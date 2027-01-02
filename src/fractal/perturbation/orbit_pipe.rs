//! Orbite de référence À LA CHAÎNE : les étages d'`orbit_fixed` avancent chacun
//! sur un cœur, avec jusqu'à `RING` pas d'avance sur le suivant.
//!
//! Un pas dépend du précédent, mais un étage ne dépend que des blocs plus hauts :
//! la latence entre cœurs ne se paie qu'au départ et à l'arrêt d'un tronçon, pas à
//! chaque pas comme dans `orbit_par`.
//!
//! Un TRONÇON part d'un `z` entier et finit au premier de : la borne demandée, un
//! chiffre de garde plein, un point trop petit pour être lu sur les premiers blocs, ou
//! l'arrêt voulu par le lecteur. Chaque fil ne peut qu'ABAISSER ce pas d'arrêt, et
//! chacun va jusqu'au plus petit : le résultat ne dépend ni du nombre de fils ni de
//! leur vitesse. Un fil seul fait les mêmes opérations.
//!
//! Synchronisation : un compteur par étage, écrit par lui seul. L'étage i attend que
//! `i − 1` ait publié le pas, et que `i + 1` ait fini de lire la case qu'il réécrit.

use rug::Complex;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

use super::orbit_fixed::{Plan, Point, Shared, MAX_STAGES, RING};

/// `FRACTALL_ORBIT_FIXED=0` : pas MPFR partout (A/B).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        super::orbit_fixed::supported()
            && !matches!(std::env::var("FRACTALL_ORBIT_FIXED").ok().as_deref().map(str::trim), Some("0") | Some("off"))
    })
}

#[repr(align(128))]
#[derive(Default)]
struct Line<T>(T);

struct Job {
    plan: Shared,
    stages: usize,
    reader: usize,
}

/// Points lus gardés : l'étage qui lit a au plus `RING` pas d'avance par étage
/// jusqu'à l'appelant.
const POINTS: usize = 128;
const _: () = assert!(POINTS > RING * MAX_STAGES);

/// Case du point lu, entre l'étage qui lit et le fil appelant.
struct Slot(std::cell::UnsafeCell<[Point; POINTS]>);
// SAFETY : une case n'est écrite qu'entre sa lecture et sa publication, ordonnées
// par les compteurs.
unsafe impl Sync for Slot {}

struct State {
    /// Numéro du tronçon ; change quand `job` est prêt.
    round: Line<AtomicU64>,
    job: Mutex<Option<Arc<Job>>>,
    /// Dernier pas du tronçon (ne fait que baisser).
    stop: Line<AtomicUsize>,
    /// Pas publiés par chaque étage ; le dernier compteur est celui du lecteur.
    done: [Line<AtomicUsize>; MAX_STAGES + 1],
    /// Fils encore dans le tronçon.
    busy: Line<AtomicUsize>,
    quit: AtomicBool,
    points: Slot,
    /// Fils endormis entre deux tronçons.
    asleep: [AtomicBool; MAX_STAGES],
}

/// Tours d'attente d'un fil sans travail avant de s'endormir.
const IDLE: u32 = 20_000;
/// Pas d'avance repris à chaque attente.
const BATCH: usize = 3;
/// Pas à plusieurs étages faits par un fil seul avant d'en lancer d'autres : une
/// orbite courte ne paie pas leur démarrage.
const WARM_UP: usize = 1_500;

/// Attente active, puis main rendue si la machine est chargée.
struct Wait(u32);
impl Wait {
    #[inline]
    fn once(&mut self) {
        self.0 += 1;
        if self.0 < 4_000 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

impl State {
    #[inline]
    fn stopped(&self, k: usize) -> bool {
        self.stop.0.load(Ordering::Acquire) < k
    }

    /// Attend que l'étage (ou le lecteur) `who` ait fini le pas `k`, `slack` pas
    /// plus tôt. Faux : le tronçon finit avant `k`.
    ///
    /// Quitte à attendre, prendre [`BATCH`] pas d'avance : sinon deux étages qui se
    /// talonnent se disputent les mêmes lignes de cache à chaque pas. Chaque
    /// voisin a son attente : un étage du même fil n'a jamais d'avance à donner.
    #[inline]
    fn wait(&self, who: usize, k: usize, slack: usize) -> bool {
        let mut ahead = 0;
        let mut wait = Wait(0);
        while self.done[who].0.load(Ordering::Acquire) + slack <= k + ahead {
            let stop = self.stop.0.load(Ordering::Acquire);
            if stop < k || self.quit.load(Ordering::Relaxed) {
                return false;
            }
            ahead = BATCH.min(stop - k);
            wait.once();
        }
        true
    }

    /// Pas `k` de l'étage `i`, attentes comprises. Faux : rien à faire, le tronçon
    /// finit avant.
    #[inline]
    fn step(&self, job: &Job, i: usize, k: usize) -> bool {
        let next = if i + 1 < job.stages { i + 1 } else { MAX_STAGES };
        if (i > 0 && !self.wait(i - 1, k, 0)) || !self.wait(next, k, RING) {
            return false;
        }
        let stop = self.stop.0.load(Ordering::Acquire);
        if stop < k {
            return false;
        }
        // SAFETY : message `k` publié par l'étage d'avant et gardé tant que notre
        // compteur ne dépasse pas `k` ; notre case `k` de message (et de point)
        // n'est relue que par des pas finis d'après `done`.
        let full = unsafe {
            let out = (i == job.reader).then(|| &mut (*self.points.0.get())[k % POINTS]);
            if job.stages > 1 {
                let read = i > 0 && self.done[i - 1].0.load(Ordering::Relaxed) > k + 1;
                let write = self.done[next].0.load(Ordering::Relaxed) + RING > k + 1;
                job.plan.prefetch(i, k + 1, read, write);
            }
            let p: *mut Point = out.map_or(std::ptr::null_mut(), |o| o);
            let full = job.plan.step(i, k, stop == k, p.as_mut());
            if !p.is_null() && !(*p).known && k > 0 {
                self.stop.0.fetch_min(k, Ordering::AcqRel);
            }
            full
        };
        if full {
            self.stop.0.fetch_min(k + 1, Ordering::AcqRel);
        }
        self.done[i].0.store(k + 1, Ordering::Release);
        true
    }

    /// Un fil : ses étages, tour à tour.
    fn work(&self, job: &Job, mine: std::ops::Range<usize>) {
        let mut k = 0;
        while mine.clone().all(|i| self.step(job, i, k)) {
            k += 1;
        }
    }
}

/// Étages confiés au fil `w` parmi `threads`.
fn share(w: usize, threads: usize, stages: usize) -> std::ops::Range<usize> {
    (w * stages).div_ceil(threads)..((w + 1) * stages).div_ceil(threads)
}

/// Ce que l'appelant fait d'un point.
pub(super) enum Next {
    Go,
    /// Le tronçon s'arrête à ce point.
    Stop,
}

/// Moteur d'une orbite : ses fils et ses derniers découpages.
pub(super) struct Pipe {
    state: Arc<State>,
    helpers: Vec<JoinHandle<()>>,
    /// Fils à lancer une fois l'orbite reconnue longue.
    wanted: usize,
    warm: usize,
    plans: VecDeque<Box<Plan>>,
    c: Complex,
    real: bool,
    /// Étages au plus d'un découpage.
    most: usize,
}

impl Pipe {
    /// `real` : orbite sur l'axe réel. `cores` : fils au plus, appelant compris.
    /// `most` : étages au plus (l'orbite en dépend, pas des fils).
    pub fn new(c: &Complex, real: bool, cores: usize, most: usize) -> Self {
        let state = Arc::new(State {
            round: Line::default(),
            job: Mutex::new(None),
            stop: Line::default(),
            done: Default::default(),
            busy: Line::default(),
            quit: AtomicBool::new(false),
            points: Slot(std::cell::UnsafeCell::new([Point::default(); POINTS])),
            asleep: Default::default(),
        });
        let wanted = (cores.max(1) - 1).min(MAX_STAGES);
        Self { state, helpers: Vec::new(), wanted, warm: 0, plans: VecDeque::new(), c: c.clone(), real, most }
    }

    fn start(&mut self) {
        let threads = std::mem::take(&mut self.wanted);
        for w in 0..threads {
            let sh = Arc::clone(&self.state);
            let Ok(h) = std::thread::Builder::new().name("fractall-orbit".into()).spawn(move || helper(&sh, w, threads)) else {
                // Parts calculées pour `threads` fils : sans eux tous, un seul fil.
                quit(&self.state, &mut self.helpers);
                return;
            };
            self.helpers.push(h);
        }
    }

    /// Fils au plus sur cette machine.
    pub fn cores() -> usize {
        std::thread::available_parallelism().map_or(1, |n| n.get()).min(rayon::current_num_threads())
    }

    /// Avance `z` d'au plus `limit` pas sur `n` chiffres de fraction, blocs à `guard`
    /// chiffres de garde. `read(point, dernier)`
    /// reçoit les points 1, 2, … ; rend (pas faits, dernier point déjà lu). `z`, à
    /// `prec` bits, porte alors le dernier point.
    pub fn run(
        &mut self,
        z: &mut Complex,
        n: usize,
        guard: usize,
        prec: u32,
        limit: usize,
        digits: bool,
        mut read: impl FnMut(&Point, bool) -> Next,
    ) -> (usize, bool) {
        let mut plan = match self.plans.iter().position(|p| (p.n, p.guard) == (n, guard)) {
            Some(at) => self.plans.remove(at).unwrap(),
            None => {
                self.plans.truncate(5);
                Box::new(Plan::new(&self.c, n, guard, self.most, self.real, digits))
            }
        };
        plan.load(z);
        if plan.stages() > 1 && self.wanted > 0 {
            self.warm += limit;
            if self.warm > WARM_UP {
                self.start();
            }
        }
        let st = &*self.state;
        st.stop.0.store(limit, Ordering::Relaxed);
        for d in &st.done {
            d.0.store(0, Ordering::Relaxed);
        }
        let (stages, reader) = (plan.stages(), plan.reader);
        let job = Arc::new(Job { plan: plan.shared(), stages, reader });
        // Un seul étage : aucun fil à réveiller.
        let alone = self.helpers.is_empty() || stages == 1;
        if !alone {
            // Publier le numéro et le travail sous le même verrou. Un fil
            // inutilisé au tour précédent peut encore être en train de le lire.
            let mut slot = st.job.lock().unwrap();
            *slot = Some(Arc::clone(&job));
            let used = self.helpers.len().min(stages);
            st.busy.0.store(used, Ordering::Relaxed);
            st.round.0.fetch_add(1, Ordering::SeqCst);
            drop(slot);
            for (h, asleep) in self.helpers.iter().zip(&st.asleep).take(used) {
                if asleep.load(Ordering::SeqCst) {
                    h.thread().unpark();
                }
            }
        }
        // Si le lecteur panique, arrêter les fils AVANT de libérer le plan
        // dont ils ont les pointeurs. En temps normal, busy suffit.
        struct Running<'a>(&'a State, &'a mut Vec<JoinHandle<()>>);
        impl Drop for Running<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    quit(self.0, self.1);
                }
            }
        }
        let running = Running(st, &mut self.helpers);
        let mut last_read = false;
        let mut k = 0;
        loop {
            if alone {
                if !(0..stages).all(|i| st.step(&job, i, k)) {
                    break;
                }
            } else {
                let mut wait = Wait(0);
                while st.done[stages - 1].0.load(Ordering::Acquire) <= k && !st.stopped(k) {
                    if st.quit.load(Ordering::Relaxed) {
                        panic!("orbit pipeline: helper failed");
                    }
                    wait.once();
                }
                if st.stopped(k) {
                    break;
                }
            }
            if k > 0 {
                // SAFETY : point `k` publié (tous les étages ont fini ce pas), et sa
                // case n'est réécrite qu'après notre compteur.
                let point = unsafe { (*st.points.0.get())[k % POINTS] };
                last_read = point.known;
                if !point.known {
                    break;
                }
                if let Next::Stop = read(&point, st.stop.0.load(Ordering::Acquire) == k) {
                    st.stop.0.fetch_min(k, Ordering::AcqRel);
                    break;
                }
            }
            k += 1;
            st.done[MAX_STAGES].0.store(k, Ordering::Release);
        }
        if !alone {
            let mut wait = Wait(0);
            while st.busy.0.load(Ordering::Acquire) != 0 {
                if running.1.iter().any(|h| h.is_finished()) {
                    panic!("orbit pipeline: a helper thread stopped in the middle of a run");
                }
                wait.once();
            }
        }
        drop(running);
        let end = st.stop.0.load(Ordering::Acquire);
        plan.store(end, z, prec);
        self.plans.push_front(plan);
        (end, last_read && k >= end)
    }
}

fn quit(state: &State, helpers: &mut Vec<JoinHandle<()>>) {
    state.quit.store(true, Ordering::SeqCst);
    for h in helpers.drain(..) {
        h.thread().unpark();
        let _ = h.join();
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        quit(&self.state, &mut self.helpers);
    }
}

fn helper(st: &State, w: usize, threads: usize) {
    struct Failure<'a>(&'a State);
    impl Drop for Failure<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                self.0.quit.store(true, Ordering::Release);
            }
        }
    }
    let _failure = Failure(st);
    let mut seen = 0;
    let mut wait = Wait(0);
    loop {
        if st.quit.load(Ordering::Acquire) {
            return;
        }
        let round = st.round.0.load(Ordering::Acquire);
        if round == seen {
            wait.once();
            if wait.0 > IDLE {
                st.asleep[w].store(true, Ordering::SeqCst);
                if st.round.0.load(Ordering::SeqCst) == seen && !st.quit.load(Ordering::SeqCst) {
                    std::thread::park();
                }
                st.asleep[w].store(false, Ordering::SeqCst);
            }
            continue;
        }
        let job = {
            let slot = st.job.lock().unwrap();
            seen = st.round.0.load(Ordering::Relaxed);
            slot.clone()
        };
        if let Some(job) = job {
            let threads = threads.min(job.stages);
            if w < threads {
                st.work(&job, share(w, threads, job.stages));
                st.busy.0.fetch_sub(1, Ordering::AcqRel);
                wait = Wait(0);
            }
        }
    }
}

#[cfg(test)]
#[path = "orbit_pipe_tests.rs"]
mod tests;
