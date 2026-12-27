//! Itération GMP de l'orbite de référence sur TROIS cœurs (G14.3).
//!
//! L'orbite de référence est le seul travail strictement séquentiel du
//! rendu : pendant qu'elle tourne, tous les autres cœurs attendent. À haute
//! précision un pas est fait de trois carrés INDÉPENDANTS
//! (`orbit::three_squares_step`) :
//!
//! ```text
//! a = re²    b = im²    s = (re+im)²      re' = a − b + cr    im' = s − a − b + ci
//! ```
//!
//! [`ParSqr`] confie `a` et `b` à deux fils assistants (un seul sur une machine
//! à deux cœurs) pendant que le fil appelant calcule `s`. Mêmes opérations MPFR,
//! mêmes précisions, même ordre : l'orbite est **identique au bit près** à celle
//! du pas en série (verrou `par_sqr_matches_serial_step_bit_for_bit`), donc aussi
//! à sa relecture. Un carré coûte 0,67 fois un produit au-delà de 2 000 bits : en
//! série les trois carrés valent les deux produits de `fast_sqr_step`, à trois
//! cœurs ils en font gagner un tiers.
//!
//! Synchronisation : une itération dure ~1 µs, un réveil de fil 10 à 50 µs —
//! l'assistant ATTEND ACTIVEMENT entre deux tâches. Aucun `unsafe` : les
//! `Float` changent de propriétaire par une case (`Mutex<Option<…>>`, jamais
//! disputée — les accès alternent).
//!
//! ⚠️ **Une tâche se RÉCLAME par un échange atomique** (`POSTED → TAKEN` pour
//! l'assistant, `POSTED → IDLE` pour la reprise par l'appelant) : celui qui
//! gagne l'échange, et lui seul, vide la case. La première version laissait
//! l'assistant vider la case sur la foi d'un `POSTED` LU plus tôt : retardé
//! entre la lecture et la case, il pouvait prendre la tâche SUIVANTE avant
//! que l'appelant n'ait écrit son `POSTED`, la finir, écrire `DONE` — que le
//! `POSTED` tardif écrasait : appelant en attente de `DONE` pour toujours,
//! deux cœurs à 100 %, rendu bloqué (trouvé à la relecture, 2026-11-06,
//! reproduit sur modèle avec deux retards injectés ; protocole exercé sous
//! préemption par `claimed_handoff_survives_preemption_at_every_step`).
//!
//! Garde-fous :
//! - **reprise** : si l'assistant n'a pas encore pris la tâche quand le fil
//!   appelant a fini sa multiplication, celui-ci la reprend et la fait
//!   lui-même — machine saturée, on retombe au coût série plus deux verrous ;
//! - **mise à l'écart** : une attente anormalement longue (assistant
//!   désordonnancé en pleine multiplication) ou des reprises en rafale
//!   renvoient au pas série, assistant ENDORMI (`park`), pour une fenêtre
//!   qui double à chaque récidive (`BACKOFF_ITERS` → `BACKOFF_MAX`) : sur
//!   une machine saturée le coût converge vers celui de la série ;
//! - **seuil de précision** (`FRACTALL_ORBIT_PAR_MIN_BITS`, au moins celui des
//!   trois carrés, `orbit::THREE_SQUARES_BITS`) : en dessous, la
//!   synchronisation coûte plus que la multiplication épargnée ;
//! - `FRACTALL_ORBIT_PAR=0` coupe tout (A/B).

use rug::{Assign, Complex, Float};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

/// Précision minimale (bits) par défaut à partir de laquelle l'assistant est
/// lancé (Comet Lake : 1 021 ns contre 869 en série à 2 100 bits, 1 074 contre
/// 1 151 à 2 560, moitié moins à 8 000 — `lone_pixel::tests::bench_step`).
pub const PAR_MIN_BITS_DEFAULT: u32 = 2560;

/// Première fenêtre série après une attente anormale ou une rafale de
/// reprises ; doublée à chaque récidive jusqu'à `BACKOFF_MAX`, ramenée ici
/// après une fenêtre parallèle sans incident.
const BACKOFF_ITERS: u64 = 4_096;
const BACKOFF_MAX: u64 = 1 << 20;
/// Tours d'attente active avant de regarder l'horloge (quelques µs).
const SPINS_BEFORE_CLOCK: u32 = 2_000;
/// Reprises consécutives au-delà desquelles l'assistant est jugé affamé.
const STARVED_STEALS: u32 = 4_096;

const IDLE: u32 = 0;
const POSTED: u32 = 1;
const DONE: u32 = 2;
const QUIT: u32 = 3;
/// Tâche réclamée par l'assistant, calcul en cours.
const TAKEN: u32 = 5;
/// Assistant endormi pendant une fenêtre série.
const PARKED: u32 = 4;

fn par_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("FRACTALL_ORBIT_PAR").ok().as_deref().map(str::trim),
            Some("0") | Some("off")
        )
    })
}

fn par_min_bits() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("FRACTALL_ORBIT_PAR_MIN_BITS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(PAR_MIN_BITS_DEFAULT)
            .max(super::orbit::THREE_SQUARES_BITS)
    })
}

struct Shared {
    /// Nombre à élever au carré.
    job: Mutex<Option<Float>>,
    /// Son carré.
    result: Mutex<Option<Float>>,
    state: AtomicU32,
}

fn helper_loop(sh: &Shared) {
    let mut spins = 0u32;
    loop {
        match sh.state.load(Ordering::Acquire) {
            QUIT => return,
            PARKED => {
                // Fenêtre série : dormir jusqu'au `unpark` (réveils parasites
                // tolérés : l'état est relu).
                std::thread::park();
                spins = 0;
                continue;
            }
            POSTED => {
                // Réclamation atomique : la lecture ci-dessus peut être
                // périmée (tâche reprise entre-temps, tâche suivante en cours
                // de dépôt). Seul le gagnant de l'échange touche la case.
                if sh
                    .state
                    .compare_exchange(POSTED, TAKEN, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    test_delay(DelayPoint::HelperClaimed);
                    let mut x = sh
                        .job
                        .lock()
                        .unwrap()
                        .take()
                        .expect("task claimed but slot empty");
                    x.square_mut();
                    *sh.result.lock().unwrap() = Some(x);
                    // `TAKEN → DONE` par échange : si l'appelant a été lâché
                    // entre-temps (`QUIT` posé par `Drop` pendant le
                    // déroulement d'une panique), ne pas l'écraser — sortir.
                    if sh
                        .state
                        .compare_exchange(TAKEN, DONE, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                    {
                        return;
                    }
                    spins = 0;
                    continue;
                }
            }
            _ => {}
        }
        test_delay(DelayPoint::HelperIdle);
        spins = spins.saturating_add(1);
        if spins < 50_000 {
            std::hint::spin_loop();
        } else {
            // Fil appelant occupé ailleurs : rendre la main.
            std::thread::yield_now();
        }
    }
}

/// Points où les tests injectent un retard (simulation d'une préemption).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
enum DelayPoint {
    HelperIdle,
    HelperClaimed,
    CallerBetweenJobAndPost,
    CallerAfterPost,
    CallerBeforeReclaim,
}

#[cfg(not(test))]
#[inline(always)]
fn test_delay(_point: DelayPoint) {}

#[cfg(test)]
fn test_delay(point: DelayPoint) {
    // Hors du test de préemption : un seul chargement atomique (les autres
    // tests du processus ne paient ni verrou ni retard).
    if !TEST_DELAY_ARMED.load(Ordering::Relaxed) {
        return;
    }
    let (target, every, micros) = *TEST_DELAY.lock().unwrap();
    if target == Some(point) {
        let n = TEST_DELAY_COUNT.fetch_add(1, Ordering::Relaxed);
        if n % every == 0 {
            std::thread::sleep(std::time::Duration::from_micros(micros));
        }
    }
}

#[cfg(test)]
static TEST_DELAY: Mutex<(Option<DelayPoint>, u32, u64)> = Mutex::new((None, 1, 0));
#[cfg(test)]
static TEST_DELAY_COUNT: AtomicU32 = AtomicU32::new(0);
#[cfg(test)]
static TEST_DELAY_ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Un fil assistant.
struct Helper {
    shared: Arc<Shared>,
    handle: Option<JoinHandle<()>>,
    /// Logé dans `z` pendant que sa composante est chez l'assistant (aucune
    /// allocation par itération).
    spare: Option<Float>,
}

impl Helper {
    fn spawn() -> Option<Self> {
        let shared = Arc::new(Shared {
            job: Mutex::new(None),
            result: Mutex::new(None),
            state: AtomicU32::new(IDLE),
        });
        let sh = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("fractall-orbit-par".into())
            .spawn(move || helper_loop(&sh))
            .ok()?;
        Some(Self { shared, handle: Some(handle), spare: Some(Float::new(2)) })
    }

    /// Confie le carré de `x` (remplacé par le substitut).
    #[inline]
    fn post(&mut self, x: &mut Float) {
        let mut job = self.spare.take().expect("spare");
        std::mem::swap(x, &mut job);
        // État IDLE ici (seul l'appelant l'écrit, et il vient de le faire) :
        // l'assistant ne peut rien réclamer avant le `POSTED` ci-dessous, et
        // la case est pleine quand il le voit.
        *self.shared.job.lock().unwrap() = Some(job);
        test_delay(DelayPoint::CallerBetweenJobAndPost);
        self.shared.state.store(POSTED, Ordering::Release);
        test_delay(DelayPoint::CallerAfterPost);
    }

    /// Récupère le carré dans `x`. Rend (repris par l'appelant, attente trop
    /// longue).
    #[inline]
    fn collect(&mut self, x: &mut Float, slow_wait: std::time::Duration) -> (bool, bool) {
        let sh = &*self.shared;
        // Reprise si l'assistant n'a pas RÉCLAMÉ la tâche (échange atomique :
        // un seul des deux fils vide la case) ; sinon attente active.
        test_delay(DelayPoint::CallerBeforeReclaim);
        if sh.state.compare_exchange(POSTED, IDLE, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            let mut job = sh.job.lock().unwrap().take().expect("task reclaimed but slot empty");
            job.square_mut();
            std::mem::swap(x, &mut job);
            self.spare = Some(job);
            return (true, false);
        }
        let mut late = false;
        let mut spins = 0u32;
        let mut since: Option<std::time::Instant> = None;
        while sh.state.load(Ordering::Acquire) != DONE {
            spins = spins.wrapping_add(1);
            if spins >= SPINS_BEFORE_CLOCK && spins % 256 == 0 {
                let t0 = *since.get_or_insert_with(std::time::Instant::now);
                if t0.elapsed() > slow_wait {
                    late = true;
                    // Assistant mort (panique) : mieux vaut une erreur
                    // franche qu'une attente sans fin.
                    if self.handle.as_ref().is_some_and(|h| h.is_finished()) {
                        panic!("multi-core orbit: the helper thread stopped in the middle of a task");
                    }
                    std::thread::yield_now();
                }
            } else {
                std::hint::spin_loop();
            }
        }
        let mut done = sh.result.lock().unwrap().take().expect("helper result");
        sh.state.store(IDLE, Ordering::Release);
        std::mem::swap(x, &mut done);
        self.spare = Some(done);
        (false, late)
    }
}

impl Drop for Helper {
    fn drop(&mut self) {
        self.shared.state.store(QUIT, Ordering::Release);
        if let Some(h) = self.handle.take() {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

/// Pas d'orbite `z ← z² + c` sur trois cœurs, bit-identique à
/// `orbit::three_squares_step`.
pub(super) struct ParSqr {
    /// Un ou deux assistants.
    helpers: Vec<Helper>,
    iter: u64,
    /// Fin de la fenêtre série en cours (assistants endormis) ; 0 = aucune.
    serial_until: u64,
    /// Longueur de la prochaine fenêtre série.
    backoff: u64,
    /// Itération à partir de laquelle une fenêtre parallèle sans incident
    /// ramène `backoff` à son plancher.
    clean_since: u64,
    steals_in_a_row: u32,
    /// Attente au-delà de laquelle un assistant est jugé désordonnancé.
    slow_wait: std::time::Duration,
    /// Précision sous laquelle un pas reste en série.
    min_bits: u32,
}

impl ParSqr {
    /// Assistants pour une orbite à `prec` bits, ou `None` si le dispositif ne
    /// s'applique pas (coupé, précision sous le seuil, machine à un seul cœur).
    pub(super) fn new(prec: u32) -> Option<Self> {
        if !par_enabled() || prec < par_min_bits() {
            return None;
        }
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rayon::current_num_threads());
        if cores < 2 {
            return None;
        }
        let mut par = Self::spawn(prec, (cores - 1).min(2))?;
        par.min_bits = par_min_bits();
        Some(par)
    }

    /// Sans les conditions d'entrée (tests).
    fn spawn(prec: u32, helpers: usize) -> Option<Self> {
        Some(Self {
            helpers: (0..helpers).map(|_| Helper::spawn()).collect::<Option<_>>()?,
            iter: 0,
            serial_until: 0,
            backoff: BACKOFF_ITERS,
            clean_since: 0,
            steals_in_a_row: 0,
            // ~30 µs + 2 ns par bit : large devant le décalage normal entre
            // deux multiplications de même taille, court devant un quantum.
            slow_wait: std::time::Duration::from_nanos(30_000 + 2 * prec as u64),
            min_bits: 0,
        })
    }

    fn park(&mut self, iters: u64) {
        self.serial_until = self.iter + iters;
        self.steals_in_a_row = 0;
        for h in &self.helpers {
            h.shared.state.store(PARKED, Ordering::Release);
        }
    }

    /// Ouvre une fenêtre série : les assistants s'endorment, la fenêtre
    /// suivante sera deux fois plus longue.
    #[cold]
    fn back_off(&mut self) {
        let iters = self.backoff;
        self.backoff = (self.backoff * 2).min(BACKOFF_MAX);
        self.park(iters);
    }

    /// Un pas `z ← z² + cref`. `t1`/`t2` : tampons à la précision de `z`
    /// (ceux de `fast_sqr_step`).
    #[inline]
    pub(super) fn step(&mut self, z: &mut Complex, cref: &Complex, t1: &mut Float, t2: &mut Float) {
        self.iter += 1;
        if z.prec().0 < self.min_bits {
            // Précision descendante : la synchronisation ne se paie plus.
            if self.iter >= self.serial_until {
                self.park(BACKOFF_ITERS);
            }
            super::orbit::fast_sqr_step(z, cref, t1, t2);
            return;
        }
        if self.serial_until != 0 {
            if self.iter < self.serial_until {
                super::orbit::three_squares_step(z, cref, t1);
                return;
            }
            // Fin de fenêtre série : réveil des assistants.
            self.serial_until = 0;
            self.clean_since = self.iter;
            for h in &self.helpers {
                h.shared.state.store(IDLE, Ordering::Release);
                if let Some(j) = h.handle.as_ref() {
                    j.thread().unpark();
                }
            }
        } else if self.backoff > BACKOFF_ITERS && self.iter - self.clean_since > 4 * self.backoff {
            self.backoff = BACKOFF_ITERS;
        }
        let (re, im) = z.as_mut_real_imag();
        t1.assign(&*re + &*im);
        self.helpers[0].post(re);
        match self.helpers.get_mut(1) {
            Some(second) => second.post(im),
            None => im.square_mut(),
        }
        t1.square_mut();
        let (stolen, late) = self.helpers[0].collect(re, self.slow_wait);
        let (stolen2, late2) = match self.helpers.get_mut(1) {
            Some(second) => second.collect(im, self.slow_wait),
            None => (false, false),
        };
        self.steals_in_a_row = if stolen || stolen2 { self.steals_in_a_row + 1 } else { 0 };
        if late || late2 || self.steals_in_a_row >= STARVED_STEALS {
            self.back_off();
        }
        super::orbit::gather_squares(re, im, cref, t1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// L'orbite sur deux cœurs est celle de `fast_sqr_step` au bit près, à
    /// chaque itération — y compris quand des pas série s'intercalent
    /// (mise à l'écart) et pour une orbite qui s'évade (valeurs énormes).
    #[test]
    fn par_sqr_matches_serial_step_bit_for_bit() {
        for &(prec, cr, ci, iters) in &[
            (192u32, -0.1234567891234, 0.6543219876543, 3000u32),
            (1024, -1.7499, 1e-9, 2000),
            (4096, -0.1234567891234, 0.6543219876543, 600),
            // Extérieur : évasion puis croissance jusqu'à l'infini MPFR.
            (512, 0.4, 0.4, 40),
        ] {
            let c = Complex::with_val(prec, (cr, ci));
            let mut zs = Complex::with_val(prec, (0.0, 0.0));
            let mut zp = Complex::with_val(prec, (0.0, 0.0));
            let mut s1 = Float::new(prec);
            let (mut p1, mut p2) = (Float::new(prec), Float::new(prec));
            for helpers in [1, 2] {
            zs.assign((0.0, 0.0));
            zp.assign((0.0, 0.0));
            let mut par = ParSqr::spawn(prec, helpers).expect("assistant");
            for i in 0..iters {
                // Force des fenêtres série (assistant endormi puis réveillé)
                // au milieu de l'orbite.
                if i == iters / 3 || i == iters / 2 {
                    par.back_off();
                    par.serial_until = par.iter + 50;
                }
                crate::fractal::perturbation::orbit::three_squares_step(&mut zs, &c, &mut s1);
                par.step(&mut zp, &c, &mut p1, &mut p2);
                let same = |a: &Float, b: &Float| {
                    (a.is_nan() && b.is_nan()) || (a == b && a.prec() == b.prec())
                };
                assert!(
                    same(zs.real(), zp.real()) && same(zs.imag(), zp.imag()),
                    "orbite ≠ à l'itération {i} (prec {prec}, {helpers} assistants)"
                );
            }
            }
        }
    }

    /// Le passage de tâche tient quand l'un ou l'autre fil est retardé à
    /// N'IMPORTE quel point du protocole (préemption simulée) : pas de
    /// blocage, orbite toujours identique au bit près. (Le blocage de la
    /// première version demandait DEUX retards conjoints ; il est exclu ici
    /// par construction — la case n'est vidée que par le gagnant d'un échange
    /// atomique — et ce test exerce le protocole sous préemption, point par
    /// point, y compris la reprise de tâche et l'attente de l'assistant.)
    #[test]
    fn claimed_handoff_survives_preemption_at_every_step() {
        // Un seul test à la fois règle les retards (état global de test).
        static SERIAL: Mutex<()> = Mutex::new(());
        let _guard = SERIAL.lock().unwrap();
        // Désarme les retards à la sortie, y compris sur panique du test.
        struct Disarm;
        impl Drop for Disarm {
            fn drop(&mut self) {
                TEST_DELAY_ARMED.store(false, Ordering::Relaxed);
                if let Ok(mut d) = TEST_DELAY.lock() {
                    *d = (None, 1, 0);
                }
            }
        }
        let _disarm = Disarm;
        TEST_DELAY_ARMED.store(true, Ordering::Relaxed);
        let prec = 256u32;
        let c = Complex::with_val(prec, (-0.1234567891234, 0.6543219876543));
        let points = [
            DelayPoint::HelperIdle,
            DelayPoint::HelperClaimed,
            DelayPoint::CallerBetweenJobAndPost,
            DelayPoint::CallerAfterPost,
            DelayPoint::CallerBeforeReclaim,
        ];
        for &point in &points {
            for &(every, micros) in &[(1u32, 30u64), (3, 200), (7, 5)] {
                *TEST_DELAY.lock().unwrap() = (Some(point), every, micros);
                let (done_tx, done_rx) = std::sync::mpsc::channel();
                let c2 = c.clone();
                let worker = std::thread::spawn(move || {
                    let mut zs = Complex::with_val(prec, (0.0, 0.0));
                    let mut zp = Complex::with_val(prec, (0.0, 0.0));
                    let mut s1 = Float::new(prec);
                    let (mut p1, mut p2) = (Float::new(prec), Float::new(prec));
                    let mut par = ParSqr::spawn(prec, 2).expect("assistant");
                    let mut ok = true;
                    for _ in 0..400 {
                        crate::fractal::perturbation::orbit::three_squares_step(&mut zs, &c2, &mut s1);
                        par.step(&mut zp, &c2, &mut p1, &mut p2);
                        ok &= zs == zp;
                    }
                    let _ = done_tx.send(ok);
                });
                let ok = done_rx
                    .recv_timeout(std::time::Duration::from_secs(20))
                    .unwrap_or_else(|_| panic!("BLOCAGE avec retard à {point:?} (1/{every}, {micros} µs)"));
                *TEST_DELAY.lock().unwrap() = (None, 1, 0);
                worker.join().unwrap();
                assert!(ok, "orbite ≠ avec retard à {point:?}");
            }
        }
    }

    /// Le fil assistant se termine quand `ParSqr` est lâché, même sans avoir
    /// jamais reçu de tâche.
    #[test]
    fn helper_thread_stops_on_drop() {
        let par = ParSqr::spawn(256, 2).expect("assistant");
        drop(par);
        // … et même endormi dans une fenêtre série.
        let mut par = ParSqr::spawn(256, 2).expect("assistant");
        par.back_off();
        std::thread::sleep(std::time::Duration::from_millis(5));
        drop(par);
    }
}
