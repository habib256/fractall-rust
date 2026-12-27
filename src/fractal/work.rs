//! Travail des corrections à précision croissante (bords chaotiques).
//!
//! Le nombre de bits qu'un compte exige croît comme le compte : l'exactitude
//! y coûte `n³`. Seul un budget de TRAVAIL la borne. Il se compte dans un
//! modèle fixe (ns·fil de la machine de référence), jamais en secondes
//! écoulées : l'image ne dépend ni de la machine ni de sa charge.

use std::cell::Cell;

/// Travail maximal d'une correction (~4 minutes sur 16 fils).
const FRAME_BUDGET: f64 = 4e12;

/// Travail que le choix AUTOMATIQUE des itérations s'autorise par image
/// (~20 s sur 16 fils) : au-delà, un plafond plus haut ne rendrait que des
/// comptes trop chers pour être garantis.
pub const AUTO_BUDGET: f64 = 3e11;

thread_local! {
    static NEEDED: Cell<f64> = const { Cell::new(0.0) };
}

/// `FRACTALL_DIRECT_WORK_BUDGET=x` : `x` fois le budget de travail d'une image
/// (lu une fois ; `inf` : aucun, `0` : pas de correction longue).
pub(crate) fn frame_budget() -> f64 {
    static B: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let x = std::env::var("FRACTALL_DIRECT_WORK_BUDGET").ok().and_then(|v| v.trim().parse::<f64>().ok());
        FRAME_BUDGET * x.filter(|x| *x >= 0.0).unwrap_or(1.0)
    })
}

/// Durée qu'un seul pixel peut demander (5 s) : il n'occupe qu'un fil ou trois,
/// et l'image entière l'attend.
pub(crate) fn pixel_budget() -> f64 {
    frame_budget() / 800.0
}

/// Une correction du rendu en cours exige `work` pour tout garantir. Appelé
/// sur le fil qui rend l'image.
pub(crate) fn report(work: f64) {
    NEEDED.with(|n| n.set(n.get() + work));
}

/// Travail exigé par le dernier rendu de CE fil ([`crate::render::render_request`]
/// remet le compteur à zéro en entrée).
pub fn take() -> f64 {
    NEEDED.with(|n| n.replace(0.0))
}

/// Plus haut plafond abordable, sachant que `cap` exige `work` par image :
/// au plus `cap` si le budget est déjà dépassé.
pub fn affordable_cap(cap: u32, work: f64) -> u32 {
    if work <= 0.0 {
        return u32::MAX;
    }
    (cap as f64 * (AUTO_BUDGET / work).cbrt()).min(u32::MAX as f64) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affordable_cap_follows_the_cubic_cost() {
        assert_eq!(affordable_cap(5000, 0.0), u32::MAX);
        assert_eq!(affordable_cap(5000, AUTO_BUDGET), 5000);
        assert_eq!(affordable_cap(5000, 8.0 * AUTO_BUDGET), 2500);
        assert!(affordable_cap(5000, AUTO_BUDGET / 27.0).abs_diff(15000) <= 1);
    }

    #[test]
    fn work_is_counted_per_thread_and_taken_once() {
        take();
        report(2.0);
        report(3.0);
        assert_eq!(std::thread::spawn(take).join().unwrap(), 0.0);
        assert_eq!((take(), take()), (5.0, 0.0));
    }
}
