//! Pixel posé sur la référence (centre d'une image de dimensions impaires) après
//! la fin de celle-ci.
//!
//! Son écart est nul sur toute la référence : il en hérite l'erreur `E`, puis
//! repart de `δ = Z[N]`. [`super::delta::central_bound`] le refuse dès que `E`
//! dépasse l'arrondi du double-double ; l'étage quad-double le garantissait en
//! relisant toute l'orbite (1,2 s sur triangle) parce qu'il COMPTE cette erreur.
//! Le double-double en fait autant ici : il part de `E` et ajoute, à chaque pas,
//! ce que l'arrondi de la référence y met.

use num_complex::Complex64;

use super::orbit::ReferenceOrbit;
use super::types::FloatExp;
use crate::fractal::bytecode::pixel_loop::PixelLoopLimits;
use crate::fractal::bytecode::pixel_loop_dd::lanes;

/// `FRACTALL_CENTRAL_DD=0` : le pixel central part aux étages suivants, comme avant.
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_CENTRAL_DD").as_deref(), Ok("0") | Ok("off")))
}

/// Ce que le double-double dit du pixel central.
#[derive(Clone, Copy, Debug)]
pub(super) enum Central {
    Done(u32, Complex64),
    /// Le double-double ne suffit pas.
    Lost,
    /// L'erreur de la référence, à elle seule, noie le pixel : aucun étage qui la
    /// relit n'y peut rien.
    BeyondReference,
}

/// Erreur de la pseudo-orbite de référence, pas à pas.
pub(super) struct Inherited {
    /// Au dernier point.
    end: FloatExp,
    /// Aux points `1 + 32·k`, d'où partent les sauts.
    marks: Vec<FloatExp>,
    /// Arrondi relatif d'un pas.
    unit: FloatExp,
}

impl Inherited {
    /// `None` : noyée avant la fin.
    pub(super) fn new(orbit: &ReferenceOrbit, prec: u32) -> Option<Self> {
        let z = &orbit.z_ref_f64;
        let c = orbit.cref.norm();
        let unit = FloatExp::new(1.0, 2 - prec.min(1 << 30) as i32);
        let mut e = FloatExp::zero();
        let mut marks = Vec::with_capacity(z.len() / 32 + 1);
        for m in 1..z.len() {
            let size = z[m - 1].norm();
            // Retour près de 0, sous le f64 : un plancher y gonflerait l'erreur de
            // centaines de bits.
            e = if size > 1e-250 {
                e * (2.0 * (size + e.to_f64()))
            } else {
                let z = orbit.z_ref[m - 1];
                e * ((z.re.abs() + z.im.abs() + e) * 2.0)
            };
            e = e + unit * (z[m].norm() + c);
            if !(e.to_f64() < 1e30) {
                return None;
            }
            if m & 31 == 1 {
                marks.push(e);
            }
        }
        Some(Inherited { end: e, marks, unit })
    }
}

/// Mène le pixel central au-delà de la référence `orbit` (orbite f64 du cache),
/// dont `z` est la lecture double-double.
pub(super) fn settle(
    orbit: &ReferenceOrbit,
    prec: u32,
    z: lanes::DdOrbit,
    table: &lanes::DdTable,
    limits: &PixelLoopLimits,
) -> Central {
    if orbit.z_ref_f64.len() != z.exact.len() || orbit.z_ref.len() != z.exact.len() {
        return Central::Lost;
    }
    let verdict = Inherited::new(orbit, prec).map_or(Central::BeyondReference, |from| {
        let start = lanes::Start { err: from.end, marks: &from.marks, unit: from.unit, c_abs: orbit.cref.norm() };
        match lanes::central(z, table, limits, &start) {
            Some(Ok((n, z))) => Central::Done(n, z),
            Some(Err(true)) => Central::BeyondReference,
            _ => Central::Lost,
        }
    });
    if super::perf_enabled() {
        eprintln!("[RELIABILITY-CENTRAL] {verdict:?}");
    }
    verdict
}
