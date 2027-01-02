//! `orbit_steps` sur un processeur sans noyau vectoriel : pas MPFR partout.

use num_complex::Complex64;
use rug::Complex;

use super::orbit_descent::{AtomPeriod, Growth};
use super::orbit_qd::QdOrbit;
use super::types::ComplexExp;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Steps;

/// Jamais construit.
pub(super) enum Engine {}

#[allow(dead_code)]
pub(super) struct Out<'a> {
    pub z_ref: &'a mut Vec<ComplexExp>,
    pub z_ref_f64: &'a mut Vec<Complex64>,
    pub z_ref_lo: Option<&'a mut Vec<Complex64>>,
    pub z_ref_qd: Option<&'a mut QdOrbit>,
    pub growth: &'a mut Growth,
    pub atom: Option<&'a mut AtomPeriod>,
    pub atom_hit: bool,
}

impl Engine {
    pub(super) fn new(_: &Complex, _: u32, _: bool) -> Option<Self> {
        None
    }

    pub(super) fn ready(&self, _: &Steps, _: u32, _: &Growth, _: ComplexExp) -> bool {
        match *self {}
    }

    pub(super) fn run(&mut self, _: &mut Steps, _: &mut Complex, _: u32, _: u32, _: &mut Out) -> (u32, bool) {
        match *self {}
    }
}
