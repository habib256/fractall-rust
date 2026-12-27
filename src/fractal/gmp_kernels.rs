//! Noyaux de multiplication de GMP adaptés au processeur.
//!
//! La bibliothèque est compilée avec tous ses noyaux et choisit au premier appel
//! d'après une liste de modèles. Celle de GMP 6.3.0 s'arrête à Kaby Lake : tout
//! processeur Intel plus récent reçoit les noyaux x86-64 GÉNÉRIQUES, et sa
//! branche Skylake teste BMI2 sans relire la feuille CPUID qui le porte. Les
//! noyaux Haswell / Broadwell, présents dans la même bibliothèque, ne demandent
//! que BMI2 et ADX : sur un i7-10700F un produit long y coûte 30 % de moins, un
//! carré 40 % de moins.
//!
//! [`tune`] les installe dans la table d'aiguillage. Rien n'est touché si la
//! version de GMP n'est pas celle dont la table est décrite ici, si le processeur
//! n'a pas les instructions, ou si une seule case à changer ne contient pas le
//! noyau générique attendu. Les noyaux calculent tous le même résultat exact :
//! aucun bit d'aucun rendu n'en dépend. `FRACTALL_GMP_KERNELS=0` garde le choix de
//! GMP.

/// À appeler avant un calcul GMP long ; sans effet après la première fois.
pub fn tune() {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        static DONE: std::sync::Once = std::sync::Once::new();
        DONE.call_once(|| {
            linux::install();
        });
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod linux {
    use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

    /// `struct cpuvec_t` de `gmp-impl.h` (6.3.0) : 37 noyaux, 5 seuils.
    #[repr(C)]
    struct Table {
        kernels: [AtomicPtr<u8>; 37],
        thresholds: [AtomicU64; 5],
    }

    /// Un noyau de la bibliothèque : seule son adresse sert ici.
    type Kernel = unsafe extern "C" fn();

    macro_rules! kernels {
        ($($slot:literal: $generic:ident, $sandy:ident => $best:ident;)*) => {
            extern "C" {
                $(fn $generic(); fn $sandy(); fn $best();)*
            }
            /// (case, noyaux que GMP a pu y mettre, noyau voulu).
            const KERNELS: &[(usize, [Kernel; 2], Kernel)] = &[$(($slot, [$generic, $sandy], $best)),*];
        };
    }

    kernels! {
        0: __gmpn_add_n_x86_64, __gmpn_add_n_coreisbr => __gmpn_add_n_coreihwl;
        3: __gmpn_addmul_1_x86_64, __gmpn_addmul_1_coreisbr => __gmpn_addmul_1_coreibwl;
        25: __gmpn_mul_1_x86_64, __gmpn_mul_1_coreisbr => __gmpn_mul_1_coreibwl;
        26: __gmpn_mul_basecase_fat, __gmpn_mul_basecase_coreisbr => __gmpn_mul_basecase_coreibwl;
        27: __gmpn_mullo_basecase_fat, __gmpn_mullo_basecase_coreisbr => __gmpn_mullo_basecase_coreibwl;
        30: __gmpn_redc_1_fat, __gmpn_redc_1_coreisbr => __gmpn_redc_1_coreihwl;
        4: __gmpn_addmul_2_fat, __gmpn_addmul_2_coreisbr => __gmpn_addmul_2_coreihwl;
        33: __gmpn_sqr_basecase_fat, __gmpn_sqr_basecase_coreisbr => __gmpn_sqr_basecase_coreibwl;
        34: __gmpn_sub_n_x86_64, __gmpn_sub_n_coreisbr => __gmpn_sub_n_coreihwl;
        36: __gmpn_submul_1_x86_64, __gmpn_submul_1_coreisbr => __gmpn_submul_1_coreihwl;
    }

    extern "C" {
        static __gmpn_cpuvec: Table;
        static __gmp_version: *const std::ffi::c_char;
        fn __gmpn_cpuvec_init();
        fn __gmpn_lshift_x86_64();
        fn __gmpn_lshift_coreisbr();
        fn __gmpn_rshift_x86_64();
        fn __gmpn_rshift_coreisbr();
    }

    /// Décalages : la variante Sandy Bridge est la dernière.
    const SHIFTS: [(usize, [Kernel; 2], Kernel); 2] = [
        (14, [__gmpn_lshift_x86_64, __gmpn_lshift_coreisbr], __gmpn_lshift_coreisbr),
        (32, [__gmpn_rshift_x86_64, __gmpn_rshift_coreisbr], __gmpn_rshift_coreisbr),
    ];

    /// Seuils de Karatsuba et Toom-3 (produit, carré) mesurés par GMP pour
    /// Broadwell, et bornes de ceux qu'on accepte de remplacer.
    const THRESHOLDS: [u64; 4] = [26, 73, 34, 117];

    /// Vrai si les noyaux ont été changés.
    pub(super) fn install() -> bool {
        let off = matches!(std::env::var("FRACTALL_GMP_KERNELS").ok().as_deref().map(str::trim), Some("0") | Some("off"));
        // AVX2 écarte des Pentium qui annoncent BMI2 sans l'avoir.
        if off
            || !std::arch::is_x86_feature_detected!("adx")
            || !std::arch::is_x86_feature_detected!("bmi2")
            || !std::arch::is_x86_feature_detected!("avx2")
        {
            return false;
        }
        // SAFETY : symboles de la GMP liée statiquement ; la table est celle de la
        // version vérifiée, et n'est écrite que si chaque case contient bien un
        // noyau connu. Écritures atomiques d'adresses de noyaux équivalents.
        unsafe {
            if std::ffi::CStr::from_ptr(__gmp_version).to_bytes() != b"6.3.0" {
                return false;
            }
            __gmpn_cpuvec_init();
            let table = &__gmpn_cpuvec;
            let all = || KERNELS.iter().chain(&SHIFTS);
            let known = all().all(|(slot, from, _)| {
                let now = table.kernels[*slot].load(Ordering::Relaxed);
                from.iter().any(|&k| k as *mut u8 == now)
            });
            let sane = table.thresholds.iter().all(|t| (4..1000).contains(&t.load(Ordering::Relaxed)));
            if !known || !sane {
                return false;
            }
            for (slot, _, to) in all() {
                table.kernels[*slot].store(*to as *mut u8, Ordering::Relaxed);
            }
            for (t, v) in table.thresholds.iter().zip(THRESHOLDS) {
                t.store(v, Ordering::Relaxed);
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use rug::{integer::Order, Assign, Integer};

    /// Produit, carré et reste contre une multiplication à la main, de 1 à 260
    /// mots : tous les noyaux et tous les seuils traversés.
    #[test]
    fn long_products_are_exact() {
        super::tune();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Mots pleins ou vides : retenues les plus longues.
            match seed % 5 {
                0 => u64::MAX,
                1 => 0,
                _ => seed,
            }
        };
        let schoolbook = |a: &[u64], b: &[u64]| {
            let mut out = vec![0u64; a.len() + b.len()];
            for (i, &x) in a.iter().enumerate() {
                let mut carry = 0u128;
                for (j, &y) in b.iter().enumerate() {
                    carry += x as u128 * y as u128 + out[i + j] as u128;
                    out[i + j] = carry as u64;
                    carry >>= 64;
                }
                out[i + b.len()] = carry as u64;
            }
            out
        };
        let int = |d: &[u64]| Integer::from_digits(d, Order::Lsf);
        let mut p = Integer::new();
        for n in 1..=260usize {
            let a: Vec<u64> = (0..n).map(|_| next()).collect();
            let b: Vec<u64> = (0..(n * 2).div_ceil(3)).map(|_| next()).collect();
            let c: Vec<u64> = (0..n).map(|_| next()).collect();
            for (x, y) in [(&a, &b), (&a, &c)] {
                p.assign(&int(x) * &int(y));
                assert_eq!(p, int(&schoolbook(x, y)), "produit, {n} mots");
                assert_eq!(Integer::from(&p + &int(x)) - &p, int(x), "somme, {n} mots");
                let shift = (n % 63 + 1) as u32;
                assert_eq!(Integer::from(&p << shift) >> shift, p, "décalage, {n} mots");
                let d = int(y) + 1u32;
                let (q, r) = p.clone().div_rem(d.clone());
                assert!(r < d);
                assert_eq!(q * d + r, p, "division, {n} mots");
            }
            assert_eq!(int(&a).square(), int(&schoolbook(&a, &a)), "carré, {n} mots");
        }
    }

    /// Exponentiation modulaire (réduction de Montgomery) contre des restes
    /// successifs.
    #[test]
    fn modular_powers_are_exact() {
        super::tune();
        for bits in [64u32, 200, 700, 1500, 4000] {
            let m = (Integer::from(1) << bits) - 159u32;
            let base = (Integer::from(1) << (bits - 3)) / 7u32;
            let mut want = Integer::from(1);
            for _ in 0..45 {
                want = want * &base % &m;
            }
            assert_eq!(base.pow_mod(&Integer::from(45), &m).unwrap(), want, "{bits} bits");
        }
    }
}
