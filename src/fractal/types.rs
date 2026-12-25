use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use super::orbit_traps::OrbitTrapType;
use rug;

/// Types de fractales pris en charge par la version CLI.
///
/// Les identifiants correspondent aux `type` C :
/// 1=Von Koch, 2=Dragon (vectoriels),
/// 3=Mandelbrot, 4=Julia, 5=JuliaSin, 6=Newton, 7=Phoenix,
/// 8=Buffalo, 9=Barnsley Julia, 10=Barnsley Mandelbrot,
/// 11=Magnet Julia, 12=Magnet Mandelbrot, 13=Burning Ship,
/// 14=Tricorn, 15=Mandelbulb, 16=Buddhabrot, 17=Lyapunov,
/// 18=Perpendicular Burning Ship, 19=Celtic, 20=Alpha Mandelbrot,
/// 21=Pickover Stalks, 22=Nova, 23=Multibrot, 24=Nebulabrot.
/// Extension (non C): 25=Burning Ship Julia, ..., 31=Alpha Mandelbrot Julia,
/// 32=Mandelbrot Sin (correspond à Julia Sin).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FractalType {
    VonKoch,
    Dragon,
    Mandelbrot,
    Julia,
    JuliaSin,
    Newton,
    Phoenix,
    Buffalo,
    BarnsleyJulia,
    BarnsleyMandelbrot,
    MagnetJulia,
    MagnetMandelbrot,
    BurningShip,
    Tricorn,
    Mandelbulb,
    Buddhabrot,
    Lyapunov,
    PerpendicularBurningShip,
    Celtic,
    AlphaMandelbrot,
    PickoverStalks,
    Nova,
    Multibrot,
    Nebulabrot,
    BurningShipJulia,
    TricornJulia,
    CelticJulia,
    BuffaloJulia,
    MultibrotJulia,
    PerpendicularBurningShipJulia,
    AlphaMandelbrotJulia,
    MandelbrotSin,
    AntiBuddhabrot,
}

impl FractalType {
    /// Parse un nom de type pour `--phases` (hybrides G4). Seuls les types
    /// escape-time représentables en bytecode peuvent être une phase — les
    /// autres renvoient `None`. Insensible à la casse ; `_`/`-`/espaces ignorés.
    pub fn from_hybrid_name(s: &str) -> Option<Self> {
        let k: String = s
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(|c| c.to_lowercase())
            .collect();
        Some(match k.as_str() {
            "mandelbrot" | "mandel" | "m" => FractalType::Mandelbrot,
            "julia" | "j" => FractalType::Julia,
            "burningship" | "ship" | "bs" => FractalType::BurningShip,
            "tricorn" | "mandelbar" => FractalType::Tricorn,
            "celtic" => FractalType::Celtic,
            "buffalo" => FractalType::Buffalo,
            "perpendicularburningship" | "perpbs" | "pbs" => {
                FractalType::PerpendicularBurningShip
            }
            "multibrot" | "mb" => FractalType::Multibrot,
            _ => return None,
        })
    }

    /// Convertit un identifiant numérique (comme dans la version C) en enum.
    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(FractalType::VonKoch),
            2 => Some(FractalType::Dragon),
            3 => Some(FractalType::Mandelbrot),
            4 => Some(FractalType::Julia),
            5 => Some(FractalType::JuliaSin),
            6 => Some(FractalType::Newton),
            7 => Some(FractalType::Phoenix),
            8 => Some(FractalType::Buffalo),
            9 => Some(FractalType::BarnsleyJulia),
            10 => Some(FractalType::BarnsleyMandelbrot),
            11 => Some(FractalType::MagnetJulia),
            12 => Some(FractalType::MagnetMandelbrot),
            13 => Some(FractalType::BurningShip),
            14 => Some(FractalType::Tricorn),
            15 => Some(FractalType::Mandelbulb),
            16 => Some(FractalType::Buddhabrot),
            17 => Some(FractalType::Lyapunov),
            18 => Some(FractalType::PerpendicularBurningShip),
            19 => Some(FractalType::Celtic),
            20 => Some(FractalType::AlphaMandelbrot),
            21 => Some(FractalType::PickoverStalks),
            22 => Some(FractalType::Nova),
            23 => Some(FractalType::Multibrot),
            24 => Some(FractalType::Nebulabrot),
            25 => Some(FractalType::BurningShipJulia),
            26 => Some(FractalType::TricornJulia),
            27 => Some(FractalType::CelticJulia),
            28 => Some(FractalType::BuffaloJulia),
            29 => Some(FractalType::MultibrotJulia),
            30 => Some(FractalType::PerpendicularBurningShipJulia),
            31 => Some(FractalType::AlphaMandelbrotJulia),
            32 => Some(FractalType::MandelbrotSin),
            33 => Some(FractalType::AntiBuddhabrot),
            _ => None,
        }
    }

    /// Identifiant numérique C correspondant.
    #[allow(dead_code)]
    pub fn id(self) -> u8 {
        match self {
            FractalType::VonKoch => 1,
            FractalType::Dragon => 2,
            FractalType::Mandelbrot => 3,
            FractalType::Julia => 4,
            FractalType::JuliaSin => 5,
            FractalType::Newton => 6,
            FractalType::Phoenix => 7,
            FractalType::Buffalo => 8,
            FractalType::BarnsleyJulia => 9,
            FractalType::BarnsleyMandelbrot => 10,
            FractalType::MagnetJulia => 11,
            FractalType::MagnetMandelbrot => 12,
            FractalType::BurningShip => 13,
            FractalType::Tricorn => 14,
            FractalType::Mandelbulb => 15,
            FractalType::Buddhabrot => 16,
            FractalType::Lyapunov => 17,
            FractalType::PerpendicularBurningShip => 18,
            FractalType::Celtic => 19,
            FractalType::AlphaMandelbrot => 20,
            FractalType::PickoverStalks => 21,
            FractalType::Nova => 22,
            FractalType::Multibrot => 23,
            FractalType::Nebulabrot => 24,
            FractalType::BurningShipJulia => 25,
            FractalType::TricornJulia => 26,
            FractalType::CelticJulia => 27,
            FractalType::BuffaloJulia => 28,
            FractalType::MultibrotJulia => 29,
            FractalType::PerpendicularBurningShipJulia => 30,
            FractalType::AlphaMandelbrotJulia => 31,
            FractalType::MandelbrotSin => 32,
            FractalType::AntiBuddhabrot => 33,
        }
    }

    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            FractalType::VonKoch => "Von Koch",
            FractalType::Dragon => "Dragon",
            FractalType::Mandelbrot => "Mandelbrot",
            FractalType::Julia => "Julia",
            FractalType::JuliaSin => "Julia Sin",
            FractalType::Newton => "Newton",
            FractalType::Phoenix => "Phoenix",
            FractalType::Buffalo => "Buffalo",
            FractalType::BarnsleyJulia => "Barnsley Julia",
            FractalType::BarnsleyMandelbrot => "Barnsley Mandelbrot",
            FractalType::MagnetJulia => "Magnet Julia",
            FractalType::MagnetMandelbrot => "Magnet Mandelbrot",
            FractalType::BurningShip => "Burning Ship",
            FractalType::Tricorn => "Tricorn",
            FractalType::Mandelbulb => "Mandelbulb (2D power 8)",
            FractalType::Buddhabrot => "Buddhabrot",
            FractalType::Lyapunov => "Lyapunov",
            FractalType::PerpendicularBurningShip => "Perpendicular Burning Ship",
            FractalType::Celtic => "Celtic",
            FractalType::AlphaMandelbrot => "Alpha Mandelbrot",
            FractalType::PickoverStalks => "Pickover Stalks",
            FractalType::Nova => "Nova",
            FractalType::Multibrot => "Multibrot",
            FractalType::Nebulabrot => "Nebulabrot",
            FractalType::BurningShipJulia => "Burning Ship Julia",
            FractalType::TricornJulia => "Tricorn Julia",
            FractalType::CelticJulia => "Celtic Julia",
            FractalType::BuffaloJulia => "Buffalo Julia",
            FractalType::MultibrotJulia => "Multibrot Julia",
            FractalType::PerpendicularBurningShipJulia => "Perpendicular Burning Ship Julia",
            FractalType::AlphaMandelbrotJulia => "Alpha Mandelbrot Julia",
            FractalType::MandelbrotSin => "Mandelbrot Sin",
            FractalType::AntiBuddhabrot => "Anti-Buddhabrot",
        }
    }

    /// Returns true if this fractal type has a corresponding Julia variant.
    /// Used for the Julia preview mode in the GUI.
    #[allow(dead_code)]
    pub fn has_julia_variant(self) -> bool {
        matches!(
            self,
            FractalType::Mandelbrot
                | FractalType::BarnsleyMandelbrot
                | FractalType::MagnetMandelbrot
                | FractalType::BurningShip
                | FractalType::Tricorn
                | FractalType::Celtic
                | FractalType::Buffalo
                | FractalType::Multibrot
                | FractalType::PerpendicularBurningShip
                | FractalType::AlphaMandelbrot
                | FractalType::MandelbrotSin
        )
    }

    /// Returns the corresponding Julia type for this Mandelbrot-like fractal.
    /// Returns None if there is no Julia variant.
    #[allow(dead_code)]
    pub fn julia_variant(self) -> Option<FractalType> {
        match self {
            FractalType::Mandelbrot => Some(FractalType::Julia),
            FractalType::BarnsleyMandelbrot => Some(FractalType::BarnsleyJulia),
            FractalType::MagnetMandelbrot => Some(FractalType::MagnetJulia),
            FractalType::BurningShip => Some(FractalType::BurningShipJulia),
            FractalType::Tricorn => Some(FractalType::TricornJulia),
            FractalType::Celtic => Some(FractalType::CelticJulia),
            FractalType::Buffalo => Some(FractalType::BuffaloJulia),
            FractalType::Multibrot => Some(FractalType::MultibrotJulia),
            FractalType::PerpendicularBurningShip => Some(FractalType::PerpendicularBurningShipJulia),
            FractalType::AlphaMandelbrot => Some(FractalType::AlphaMandelbrotJulia),
            FractalType::MandelbrotSin => Some(FractalType::JuliaSin),
            _ => None,
        }
    }

    /// Nom de la famille (sous-menu) pour l'affichage du menu Type.
    /// Permet d'afficher "Famille: Nom" (ex. "Mandelbrot: Julia").
    #[allow(dead_code)]
    pub fn menu_family(self) -> &'static str {
        match self {
            FractalType::Mandelbrot | FractalType::Julia => "Mandelbrot",
            FractalType::BarnsleyMandelbrot | FractalType::BarnsleyJulia => "Barnsley",
            FractalType::MagnetMandelbrot | FractalType::MagnetJulia => "Magnet",
            FractalType::BurningShip | FractalType::BurningShipJulia
            | FractalType::PerpendicularBurningShip | FractalType::PerpendicularBurningShipJulia => "Burning Ship",
            FractalType::Tricorn | FractalType::TricornJulia => "Tricorn",
            FractalType::Celtic | FractalType::CelticJulia => "Celtic",
            FractalType::Buffalo | FractalType::BuffaloJulia => "Buffalo",
            FractalType::Multibrot | FractalType::MultibrotJulia => "Multibrot",
            FractalType::AlphaMandelbrot | FractalType::AlphaMandelbrotJulia => "Alpha Mandelbrot",
            FractalType::VonKoch | FractalType::Dragon => "Vector",
            FractalType::Buddhabrot | FractalType::Nebulabrot | FractalType::AntiBuddhabrot => "Density",
            FractalType::Lyapunov => "Lyapunov",
            FractalType::Mandelbulb => "M variants",
            FractalType::JuliaSin => "Julia all",
            FractalType::MandelbrotSin => "Mandelbrot Sin",
            FractalType::Newton | FractalType::Phoenix | FractalType::PickoverStalks => "Others",
            FractalType::Nova => "Nova",
        }
    }
}

/// Mode d'algorithme pour le rendu escape-time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AlgorithmMode {
    #[default]
    Auto,
    StandardF64,
    Perturbation,
    ReferenceGmp,
}

impl AlgorithmMode {
    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            AlgorithmMode::Auto => "Auto",
            AlgorithmMode::StandardF64 => "Standard f64",
            AlgorithmMode::Perturbation => "Perturbation",
            AlgorithmMode::ReferenceGmp => "Reference GMP",
        }
    }

    #[allow(dead_code)]
    pub fn from_cli_name(value: &str) -> Option<Self> {
        match value.trim().to_lowercase().as_str() {
            "auto" => Some(AlgorithmMode::Auto),
            "f64" | "standard" | "standardf64" => Some(AlgorithmMode::StandardF64),
            "perturbation" | "perturb" => Some(AlgorithmMode::Perturbation),
            "gmp" | "referencegmp" | "reference-gmp" => Some(AlgorithmMode::ReferenceGmp),
            _ => None,
        }
    }
}

/// Espace colorimétrique pour les gradients
/// (`Hash` : clé du cache de LUT palette, cf. `PaletteLut::cached`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[allow(dead_code)]
pub enum ColorSpace {
    /// Espace RGB standard (défaut)
    #[default]
    Rgb,
    /// Espace HSB/HSV (Teinte, Saturation, Brillance) - transitions plus naturelles
    Hsb,
    /// Espace LCH (Luminosité, Chroma, Teinte) - perceptuellement uniforme
    Lch,
}

impl ColorSpace {
    #[allow(dead_code)]
    pub fn all() -> &'static [ColorSpace] {
        &[ColorSpace::Rgb, ColorSpace::Hsb, ColorSpace::Lch]
    }
    
    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            ColorSpace::Rgb => "RGB",
            ColorSpace::Hsb => "HSB",
            ColorSpace::Lch => "LCH",
        }
    }
}

/// Mode de colorisation pour les pixels extérieurs (XaoS-style outcoloring).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OutColoringMode {
    /// Discrete iteration bands (no smoothing)
    Iter,
    /// iteration + z.re contribution
    IterPlusReal,
    /// iteration + z.im contribution
    IterPlusImag,
    /// iteration + atan(z.re/z.im) ratio
    IterPlusRealImag,
    /// combination of real, imag, and ratio
    IterPlusAll,
    /// different color based on sign of z.im
    BinaryDecomposition,
    /// boundary detection (|z.re| < 10 or |z.im| < 10)
    Biomorphs,
    /// electrostatic potential: log(|z|) / 2^n
    Potential,
    /// based on angle/phase of z: atan2(z.im, z.re)
    ColorDecomposition,
    /// current default smooth coloring
    #[default]
    Smooth,
    /// Coloration basée sur orbit traps (distance minimale à une forme géométrique)
    OrbitTraps,
    /// Technique Wings utilisant sinh() sur l'orbite pour motifs en ailes
    Wings,
    /// Distance field gradient (smooth distance-based coloring)
    Distance,
    /// Distance with ambient occlusion effect (darker near edges)
    DistanceAO,
    /// 3D shading effect using distance gradient
    Distance3D,
}

impl OutColoringMode {
    /// Le mode consomme le canal `distances` du dispatcher (estimation de
    /// distance). Sans ce canal la colorisation retombe pixel par pixel sur
    /// Smooth — la classe de bug « Smooth silencieux » (G5 RenderOutput).
    pub fn requires_distance_channel(self) -> bool {
        matches!(
            self,
            OutColoringMode::Distance | OutColoringMode::DistanceAO | OutColoringMode::Distance3D
        )
    }

    /// Le mode consomme le canal `orbits` (orbit traps) du dispatcher.
    pub fn requires_orbit_channel(self) -> bool {
        matches!(self, OutColoringMode::OrbitTraps | OutColoringMode::Wings)
    }

    /// Returns all available outcoloring modes.
    #[allow(dead_code)]
    pub fn all() -> &'static [OutColoringMode] {
        &[
            OutColoringMode::Iter,
            OutColoringMode::IterPlusReal,
            OutColoringMode::IterPlusImag,
            OutColoringMode::IterPlusRealImag,
            OutColoringMode::IterPlusAll,
            OutColoringMode::BinaryDecomposition,
            OutColoringMode::Biomorphs,
            OutColoringMode::Potential,
            OutColoringMode::ColorDecomposition,
            OutColoringMode::Smooth,
            OutColoringMode::OrbitTraps,
            OutColoringMode::Wings,
            OutColoringMode::Distance,
            OutColoringMode::DistanceAO,
            OutColoringMode::Distance3D,
        ]
    }

    /// Modes proposés dans le menu GUI (Biomorph, Orbit Trap, Wings et distances exclus).
    #[allow(dead_code)]
    pub fn menu_modes() -> &'static [OutColoringMode] {
        &[
            OutColoringMode::Iter,
            OutColoringMode::IterPlusReal,
            OutColoringMode::IterPlusImag,
            OutColoringMode::IterPlusRealImag,
            OutColoringMode::IterPlusAll,
            OutColoringMode::BinaryDecomposition,
            OutColoringMode::Potential,
            OutColoringMode::ColorDecomposition,
            OutColoringMode::Smooth,
        ]
    }

    /// Display name for UI.
    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            OutColoringMode::Iter => "Iter",
            OutColoringMode::IterPlusReal => "Iter+Real",
            OutColoringMode::IterPlusImag => "Iter+Imag",
            OutColoringMode::IterPlusRealImag => "Iter+Real/Imag",
            OutColoringMode::IterPlusAll => "Iter+All",
            OutColoringMode::BinaryDecomposition => "Binary Decomp",
            OutColoringMode::Biomorphs => "Biomorphs",
            OutColoringMode::Potential => "Potential",
            OutColoringMode::ColorDecomposition => "Color Decomp",
            OutColoringMode::Smooth => "Smooth",
            OutColoringMode::OrbitTraps => "Orbit Traps",
            OutColoringMode::Wings => "Wings",
            OutColoringMode::Distance => "Distance",
            OutColoringMode::DistanceAO => "Distance AO",
            OutColoringMode::Distance3D => "Distance 3D",
        }
    }

    /// Numeric ID for serialization.
    #[allow(dead_code)]
    pub fn id(self) -> u8 {
        match self {
            OutColoringMode::Iter => 0,
            OutColoringMode::IterPlusReal => 1,
            OutColoringMode::IterPlusImag => 2,
            OutColoringMode::IterPlusRealImag => 3,
            OutColoringMode::IterPlusAll => 4,
            OutColoringMode::BinaryDecomposition => 5,
            OutColoringMode::Biomorphs => 6,
            OutColoringMode::Potential => 7,
            OutColoringMode::ColorDecomposition => 8,
            OutColoringMode::Smooth => 9,
            OutColoringMode::OrbitTraps => 10,
            OutColoringMode::Wings => 11,
            OutColoringMode::Distance => 12,
            OutColoringMode::DistanceAO => 13,
            OutColoringMode::Distance3D => 14,
        }
    }

    /// Create from numeric ID.
    #[allow(dead_code)]
    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(OutColoringMode::Iter),
            1 => Some(OutColoringMode::IterPlusReal),
            2 => Some(OutColoringMode::IterPlusImag),
            3 => Some(OutColoringMode::IterPlusRealImag),
            4 => Some(OutColoringMode::IterPlusAll),
            5 => Some(OutColoringMode::BinaryDecomposition),
            6 => Some(OutColoringMode::Biomorphs),
            7 => Some(OutColoringMode::Potential),
            8 => Some(OutColoringMode::ColorDecomposition),
            9 => Some(OutColoringMode::Smooth),
            10 => Some(OutColoringMode::OrbitTraps),
            11 => Some(OutColoringMode::Wings),
            12 => Some(OutColoringMode::Distance),
            13 => Some(OutColoringMode::DistanceAO),
            14 => Some(OutColoringMode::Distance3D),
            _ => None,
        }
    }

    /// CLI name for command-line argument.
    #[allow(dead_code)]
    pub fn cli_name(self) -> &'static str {
        match self {
            OutColoringMode::Iter => "iter",
            OutColoringMode::IterPlusReal => "iter+real",
            OutColoringMode::IterPlusImag => "iter+imag",
            OutColoringMode::IterPlusRealImag => "iter+real/imag",
            OutColoringMode::IterPlusAll => "iter+all",
            OutColoringMode::BinaryDecomposition => "binary",
            OutColoringMode::Biomorphs => "biomorphs",
            OutColoringMode::Potential => "potential",
            OutColoringMode::ColorDecomposition => "color-decomp",
            OutColoringMode::Smooth => "smooth",
            OutColoringMode::OrbitTraps => "orbit-traps",
            OutColoringMode::Wings => "wings",
            OutColoringMode::Distance => "distance",
            OutColoringMode::DistanceAO => "distance-ao",
            OutColoringMode::Distance3D => "distance-3d",
        }
    }

    /// Parse from CLI name.
    #[allow(dead_code)]
    pub fn from_cli_name(value: &str) -> Option<Self> {
        match value.trim().to_lowercase().as_str() {
            "iter" | "0" => Some(OutColoringMode::Iter),
            "iter+real" | "iterreal" | "1" => Some(OutColoringMode::IterPlusReal),
            "iter+imag" | "iterimag" | "2" => Some(OutColoringMode::IterPlusImag),
            "iter+real/imag" | "iterrealimag" | "3" => Some(OutColoringMode::IterPlusRealImag),
            "iter+all" | "iterall" | "4" => Some(OutColoringMode::IterPlusAll),
            "binary" | "binary-decomp" | "binarydecomp" | "5" => Some(OutColoringMode::BinaryDecomposition),
            "biomorphs" | "biomorph" | "6" => Some(OutColoringMode::Biomorphs),
            "potential" | "7" => Some(OutColoringMode::Potential),
            "color-decomp" | "colordecomp" | "decomp" | "8" => Some(OutColoringMode::ColorDecomposition),
            "smooth" | "9" => Some(OutColoringMode::Smooth),
            "orbit-traps" | "orbittraps" | "10" => Some(OutColoringMode::OrbitTraps),
            "wings" | "11" => Some(OutColoringMode::Wings),
            "distance" | "12" => Some(OutColoringMode::Distance),
            "distance-ao" | "distanceao" | "13" => Some(OutColoringMode::DistanceAO),
            "distance-3d" | "distance3d" | "14" => Some(OutColoringMode::Distance3D),
            _ => None,
        }
    }
}

/// Complex plane transformation mode (XaoS-style).
/// Transforms coordinate c before fractal iteration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PlaneTransform {
    /// Normal mode: c = c (no transformation)
    #[default]
    Mu,
    /// Inversion: c = 1/c (infinity <-> 0)
    Inversion,
    /// Inversion with shifted center: c = 1/(c + 0.25)
    InversionShifted,
    /// Lambda plane: c = 4*mu*(1-mu)
    Lambda,
    /// Inverse lambda: c = 1/(4*mu*(1-mu))
    InversionLambda,
    /// Inverse lambda minus 1: c = 1/(4*mu*(1-mu)) - 1
    InversionLambdaMinus1,
    /// Special inversion for Mandelbrot details: c = 1/(c - 1.40115)
    InversionSpecial,
}

impl PlaneTransform {
    /// Returns all available plane transforms.
    #[allow(dead_code)]
    pub fn all() -> &'static [PlaneTransform] {
        &[
            PlaneTransform::Mu,
            PlaneTransform::Inversion,
            PlaneTransform::InversionShifted,
            PlaneTransform::Lambda,
            PlaneTransform::InversionLambda,
            PlaneTransform::InversionLambdaMinus1,
            PlaneTransform::InversionSpecial,
        ]
    }

    /// Display name for UI.
    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            PlaneTransform::Mu => "μ (normal)",
            PlaneTransform::Inversion => "1/μ",
            PlaneTransform::InversionShifted => "1/(μ+0.25)",
            PlaneTransform::Lambda => "λ",
            PlaneTransform::InversionLambda => "1/λ",
            PlaneTransform::InversionLambdaMinus1 => "1/λ-1",
            PlaneTransform::InversionSpecial => "1/(μ-1.40115)",
        }
    }

    /// Numeric ID for serialization.
    #[allow(dead_code)]
    pub fn id(self) -> u8 {
        match self {
            PlaneTransform::Mu => 0,
            PlaneTransform::Inversion => 1,
            PlaneTransform::InversionShifted => 2,
            PlaneTransform::Lambda => 3,
            PlaneTransform::InversionLambda => 4,
            PlaneTransform::InversionLambdaMinus1 => 5,
            PlaneTransform::InversionSpecial => 6,
        }
    }

    /// Create from numeric ID.
    #[allow(dead_code)]
    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            0 => Some(PlaneTransform::Mu),
            1 => Some(PlaneTransform::Inversion),
            2 => Some(PlaneTransform::InversionShifted),
            3 => Some(PlaneTransform::Lambda),
            4 => Some(PlaneTransform::InversionLambda),
            5 => Some(PlaneTransform::InversionLambdaMinus1),
            6 => Some(PlaneTransform::InversionSpecial),
            _ => None,
        }
    }

    /// CLI name for command-line argument.
    #[allow(dead_code)]
    pub fn cli_name(self) -> &'static str {
        match self {
            PlaneTransform::Mu => "mu",
            PlaneTransform::Inversion => "1/mu",
            PlaneTransform::InversionShifted => "1/(mu+0.25)",
            PlaneTransform::Lambda => "lambda",
            PlaneTransform::InversionLambda => "1/lambda",
            PlaneTransform::InversionLambdaMinus1 => "1/lambda-1",
            PlaneTransform::InversionSpecial => "1/(mu-1.40115)",
        }
    }

    /// Parse from CLI name.
    #[allow(dead_code)]
    pub fn from_cli_name(value: &str) -> Option<Self> {
        match value.trim().to_lowercase().as_str() {
            "mu" | "0" => Some(PlaneTransform::Mu),
            "1/mu" | "inv" | "inversion" | "1" => Some(PlaneTransform::Inversion),
            "1/(mu+0.25)" | "inv-shifted" | "2" => Some(PlaneTransform::InversionShifted),
            "lambda" | "3" => Some(PlaneTransform::Lambda),
            "1/lambda" | "inv-lambda" | "4" => Some(PlaneTransform::InversionLambda),
            "1/lambda-1" | "inv-lambda-1" | "5" => Some(PlaneTransform::InversionLambdaMinus1),
            "1/(mu-1.40115)" | "inv-special" | "6" => Some(PlaneTransform::InversionSpecial),
            _ => None,
        }
    }

    /// Apply the plane transformation to a complex coordinate in GMP precision.
    /// This version avoids the GMP → f64 → GMP conversion that loses precision at deep zooms.
    pub fn transform_gmp(self, mu: &rug::Complex, prec: u32) -> rug::Complex {
        use rug::Float;
        match self {
            PlaneTransform::Mu => mu.clone(),
            PlaneTransform::Inversion => {
                // c = 1/mu = conj(mu) / |mu|^2
                let mut denom = mu.real().clone();
                denom *= mu.real();
                let mut im_sq = mu.imag().clone();
                im_sq *= mu.imag();
                denom += &im_sq;
                let threshold = Float::with_val(prec, 1e-20);
                if denom < threshold {
                    return rug::Complex::with_val(prec, (Float::with_val(prec, 1e10), Float::with_val(prec, 0.0)));
                }
                let mut result = mu.clone().conj();
                result /= &denom;
                result
            }
            PlaneTransform::InversionShifted => {
                // c = 1/(mu + 0.25)
                let mut shifted = mu.clone();
                shifted += rug::Complex::with_val(prec, (Float::with_val(prec, 0.25), Float::with_val(prec, 0.0)));
                let mut denom = shifted.real().clone();
                denom *= shifted.real();
                let mut im_sq = shifted.imag().clone();
                im_sq *= shifted.imag();
                denom += &im_sq;
                let threshold = Float::with_val(prec, 1e-20);
                if denom < threshold {
                    return rug::Complex::with_val(prec, (Float::with_val(prec, 1e10), Float::with_val(prec, 0.0)));
                }
                let mut result = shifted.conj();
                result /= &denom;
                result
            }
            PlaneTransform::Lambda => {
                // c = 4*mu*(1-mu)
                let one = rug::Complex::with_val(prec, (Float::with_val(prec, 1.0), Float::with_val(prec, 0.0)));
                let mut one_minus_mu = one.clone();
                one_minus_mu -= mu;
                let mut result = mu.clone();
                result *= &one_minus_mu;
                result *= Float::with_val(prec, 4.0);
                result
            }
            PlaneTransform::InversionLambda => {
                // c = 1/(4*mu*(1-mu))
                let one = rug::Complex::with_val(prec, (Float::with_val(prec, 1.0), Float::with_val(prec, 0.0)));
                let mut one_minus_mu = one.clone();
                one_minus_mu -= mu;
                let mut lambda = mu.clone();
                lambda *= &one_minus_mu;
                lambda *= Float::with_val(prec, 4.0);
                let mut denom = lambda.real().clone();
                denom *= lambda.real();
                let mut im_sq = lambda.imag().clone();
                im_sq *= lambda.imag();
                denom += &im_sq;
                let threshold = Float::with_val(prec, 1e-20);
                if denom < threshold {
                    return rug::Complex::with_val(prec, (Float::with_val(prec, 1e10), Float::with_val(prec, 0.0)));
                }
                let mut result = lambda.conj();
                result /= &denom;
                result
            }
            PlaneTransform::InversionLambdaMinus1 => {
                // c = 1/(4*mu*(1-mu)) - 1
                let one = rug::Complex::with_val(prec, (Float::with_val(prec, 1.0), Float::with_val(prec, 0.0)));
                let mut one_minus_mu = one.clone();
                one_minus_mu -= mu;
                let mut lambda = mu.clone();
                lambda *= &one_minus_mu;
                lambda *= Float::with_val(prec, 4.0);
                let mut denom = lambda.real().clone();
                denom *= lambda.real();
                let mut im_sq = lambda.imag().clone();
                im_sq *= lambda.imag();
                denom += &im_sq;
                let threshold = Float::with_val(prec, 1e-20);
                if denom < threshold {
                    return rug::Complex::with_val(prec, (Float::with_val(prec, 1e10), Float::with_val(prec, 0.0)));
                }
                let mut result = lambda.conj();
                result /= &denom;
                result -= &one;
                result
            }
            PlaneTransform::InversionSpecial => {
                // c = 1/(mu - 1.40115)
                let shift_val = Float::with_val(prec, 1.40115);
                let mut shifted = mu.clone();
                shifted -= rug::Complex::with_val(prec, (shift_val.clone(), Float::with_val(prec, 0.0)));
                let mut denom = shifted.real().clone();
                denom *= shifted.real();
                let mut im_sq = shifted.imag().clone();
                im_sq *= shifted.imag();
                denom += &im_sq;
                let threshold = Float::with_val(prec, 1e-20);
                if denom < threshold {
                    return rug::Complex::with_val(prec, (Float::with_val(prec, 1e10), Float::with_val(prec, 0.0)));
                }
                let mut result = shifted.conj();
                result /= &denom;
                result
            }
        }
    }

    /// Apply the plane transformation to a complex coordinate.
    #[inline]
    pub fn transform(self, mu: Complex64) -> Complex64 {
        match self {
            PlaneTransform::Mu => mu,
            PlaneTransform::Inversion => {
                // c = 1/mu = conj(mu) / |mu|^2
                let denom = mu.norm_sqr();
                if denom < 1e-20 {
                    return Complex64::new(1e10, 0.0);
                }
                mu.conj() / denom
            }
            PlaneTransform::InversionShifted => {
                // c = 1/(mu + 0.25)
                let shifted = mu + Complex64::new(0.25, 0.0);
                let denom = shifted.norm_sqr();
                if denom < 1e-20 {
                    return Complex64::new(1e10, 0.0);
                }
                shifted.conj() / denom
            }
            PlaneTransform::Lambda => {
                // c = 4*mu*(1-mu)
                let one = Complex64::new(1.0, 0.0);
                mu * (one - mu) * 4.0
            }
            PlaneTransform::InversionLambda => {
                // c = 1/(4*mu*(1-mu))
                let one = Complex64::new(1.0, 0.0);
                let lambda = mu * (one - mu) * 4.0;
                let denom = lambda.norm_sqr();
                if denom < 1e-20 {
                    return Complex64::new(1e10, 0.0);
                }
                lambda.conj() / denom
            }
            PlaneTransform::InversionLambdaMinus1 => {
                // c = 1/(4*mu*(1-mu)) - 1
                let one = Complex64::new(1.0, 0.0);
                let lambda = mu * (one - mu) * 4.0;
                let denom = lambda.norm_sqr();
                if denom < 1e-20 {
                    return Complex64::new(1e10, 0.0);
                }
                lambda.conj() / denom - one
            }
            PlaneTransform::InversionSpecial => {
                // c = 1/(mu - 1.40115)
                let shifted = mu - Complex64::new(1.40115, 0.0);
                let denom = shifted.norm_sqr();
                if denom < 1e-20 {
                    return Complex64::new(1e10, 0.0);
                }
                shifted.conj() / denom
            }
        }
    }
}

use crate::fractal::lyapunov::LyapunovPreset;

/// Ce qui définit la formule itérée, au-delà de [`FractalType`] : puissance du
/// Multibrot, séquence de phases hybrides, opcodes Fraktaler-3, séquence
/// Lyapunov.
///
/// Sérialisation à plat comme les autres groupes (cf. [`ColorParams`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FormulaParams {
    /// Puissance pour Multibrot (z^d + c), défaut 2.5. Utilisé aussi pour le calcul BLA.
    #[serde(default = "default_multibrot_power")]
    pub multibrot_power: f64,

    /// **Hybride multi-phase (G4)** : liste de types escape-time itérés
    /// CYCLIQUEMENT (`phases[n % len]`), ex. `[Mandelbrot, BurningShip]` =
    /// Mandel-Ship alternant. Quand `Some` (non vide), la formule bytecode est
    /// `compile_hybrid_formula(phases, multibrot_power)` au lieu de
    /// `compile_formula(fractal_type)` — `fractal_type` sert alors seulement la
    /// convention d'appel (Mandelbrot-like : δ₀=0, dc=pixel). Chaque type doit
    /// être représentable en bytecode (sinon fallback au path dédié). CPU
    /// uniquement (le GPU multi-phase n'est pas implémenté → force CPU).
    /// `None` = mono-formule classique.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_phases: Option<Vec<FractalType>>,

    /// **Formule opcodes F3 (G4 `Op::Rot` per-phase)** : chaîne d'opcodes au
    /// format Fraktaler-3 (`[[formula]] opcodes = "…"`), phases séparées par
    /// `add`, ex. `"sqr rot{15} add absx absy sqr add"`. Mots reconnus :
    /// `add sqr mul store absx absy negx negy rot{DEG}` (cf. F3
    /// `param.cc::parse_opcodess`). Quand `Some` (non vide), PRIORITAIRE sur
    /// `hybrid_phases` : la formule bytecode est
    /// `parse_opcodes_formula(opcodes)` — seule voie qui ÉMET `Op::Rot`.
    /// `fractal_type` sert la convention d'appel (Mandelbrot-like). Routage =
    /// identique aux hybrides (cf. [`FractalParams::is_hybrid_formula`]) même
    /// mono-phase : la formule n'est pas z²+c-garantie.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_opcodes: Option<String>,

    /// Preset Lyapunov sélectionné (`FractalType::Lyapunov` uniquement) : il
    /// nomme la séquence dans les menus, `apply_lyapunov_preset` écrivant les
    /// deux champs ensemble.
    #[serde(default)]
    pub lyapunov_preset: LyapunovPreset,
    /// Séquence Lyapunov (true=A, false=B) — la formule itérée elle-même pour
    /// ce type. Si vide, la séquence par défaut du preset est utilisée.
    #[serde(default)]
    pub lyapunov_sequence: Vec<bool>,
}

impl Default for FormulaParams {
    fn default() -> Self {
        Self {
            multibrot_power: default_multibrot_power(),
            hybrid_phases: None,
            hybrid_opcodes: None,
            lyapunov_preset: LyapunovPreset::default(),
            lyapunov_sequence: Vec::new(),
        }
    }
}

/// Canaux annexes produits par la boucle pixel en plus du compte d'itérations.
///
/// Ils coûtent cher (dual-numbers, orbite complète) et conditionnent la
/// colorisation : `render::output::required_channels` en dérive ce que le mode
/// de coloriage exige, et la colorisation vérifiée REFUSE un canal manquant.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelParams {
    /// Active le calcul de distance estimation (nécessite DualComplex, ajoute overhead)
    #[serde(default)]
    pub enable_distance_estimation: bool,
    /// Active la détection d'intérieur (nécessite ExtendedDualComplex, ajoute overhead)
    #[serde(default)]
    pub enable_interior_detection: bool,
    /// Seuil pour détection d'intérieur (défaut 0.001)
    #[serde(default = "default_interior_threshold")]
    pub interior_threshold: f64,

    /// Active le calcul d'orbit traps (nécessite stockage de l'orbite complète)
    #[serde(default)]
    pub enable_orbit_traps: bool,
    /// Type d'orbit trap à utiliser
    #[serde(default)]
    pub orbit_trap_type: OrbitTrapType,
}

impl Default for ChannelParams {
    fn default() -> Self {
        Self {
            enable_distance_estimation: false,
            enable_interior_detection: false,
            interior_threshold: default_interior_threshold(),
            enable_orbit_traps: false,
            orbit_trap_type: OrbitTrapType::default(),
        }
    }
}

/// Réglages de colorisation : palette, espace colorimétrique et mode de
/// coloriage extérieur.
///
/// ⚠️ Les noms des champs sont conservés tels quels : ce sont aussi les CLÉS
/// sérialisées (`#[serde(flatten)]` garde la représentation À PLAT), et les
/// PNG, `.fmap` et TOML déjà écrits doivent se relire à l'identique.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColorParams {
    /// Palette (0-26).
    #[serde(default = "default_color_mode")]
    pub color_mode: u8,
    /// Nombre de répétitions du gradient (2-120).
    #[serde(default = "default_color_repeat")]
    pub color_repeat: u32,
    /// Espace colorimétrique pour les gradients (RGB, HSB, LCH)
    #[serde(default)]
    pub color_space: ColorSpace,
    /// Décalage cyclique de palette, en cycles de gradient (0.0 = neutre).
    /// Ajouté au produit `t·color_repeat` avant le découpage en cycles ;
    /// `+ 0.0` étant bit-exact, le défaut ne change AUCUN pixel (goldens).
    /// Animé par le pipeline vidéo (G12 jalon 4, `[dynamics] palette_offset`).
    #[serde(default, skip_serializing_if = "color_offset_is_zero")]
    pub color_offset: f64,

    /// Mode de colorisation pour les pixels extérieurs (XaoS-style).
    #[serde(default)]
    pub out_coloring_mode: OutColoringMode,
}

impl Default for ColorParams {
    fn default() -> Self {
        Self {
            color_mode: default_color_mode(),
            color_repeat: default_color_repeat(),
            color_space: ColorSpace::default(),
            color_offset: 0.0,
            out_coloring_mode: OutColoringMode::default(),
        }
    }
}

/// Échantillonnage sous-pixel. `aa_samples` et `jitter_scale` sont persistés. Les
/// deux autres champs portent l'ÉTAT TRANSITOIRE d'une passe d'anti-aliasing
/// multi-sample, jamais sérialisé (`#[serde(skip)]`), et `aa_jitter` prime sur
/// `aa_subpixel_offset` quand il est présent.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SamplingParams {
    /// Number of samples in a saved RGB average. Older PNGs omit this field.
    /// Rendering a single pass never interprets this as a request for more work.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aa_samples: Option<u32>,
    /// Jitter scale for sub-pixel anti-aliasing in perturbation rendering.
    /// Inspired by rust-fractal-core: adds a small random offset to each pixel's
    /// position to reduce Moiré patterns and aliasing artifacts in deep zooms.
    /// 0.0 = disabled (default), 1.0 = full pixel jitter, 0.5 = half pixel.
    #[serde(default)]
    pub jitter_scale: f64,

    /// Offset sous-pixel **transitoire** (en unités de pixel) ajouté au mapping
    /// pixel→c par TOUS les paths de rendu (f64/GMP/perturbation). Sert à
    /// l'anti-aliasing multi-sample « per-frame » : chaque sample décale la
    /// grille entière d'un offset low-discrepancy (cf. `fractal::jitter`), puis
    /// les rendus colorés sont moyennés. Ce n'est PAS un paramètre utilisateur
    /// (état de rendu transitoire) → `#[serde(skip)]` : jamais sérialisé dans
    /// les PNG, toujours `[0.0, 0.0]` au chargement.
    #[serde(skip)]
    pub aa_subpixel_offset: [f64; 2],

    /// Sample AA **par pixel** (transitoire) : `Some((k, scale))` active la
    /// décorrélation Cranley-Patterson F3 (`fractal::jitter::pixel_offset`) pour
    /// le sample `k`, chaque pixel recevant sa propre rotation de la séquence de
    /// Halton (échelle `scale` en pixels). Prioritaire sur `aa_subpixel_offset`
    /// (offset uniforme legacy) : quand `Some`, les paths de rendu ajoutent
    /// l'offset PAR PIXEL au mapping pixel→c. `None` hors AA (tous les rendus
    /// single-shot : CLI, goldens, quality, harness) → chemin bit-identique.
    /// `#[serde(skip)]` : état de rendu, jamais dans les PNG.
    #[serde(skip)]
    pub aa_jitter: Option<(u64, f64)>,
    /// Distance du centre de vue à la référence, en pixels : posée par le rendu
    /// quand le nucleus finder a déplacé la référence, pour que les rayons BLA
    /// couvrent les vrais `|dc|`. 0 sinon. État de rendu, jamais sérialisé.
    #[serde(skip)]
    pub reference_distance_px: f64,
}

/// Réglages du chemin perturbation : approximation bilinéaire, série de
/// Taylor, détection de glitch et bornes de boucle pixel.
///
/// Regroupés hors de [`FractalParams`] parce qu'ils forment un tout : ils ne
/// sont lus que par `fractal::perturbation` et les boucles pixel, et n'ont
/// aucun effet sur les autres chemins de rendu. Comme pour [`ColorParams`], la
/// sérialisation reste à plat.
///
/// ⚠️ Plusieurs de ces réglages sont hérités de la résolution de glitch
/// Pauldelbrot, remplacée par le rebasing F3 : ils ne pilotent plus que le
/// chemin legacy, gaté `!bytecode_path`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PerturbationParams {
    /// Seuil delta pour activer BLA.
    #[serde(default = "default_bla_threshold")]
    pub bla_threshold: f64,
    /// Multiplicateur du rayon de validité BLA (1.0 = conservateur, >1 = agressif).
    #[serde(default = "default_one_f64")]
    pub bla_validity_scale: f64,
    /// Seuil de fiabilité `|δ|² > tol²·|Z|²` du chemin legacy : un pixel qui le
    /// dépasse est recalculé en GMP. Le chemin par défaut (rebasing F3) ne
    /// produit pas ce cas et ne lit donc pas ce réglage.
    #[serde(default = "default_glitch_tolerance")]
    pub glitch_tolerance: f64,
    /// Ordre de la série (0=off, 1=linéaire, 2=quadratique).
    #[serde(default = "default_series_order")]
    pub series_order: u8,
    /// Seuil de delta pour activer la série.
    #[serde(default = "default_series_threshold")]
    pub series_threshold: f64,
    /// Tolérance d'erreur estimée pour la série.
    #[serde(default = "default_series_error_tolerance")]
    pub series_error_tolerance: f64,
    /// Active l'approximation par série standalone (sans BLA).
    /// Permet de sauter des itérations initiales en utilisant une série de Taylor.
    #[serde(default = "default_true")]
    pub series_standalone: bool,

    /// Nombre maximum d'itérations de perturbation par pixel (aligné C++ Fraktaler-3: PerturbIterations).
    /// 0 = illimité (comportement historique). Défaut 1024.
    #[serde(default = "default_perturb_cap")]
    pub max_perturb_iterations: u32,
    /// Nombre maximum de pas BLA par pixel (aligné C++ Fraktaler-3: BLASteps).
    /// 0 = illimité. Défaut 1024.
    #[serde(default = "default_perturb_cap")]
    pub max_bla_steps: u32,
    /// Utiliser la formule de précision de la référence C++ (prec = max(24, 24 + exp(zoom*height))).
    /// Si true (défaut), utilise la formule C++ Fraktaler-3. Si false, utilise une politique plus conservative (log2(zoom) + marge par palier).
    #[serde(default = "default_true")]
    pub use_reference_precision_formula: bool,
}

impl Default for PerturbationParams {
    fn default() -> Self {
        Self {
            bla_threshold: default_bla_threshold(),
            bla_validity_scale: default_one_f64(),
            glitch_tolerance: default_glitch_tolerance(),
            series_order: default_series_order(),
            series_threshold: default_series_threshold(),
            series_error_tolerance: default_series_error_tolerance(),
            series_standalone: true,
            max_perturb_iterations: default_perturb_cap(),
            max_bla_steps: default_perturb_cap(),
            use_reference_precision_formula: true,
        }
    }
}

/// Ce qui pilote la SÉLECTION du chemin d'exécution : mode d'algorithme,
/// moteur d'itération, tier numérique et précision de la référence.
///
/// C'est le jeu de réglages que `wisdom::plan` consulte pour résoudre device +
/// algorithme + tier : les autres groupes décrivent QUOI calculer, celui-ci
/// COMMENT. Sérialisation à plat comme les autres groupes (cf.
/// [`ColorParams`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EngineParams {
    /// Mode d'algorithme (auto/f64/perturbation/GMP).
    #[serde(default)]
    pub algorithm_mode: AlgorithmMode,

    /// Active le chemin GMP pour la haute précision.
    #[serde(default)]
    pub use_gmp: bool,
    /// Précision GMP en bits (ex. 128, 256, 512). Sert aussi de PLANCHER à la
    /// formule de précision de la référence perturbation.
    #[serde(default = "default_precision_bits")]
    pub precision_bits: u32,

    /// Active le moteur d'itération bytecode hybride (Fraktaler-3 style).
    /// Activé par défaut depuis P3.1 Session E. Path unifié BLA mat2 +
    /// delta-form + rebasing F3 pour les types escape-time supportés
    /// (Mandelbrot/Julia, BurningShip/J, Tricorn/J, Celtic/J, Buffalo/J,
    /// PerpBS/J, Multibrot/J). Fallback automatique sur le path legacy
    /// pour les autres types, deep zoom GMP, ou features avancées
    /// (distance/interior/orbit_traps).
    ///
    /// Note serde : default à `true` côté deserialization pour que les
    /// anciens PNG (sauvegardés avant P3.1) chargés dans le nouveau
    /// fractall bénéficient du path bytecode par défaut. Si l'utilisateur
    /// veut explicitement le path legacy il peut passer `--no-bytecode`.
    #[serde(default = "default_true")]
    pub use_bytecode_engine: bool,

    /// Active le **tier haute précision double-double** (~106 bits de mantisse)
    /// pour le path perturbation deep-zoom Mandelbrot. Équivalent pur-Rust du
    /// `float128` de Fraktaler-3 (sélectionné par son wisdom file). À utiliser
    /// dans les **spirales ultra-sensibles** profondes (ex. e30/e50) où la
    /// mantisse f64 (53 bits) du path `ComplexExp` sature : l'amplification de
    /// Lyapunov sur ~25000 itérations transforme le 2⁻⁵² d'arrondi en O(1) →
    /// écart d'itération vs GMP (cf. TODO G2, commit e30/e50). Le tier dd
    /// stocke la référence ET itère le delta en double-double (pas de BLA →
    /// plus lent, mais précision préservée de bout en bout).
    ///
    /// Opt-in (défaut `false`) car ~4-8× plus lent que le path ComplexExp : ne
    /// l'activer que là où c'est nécessaire. À terme un wisdom auto-sélectionne
    /// le tier (TODO). Mandelbrot escape-time uniquement pour l'instant.
    #[serde(default)]
    pub use_dd_tier: bool,

    /// Active la recherche de nucleus (Mandelbrot uniquement) avant le build
    /// de l'orbite référence. À zoom profond, l'utilisateur cible souvent un
    /// point près d'un minibrot dont l'orbite escape avant `iteration_max`,
    /// rendant la perturbation inopérante. Le nucleus finder détecte la
    /// période et raffine le centre via Newton vers le centre exact du
    /// minibrot, donnant une orbite référence non-évadée parfaitement
    /// adaptée à la perturbation.
    ///
    /// Inspiré de Fraktaler-3.1 `hybrid_center` (`fraktaler-3-3.1/src/hybrid.cc:493`).
    ///
    /// Désactivé par défaut : coût orbit_iter × prec_bits avant le render,
    /// peut être lent à très deep zoom. Activé via `--find-nucleus` CLI.
    #[serde(default)]
    pub find_nucleus: bool,
}

impl Default for EngineParams {
    fn default() -> Self {
        Self {
            algorithm_mode: AlgorithmMode::default(),
            use_gmp: false,
            precision_bits: default_precision_bits(),
            use_bytecode_engine: true,
            use_dd_tier: false,
            find_nucleus: false,
        }
    }
}

/// Paramètres d'une fractale pour le rendu escape-time.
///
/// Cette structure est une version simplifiée de `struct fractal` en C,
/// adaptée au mode non interactif/CLI.
///
/// Les coordonnées du plan complexe sont représentées par centre + étendue
/// (center_x/center_y + span_x/span_y) plutôt que par bornes (xmin/xmax/ymin/ymax).
/// Cela permet des zooms profonds (> 1e15) sans perte de précision f64.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FractalParams {
    #[serde(default)]
    pub density: super::density_params::DensityParams,
    #[serde(default)]
    pub density_presentation: super::density_params::DensityPresentation,
    pub width: u32,
    pub height: u32,

    /// Centre X du plan complexe.
    pub center_x: f64,
    /// Centre Y du plan complexe.
    pub center_y: f64,
    /// Étendue (largeur) du plan complexe.
    pub span_x: f64,
    /// Étendue (hauteur) du plan complexe.
    pub span_y: f64,
    
    /// Coordonnées haute précision (String) pour préserver la précision arbitraire.
    /// Utilisées pour les calculs GMP aux zooms profonds (>10^15).
    /// Si None, les valeurs f64 sont utilisées (compatibilité GPU/CPU standard).
    pub center_x_hp: Option<String>,
    pub center_y_hp: Option<String>,
    pub span_x_hp: Option<String>,
    pub span_y_hp: Option<String>,

    pub seed: Complex64,
    pub iteration_max: u32,
    pub bailout: f64,

    pub fractal_type: FractalType,

    /// Palette, espace colorimétrique et mode de colorisation.
    #[serde(flatten)]
    pub color: ColorParams,

    /// Échantillonnage sous-pixel (anti-aliasing).
    #[serde(flatten)]
    pub sampling: SamplingParams,

    /// Sélection du chemin d'exécution : algorithme, moteur, tier, précision.
    #[serde(flatten)]
    pub engine: EngineParams,

    /// Réglages du chemin perturbation (BLA, série, glitch, bornes).
    #[serde(flatten)]
    pub perturbation: PerturbationParams,

    /// Ce qui définit la formule itérée au-delà du type.
    #[serde(flatten)]
    pub formula: FormulaParams,

    /// Canaux annexes produits en plus de l'itération.
    #[serde(flatten)]
    pub channels: ChannelParams,

    /// Complex plane transformation (XaoS-style).
    #[serde(default)]
    pub plane_transform: PlaneTransform,

    /// Rotation appliquée au mapping pixel→c, en degrés (CCW).
    /// 0.0 = pas de rotation. Équivalent à `transform.rotate` de Fraktaler-3
    /// (cf. F3 hybrid.cc:234 `K = mat2(cos, -sin, sin, cos)` puis
    /// `c = K * c + offset`). Plusieurs TOML du corpus l'utilisent
    /// (olbaid*, opus*, x.toml).
    #[serde(default)]
    pub rotation: f64,

    /// Matrice K 2×2 (row-major `[k00, k01, k10, k11]`) appliquée au mapping
    /// pixel→c. Aligné Fraktaler-3 `param.transform` (`engine.cc:235`).
    ///
    /// Quand `Some`, remplace entièrement la rotation calculée à partir de
    /// `rotation` (P1.6.a/b extrayait juste l'angle ; les hybrides
    /// non-conformes — Burning Ship roté, Tricorn roté, flake — exigent la
    /// matrice complète pour porter le skew/scale non-uniforme).
    ///
    /// Pour Mandelbrot conformal, `K = (1/β²) · R(θ)` où β = `hybrid_size_mat2`
    /// scaling : on peut stocker `R` ici et laisser `zoom` absorber le
    /// 1/β². Pour les hybrides, K diffère d'une rotation pure.
    ///
    /// Défaut `None` : utiliser `rotation` (degrés) seul.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform_k: Option<[f64; 4]>,

}

// Helpers pour `#[serde(default = "...")]`. Permettent de charger des PNG
// sauvegardés avant l'introduction d'un champ : le champ manquant prend
// sa valeur canonique au lieu du `Default::default()` de Rust (qui est
// souvent inadapté, ex. `bla_threshold = 0.0` casserait BLA).

fn default_true() -> bool { true }
fn default_one_f64() -> f64 { 1.0 }
fn default_color_mode() -> u8 { 6 } // Plasma
fn default_color_repeat() -> u32 { 40 }
/// skip_serializing_if de `color_offset` : le défaut 0.0 ne s'écrit pas
/// (JSON métadonnées PNG/fmap inchangé hors animation vidéo).
fn color_offset_is_zero(v: &f64) -> bool { *v == 0.0 }
fn default_precision_bits() -> u32 { 256 }
// Aligné Fraktaler-3 (`engine.cc:283`) : e = 1.0 / (1 << 24) ≈ 5.96e-8.
// L'ancien défaut 1e-8 était inutilement conservateur, divisant par ~6 le
// volume de BLA skip exploitable.
fn default_bla_threshold() -> f64 { 1.0 / (1u64 << 24) as f64 }
fn default_glitch_tolerance() -> f64 { 1e-4 }
fn default_series_order() -> u8 { 2 }
fn default_series_threshold() -> f64 { 1e-6 }
fn default_series_error_tolerance() -> f64 { 1e-9 }
fn default_multibrot_power() -> f64 { 2.5 }
fn default_perturb_cap() -> u32 { 1024 }
fn default_interior_threshold() -> f64 { 0.001 }

impl FractalParams {
    /// Formule GÉNÉRIQUE active : hybride multi-phase (`hybrid_phases`) OU
    /// formule opcodes F3 (`hybrid_opcodes`). Prédicat UNIQUE pour tous les
    /// gates « pas z²+c hardcodé » (fast-path dd, atom-domain z²+c, Brent,
    /// harmonic, GMP per-pixel `iterate_point_mpc`, GPU, série Taylor…) :
    /// une formule opcodes MÊME mono-phase peut contenir rot/abs/neg — aucun
    /// chemin spécialisé Mandelbrot ne doit s'y appliquer.
    #[inline]
    pub fn is_hybrid_formula(&self) -> bool {
        self.formula.hybrid_phases.as_ref().is_some_and(|p| !p.is_empty())
            || self
                .formula.hybrid_opcodes
                .as_ref()
                .is_some_and(|s| !s.trim().is_empty())
    }

    /// Borne minimale X (calculée à la demande).
    /// Conservée pour compatibilité, mais le code utilise maintenant center+span directement.
    #[inline]
    #[allow(dead_code)]
    pub fn xmin(&self) -> f64 {
        self.center_x - self.span_x * 0.5
    }

    /// Borne maximale X (calculée à la demande).
    /// Conservée pour compatibilité, mais le code utilise maintenant center+span directement.
    #[inline]
    #[allow(dead_code)]
    pub fn xmax(&self) -> f64 {
        self.center_x + self.span_x * 0.5
    }

    /// Borne minimale Y (calculée à la demande).
    /// Conservée pour compatibilité, mais le code utilise maintenant center+span directement.
    #[inline]
    #[allow(dead_code)]
    pub fn ymin(&self) -> f64 {
        self.center_y - self.span_y * 0.5
    }

    /// Borne maximale Y (calculée à la demande).
    /// Conservée pour compatibilité, mais le code utilise maintenant center+span directement.
    #[inline]
    #[allow(dead_code)]
    pub fn ymax(&self) -> f64 {
        self.center_y + self.span_y * 0.5
    }

    /// Étendue X (identique à span_x, pour compatibilité).
    #[inline]
    #[allow(dead_code)]
    pub fn x_range(&self) -> f64 {
        self.span_x
    }

    /// Étendue Y (identique à span_y, pour compatibilité).
    #[inline]
    #[allow(dead_code)]
    pub fn y_range(&self) -> f64 {
        self.span_y
    }

    /// Définit les bornes à partir de xmin/xmax/ymin/ymax (pour compatibilité CLI).
    #[allow(dead_code)]
    pub fn set_bounds(&mut self, xmin: f64, xmax: f64, ymin: f64, ymax: f64) {
        self.center_x = (xmin + xmax) * 0.5;
        self.center_y = (ymin + ymax) * 0.5;
        self.span_x = xmax - xmin;
        self.span_y = ymax - ymin;
    }

    /// Matrice de rotation 2×2 à appliquer au delta pixel→c (CCW).
    /// Renvoie `None` si `rotation == 0` (cas dominant : skip le calcul + le coût trigo).
    /// Sinon `Some((cos, -sin, sin, cos))` au format row-major (R[0][0], R[0][1], R[1][0], R[1][1]).
    /// Aligné F3 (matrix.h:202, hybrid.cc:234) : R = mat2(cos, -sin, sin, cos).
    #[inline]
    pub fn rotation_matrix(&self) -> Option<(f64, f64, f64, f64)> {
        if self.rotation == 0.0 || !self.rotation.is_finite() {
            return None;
        }
        let theta = self.rotation * std::f64::consts::PI / 180.0;
        let (s, c) = theta.sin_cos();
        Some((c, -s, s, c))
    }

    /// Matrice 2×2 effective appliquée au mapping pixel→c.
    ///
    /// Priorité :
    /// 1. Si `transform_k` est `Some`, on l'utilise tel quel (porte skew/scale
    ///    en plus de la rotation — F3 `param.transform`).
    /// 2. Sinon, on retombe sur `rotation_matrix()` (rotation pure dérivée
    ///    de `rotation` en degrés).
    /// 3. Sinon `None` (no-op pour les chemins qui skippent quand pas de
    ///    transform).
    ///
    /// Format de retour : `(m00, m01, m10, m11)` — identique à
    /// `rotation_matrix()` pour drop-in replacement aux callsites existants.
    #[inline]
    pub fn transform_matrix(&self) -> Option<(f64, f64, f64, f64)> {
        if let Some(k) = self.transform_k {
            if k.iter().all(|x| x.is_finite()) {
                return Some((k[0], k[1], k[2], k[3]));
            }
        }
        self.rotation_matrix()
    }

    /// Plus grande valeur singulière σ₁ de la matrice pixel→c effective
    /// (`transform_matrix()`), 1.0 si aucune transform.
    ///
    /// Sert à borner `max |δc|` sur l'image pour le rayon de validité BLA :
    /// un K *skewé* (non-conforme, produit par le nucleus finder hybride)
    /// étire la grille de δc d'un facteur σ₁ ≥ 1 (K normalisée det=1 ⇒
    /// σ₁ = 1/σ₂ ≥ 1) — sans ce facteur le rayon BLA est sur-permissif
    /// (over-skip). Pour un K conforme (rotation pure), σ₁ = 1 : on snappe
    /// à 1.0 sous tolérance pour garantir le no-op bit-identique du chemin
    /// rotation existant.
    #[inline]
    pub fn transform_sigma1(&self) -> f64 {
        let Some((m00, m01, m10, m11)) = self.transform_matrix() else {
            return 1.0;
        };
        // σ₁² = (S + √(S² − 4·det²)) / 2 avec S = ‖M‖_F².
        let s = m00 * m00 + m01 * m01 + m10 * m10 + m11 * m11;
        let det = m00 * m11 - m01 * m10;
        let disc = (s * s - 4.0 * det * det).max(0.0);
        let sigma1 = ((s + disc.sqrt()) / 2.0).sqrt();
        if !sigma1.is_finite() || (sigma1 - 1.0).abs() < 1e-9 {
            1.0
        } else {
            sigma1
        }
    }
}

/// Résultat du calcul d'un point de fractale.
#[derive(Clone, Debug)]
pub struct FractalResult {
    pub iteration: u32,
    pub z: Complex64,
    /// Données d'orbite pour orbit traps (None si orbit traps désactivés)
    #[allow(dead_code)]
    pub orbit: Option<crate::fractal::orbit_traps::OrbitData>,
    /// Estimation de distance (pour modes Distance / Distance AO / 3D), None si désactivé ou non calculé
    pub distance: Option<f64>,
}

#[cfg(test)]
mod transform_tests {
    use super::*;
    use crate::fractal::definitions::default_params_for_type;

    fn mat_close(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64), tol: f64) -> bool {
        (a.0 - b.0).abs() < tol
            && (a.1 - b.1).abs() < tol
            && (a.2 - b.2).abs() < tol
            && (a.3 - b.3).abs() < tol
    }

    /// Sans rotation ni K : `transform_matrix()` renvoie `None`, le pixel→c
    /// applique l'identité (pas de produit matrice).
    #[test]
    fn transform_matrix_returns_none_when_neither_set() {
        let p = default_params_for_type(FractalType::Mandelbrot, 100, 100);
        assert!(p.rotation == 0.0 && p.transform_k.is_none());
        assert!(p.transform_matrix().is_none());
    }

    /// Avec `rotation` mais sans K : on retombe sur `rotation_matrix()`.
    #[test]
    fn transform_matrix_falls_back_to_rotation_when_k_none() {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 100, 100);
        p.rotation = 90.0;
        let m = p.transform_matrix().expect("rotation 90 should yield a matrix");
        // R(90°) row-major = (cos, -sin, sin, cos) = (0, -1, 1, 0).
        assert!(mat_close(m, (0.0, -1.0, 1.0, 0.0), 1e-12), "got {:?}", m);
    }

    /// K identité forcée : transform_matrix renvoie K (et non la rotation).
    /// Vérifie que K supplante la rotation même quand elle est non nulle.
    #[test]
    fn transform_k_overrides_rotation() {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 100, 100);
        p.rotation = 45.0; // serait normalement utilisé
        p.transform_k = Some([1.0, 0.0, 0.0, 1.0]);
        let m = p.transform_matrix().expect("K identity should yield identity");
        assert!(mat_close(m, (1.0, 0.0, 0.0, 1.0), 1e-12), "got {:?}", m);
    }

    /// K avec skew (non-conformal hybride synthétique) : la matrice est
    /// renvoyée telle quelle pour permettre au pixel→c d'appliquer le
    /// stretching directionnel sans le réduire à une rotation pure.
    #[test]
    fn transform_k_preserves_non_uniform_skew() {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 100, 100);
        let k = [1.2, 0.3, -0.1, 0.8];
        p.transform_k = Some(k);
        let m = p.transform_matrix().expect("K should yield a matrix");
        assert!(mat_close(m, (k[0], k[1], k[2], k[3]), 1e-12));
    }

    /// K avec composantes NaN : `transform_matrix` retombe sur la rotation
    /// scalaire au lieu de propager des NaN dans le rendu.
    #[test]
    fn transform_matrix_rejects_non_finite_k_and_falls_back() {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 100, 100);
        p.rotation = 30.0;
        p.transform_k = Some([f64::NAN, 0.0, 0.0, 1.0]);
        let m = p.transform_matrix().expect("should fall back to rotation");
        let theta = 30f64.to_radians();
        let (s, c) = theta.sin_cos();
        assert!(mat_close(m, (c, -s, s, c), 1e-12));
    }

    /// σ₁ = 1.0 EXACTEMENT (pas ≈) sans transform et pour toute rotation
    /// pure : garantit le no-op bit-identique du c_norm BLA sur les chemins
    /// rotation/identité existants (goldens rotated).
    #[test]
    fn transform_sigma1_is_exactly_one_for_conformal() {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 100, 100);
        assert_eq!(p.transform_sigma1(), 1.0);
        for deg in [30.0, 45.0, 90.0, 123.456] {
            p.rotation = deg;
            assert_eq!(p.transform_sigma1(), 1.0, "rotation {deg}°");
        }
        // K conforme det=1 (rotation stockée en matrice, cas nucleus [M,M]).
        p.transform_k = Some([0.6, -0.8, 0.8, 0.6]);
        assert_eq!(p.transform_sigma1(), 1.0);
    }

    /// σ₁ d'un K skewé det=1 (cas nucleus hybride genuine) : pour
    /// diag(s, 1/s), σ₁ = s ; pour un skew général, σ₁ ≥ 1 et cohérent avec
    /// la définition (max ‖Kv‖ sur ‖v‖=1).
    #[test]
    fn transform_sigma1_of_skewed_k() {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 100, 100);
        p.transform_k = Some([1.5, 0.0, 0.0, 1.0 / 1.5]);
        assert!((p.transform_sigma1() - 1.5).abs() < 1e-12);
        // Shear [1 1; 0 1] : σ₁ = (1+√5)/2 (nombre d'or).
        p.transform_k = Some([1.0, 1.0, 0.0, 1.0]);
        let golden = (1.0 + 5f64.sqrt()) / 2.0;
        assert!((p.transform_sigma1() - golden).abs() < 1e-12);
        // K non-conforme du jalon 5f ([M,BS] satellite p=123), normalisé
        // det=1 comme le stocke `orbit.rs` (k_normalized) : colonnes
        // orthogonales de normes s et 1/s → σ₁ = norme de la grande colonne.
        let raw = [0.362f64, 0.680, -0.362, 0.680];
        let det = (raw[0] * raw[3] - raw[1] * raw[2]).abs().sqrt();
        p.transform_k = Some([raw[0] / det, raw[1] / det, raw[2] / det, raw[3] / det]);
        let s1 = p.transform_sigma1();
        assert!(s1 > 1.3, "K skewé det=1 doit avoir σ₁ > 1, got {s1}");
        let col_y = 2f64.sqrt() * (0.680 / det);
        assert!((s1 - col_y).abs() < 1e-12, "σ₁={s1} vs ‖col_y‖={col_y}");
    }
}

#[cfg(test)]
mod serde_tests {
    use super::*;

    /// Params dont **CHAQUE** champ porte une valeur distinctive non-défaut
    /// (y compris les `Option` : `Some`, sinon `skip_serializing_if` les
    /// masque). Base des deux verrous de surface ci-dessous — un champ ajouté
    /// sans être posé ici fait tomber `params_serialization_surface_is_exhaustive`.
    fn fully_populated_params() -> FractalParams {
        use crate::fractal::lyapunov::LyapunovPreset;
        use crate::fractal::orbit_traps::OrbitTrapType;
        use crate::fractal::{default_params_for_type, FractalType};

        let mut p = default_params_for_type(FractalType::Mandelbrot, 137, 79);
        p.center_x = -0.743_643_887_037_151;
        p.center_y = 0.131_825_904_205_330;
        p.span_x = 1.5e-9;
        p.span_y = 1.1e-9;
        p.center_x_hp = Some("-0.7436438870371510".into());
        p.center_y_hp = Some("0.1318259042053300".into());
        p.span_x_hp = Some("1.5e-9".into());
        p.span_y_hp = Some("1.1e-9".into());
        p.seed = Complex64::new(-0.8, 0.156);
        p.iteration_max = 4321;
        p.bailout = 17.5;
        p.fractal_type = FractalType::BurningShip;
        p.plane_transform = PlaneTransform::InversionLambda;
        p.rotation = 37.5;
        p.transform_k = Some([1.5, -0.25, 0.125, 0.75]);

        p.color = ColorParams {
            color_mode: 11,
            color_repeat: 73,
            color_space: ColorSpace::Lch,
            color_offset: 0.375,
            out_coloring_mode: OutColoringMode::Biomorphs,
        };
        p.sampling = SamplingParams {
            aa_samples: None,
            jitter_scale: 0.625,
            // Transitoires : posés non-défaut EXPRÈS, ils ne doivent pas
            // survivre (cf. `transient_sampling_state_is_never_serialized`).
            aa_subpixel_offset: [0.25, -0.125],
            aa_jitter: Some((7, 0.5)),
            reference_distance_px: 3.0,
        };
        p.engine = EngineParams {
            algorithm_mode: AlgorithmMode::ReferenceGmp,
            use_gmp: true,
            precision_bits: 1024,
            use_bytecode_engine: false,
            use_dd_tier: true,
            find_nucleus: true,
        };
        p.perturbation = PerturbationParams {
            bla_threshold: 1.25e-7,
            bla_validity_scale: 2.5,
            glitch_tolerance: 3.5e-4,
            series_order: 1,
            series_threshold: 4.5e-6,
            series_error_tolerance: 5.5e-9,
            series_standalone: false,
            max_perturb_iterations: 2048,
            max_bla_steps: 4096,
            use_reference_precision_formula: false,
        };
        p.formula = FormulaParams {
            multibrot_power: 3.5,
            hybrid_phases: Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]),
            hybrid_opcodes: Some("sqr rot{30} add".into()),
            lyapunov_preset: LyapunovPreset::Jellyfish,
            lyapunov_sequence: vec![true, false, true],
        };
        p.channels = ChannelParams {
            enable_distance_estimation: true,
            enable_interior_detection: true,
            interior_threshold: 0.007,
            enable_orbit_traps: true,
            orbit_trap_type: OrbitTrapType::Circle {
                center: Complex64::new(0.25, -0.5),
                radius: 1.75,
            },
        };
        p
    }

    /// SURFACE de sérialisation verrouillée : la liste EXACTE des clés à plat.
    ///
    /// Ce contrat porte les métadonnées PNG, les `.fmap`, les TOML **et** les
    /// empreintes de cache (`video::map_fingerprint`, `xaos::params_fingerprint`,
    /// qui comparent des chaînes JSON). Une clé ajoutée, renommée ou déplacée
    /// doit donc être une décision explicite — pas un effet de bord.
    #[test]
    fn params_serialization_surface_is_exhaustive() {
        const KEYS: &[&str] = &[
            "density", "density_presentation",
            // FractalParams, champs propres
            "bailout", "center_x", "center_x_hp", "center_y", "center_y_hp",
            "fractal_type", "height", "iteration_max", "plane_transform",
            "rotation", "seed", "span_x", "span_x_hp", "span_y", "span_y_hp",
            "transform_k", "width",
            // ColorParams
            "color_mode", "color_offset", "color_repeat", "color_space",
            "out_coloring_mode",
            // SamplingParams (les deux champs transitoires sont `serde(skip)`)
            "jitter_scale",
            // EngineParams
            "algorithm_mode", "find_nucleus", "precision_bits",
            "use_bytecode_engine", "use_dd_tier", "use_gmp",
            // PerturbationParams
            "bla_threshold", "bla_validity_scale", "glitch_tolerance",
            "max_bla_steps", "max_perturb_iterations", "series_error_tolerance",
            "series_order", "series_standalone", "series_threshold",
            "use_reference_precision_formula",
            // FormulaParams
            "hybrid_opcodes", "hybrid_phases", "lyapunov_preset",
            "lyapunov_sequence", "multibrot_power",
            // ChannelParams
            "enable_distance_estimation", "enable_interior_detection",
            "enable_orbit_traps", "interior_threshold", "orbit_trap_type",
        ];

        let json = serde_json::to_value(fully_populated_params()).expect("sérialisation");
        let obj = json.as_object().expect("objet JSON");
        let mut got: Vec<&str> = obj.keys().map(|k| k.as_str()).collect();
        got.sort_unstable();
        let mut want: Vec<&str> = KEYS.to_vec();
        want.sort_unstable();
        assert_eq!(
            got, want,
            "surface de sérialisation modifiée : mettre à jour KEYS **en connaissance \
             de cause** (PNG/.fmap/TOML existants + empreintes de cache)"
        );
    }

    /// Round-trip à valeurs TOUTES non-défaut. Détecte ce que le verrou à plat
    /// échantillonné ne voit pas : un champ perdu (il revient au défaut), un
    /// `#[serde(default)]` manquant, et surtout une **collision de nom entre
    /// deux groupes `flatten`** — serde_json ne garderait qu'une valeur et
    /// l'autre groupe repartirait silencieusement au défaut.
    #[test]
    fn params_round_trip_preserves_every_field() {
        let params = fully_populated_params();
        let once = serde_json::to_string(&params).expect("sérialisation");
        let reread: FractalParams = serde_json::from_str(&once).expect("relecture");
        let twice = serde_json::to_string(&reread).expect("re-sérialisation");
        assert_eq!(once, twice, "un champ n'a pas survécu au round-trip");

        // Témoins par groupe : le round-trip ne doit pas être vacuant (des
        // valeurs par défaut partout passeraient trivialement).
        assert_eq!(reread.color.color_space, ColorSpace::Lch);
        assert_eq!(reread.engine.precision_bits, 1024);
        assert!(!reread.engine.use_bytecode_engine);
        assert_eq!(reread.perturbation.max_bla_steps, 4096);
        assert_eq!(reread.formula.lyapunov_sequence, vec![true, false, true]);
        assert!(reread.channels.enable_interior_detection);
        assert_eq!(reread.sampling.jitter_scale, 0.625);
    }

    /// L'état de rendu TRANSITOIRE (offset AA uniforme, sample AA par pixel)
    /// vit dans `SamplingParams` mais n'est PAS de la configuration : il ne
    /// doit jamais atteindre un PNG ni une empreinte de cache, et repart à
    /// zéro à la relecture.
    #[test]
    fn transient_sampling_state_is_never_serialized() {
        let params = fully_populated_params();
        let json = serde_json::to_value(&params).expect("sérialisation");
        assert!(json.get("aa_subpixel_offset").is_none());
        assert!(json.get("aa_jitter").is_none());

        let reread: FractalParams = serde_json::from_value(json).expect("relecture");
        assert_eq!(reread.sampling.aa_subpixel_offset, [0.0, 0.0]);
        assert!(reread.sampling.aa_jitter.is_none());
        assert_eq!(reread.sampling.reference_distance_px, 0.0);
    }

    /// Les réglages regroupés restent SÉRIALISÉS À PLAT : les métadonnées PNG,
    /// les `.fmap` et les TOML écrits avant le regroupement doivent se relire à
    /// l'identique.
    ///
    /// Le verrou couvre les deux sens : aucune clé imbriquée à l'écriture, et
    /// une clé à plat atterrit bien dans la sous-structure à la lecture.
    #[test]
    fn grouped_params_serialize_flat() {
        use crate::fractal::{default_params_for_type, FractalType};

        let params = default_params_for_type(FractalType::Mandelbrot, 64, 48);
        let mut json = serde_json::to_value(&params).expect("sérialisation");
        for group in [
            "perturbation",
            "color",
            "sampling",
            "formula",
            "channels",
            "engine",
        ] {
            assert!(
                json.get(group).is_none(),
                "les réglages `{group}` ne doivent PAS être imbriqués : {json}"
            );
        }
        for key in [
            "bla_threshold",
            "max_bla_steps",
            "color_repeat",
            "out_coloring_mode",
            "multibrot_power",
            "lyapunov_sequence",
            "enable_distance_estimation",
            "algorithm_mode",
            "precision_bits",
        ] {
            assert!(json.get(key).is_some(), "clé `{key}` absente : {json}");
        }

        // Une valeur écrite à plat par une version antérieure est relue dans la
        // sous-structure...
        json["max_bla_steps"] = serde_json::json!(4242);
        json["color_repeat"] = serde_json::json!(7);
        json["multibrot_power"] = serde_json::json!(3.5);
        json["enable_orbit_traps"] = serde_json::json!(true);
        json["precision_bits"] = serde_json::json!(512);
        json["algorithm_mode"] = serde_json::json!("ReferenceGmp");
        // ... et une clé absente retombe sur le défaut du champ.
        json.as_object_mut().unwrap().remove("bla_threshold");
        json.as_object_mut().unwrap().remove("use_bytecode_engine");

        let reread: FractalParams = serde_json::from_value(json).expect("relecture");
        assert_eq!(reread.perturbation.max_bla_steps, 4242);
        assert_eq!(reread.color.color_repeat, 7);
        assert_eq!(reread.formula.multibrot_power, 3.5);
        assert!(reread.channels.enable_orbit_traps);
        assert_eq!(reread.engine.precision_bits, 512);
        assert_eq!(reread.engine.algorithm_mode, AlgorithmMode::ReferenceGmp);
        assert_eq!(
            reread.perturbation.bla_threshold,
            default_bla_threshold(),
            "clé absente ⇒ défaut du champ"
        );
        assert!(
            reread.engine.use_bytecode_engine,
            "clé absente ⇒ défaut du champ, y compris un défaut non-Rust (`true`)"
        );
    }
}
