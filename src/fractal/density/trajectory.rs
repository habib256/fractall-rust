//! Points d'une orbite en coordonnées **fraction de pixel** de la vue cible :
//! `(0, 0)` est le coin haut-gauche, `(width, height)` le coin bas-droit. Ce
//! système garde toute la résolution près de la fenêtre, même quand celle-ci
//! est à 1e-40 du reste du plan.
//!
//! Abscisses et ordonnées vivent dans deux tableaux : entrelacées, ni la note
//! ni le dépôt d'une orbite ne se vectorisaient, et ils coûtaient ensemble
//! trois fois l'orbite elle-même.

/// Orbite projetée.
#[derive(Clone, Debug, Default)]
pub(super) struct Trajectory {
    /// Points écrits, dans des tableaux tenus plus longs.
    len: usize,
    x: Vec<f64>,
    y: Vec<f64>,
}

impl PartialEq for Trajectory {
    fn eq(&self, other: &Self) -> bool {
        (self.points().x, self.points().y) == (other.points().x, other.points().y)
    }
}

/// Points réservés d'un coup par [`Trajectory::room`].
pub(super) const BLOCK: usize = 8;

/// Points consécutifs d'une [`Trajectory`].
#[derive(Clone, Copy)]
pub(super) struct Points<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
}

impl Trajectory {
    pub const fn new() -> Self {
        Self { len: 0, x: Vec::new(), y: Vec::new() }
    }

    /// La place des [`BLOCK`] points suivants, à valider par [`Self::grow`].
    #[inline(always)]
    pub fn room(&mut self) -> (&mut [f64; BLOCK], &mut [f64; BLOCK]) {
        let (from, to) = (self.len, self.len + BLOCK);
        if self.x.len() < to || self.y.len() < to {
            self.lengthen(to);
        }
        (self.x[from..to].first_chunk_mut().unwrap(), self.y[from..to].first_chunk_mut().unwrap())
    }

    #[cold]
    fn lengthen(&mut self, to: usize) {
        let len = (2 * self.x.len()).max(to).max(64);
        self.x.resize(len, 0.0);
        self.y.resize(len, 0.0);
    }

    /// Valide les `n` premiers points de la dernière place réservée.
    #[inline(always)]
    pub fn grow(&mut self, n: usize) {
        self.len += n;
    }

    pub fn push(&mut self, (x, y): (f64, f64)) {
        let (xs, ys) = self.room();
        (xs[0], ys[0]) = (x, y);
        self.grow(1);
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Oublie les `n` premiers points.
    pub fn skip(&mut self, n: usize) {
        let n = n.min(self.len);
        for v in [&mut self.x, &mut self.y] {
            v.copy_within(n..self.len, 0);
        }
        self.len -= n;
    }

    /// Recopie `count` points de plus : la répétition des `period` derniers.
    pub fn repeat(&mut self, period: usize, count: usize) {
        for v in [&mut self.x, &mut self.y] {
            v.truncate(self.len);
            for k in v.len() - period..v.len() - period + count {
                v.push(v[k]);
            }
        }
        self.len += count;
    }

    pub fn points(&self) -> Points<'_> {
        Points { x: &self.x[..self.len], y: &self.y[..self.len] }
    }
}

impl<'a> Points<'a> {
    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn split_at(self, n: usize) -> (Self, Self) {
        let ((x0, x1), (y0, y1)) = (self.x.split_at(n), self.y.split_at(n));
        (Points { x: x0, y: y0 }, Points { x: x1, y: y1 })
    }

    pub fn iter(self) -> impl Iterator<Item = (f64, f64)> + 'a {
        self.x.iter().copied().zip(self.y.iter().copied())
    }

    /// Paquets de `N` points, puis le reste.
    pub fn lanes<const N: usize>(self) -> (impl Iterator<Item = (&'a [f64; N], &'a [f64; N])>, Self) {
        let (x, more_x) = self.x.as_chunks::<N>();
        let (y, more_y) = self.y.as_chunks::<N>();
        (x.iter().zip(y), Points { x: more_x, y: more_y })
    }
}
