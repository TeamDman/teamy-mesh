use std::array::from_fn;

#[derive(Debug, Clone, Copy)]
pub(crate) struct OverlapBounds<const D: usize> {
    pub(crate) low: [f32; D],
    pub(crate) high: [f32; D],
}

impl<const D: usize> OverlapBounds<D> {
    pub(crate) fn of([a, b, c]: [[f32; D]; 3]) -> Self {
        Self {
            low: from_fn(|i| a[i].min(b[i]).min(c[i])),
            high: from_fn(|i| a[i].max(b[i]).max(c[i])),
        }
    }
    pub(crate) fn extend(&mut self, other: Self) {
        for i in 0..D {
            self.low[i] = self.low[i].min(other.low[i]);
            self.high[i] = self.high[i].max(other.high[i]);
        }
    }
    pub(super) fn split_axis(self) -> usize {
        let range = |i: usize| f64::from(self.high[i]) - f64::from(self.low[i]);
        (1..D).fold(0, |best, i| if range(i) > range(best) { i } else { best })
    }
    pub(super) fn center(self, i: usize) -> f32 {
        self.low[i].midpoint(self.high[i])
    }
    pub(crate) fn intersects(self, other: Self) -> bool {
        if D == 2 {
            (0..D).all(|i| self.low[i] < other.high[i] && other.low[i] < self.high[i])
        } else {
            // A surface lying on a coordinate plane has zero depth in one
            // dimension. Inclusive bounds retain coincident triangles.
            (0..D).all(|i| self.low[i] <= other.high[i] && other.low[i] <= self.high[i])
        }
    }
}
