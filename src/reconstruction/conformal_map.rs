//! Matrix-free, diagonally preconditioned conjugate gradients for the
//! two-pinned normal equations. All work is counted against a finite budget.
//! A failed solve always leaves the input projection intact.
use super::conformal_row::ConformalRow;
use super::stretch::Stretch;
use super::uv_patch::UvPatch;
use eyre::Result;
use teamy_cancellation::CancellationScope;

type Coord = [f64; 2];

struct System {
    rows: Vec<ConformalRow>,
    pins: [usize; 2],
    diagonal: Vec<f64>,
    damp: f64,
}

fn inner(a: &[Coord], b: &[Coord]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x[0] * y[0] + x[1] * y[1])
        .sum()
}

impl System {
    fn new(patch: &UvPatch, pins: [usize; 2], cancel: &CancellationScope) -> Result<Self> {
        let mut rows = Vec::with_capacity(patch.faces.len());
        let mut diagonal = vec![0.; patch.vertices.len()];
        for (i, &face) in patch.faces.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let row = ConformalRow::new(&patch.vertices, face);
            for (id, [real, imag]) in row.ids.into_iter().zip(row.factors) {
                diagonal[id] += real * real + imag * imag;
            }
            rows.push(row);
        }
        for id in pins {
            diagonal[id] = 0.;
        }
        let damp = if diagonal.len() <= 256 {
            let mut values: Vec<_> = diagonal.iter().copied().filter(|&v| v > 0.).collect();
            values.sort_unstable_by(f64::total_cmp);
            let n = values.len();
            let median = if n > 0 {
                f64::midpoint(values[(n - 1) / 2], values[n / 2])
            } else {
                1e-8
            };
            1e-12 * median.max(1e-20)
        } else {
            0.
        };
        for (i, entry) in diagonal.iter_mut().enumerate() {
            *entry = if pins.contains(&i) {
                1.
            } else {
                (*entry + damp).max(1e-30)
            };
        }
        Ok(Self {
            rows,
            pins,
            diagonal,
            damp,
        })
    }

    fn apply(&self, values: &[Coord], out: &mut [Coord], cancel: &CancellationScope) -> Result<()> {
        cancel.bail_if_cancelled()?;
        for (to, v) in out.iter_mut().zip(values) {
            *to = v.map(|c| c * self.damp);
        }
        for (i, row) in self.rows.iter().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            row.accumulate(values, out);
        }
        for id in self.pins {
            out[id] = [0.; 2];
        }
        Ok(())
    }

    fn solve(
        &self,
        uv: &[Coord],
        budget: &mut usize,
        cancel: &CancellationScope,
    ) -> Result<Option<Vec<Coord>>> {
        let n = uv.len();
        let mut result = vec![[0.; 2]; n];
        for pin in self.pins {
            result[pin] = uv[pin];
        }
        let mut residual = vec![[0.; 2]; n];
        self.apply(&result, &mut residual, cancel)?;
        for value in &mut residual {
            *value = value.map(|v| -v);
        }
        let mut direction = vec![[0.; 2]; n];
        let mut action = vec![[0.; 2]; n];
        let mut previous = 1.;
        let initial = inner(&residual, &residual);
        if !initial.is_finite() || initial <= 1e-30 {
            return Ok(None);
        }
        for step in 0..(4 * n + 32).min(2048) {
            let Some(left) = budget.checked_sub(n + self.rows.len()) else {
                return Ok(None);
            };
            *budget = left;
            for ((r, &scale), z) in residual.iter().zip(&self.diagonal).zip(&mut action) {
                *z = r.map(|v| v / scale);
            }
            let norm = inner(&residual, &action);
            let beta = if step == 0 { 0. } else { norm / previous };
            for (v, z) in direction.iter_mut().zip(&action) {
                for k in 0..2 {
                    v[k] = z[k] + beta * v[k];
                }
            }
            self.apply(&direction, &mut action, cancel)?;
            let denominator = inner(&direction, &action);
            if !denominator.is_finite() || denominator <= 0. {
                return Ok(None);
            }
            let alpha = norm / denominator;
            for i in 0..n {
                for k in 0..2 {
                    result[i][k] += alpha * direction[i][k];
                    residual[i][k] -= alpha * action[i][k];
                }
            }
            if inner(&residual, &residual) <= initial * 1e-24 {
                return Ok(result
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite())
                    .then_some(result));
            }
            previous = norm;
        }
        Ok(None)
    }
}

impl UvPatch {
    pub(super) fn conform(
        &mut self,
        budget: &mut usize,
        cancel: &CancellationScope,
    ) -> Result<bool> {
        cancel.bail_if_cancelled()?;
        if self.vertices.len() > 16384 || *budget < self.faces.len() {
            return Ok(false);
        }
        let pins = self.pins(cancel)?;
        if pins[0] == pins[1] {
            return Ok(false);
        }
        let equations = System::new(self, pins, cancel)?;
        let Some(uv) = equations.solve(&self.uv, budget, cancel)? else {
            return Ok(false);
        };
        self.metrics = Stretch::measure(&self.vertices, &uv, &self.faces, cancel)?;
        self.uv = uv;
        Ok(true)
    }
}
