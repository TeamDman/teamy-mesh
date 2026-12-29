use super::midpoint_match::MidpointMatch;
use super::midpoint_metrics::norm;
use super::surface::Surface;
use crate::asset::sub;
use crate::file_io;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use teamy_cancellation::CancellationScope;

/// One threshold round, including empty rounds. Each digest covers all
/// selected (keep, discard) vertex IDs as little-endian pairs.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct MidpointRound {
    pub candidates: usize,
    pub selected: usize,
    pub pairs_sha256: String,
}

impl Surface {
    fn midpoint_apply(
        &mut self,
        selected: &[MidpointMatch],
        cancel: &CancellationScope,
    ) -> Result<()> {
        let mut remap: Vec<_> = (0..u32::try_from(self.points.len())?).collect();
        for (i, choice) in selected.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b] = choice.edge;
            self.points[a as usize] = choice.position;
            remap[b as usize] = a;
        }
        let mut next = 0;
        for i in 0..self.faces.len() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let [a, b, c] = self.faces[i].map(|v| remap[v as usize]);
            if a != b && b != c && c != a {
                self.faces[next] = [a, b, c];
                next += 1;
            }
        }
        self.faces.truncate(next);
        Ok(())
    }

    /// The midpoint replay is for closed, consistently wound inputs.
    /// It stops where a link relaxation or a larger fan would be needed.
    pub(super) fn midpoint(
        &mut self,
        target: usize,
        mut progress: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<Vec<MidpointRound>> {
        cancel.bail_if_cancelled()?;
        ensure!(
            target >= 4 && self.faces.len() <= 1_000_000 && self.points.len() <= 1_000_000,
            "Expected a midpoint target of at least four and at most 1M input faces and positions"
        );
        self.midpoint_prepare(cancel)?;
        let mut rounds = Vec::new();
        if self.faces.len() <= target {
            return Ok(rounds);
        }
        let [low, high] = self.bounds(cancel)?;
        let diagonal = norm(sub(high, low));
        let diagonal2 = diagonal * diagonal;
        ensure!(diagonal2.is_normal(), "Invalid midpoint scale");
        let mut threshold = f64::from(diagonal2) * f64::from(1e-8_f32);
        while self.faces.len() > target {
            cancel.bail_if_cancelled()?;
            ensure!(rounds.len() < 160, "Midpoint reduction exceeded 160 rounds");
            let before = self.faces.len();
            let limit = ((before - target) / 2).max(1);
            let (choices, candidates) =
                MidpointMatch::select(self, diagonal2, limit, &mut threshold, cancel)?;
            let mut bytes = Vec::with_capacity(choices.len() * 8);
            for (i, entry) in choices.iter().enumerate() {
                if i.is_multiple_of(4096) {
                    cancel.bail_if_cancelled()?;
                }
                for v in entry.edge {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            rounds.push(MidpointRound {
                candidates,
                selected: choices.len(),
                pairs_sha256: file_io::digest(&bytes, cancel)?,
            });
            if !choices.is_empty() {
                self.midpoint_apply(&choices, cancel)?;
                ensure!(
                    self.faces.len() < before,
                    "Midpoint reduction made no progress"
                );
                progress(self.faces.len());
            }
            if choices.len() * 200 < before {
                threshold *= 10.;
            }
        }
        self.midpoint_finish(cancel)?;
        Ok(rounds)
    }
}
