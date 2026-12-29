use super::texel_grid::TexelGrid;
use crate::asset::Asset;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use std::ops::Range;
use teamy_cancellation::CancellationScope;

fn area(origin: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])
}

fn covered(point: [f32; 2], [a, b, c]: [[f32; 2]; 3], signed: f32) -> Option<[f32; 3]> {
    let weights = [area(point, b, c), area(point, c, a), area(point, a, b)].map(|w| w / signed);
    if weights.iter().any(|&w| w < -1e-7 || !w.is_finite()) {
        return None;
    }
    let bounded = weights.map(|w| w.max(0.));
    let total = bounded.iter().sum::<f32>();
    (total > 1e-12).then(|| bounded.map(|w| w / total))
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Validated normalized UVs map to at most 4096 texels. Saturating casts clip negatives."
)]
fn span(axis: [f32; 3], limit: usize) -> Range<usize> {
    let low = axis.into_iter().fold(f32::INFINITY, f32::min);
    let high = axis.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let begin = (low - 0.5).ceil() as usize;
    let end = ((high - 0.5).floor() + 1.) as usize;
    begin.min(limit)..end.min(limit)
}

impl TexelGrid {
    /// Visit faces in ascending order. The lowest face ID wins any overlap,
    /// including shared edges. Retain the target's texel centers and winding.
    pub(super) fn project(
        &mut self,
        mesh: &Asset,
        sample_at: impl FnMut([f32; 3]) -> Result<[f32; 5]>,
        report: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<usize> {
        let faces = mesh.faces.iter().map(|face| {
            (
                face.map(|id| mesh.uv[id]),
                face.map(|id| mesh.positions[id]),
            )
        });
        self.project_faces(faces, sample_at, report, cancel)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Only bounded pixel coordinates enter f32 arithmetic"
    )]
    pub(super) fn project_faces(
        &mut self,
        faces: impl ExactSizeIterator<Item = ([[f32; 2]; 3], [[f32; 3]; 3])>,
        mut sample_at: impl FnMut([f32; 3]) -> Result<[f32; 5]>,
        mut report: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<usize> {
        let total = faces.len();
        let mut budget = 32_000_000 + 128 * self.texels.len();
        let mut count = 0;
        for (i, (texture, vertices)) in faces.enumerate() {
            if i.is_multiple_of(128) {
                cancel.bail_if_cancelled()?;
                report(i);
            }
            ensure!(
                texture.iter().flatten().all(|c| (0.0..=1.0).contains(c)),
                "Target UVs must be in [0,1]"
            );
            let pixels = texture.map(|[u, v]| [u * self.width as f32, v * self.height as f32]);
            let signed = area(pixels[0], pixels[1], pixels[2]);
            if signed.abs() <= 1e-12 {
                continue;
            }
            let columns = span(pixels.map(|p| p[0]), self.width);
            let rows = span(pixels.map(|p| p[1]), self.height);
            let tests = columns.len() * rows.len();
            ensure!(
                tests <= budget,
                "UV rasterization exceeds the texture work limit"
            );
            budget -= tests;
            for row in rows {
                cancel.bail_if_cancelled()?;
                for col in columns.clone() {
                    if col.is_multiple_of(256) {
                        cancel.bail_if_cancelled()?;
                    }
                    let texel = &mut self.texels[row * self.width + col];
                    if texel[5] > 0. {
                        continue;
                    }
                    let Some([a, b, c]) =
                        covered([col as f32 + 0.5, row as f32 + 0.5], pixels, signed)
                    else {
                        continue;
                    };
                    let point =
                        from_fn(|k| a * vertices[0][k] + b * vertices[1][k] + c * vertices[2][k]);
                    let sample = sample_at(point)?;
                    ensure!(
                        sample.iter().all(|v| v.is_finite()),
                        "Non-finite projected material"
                    );
                    texel[..5].copy_from_slice(&sample);
                    texel[5] = 1.;
                    count += 1;
                }
            }
        }
        ensure!(count > 0, "UV layout covers no texel centers");
        report(total);
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_uses_centers_and_accepts_both_windings() {
        let a = [0., 0.];
        let b = [4., 0.];
        let c = [4., 4.];
        let signed = area(a, b, c);
        assert_eq!(span([0., 4., 4.], 4), 0..4);
        assert_eq!(span([0., 0.2, 0.4], 4), 0..0);
        assert_eq!(span([1.5, 2.0, 2.5], 4), 1..3);
        assert_eq!(
            covered([1.5, 1.5], [a, b, c], signed),
            Some([0.625, 0., 0.375])
        );
        assert_eq!(
            covered([2.5, 0.5], [a, c, b], -signed),
            Some([0.375, 0.125, 0.5])
        );
        assert_eq!(covered([0.5, 2.5], [a, b, c], signed), None);
    }
}
