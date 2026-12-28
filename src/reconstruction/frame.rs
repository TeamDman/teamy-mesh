use super::surface::Surface;
use crate::asset::sub;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

/// Build and simplify in a centered unit cube. Convert to world coordinates only once,
/// after atlas projection. Preserved meshes bypass this transform.
pub(super) struct Frame {
    center: [f64; 3],
    extent: f64,
}
impl Frame {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Centered coordinates stay in a unit cube"
    )]
    pub(super) fn center(
        mesh: &mut Surface,
        grid: u32,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let [low, high] = mesh.bounds(cancel)?;
        let center = from_fn(|i| f64::midpoint(f64::from(low[i]), f64::from(high[i])));
        let extent = f64::from(sub(high, low).into_iter().fold(0_f32, f32::max));
        let precision =
            center.iter().map(|v| v.abs()).fold(0_f64, f64::max) * f64::from(f32::EPSILON);
        ensure!(
            precision * 64. * f64::from(grid) < extent,
            "Insufficient coordinate precision for this grid. Center the mesh or use a coarser grid"
        );
        for (i, point) in mesh.points.iter_mut().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            *point = from_fn(|k| ((f64::from(point[k]) - center[k]) / extent) as f32);
        }
        Ok(Self { center, extent })
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "The GLB position accessor stores validated f32 world coordinates"
    )]
    pub(super) fn world(&self, point: [f32; 3]) -> [f32; 3] {
        from_fn(|k| (f64::from(point[k]) * self.extent + self.center[k]) as f32)
    }
    pub(super) fn restore(&self, mesh: &mut Surface, cancel: &CancellationScope) -> Result<()> {
        for (i, point) in mesh.points.iter_mut().enumerate() {
            if i.is_multiple_of(8192) {
                cancel.bail_if_cancelled()?;
            }
            *point = self.world(*point);
        }
        Ok(())
    }
}
