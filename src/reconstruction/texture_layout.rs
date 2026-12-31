use super::UvReport;
use super::pec_atlas::charts;
use super::surface::Surface;
use super::uv_layout::Coordinates;
use crate::asset::Asset;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

/// Cluster adjacent faces with normal cones, then reuse PEC fold checks.
/// Return one chart-space triangle per input face, in stable input order.
pub(crate) fn texture_layout(
    mesh: &Asset,
    size: u32,
    cancel: &CancellationScope,
) -> Result<(Vec<Coordinates>, UvReport)> {
    ensure!(
        !mesh.has_material(),
        "Expected a geometry-only GLB for parameterization"
    );
    ensure!(
        (1..=1_500_000).contains(&mesh.faces.len()) && mesh.positions.len() <= 2_000_000,
        "Unsupported mesh size"
    );
    let mut faces = Vec::with_capacity(mesh.faces.len());
    for (i, &[a, b, c]) in mesh.faces.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        faces.push([u32::try_from(a)?, u32::try_from(b)?, u32::try_from(c)?]);
    }
    charts(
        &Surface {
            points: mesh.positions.clone(),
            faces,
        },
        size,
        true,
        cancel,
    )
}
