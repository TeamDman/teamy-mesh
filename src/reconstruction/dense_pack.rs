//! Larger meshes use silhouette-aware packing. Every candidate has a
//! finite work budget and both sides of a chart have one pixel of padding.
use super::chart::Chart;
use super::skyline::CELL;
use super::skyline::Pose;
use super::skyline::Profile;
use super::skyline::insert;
use super::uv_layout::Coordinates;
use super::uv_validation::simple;
use crate::asset::collapsed_uv;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

struct DensePack {
    poses: Vec<Pose>,
    islands: Vec<(usize, Coordinates)>,
}

/// The native atlas stores V from the bottom. GLB uses a top-left origin.
pub(crate) fn gltf_uv([u, v]: [f32; 2]) -> [f32; 2] {
    [u, 1. - v]
}

fn needs_island(packed: Coordinates) -> bool {
    // Subtracting V from one can erase a small delta near the bottom
    // of the atlas. Test the exact coordinates that the exporter uses.
    collapsed_uv(packed) || collapsed_uv(packed.map(gltf_uv))
}

fn spans(c: &Chart) -> [f32; 2] {
    from_fn(|i| c.high[i] - c.low[i])
}
fn extent(c: &Chart) -> f32 {
    let [x, y] = spans(c);
    x.max(y)
}
fn area(uv: &[Coordinates], cancel: &CancellationScope) -> Result<f64> {
    let mut result = 0.;
    for (i, tri) in uv.iter().enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        let [a, b, c] = tri.map(|p| p.map(f64::from));
        result += 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]));
    }
    ensure!(result.is_finite() && result > 0., "Empty UV surface area");
    Ok(result)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "The density search bounds every span by the texture size"
)]
fn fit(
    charts: &mut [Chart],
    uv: &[Coordinates],
    side: u32,
    scale: f32,
    cancel: &CancellationScope,
) -> Result<Option<DensePack>> {
    const CELLS: usize = 6_usize.div_ceil(CELL);
    let mut skyline = vec![0; side as usize / CELL];
    let mut poses = Vec::with_capacity(charts.len());
    let mut budget = 500_000_000_usize;
    for chart in &mut *charts {
        cancel.bail_if_cancelled()?;
        chart.size = spans(chart).map(|s| ((s * scale).ceil() as u32).max(1).saturating_add(3));
        if chart.size.iter().any(|&s| s > side) {
            return Ok(None);
        }
        let profile = Profile::measure(chart, uv, &mut budget, cancel)?;
        if let Some(pose) = insert(&profile, chart.size, &mut skyline, &mut budget, cancel)? {
            poses.push(pose);
        } else {
            return Ok(None);
        }
    }
    // A valid chart can contain faces so small that the final f32
    // transform collapses them. Reserve padded 6×6 islands on the same
    // skyline, retrying at lower density if a placement would overflow.
    let dimension = f32::from(u16::try_from(side)?);
    let limit = 4096 * uv.len().div_ceil(400_000);
    let tile = Profile {
        columns: vec![[0, CELLS]; CELLS],
        rows: vec![[0, CELLS]; CELLS],
    };
    let mut islands = Vec::new();
    for (chart, pose) in charts.iter().zip(&poses) {
        for (i, &id) in chart.faces.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            if !needs_island(uv[id].map(|p| pose.rotate(chart.texel(p), dimension))) {
                continue;
            }
            ensure!(
                charts.len() + islands.len() < limit,
                "Too many sub-texel faces for this texture"
            );
            let Some(extra) = insert(&tile, [6, 6], &mut skyline, &mut budget, cancel)? else {
                return Ok(None);
            };
            let triangle = [[1., 1.], [4., 1.], [2.5, 4.]].map(|p| extra.rotate(p, dimension));
            islands.push((id, triangle));
        }
    }
    Ok(Some(DensePack { poses, islands }))
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Chart placements use f32 texels and every packed face is rechecked"
)]
pub(super) fn pack(
    charts: &mut [Chart],
    uv: &mut [Coordinates],
    side: u32,
    budget: &mut usize,
    cancel: &CancellationScope,
) -> Result<usize> {
    ensure!(
        side == 2048 && !charts.is_empty(),
        "Expected a 2048² texture"
    );
    charts.sort_by(|a, b| extent(b).total_cmp(&extent(a)));
    let dimension = f32::from(u16::try_from(side)?);
    let mut low = 0.;
    let mut high =
        (dimension / extent(&charts[0])).min((f64::from(side) / area(uv, cancel)?.sqrt()) as f32);
    ensure!(high > 0. && high.is_finite(), "Invalid UV scale");
    let mut best = None;
    for _ in 0..9 {
        let mid = f32::midpoint(low, high);
        if let Some(poses) = fit(charts, uv, side, mid, cancel)? {
            best = Some(poses);
            low = mid;
        } else {
            high = mid;
        }
    }
    let DensePack { poses, islands } =
        best.ok_or_else(|| eyre!("Texture charts could not fit. Reduce the triangle count"))?;
    let mut added = islands.len();
    let mut replacements = islands.into_iter().peekable();
    for (chart, pose) in charts.iter_mut().zip(poses) {
        cancel.bail_if_cancelled()?;
        chart.size = pose.size;
        let mut check = Vec::with_capacity(chart.faces.len());
        let mut all_replaced = true;
        for (i, &id) in chart.faces.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            if let Some((_, island)) = replacements.next_if(|(face, _)| *face == id) {
                uv[id] = island;
            } else {
                uv[id] = uv[id].map(|p| pose.rotate(chart.texel(p), dimension));
                all_replaced = false;
            }
            check.push(uv[id]);
        }
        if all_replaced {
            added -= 1;
        }
        ensure!(
            simple(&check, budget, cancel)?,
            "A UV chart folded after packing"
        );
    }
    ensure!(replacements.next().is_none(), "Unplaced UV island");
    Ok(added)
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn check_for_precision_loss_when_converting_to_gltf() {
        let triangle = [[0.125, 0.03125], [0.375, 0.03125], [0.125, 0.031_250_01]];
        assert!(!collapsed_uv(triangle));
        assert!(collapsed_uv(triangle.map(gltf_uv)));
        assert!(needs_island(triangle));
    }

    #[test]
    fn negligible_packed_face_receives_its_own_filtered_region() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut uv = vec![[[0.; 2]; 3]; 2];
            let big = [[0., 0.], [1., 0.], [0., 1.]];
            let small = [[0.9, 0.9], [0.900_000_2, 0.9], [0.9, 0.900_000_2]];
            let mut charts = [Chart::region(vec![0, 1], vec![big, small], &mut uv)];
            let mut budget = 1_000_000_usize;
            assert!(collapsed_uv(uv[1]));
            assert_eq!(pack(&mut charts, &mut uv, 2048, &mut budget, &scope)?, 1);
            assert!(simple(&uv, &mut budget, &scope)?);
            assert!(uv.iter().all(|&tri| !collapsed_uv(tri)));
            assert!(uv.iter().flatten().flatten().all(|&v| v > 0. && v < 1.));
            Ok(())
        })
    }

    #[test]
    fn skyline_preserves_winding_and_separates_adjacent_triangles() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut uv = vec![[[0.; 2]; 3]; 48];
            let mut charts = Vec::new();
            for i in 0_u16..48 {
                let w = 0.3 + f32::from(i % 5);
                let h = 0.7 + f32::from(i % 3);
                let tri = [[0., 0.], [w, 0.], [0., h]];
                charts.push(Chart::region(vec![usize::from(i)], vec![tri], &mut uv));
            }
            let mut budget = 1_000_000_usize;
            pack(&mut charts, &mut uv, 2048, &mut budget, &scope)?;
            assert!(simple(&uv, &mut budget, &scope)?);
            assert!(uv.iter().flatten().flatten().all(|&v| v > 0. && v < 1.));
            Ok(())
        })
    }
}
