use super::Pixel;
use super::SIZE;
use super::bundle::data;
use super::merge::Merge;
use super::raster::Raster;
use crate::asset::png;
use crate::file_io;
use crate::model::Comparison;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

#[derive(Debug, Facet)]
pub struct BakeComparison {
    pub different_faces: usize,
    pub different_observations: usize,
    pub positions: Comparison,
    pub merged: Comparison,
    pub map_channels: usize,
    pub different_channels: usize,
    pub observed_channels: usize,
    pub different_observed_channels: usize,
    pub absolute_channel_error: u64,
    pub absolute_observed_error: u64,
}
fn float_compare(
    dir: &Path,
    name: &str,
    values: &[f32],
    n: i64,
    cancel: &CancellationScope,
) -> Result<Comparison> {
    let bytes = data(
        dir,
        name,
        "torch.float32",
        &[2048, 2048, n],
        values.len(),
        cancel,
    )?;
    let mut actual = Vec::with_capacity(values.len() * 4);
    for block in values.chunks(65536) {
        cancel.bail_if_cancelled()?;
        actual.extend(block.iter().copied().flat_map(f32::to_le_bytes));
    }
    Comparison::measure(&actual, &bytes, cancel)
}
impl BakeComparison {
    pub(super) fn compare(
        dir: &Path,
        field: &Raster,
        merge: &Merge,
        pixels: &[Pixel],
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let read = |name| data(dir, name, "torch.int32", &[2048, 2048], SIZE * SIZE, cancel);
        let faces = read("uv_face_id")?;
        let observed = read("uv_observed")?;
        let image = |name: &str| -> Result<_> {
            let bytes = file_io::read_limited(&dir.join(name), 32 * 1024 * 1024, cancel)?;
            let bitmap = png(&bytes)?.into_rgb8();
            ensure!(bitmap.dimensions() == (2048, 2048), "Wrong reference size");
            Ok(bitmap.into_raw())
        };
        let base = image("base.png")?;
        let params = image("parameters.png")?;
        let mut out = Self {
            different_faces: 0,
            different_observations: 0,
            positions: float_compare(
                dir,
                "uv_position",
                field.positions.as_flattened(),
                3,
                cancel,
            )?,
            merged: float_compare(dir, "uv_merged", merge.color.as_flattened(), 5, cancel)?,
            map_channels: pixels.len() * 5,
            different_channels: 0,
            observed_channels: 0,
            different_observed_channels: 0,
            absolute_channel_error: 0,
            absolute_observed_error: 0,
        };
        let fs = faces.as_chunks::<4>().0;
        let seen = observed.as_chunks::<4>().0;
        for (i, &pixel) in pixels.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            out.different_faces += usize::from(i32::from_le_bytes(fs[i]) != field.faces[i]);
            let measured = i32::from_le_bytes(seen[i]) != 0;
            out.different_observations += usize::from(measured != merge.observed[i]);
            let n = i * 3;
            let target = [
                base[n],
                base[n + 1],
                base[n + 2],
                params[n + 1],
                params[n + 2],
            ];
            for (left, right) in pixel.into_iter().zip(target) {
                let d = u64::from(left.abs_diff(right));
                out.different_channels += usize::from(d > 0);
                out.absolute_channel_error += d;
                if measured {
                    out.observed_channels += 1;
                    out.different_observed_channels += usize::from(d > 0);
                    out.absolute_observed_error += d;
                }
            }
        }
        Ok(out)
    }
}
