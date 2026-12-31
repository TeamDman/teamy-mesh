use super::LayoutReport;
use super::SIZE;
use crate::asset::Asset;
use crate::file_io;
use crate::model::kandinsky::TensorInfo;
use crate::reconstruction;
use eyre::Result;
use eyre::ensure;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::fs;
use std::path::Path;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

#[derive(Debug, Default)]
pub struct Layout {
    pub(super) points: Vec<[f32; 3]>,
    pub(super) faces: Vec<[u32; 3]>,
    pub(super) uv: Vec<[f32; 2]>,
}

fn save<const N: usize, T: Copy>(
    dir: &Path,
    name: &str,
    dtype: &str,
    rows: &[[T; N]],
    encode: fn(T) -> [u8; 4],
    cancel: &CancellationScope,
) -> Result<TensorInfo> {
    let mut data = Vec::with_capacity(rows.len() * N * 4);
    for chunk in rows.chunks(4096) {
        cancel.bail_if_cancelled()?;
        data.extend(chunk.as_flattened().iter().copied().flat_map(encode));
    }
    let meta = TensorInfo {
        shape: vec![i64::try_from(rows.len())?, i64::try_from(N)?],
        dtype: dtype.into(),
        sha256: file_io::digest(&data, cancel)?,
    };
    file_io::write_new(&dir.join(format!("{name}.bin")), &data, cancel)?;
    file_io::write_new(
        &dir.join(format!("{name}.json")),
        facet_json::to_string(&meta)?.as_bytes(),
        cancel,
    )?;
    Ok(meta)
}

impl Layout {
    fn split(mesh: &Asset, uv: &[[[f32; 2]; 3]], cancel: &CancellationScope) -> Result<Self> {
        let mut bundle = Self::default();
        let mut indices = HashMap::new();
        ensure!(uv.len() == mesh.faces.len(), "Missing parameterized faces");
        for (i, (&face, triangle)) in mesh.faces.iter().zip(uv).enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let mut mapped = [0; 3];
            for j in 0..3 {
                let coord = triangle[j];
                ensure!(
                    coord.iter().all(|x| (0.0..=1.0).contains(x)),
                    "UV outside the atlas"
                );
                let xyz = face[j];
                mapped[j] = match indices.entry((xyz, coord.map(f32::to_bits))) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let idx = u32::try_from(bundle.points.len())?;
                        ensure!(
                            idx < 2_000_000,
                            "UV seams would exceed the GLB vertex limit"
                        );
                        bundle.points.push(mesh.positions[xyz]);
                        bundle.uv.push(coord);
                        *entry.insert(idx)
                    }
                };
            }
            bundle.faces.push(mapped);
        }
        Ok(bundle)
    }

    /// Parameterize a geometry-only GLB using the Rust PEC atlas. The indexed
    /// result differs from xatlas and keeps every original face, in order.
    ///
    /// # Errors
    /// Returns cancellation, fold/packing limits or a write failure.
    pub fn write(mesh: &Asset, dir: &Path, cancel: &CancellationScope) -> Result<LayoutReport> {
        let started = Instant::now();
        cancel.bail_if_cancelled()?;
        fs::create_dir(dir)?;
        let (coords, charts) = reconstruction::texture_layout(mesh, u32::try_from(SIZE)?, cancel)?;
        let layout = Self::split(mesh, &coords, cancel)?;
        let result = LayoutReport {
            points: save(
                dir,
                "points",
                "torch.float32",
                &layout.points,
                f32::to_le_bytes,
                cancel,
            )?,
            faces: save(
                dir,
                "faces",
                "torch.int32",
                &layout.faces,
                u32::to_le_bytes,
                cancel,
            )?,
            uv: save(
                dir,
                "uv",
                "torch.float32",
                &layout.uv,
                f32::to_le_bytes,
                cancel,
            )?,
            charts: charts.into(),
            elapsed_ms: u64::try_from(started.elapsed().as_millis())?,
        };
        file_io::write_new(
            &dir.join("layout.json"),
            facet_json::to_string(&result)?.as_bytes(),
            cancel,
        )?;
        Ok(result)
    }
}
