//! Strictly bounded array loading shared by native and reference captures.
use super::Layout;
use crate::file_io;
use crate::model::kandinsky::TensorInfo;
use eyre::Result;
use eyre::ensure;
use std::path::Path;
use teamy_cancellation::CancellationScope;

pub(super) fn data(
    dir: &Path,
    name: &str,
    kind: &str,
    shape: &[i64],
    limit: usize,
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    let json = file_io::read_limited(&dir.join(format!("{name}.json")), 4096, cancel)?;
    let info: TensorInfo = facet_json::from_slice(&json)?;
    ensure!(
        info.dtype == kind
            && info.shape.len() == shape.len()
            && info
                .shape
                .iter()
                .zip(shape)
                .all(|(&v, &expected)| v > 0 && (expected == -1 || v == expected)),
        "Unexpected {name} layout"
    );
    let numel = info
        .shape
        .iter()
        .try_fold(1_usize, |a, &v| a.checked_mul(usize::try_from(v).ok()?));
    let Some(count) = numel.filter(|&n| n <= limit && n <= 32 * 1024 * 1024) else {
        eyre::bail!("Out-of-bounds {name} dimensions");
    };
    let raw = file_io::read_limited(&dir.join(format!("{name}.bin")), count * 4, cancel)?;
    ensure!(
        raw.len() == count * 4 && file_io::digest(&raw, cancel)? == info.sha256,
        "Invalid {name} digest or length"
    );
    Ok(raw)
}

pub(super) fn floats<const N: usize>(
    dir: &Path,
    name: &str,
    shape: &[i64],
    limit: usize,
    bound: f32,
    cancel: &CancellationScope,
) -> Result<Vec<[f32; N]>> {
    let raw = data(dir, name, "torch.float32", shape, limit * N, cancel)?;
    let (words, tail) = raw.as_chunks::<4>();
    let (rows, remainder) = words.as_chunks::<N>();
    ensure!(
        tail.is_empty() && remainder.is_empty(),
        "Invalid {name} alignment"
    );
    let mut values = Vec::with_capacity(rows.len());
    for group in rows.chunks(8192) {
        cancel.bail_if_cancelled()?;
        for row in group {
            let v = row.map(f32::from_le_bytes);
            ensure!(
                v.iter().all(|x| x.abs() <= bound),
                "Unexpected {name} range"
            );
            values.push(v);
        }
    }
    Ok(values)
}
impl Layout {
    pub(super) fn read(dir: &Path, cancel: &CancellationScope) -> Result<Self> {
        let points = floats::<3>(dir, "points", &[-1, 3], 2_000_000, 1e4, cancel)?;
        let uv = floats::<2>(
            dir,
            "uv",
            &[i64::try_from(points.len())?, 2],
            2_000_000,
            1.,
            cancel,
        )?;
        ensure!(
            uv.as_flattened().iter().all(|&x| x >= 0.),
            "Negative texture coordinate"
        );
        let raw = data(dir, "faces", "torch.int32", &[-1, 3], 4_500_000, cancel)?;
        let mut faces = Vec::with_capacity(raw.len() / 12);
        for chunk in raw.as_chunks::<4>().0.as_chunks::<3>().0.chunks(4096) {
            cancel.bail_if_cancelled()?;
            for row in chunk {
                let f = row.map(u32::from_le_bytes);
                ensure!(
                    f.iter().all(|&i| (i as usize) < points.len()),
                    "Invalid mesh index"
                );
                faces.push(f);
            }
        }
        Ok(Self { points, faces, uv })
    }
}
