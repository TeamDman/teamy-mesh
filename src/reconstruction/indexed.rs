use super::glb::encode_target;
use crate::asset::Asset;
use crate::asset::Inspection;
use eyre::Result;
use eyre::ensure;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use teamy_cancellation::CancellationScope;

type Key = [u32; 8];

fn key(asset: &Asset, i: usize) -> Key {
    let [x, y, z] = asset.positions[i];
    let [nx, ny, nz] = asset.normals[i];
    let [tex_u, tex_v] = asset.uv[i];
    [x, y, z, nx, ny, nz, tex_u, tex_v].map(f32::to_bits)
}

fn same_bytes(left: &[u8], right: &[u8], cancel: &CancellationScope) -> Result<bool> {
    if left.len() != right.len() {
        return Ok(false);
    }
    for (a, b) in left.chunks(256 * 1024).zip(right.chunks(256 * 1024)) {
        cancel.bail_if_cancelled()?;
        if a != b {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Reuse the earliest identical corner. Before writing vertex i, the prefix
/// [0..count] contains first occurrences and [i..] is unchanged. Traversing the
/// original index stream makes the output deterministic even with a salted map.
fn merge(asset: &mut Asset, cancel: &CancellationScope) -> Result<()> {
    let mut ids = HashMap::new();
    ids.try_reserve(asset.positions.len().min(65536))?;
    for i in 0..asset.positions.len() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(
            asset.faces[i / 3][i % 3] == i,
            "Expected sequential triangle corners"
        );
        let next = ids.len();
        let index = match ids.entry(key(asset, i)) {
            Entry::Occupied(item) => *item.get(),
            Entry::Vacant(slot) => {
                asset.positions[next] = asset.positions[i];
                asset.normals[next] = asset.normals[i];
                asset.uv[next] = asset.uv[i];
                slot.insert(next);
                next
            }
        };
        asset.faces[i / 3][i % 3] = index;
    }
    ensure!(
        ids.len() < asset.positions.len(),
        "No repeated complete corners to index"
    );
    asset.positions.truncate(ids.len());
    asset.normals.truncate(ids.len());
    asset.uv.truncate(ids.len());
    Ok(())
}

/// Canonical re-encoding must reproduce every input byte first. This excludes
/// extra metadata, material settings and other layouts we would otherwise lose.
pub(crate) fn indexed(
    mut asset: Asset,
    original: &[u8],
    inspection: &Inspection,
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    cancel.bail_if_cancelled()?;
    ensure!(
        inspection.supports_indexing(),
        "Indexed export requires an expanded Teamy Mesh Rust GLB"
    );
    let verified = {
        let checked = encode_target(&asset, asset.maps(), cancel)?;
        same_bytes(original, &checked, cancel)?
    };
    ensure!(
        verified,
        "The input does not exactly match a native Teamy Mesh file. Use model export to retain all data"
    );
    merge(&mut asset, cancel)?;
    let data = encode_target(&asset, asset.maps(), cancel)?;
    ensure!(
        data.len() < original.len(),
        "Reindexing did not reduce the file size"
    );
    let result = Asset::decode(&data, cancel)?;
    let mut report = result.inspect(cancel)?;
    ensure!(
        report.vertices == asset.positions.len(),
        "Unexpected indexed vertex count"
    );
    report.bytes = inspection.bytes;
    report.vertices = inspection.vertices;
    ensure!(report == *inspection, "Inspection changed during indexing");
    for (map, saved) in asset.maps().into_iter().zip(result.maps()) {
        ensure!(
            same_bytes(map.as_raw(), saved.as_raw(), cancel)?,
            "Indexed texture changed"
        );
    }
    for (i, face) in result.faces.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        for (corner, &idx) in face.iter().enumerate() {
            ensure!(
                key(&result, idx) == key(&asset, asset.faces[i][corner]),
                "Indexed corner changed"
            );
        }
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::merge;
    use crate::asset::Asset;
    use eyre::Result;
    use image::RgbImage;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn matching_xyz_keeps_uv_splits_hard_edges_and_signed_zeros() -> Result<()> {
        let mut asset = Asset {
            positions: vec![[0., 1., 0.]; 6],
            normals: vec![[1., 0., 0.]; 6],
            uv: vec![[0., 0.]; 6],
            faces: vec![[0, 1, 2], [3, 4, 5]],
            base: RgbImage::new(1, 1),
            surface: RgbImage::new(1, 1),
            factors: [1., 1.],
            has_material: true,
            double_sided: false,
            generator: None,
            bytes: 0,
        };
        asset.uv[1][0] = 1.;
        asset.normals[2] = [0., 0., 1.];
        asset.uv[3][1] = -0.;
        asset.uv[5] = asset.uv[1];
        CancellationToken::new().with_scope(|scope| merge(&mut asset, &scope))?;
        assert_eq!(asset.positions.len(), 4);
        assert_eq!(asset.faces, [[0, 1, 2], [3, 0, 1]]);
        assert_eq!(asset.uv[3][1].to_bits(), (-0.0_f32).to_bits());
        Ok(())
    }
}
