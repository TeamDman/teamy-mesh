use super::Asset;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

pub(crate) fn pack_glb(
    mut json: Vec<u8>,
    data: &[u8],
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    let size = data.len();
    let push_len = |dest: &mut Vec<u8>, n: usize| -> Result<()> {
        dest.extend(u32::try_from(n)?.to_le_bytes());
        Ok(())
    };
    ensure!(size.is_multiple_of(4), "Misaligned GLB data");
    json.resize(json.len().next_multiple_of(4), b' ');
    let total = 28 + json.len() + size;
    let mut glb = Vec::new();
    glb.try_reserve_exact(total)?;
    glb.extend(b"glTF");
    glb.extend(2_u32.to_le_bytes());
    push_len(&mut glb, total)?;
    push_len(&mut glb, json.len())?;
    glb.extend(b"JSON");
    glb.extend(json);
    push_len(&mut glb, size)?;
    glb.extend(b"BIN\0");
    for chunk in data.chunks(256 * 1024) {
        cancel.bail_if_cancelled()?;
        glb.extend_from_slice(chunk);
    }
    Ok(glb)
}

impl Asset {
    /// Encode a single indexed triangle surface with no material, normals,
    /// or UVs. Winding, vertex order and topology are preserved.
    ///
    /// # Errors
    /// Rejects unsupported counts, invalid positions or indices and cancellation.
    pub fn encode_geometry(
        vertices: &[[f32; 3]],
        faces: &[[u32; 3]],
        cancel: &CancellationScope,
    ) -> Result<Vec<u8>> {
        cancel.bail_if_cancelled()?;
        let count = vertices.len();
        ensure!(
            (3..=2_000_000).contains(&count) && (1..=2_000_000).contains(&faces.len()),
            "Geometry exceeds the supported GLB bounds"
        );
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        let mut data = Vec::new();
        data.try_reserve_exact(12 * (count + faces.len()))?;
        for (i, v) in vertices.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for (axis, &x) in v.iter().enumerate() {
                ensure!(x.abs() <= 1e4, "Invalid position");
                low[axis] = low[axis].min(x);
                high[axis] = high[axis].max(x);
                data.extend(x.to_le_bytes());
            }
        }
        let vectors = data.len();
        for (i, face) in faces.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for &index in face {
                ensure!(usize::try_from(index)? < count, "Invalid triangle index");
                data.extend(index.to_le_bytes());
            }
        }
        let size = data.len();
        let index_count = faces.len() * 3;
        let index_bytes = size - vectors;
        let json = format!(
            r#"{{
 "asset":{{"version":"2.0","generator":"Teamy Mesh (Rust)"}},
 "scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
 "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"mode":4}}]}}],
 "buffers":[{{"byteLength":{size}}}],
 "bufferViews":[
  {{"buffer":0,"byteOffset":0,"byteLength":{vectors},"target":34962}},
  {{"buffer":0,"byteOffset":{vectors},"byteLength":{index_bytes},"target":34963}}
 ],
 "accessors":[
  {{"bufferView":0,"componentType":5126,"count":{count},"type":"VEC3","min":{low:?},"max":{high:?}}},
  {{"bufferView":1,"componentType":5125,"count":{index_count},"type":"SCALAR"}}
 ]
}}"#
        );
        pack_glb(json.into_bytes(), &data, cancel)
    }
}
