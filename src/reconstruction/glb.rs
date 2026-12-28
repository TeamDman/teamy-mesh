use super::atlas::Atlas;
use super::surface::Surface;
use crate::asset::cross;
use crate::asset::dot;
use crate::asset::normalize;
use crate::asset::sub;
use eyre::Result;
use image::ExtendedColorType;
use image::ImageEncoder;
use image::RgbImage;
use image::codecs::png::PngEncoder;
use teamy_cancellation::CancellableWriter;
use teamy_cancellation::CancellationScope;

fn png(data: &mut Vec<u8>, map: &RgbImage, cancel: &CancellationScope) -> Result<usize> {
    cancel.bail_if_cancelled()?;
    let start = data.len();
    let writer = CancellableWriter::new(data, cancel);
    PngEncoder::new(writer).write_image(
        map.as_raw(),
        map.width(),
        map.height(),
        ExtendedColorType::Rgb8,
    )?;
    let size = data.len() - start;
    data.resize(data.len().next_multiple_of(4), 0);
    Ok(size)
}

fn push_len(data: &mut Vec<u8>, len: usize) -> Result<()> {
    data.extend(u32::try_from(len)?.to_le_bytes());
    Ok(())
}

pub(super) fn encode(mesh: &Surface, atlas: &Atlas, cancel: &CancellationScope) -> Result<Vec<u8>> {
    let [low, high] = mesh.bounds(cancel)?;
    let normals = mesh.normals(cancel)?;
    let count = mesh.faces.len() * 3;
    let vectors = count * 12;
    let pairs = count * 8;
    let indices = count * 4;
    let texcoord_at = 2 * vectors;
    let indices_at = texcoord_at + pairs;
    let color_at = indices_at + indices;
    let mut data = Vec::new();
    data.try_reserve_exact(color_at)?;
    for (i, face) in mesh.faces.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        for vertex in face.map(|id| mesh.points[id as usize]) {
            data.extend(vertex.into_iter().flat_map(f32::to_le_bytes));
        }
    }
    for (i, face) in mesh.faces.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        let [a, b, c] = face.map(|id| mesh.points[id as usize]);
        let outward = normalize(cross(sub(b, a), sub(c, a)));
        for &index in face {
            let normal = normals[index as usize];
            let value = if dot(outward, normal) > 0.1 {
                normal
            } else {
                outward
            };
            data.extend(value.into_iter().flat_map(f32::to_le_bytes));
        }
    }
    for (i, coords) in atlas.uv.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        data.extend(coords.iter().flatten().copied().flat_map(f32::to_le_bytes));
    }
    for id in 0..u32::try_from(count)? {
        if id.is_multiple_of(16384) {
            cancel.bail_if_cancelled()?;
        }
        data.extend(id.to_le_bytes());
    }
    debug_assert_eq!(data.len(), color_at);
    let color_size = png(&mut data, &atlas.color, cancel)?;
    let packed_at = data.len();
    let packed_size = png(&mut data, &atlas.packed, cancel)?;
    let size = data.len();

    // Only bounded integer lengths and finite numeric arrays are interpolated.
    let mut json=format!(r#"{{
  "asset":{{"version":"2.0","generator":"Teamy Mesh (Rust)"}},
  "scene":0,
  "scenes":[{{"nodes":[0]}}],
  "nodes":[{{"mesh":0}}],
  "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":0,"mode":4}}]}}],
  "materials":[{{"name":"Surface","pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}},"metallicRoughnessTexture":{{"index":1}}}}}}],
  "textures":[{{"sampler":0,"source":0}},{{"sampler":0,"source":1}}],
  "samplers":[{{"magFilter":9729,"minFilter":9729,"wrapS":33071,"wrapT":33071}}],
  "images":[{{"bufferView":4,"mimeType":"image/png"}},{{"bufferView":5,"mimeType":"image/png"}}],
  "buffers":[{{"byteLength":{size}}}],
  "bufferViews":[
    {{"buffer":0,"byteOffset":0,"byteLength":{vectors},"target":34962}},
    {{"buffer":0,"byteOffset":{vectors},"byteLength":{vectors},"target":34962}},
    {{"buffer":0,"byteOffset":{texcoord_at},"byteLength":{pairs},"target":34962}},
    {{"buffer":0,"byteOffset":{indices_at},"byteLength":{indices},"target":34963}},
    {{"buffer":0,"byteOffset":{color_at},"byteLength":{color_size}}},
    {{"buffer":0,"byteOffset":{packed_at},"byteLength":{packed_size}}}
  ],
  "accessors":[
    {{"bufferView":0,"componentType":5126,"count":{count},"type":"VEC3","min":{low:?},"max":{high:?}}},
    {{"bufferView":1,"componentType":5126,"count":{count},"type":"VEC3"}},
    {{"bufferView":2,"componentType":5126,"count":{count},"type":"VEC2"}},
    {{"bufferView":3,"componentType":5125,"count":{count},"type":"SCALAR"}}
  ]
}}"#).into_bytes();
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
