//! In-memory mesh fixture. No user file, repository checkout or model cache is needed.
use image::ExtendedColorType;
use image::ImageEncoder;
use image::codecs::png::PngEncoder;

fn align(bytes: &mut Vec<u8>, fill: u8) {
    bytes.resize(bytes.len().next_multiple_of(4), fill);
}
fn little(n: usize) -> [u8; 4] {
    u32::try_from(n).expect("fixture length").to_le_bytes()
}

pub fn mesh(copies: usize) -> Vec<u8> {
    custom(copies, |_| {})
}
pub fn custom(copies: usize, edit: impl FnOnce(&mut String)) -> Vec<u8> {
    let xyz = [1.0_f32, 1., 1., -1., -1., 1., -1., 1., -1., 1., -1., -1.];
    let mut bin: Vec<u8> = xyz.into_iter().flat_map(f32::to_le_bytes).collect();
    bin.extend(
        xyz.into_iter()
            .flat_map(|x| (x / 3.0_f32.sqrt()).to_le_bytes()),
    );
    bin.extend(
        [0.0_f32, 0., 1., 0., 1., 1., 0., 1.]
            .into_iter()
            .flat_map(f32::to_le_bytes),
    );
    let indices = [0_u16, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3];
    let block: Vec<_> = indices.iter().flat_map(|x| x.to_le_bytes()).collect();
    for _ in 0..copies {
        bin.extend_from_slice(&block);
    }
    let count = copies * indices.len();
    let index_bytes = count * 2;
    let mut png = Vec::new();
    PngEncoder::new(&mut png)
        .write_image(
            &[10, 110, 160, 35, 125, 75, 40, 142, 130, 30, 145, 155],
            2,
            2,
            ExtendedColorType::Rgb8,
        )
        .expect("encode fixture");
    let photo = bin.len();
    bin.extend(&png);
    align(&mut bin, 0);
    let packed = bin.len();
    bin.extend(&png);
    align(&mut bin, 0);
    let mut text=r#"{
        "asset":{"version":"2.0","generator":"test tetrahedron"},
        "buffers":[{"byteLength":_size}],
        "bufferViews":[
            {"buffer":0,"byteOffset":0,"byteLength":48},
            {"buffer":0,"byteOffset":48,"byteLength":48},
            {"buffer":0,"byteOffset":96,"byteLength":32},
            {"buffer":0,"byteOffset":128,"byteLength":_length},
            {"buffer":0,"byteOffset":_photo,"byteLength":_png},
            {"buffer":0,"byteOffset":_packed,"byteLength":_png}
        ],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[-1,-1,-1],"max":[1,1,1]},
            {"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"},
            {"bufferView":2,"componentType":5126,"count":4,"type":"VEC2"},
            {"bufferView":3,"componentType":5123,"count":_count,"type":"SCALAR"}
        ],
        "nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]}],
        "textures":[{"source":0},{"source":1}],
        "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":1}}}],
        "images":[{"bufferView":4,"mimeType":"image/png"},{"bufferView":5,"mimeType":"image/png"}]
    }"#.to_owned();
    for (key, n) in [
        ("_size", bin.len()),
        ("_length", index_bytes),
        ("_count", count),
        ("_photo", photo),
        ("_packed", packed),
        ("_png", png.len()),
    ] {
        text = text.replace(key, &n.to_string());
    }
    edit(&mut text);
    let mut text = text.into_bytes();
    align(&mut text, b' ');
    let mut result = b"glTF".to_vec();
    result.extend(little(2));
    result.extend(little(28 + text.len() + bin.len()));
    result.extend(little(text.len()));
    result.extend(b"JSON");
    result.extend(text);
    result.extend(little(bin.len()));
    result.extend(b"BIN\0");
    result.extend(bin);
    result
}
