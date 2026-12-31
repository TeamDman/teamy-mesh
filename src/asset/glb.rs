use super::Asset;
use super::png;
use crate::json::Node;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet_value::Value;
use image::RgbImage;
use teamy_cancellation::CancellationScope;

/// The two chunks remain borrowed until all byte ranges have been checked.
pub(super) struct Glb<'a> {
    doc: Value,
    bin: &'a [u8],
    bytes: usize,
}
fn word(bytes: &[u8]) -> Result<usize> {
    Ok(usize::try_from(u32::from_le_bytes(bytes.try_into()?))?)
}
fn chunk<'a>(rest: &mut &'a [u8], tag: [u8; 4]) -> Result<&'a [u8]> {
    ensure!(
        rest.len() >= 8 && rest[4..8] == tag,
        "Missing or incorrect GLB chunk"
    );
    let length = word(&rest[..4])?;
    ensure!(
        length.is_multiple_of(4) && length <= rest.len() - 8,
        "Truncated or unaligned GLB chunk"
    );
    let (bytes, next) = rest[8..].split_at(length);
    *rest = next;
    Ok(bytes)
}
/// Bound the JSON graph before parsing. Ignore punctuation inside strings,
/// including escaped quotes. The JSON decoder still validates the syntax.
fn check_json(data: &[u8]) -> Result<()> {
    ensure!(data.len() <= 4 * 1024 * 1024, "GLB JSON exceeds 4 MiB");
    let mut depth = 0_i32;
    let mut tokens = 0_u32;
    let mut quoted = false;
    let mut escaped = false;
    for &byte in data {
        if escaped {
            escaped = false;
            continue;
        }
        if quoted && byte == b'\\' {
            escaped = true;
            continue;
        }
        if byte == b'"' {
            quoted = !quoted;
            continue;
        }
        if quoted {
            continue;
        }
        match byte {
            b'{' | b'[' => {
                depth += 1;
                tokens += 1;
            }
            b'}' | b']' => depth -= 1,
            b',' => tokens += 1,
            _ => continue,
        }
        ensure!(
            (0..=64).contains(&depth) && tokens <= 131_072,
            "GLB JSON structure exceeds resource limits"
        );
    }
    Ok(())
}

fn no_links(value: &Value) -> Result<()> {
    if let Some(object) = value.as_object() {
        for (key, item) in object {
            ensure!(
                !matches!(
                    key.as_str(),
                    "uri" | "extensions" | "extensionsUsed" | "extensionsRequired"
                ),
                "GLB must be embedded without external resources or extensions"
            );
            no_links(item)?;
        }
    } else if let Some(array) = value.as_array() {
        for item in array.as_slice() {
            no_links(item)?;
        }
    }
    Ok(())
}

fn identity(node: &Value, container: bool) -> Result<()> {
    let object = node
        .as_object()
        .ok_or_else(|| eyre!("Expected a GLB node"))?;
    for key in object.keys() {
        ensure!(
            matches!(
                key.as_str(),
                "name" | "extras" | "rotation" | "scale" | "translation" | "matrix"
            ) || key.as_str() == if container { "children" } else { "mesh" },
            "Unsupported node property {}",
            key.as_str()
        );
    }
    ensure!(
        node.maybe("matrix").is_none()
            || ["translation", "rotation", "scale"]
                .iter()
                .all(|k| node.maybe(k).is_none()),
        "Node matrix and TRS cannot coexist"
    );
    let expected: [(&str, &[f64]); 4] = [
        ("rotation", &[0., 0., 0., 1.]),
        ("translation", &[0.; 3]),
        ("scale", &[1.; 3]),
        (
            "matrix",
            &[
                1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
            ],
        ),
    ];
    for (name, values) in expected {
        if let Some(v) = node.maybe(name) {
            ensure!(
                v.list()?.len() == values.len()
                    && v.list()?
                        .iter()
                        .map(Node::number)
                        .collect::<Result<Vec<_>>>()?
                        == values,
                "Expected identity transform in {name}"
            );
        }
    }
    Ok(())
}

impl<'a> Glb<'a> {
    pub(super) fn parse(bytes: &'a [u8]) -> Result<Self> {
        ensure!(
            (28..=512 * 1024 * 1024).contains(&bytes.len())
                && &bytes[..4] == b"glTF"
                && word(&bytes[4..8])? == 2
                && word(&bytes[8..12])? == bytes.len(),
            "Invalid GLB header, expected a complete version 2 file"
        );
        let mut rest = &bytes[12..];
        let json = chunk(&mut rest, *b"JSON")?;
        let bin = chunk(&mut rest, *b"BIN\0")?;
        ensure!(rest.is_empty(), "Unexpected extra GLB chunks");
        check_json(json)?;
        let doc: Value = facet_json::from_slice(json)?;
        no_links(&doc)?;
        ensure!(
            doc.field("asset")?.field("version")?.string()? == "2.0",
            "Expected glTF 2.0"
        );
        let size = doc.only("buffers")?.index("byteLength")?;
        ensure!(
            size <= bin.len() && bin.len() - size <= 3,
            "GLB binary length mismatch"
        );
        // trimesh can add one identity world node. Allow only a single
        // edge to one identity mesh, with no extra nodes or transforms.
        let node = match doc.field("nodes")?.list()? {
            [mesh] => mesh,
            [world, mesh] => {
                identity(world, true)?;
                ensure!(
                    world.only("children")?.uint()? == 1,
                    "Expected a single mesh child"
                );
                mesh
            }
            _ => {
                eyre::bail!("Expected one mesh node and an optional identity parent");
            }
        };
        identity(node, false)?;
        ensure!(
            node.index("mesh")? == 0
                && doc.default_index("scene", 0)? == 0
                && doc.only("scenes")?.only("nodes")?.uint()? == 0,
            "Expected a single root mesh"
        );
        for key in ["animations", "skins", "cameras"] {
            if let Some(v) = doc.maybe(key) {
                ensure!(v.list()?.is_empty(), "Unsupported {key}");
            }
        }
        Ok(Self {
            doc,
            bin: &bin[..size],
            bytes: bytes.len(),
        })
    }

    fn view(&self, index: usize) -> Result<&'a [u8]> {
        let v = self.doc.field("bufferViews")?.at(index)?;
        let offset = v.default_index("byteOffset", 0)?;
        let len = v.index("byteLength")?;
        ensure!(
            v.index("buffer")? == 0
                && v.maybe("byteStride").is_none()
                && len > 0
                && offset <= self.bin.len()
                && len <= self.bin.len() - offset,
            "Invalid packed buffer view"
        );
        Ok(&self.bin[offset..offset + len])
    }

    fn accessor(&self, index: usize, dim: usize) -> Result<(&'a [u8], usize)> {
        let a = self.doc.field("accessors")?.at(index)?;
        let kind = match dim {
            1 => "SCALAR",
            2 => "VEC2",
            _ => "VEC3",
        };
        ensure!(
            a.field("type")?.string()? == kind
                && a.maybe("sparse").is_none()
                && !a.maybe("normalized").map_or(Ok(false), Node::boolean)?,
            "Unsupported {kind} accessor"
        );
        let width = match (dim, a.index("componentType")?) {
            (1, 5123) => 2,
            (1, 5125) | (2 | 3, 5126) => 4,
            _ => {
                eyre::bail!("Unsupported {kind} component type");
            }
        };
        let view = a.index("bufferView")?;
        let base = self
            .doc
            .field("bufferViews")?
            .at(view)?
            .default_index("byteOffset", 0)?;
        ensure!(
            base.is_multiple_of(width),
            "Misaligned packed vertex or index data"
        );
        let src = self.view(view)?;
        let offset = a.default_index("byteOffset", 0)?;
        let count = a.index("count")?;
        let limit = if dim == 1 { 6_000_000 } else { 2_000_000 };
        ensure!(
            count <= limit,
            "GLB exceeds two million positions or triangles"
        );
        let stride = dim * width;
        ensure!(
            offset.is_multiple_of(width)
                && offset <= src.len()
                && count > 0
                && count <= (src.len() - offset) / stride,
            "Accessor exceeds packed buffer view"
        );
        Ok((&src[offset..offset + count * stride], width))
    }
    fn vectors<const N: usize>(
        &self,
        index: usize,
        cancel: &CancellationScope,
    ) -> Result<Vec<[f32; N]>> {
        let (src, _) = self.accessor(index, N)?;
        let mut out = Vec::new();
        out.try_reserve_exact(src.len() / (N * 4))?;
        for (i, row) in src.chunks_exact(N * 4).enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let mut values = [0.; N];
            for (v, b) in values.iter_mut().zip(row.as_chunks::<4>().0) {
                *v = f32::from_le_bytes(*b);
                ensure!(v.is_finite(), "Nonfinite vertex value");
                ensure!(
                    N != 2 || (-0.0001..=1.0001).contains(v),
                    "Expected UVs inside one atlas"
                );
            }
            out.push(values);
        }
        Ok(out)
    }

    fn faces(
        &self,
        index: usize,
        vertices: usize,
        cancel: &CancellationScope,
    ) -> Result<Vec<[usize; 3]>> {
        let (bytes, width) = self.accessor(index, 1)?;
        ensure!(
            bytes.len().is_multiple_of(3 * width),
            "Invalid triangle index count"
        );
        let mut result = Vec::new();
        result.try_reserve_exact(bytes.len() / (3 * width))?;
        for (i, row) in bytes.chunks_exact(3 * width).enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let mut face = [0; 3];
            for (value, raw) in face.iter_mut().zip(row.chunks_exact(width)) {
                *value = if width == 2 {
                    usize::from(u16::from_le_bytes(raw.try_into()?))
                } else {
                    word(raw)?
                };
                ensure!(
                    *value < vertices
                        && !(width == 2 && *value == usize::from(u16::MAX))
                        && u32::try_from(*value)? != u32::MAX,
                    "Face index exceeds vertex count"
                );
            }
            result.push(face);
        }
        Ok(result)
    }
    fn map(&self, slot: &Value) -> Result<RgbImage> {
        ensure!(
            slot.default_index("texCoord", 0)? == 0,
            "Expected one UV atlas"
        );
        let texture = self.doc.field("textures")?.at(slot.index("index")?)?;
        if let Some(i) = texture.maybe("sampler") {
            self.doc.field("samplers")?.at(i.uint()?)?;
        }
        let image = self.doc.field("images")?.at(texture.index("source")?)?;
        ensure!(
            image.field("mimeType")?.string()? == "image/png",
            "Expected embedded PNG"
        );
        Ok(png(self.view(image.index("bufferView")?)?)?.into_rgb8())
    }
    pub(super) fn asset(&self, cancel: &CancellationScope) -> Result<Asset> {
        let primitive = self.doc.only("meshes")?.only("primitives")?;
        ensure!(
            primitive.default_index("mode", 4)? == 4 && primitive.maybe("targets").is_none(),
            "Expected a static triangle primitive"
        );
        let attrs = primitive.field("attributes")?;
        ensure!(
            attrs.as_object().is_some_and(|map| map
                .keys()
                .all(|key| matches!(key.as_str(), "POSITION" | "NORMAL" | "TEXCOORD_0"))),
            "Unsupported GLB vertex attributes"
        );
        let positions = self.vectors(attrs.index("POSITION")?, cancel)?;
        if attrs.maybe("NORMAL").is_none() && attrs.maybe("TEXCOORD_0").is_none() {
            ensure!(
                primitive.maybe("material").is_none()
                    && ["materials", "textures", "images", "samplers"]
                        .iter()
                        .all(|key| self.doc.maybe(key).is_none()),
                "A position-only mesh cannot declare material resources"
            );
            let faces = self.faces(primitive.index("indices")?, positions.len(), cancel)?;
            let generator = self
                .doc
                .field("asset")?
                .maybe("generator")
                .map(Node::string)
                .transpose()?
                .map(str::to_owned);
            return Asset::bare(positions, faces, generator, self.bytes, cancel);
        }
        let normals = self.vectors(attrs.index("NORMAL")?, cancel)?;
        let uv = self.vectors(attrs.index("TEXCOORD_0")?, cancel)?;
        ensure!(
            positions.len() == normals.len() && uv.len() == positions.len(),
            "Missing vertex attributes"
        );
        let faces = self.faces(primitive.index("indices")?, positions.len(), cancel)?;
        ensure!(primitive.index("material")? == 0, "Expected one material");
        let material = self.doc.only("materials")?;
        let pbr = opaque_material(material)?;
        if let Some(v) = pbr.maybe("baseColorFactor") {
            ensure!(
                v.list()?
                    .iter()
                    .map(Node::number)
                    .collect::<Result<Vec<_>>>()?
                    == [1.; 4],
                "Expected unmodulated base color"
            );
        }
        let factors = [
            pbr.maybe("roughnessFactor").map_or(Ok(1.), Node::number)?,
            pbr.maybe("metallicFactor").map_or(Ok(1.), Node::number)?,
        ];
        ensure!(
            factors.iter().all(|f| (0.0..=1.0).contains(f)),
            "Invalid PBR factors"
        );
        cancel.bail_if_cancelled()?;
        let base_slot = pbr.field("baseColorTexture")?;
        let packed_slot = pbr.field("metallicRoughnessTexture")?;
        let materials = self.doc.field("textures")?;
        ensure!(
            self.doc.field("images")?.list()?.len() == 2
                && materials.list()?.len() == 2
                && materials.at(base_slot.index("index")?)?.index("source")?
                    != materials.at(packed_slot.index("index")?)?.index("source")?,
            "Expected two distinct embedded maps"
        );
        let base = self.map(base_slot)?;
        cancel.bail_if_cancelled()?;
        let surface = self.map(packed_slot)?;
        ensure!(
            base.dimensions() == surface.dimensions(),
            "Mismatched material maps"
        );
        cancel.bail_if_cancelled()?;
        Ok(Asset {
            has_material: true,
            positions,
            normals,
            uv,
            faces,
            base,
            surface,
            factors,
            bytes: self.bytes,
            generator: self
                .doc
                .field("asset")?
                .maybe("generator")
                .map(Node::string)
                .transpose()?
                .map(str::to_owned),
            double_sided: material
                .maybe("doubleSided")
                .map_or(Ok(false), Node::boolean)?,
        })
    }
}

fn opaque_material(material: &Value) -> Result<&Value> {
    ensure!(
        ["normalTexture", "occlusionTexture", "emissiveTexture"]
            .iter()
            .all(|slot| material.maybe(slot).is_none()),
        "This renderer requires just base color and metallic-roughness textures"
    );
    if let Some(emission) = material.maybe("emissiveFactor") {
        ensure!(
            emission
                .list()?
                .iter()
                .map(Node::number)
                .collect::<Result<Vec<_>>>()?
                == [0.; 3],
            "Emissive material is unsupported"
        );
    }
    ensure!(
        material
            .maybe("alphaMode")
            .map_or(Ok("OPAQUE"), Node::string)?
            == "OPAQUE",
        "Expected opaque material"
    );
    material.field("pbrMetallicRoughness")
}

#[cfg(test)]
mod tests {
    use super::check_json;
    #[test]
    fn limit_nesting_before_decoding_but_ignore_escaped_string_contents() {
        let literal = format!(r#"{{"note":"\"{}\"","keep":true}}"#, "[{".repeat(96));
        check_json(literal.as_bytes()).expect("string contents are not nesting");
        let _ = check_json("[".repeat(65).as_bytes()).expect_err("depth guard");
        let _ = check_json(&vec![b','; 131_073]).expect_err("object budget");
        let _ = check_json(&vec![0; 4 * 1024 * 1024 + 1]).expect_err("byte budget");
    }
}
