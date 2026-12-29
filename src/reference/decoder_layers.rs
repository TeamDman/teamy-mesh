//! Fixed layout for pre-export BF16 decoder observations. The two packets
//! contain only dimensions, operation numbers and full activation digests.
#[cfg(feature = "native-encoder")]
use super::request::CaptureMode;
#[cfg(feature = "native-encoder")]
use super::trace_comparison::capture;
use super::trace_part::TracePart;
#[cfg(feature = "native-encoder")]
use crate::model::DecodeTarget;
use eyre::Result;
use eyre::ensure;
#[cfg(feature = "native-encoder")]
use std::path::Path;
use teamy_cancellation::CancellationScope;

pub(super) const NAMES: [&str; 2] = ["surface-layers", "texture-layers"];
const COUNT: usize = 204;
const WIDTH: usize = 36;
const LIMITS: [usize; 5] = [13_469, 131_072, 524_288, 1_572_864, 4_194_304];
const OPS: [&str; 12] = [
    "input",
    "projection",
    "conv",
    "norm",
    "expand",
    "silu",
    "contract",
    "residual",
    "selected",
    "grid",
    "final_norm",
    "logits",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Layer {
    pub(crate) label: String,
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) digest: [u8; 32],
}

fn plan(texture: bool) -> Vec<(usize, usize, usize, String)> {
    let mut rows = Vec::with_capacity(COUNT);
    let mut add = |code: usize, level: usize, width: usize, prefix: &str| {
        rows.push((code, level, width, format!("{prefix}{}", OPS[code])));
    };
    add(0, 0, 32, "");
    add(1, 0, 1024, "");
    for (level, blocks) in [4, 16, 8, 4].into_iter().enumerate() {
        let width = 1024 >> level;
        for block in 0..blocks {
            let key = format!("blocks.{level}.{block}.");
            for code in 2..=7 {
                add(
                    code,
                    level,
                    if matches!(code, 4 | 5) {
                        4 * width
                    } else {
                        width
                    },
                    &key,
                );
            }
        }
        let key = format!("blocks.{level}.{blocks}.");
        add(8, level + 1, width / 2, &key);
        add(9, level + 1, width / 2, &key);
    }
    add(10, 4, 64, "");
    add(11, 4, if texture { 6 } else { 7 }, "");
    rows
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "All packet scalars must be exact integers in 0..=4194304 before conversion"
)]
fn scalar(word: [u8; 4]) -> Result<usize> {
    let x = f32::from_le_bytes(word);
    ensure!(
        (0.0..=4_194_304.0).contains(&x) && x.fract() == 0.0,
        "Invalid decoder layer field"
    );
    Ok(x as usize)
}

pub(super) fn decode(
    part: &TracePart,
    bytes: &[u8],
    texture: bool,
    cancel: &CancellationScope,
) -> Result<Vec<Layer>> {
    ensure!(
        part.name == NAMES[usize::from(texture)]
            && part.dtype == "torch.float32"
            && part.shape == [COUNT, WIDTH]
            && bytes.len() == COUNT * WIDTH * 4
            && part.size == bytes.len(),
        "Unexpected decoder layer dimensions"
    );
    let mut counts = [0; 5];
    counts[0] = LIMITS[0];
    let mut result = Vec::with_capacity(COUNT);
    for (i, ((code, level, width, label), row)) in plan(texture)
        .into_iter()
        .zip(bytes.as_chunks::<{ WIDTH * 4 }>().0)
        .enumerate()
    {
        cancel.bail_if_cancelled()?;
        let words = row.as_chunks::<4>().0;
        let rows = scalar(words[2])?;
        if code == 8 {
            ensure!(
                (1..=LIMITS[level]).contains(&rows) && rows <= 8 * counts[level - 1],
                "Decoder layer grid outside budget"
            );
            counts[level] = rows;
        }
        ensure!(
            scalar(words[0])? == i
                && scalar(words[1])? == code
                && scalar(words[3])? == width
                && rows == counts[level],
            "Unexpected dimensions or order at {label}"
        );
        let mut digest = [0; 32];
        for (byte, &word) in digest.iter_mut().zip(&words[4..]) {
            *byte = u8::try_from(scalar(word)?)?;
        }
        result.push(Layer {
            label,
            rows,
            width,
            digest,
        });
    }
    ensure!(result.len() == COUNT, "Incomplete decoder activation list");
    Ok(result)
}

#[cfg(feature = "native-encoder")]
pub(crate) struct DecoderLayers(pub(crate) Vec<Layer>);
#[cfg(feature = "native-encoder")]
impl DecoderLayers {
    pub(crate) fn read(
        root: &Path,
        target: DecodeTarget,
        occupancy: &str,
        latent: &str,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(
            target != DecodeTarget::Cascade,
            "No observed layer data for cascade"
        );
        let texture = target == DecodeTarget::Texture;
        let index = 8 + usize::from(texture);
        let (_, set) = capture(root, cancel)?;
        ensure!(
            set.mode == CaptureMode::DecoderLayers
                && set.part(5).sha256 == occupancy
                && set.part(index - 2).sha256 == latent,
            "Use the same synthetic decoder layer capture and input latents"
        );
        Ok(Self(decode(
            set.part(index),
            set.bytes(index),
            texture,
            cancel,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn enforces_each_sparse_layer_and_finite_digest_bytes() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            for texture in [false, true] {
                let mut data = Vec::new();
                for (i, (code, _, width, _)) in plan(texture).into_iter().enumerate() {
                    for field in [i, code, 13_469, width] {
                        data.extend(f32::from(u16::try_from(field)?).to_le_bytes());
                    }
                    data.extend([0; 32 * 4]);
                }
                let part = TracePart {
                    name: NAMES[usize::from(texture)].to_owned(),
                    shape: vec![COUNT, WIDTH],
                    dtype: "torch.float32".to_owned(),
                    size: data.len(),
                    sha256: "0".repeat(64),
                    torch_version: "2.11.0+cu128".to_owned(),
                };
                let rows = decode(&part, &data, texture, &scope)?;
                assert_eq!(rows.len(), COUNT);
                assert_eq!(rows[2].label, "blocks.0.0.conv");
                assert_eq!(rows[203].label, "logits");
                let _ = decode(&part, &data, !texture, &scope)
                    .expect_err("texture and surface widths differ");
                for invalid in [f32::NAN, -1., 0.5, 256.] {
                    data[16..20].copy_from_slice(&invalid.to_le_bytes());
                    let _ = decode(&part, &data, texture, &scope).expect_err("bad digest");
                }
                data[16..20].fill(0);
                data[4..8].copy_from_slice(&1_f32.to_le_bytes());
                let _ = decode(&part, &data, texture, &scope).expect_err("swapped layer");
            }
            Ok(())
        })
    }
}
