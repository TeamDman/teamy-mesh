//! Fixed synthetic observation protocol. Optional packets contain 1,024
//! spaced components per observation. Only complete CPU packets leave
//! the isolated diagnostic. The host fixes all file names.
use crate::model::Stage;
use eyre::Result;
use eyre::ensure;
use sha2::Digest;
use sha2::Sha256;
use teamy_cancellation::CancellationScope;

pub(crate) const SAMPLES: usize = 1024;
pub(crate) const COUNT: usize = 90;
const HEADER: usize = 7;
pub(crate) const COLUMNS: usize = HEADER + SAMPLES;
const RECORD_BYTES: usize = COLUMNS * 4;
// V2 adds the image activation digest, one backend word and an optional
// digest of each of the three tensors at the PyTorch SDPA call boundary.
const EXTRA: usize = 32 + 1 + 3 * 32;
pub(crate) const EXTENDED: usize = COLUMNS + EXTRA;

fn extras(index: usize, data: &[u8]) -> Result<Option<[u8; EXTRA]>> {
    if data.is_empty() {
        return Ok(None);
    }
    ensure!(data.len() == EXTRA * 4, "Invalid observation extension");
    let mut values = [0u8; EXTRA];
    for (value, word) in values.iter_mut().zip(data.as_chunks::<4>().0) {
        // Check exact representability by round-tripping each byte, including
        // zero, rather than trusting the saturating float conversion.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "Equality below checks the complete source word"
        )]
        let byte = f32::from_le_bytes(*word) as u8;
        ensure!(
            f32::from(byte).to_le_bytes() == *word,
            "Invalid operator digest byte"
        );
        *value = byte;
    }
    let choice = values[32];
    ensure!(
        match choice {
            0 => values[33..].iter().all(|v| *v == 0),
            1..=4 => matches!(index, 11 | 19),
            _ => false,
        },
        "Unexpected attention metadata at row {index}"
    );
    Ok(Some(values))
}

const FIRST: [(&str, usize); 25] = [
    ("condition", 1_053_696),
    ("tokens", 32_768),
    ("input", 6_291_456),
    ("frequency", 256),
    ("clock", 1_536),
    ("modulation", 9_216),
    ("norm-1", 6_291_456),
    ("self-input", 6_291_456),
    ("self-qkv", 18_874_368),
    ("self-q", 6_291_456),
    ("self-k", 6_291_456),
    ("self-heads", 6_291_456),
    ("self-output", 6_291_456),
    ("self-residual", 6_291_456),
    ("norm-2", 6_291_456),
    ("cross-q-proj", 6_291_456),
    ("cross-kv", 3_161_088),
    ("cross-q", 6_291_456),
    ("cross-k", 1_580_544),
    ("cross-heads", 6_291_456),
    ("cross-output", 6_291_456),
    ("cross-residual", 6_291_456),
    ("norm-3", 6_291_456),
    ("mlp-input", 6_291_456),
    ("mlp-output", 6_291_456),
];

/// Every sample is a view of the image branch. The first pass includes all
/// 30 block outputs. Later passes keep token, time and velocity observations.
fn expected(index: usize) -> (String, usize) {
    match index {
        0..25 => (FIRST[index].0.to_owned(), FIRST[index].1),
        25..55 => (format!("block-{:02}", index - 24), 4096 * 1536),
        55 => ("final-norm".to_owned(), 4096 * 1536),
        56 => ("velocity".to_owned(), 4096 * 8),
        _ => match (index - 57) % 3 {
            0 => ("tokens".to_owned(), 4096 * 8),
            1 => ("frequency".to_owned(), 256),
            _ => ("velocity".to_owned(), 4096 * 8),
        },
    }
}

pub(super) const fn rows(stage: Stage) -> usize {
    if matches!(stage, Stage::Shape1024) {
        66
    } else {
        COUNT
    }
}

fn dimensions(index: usize, stage: Stage) -> (String, usize) {
    let (name, elements) = expected(index);
    if stage == Stage::Structure {
        return (name, elements);
    }
    let total = match name.as_str() {
        "condition" => 4101 * 1024,
        "tokens" if stage == Stage::Texture => 13_469 * 64,
        "tokens" | "velocity" => 13_469 * 32,
        "frequency" | "clock" | "modulation" => elements,
        "self-qkv" => 3 * 13_469 * 1536,
        "cross-kv" => 2 * 4101 * 1536,
        "cross-k" => 4101 * 1536,
        _ => 13_469 * 1536,
    };
    (name, total)
}

fn tag(name: &str) -> u16 {
    let digest = Sha256::digest(name.as_bytes());
    u16::from_le_bytes([digest[0], digest[1]])
}

#[expect(
    clippy::cast_precision_loss,
    reason = "All fixed counts above 2²⁴ are aligned to at least 128 elements."
)]
fn packed(n: usize) -> [u8; 4] {
    (n as f32).to_le_bytes()
}

pub(crate) fn validate(bytes: &[u8], cancel: &CancellationScope) -> Result<()> {
    validate_stage(bytes, Stage::Structure, cancel)
}

pub(super) fn validate_stage(bytes: &[u8], stage: Stage, cancel: &CancellationScope) -> Result<()> {
    ensure!(stage != Stage::Shape512, "No coarse operator packet");
    let (version, width) = if bytes.len() == rows(stage) * EXTENDED * 4 {
        (2, EXTENDED * 4)
    } else {
        ensure!(
            stage == Stage::Structure && bytes.len() == COUNT * RECORD_BYTES,
            "Invalid structure operator packet length"
        );
        (1, RECORD_BYTES)
    };
    let mut pair = None;
    for (index, row) in bytes.chunks_exact(width).enumerate() {
        cancel.bail_if_cancelled()?;
        let (name, total) = dimensions(index, stage);
        let (original, extension) = row.split_at(RECORD_BYTES);
        let _ = extras(index, extension)?;
        let values = original.as_chunks::<4>().0;
        ensure!(
            values[0] == packed(version)
                && values[1] == packed(index)
                && values[2] == packed(usize::from(tag(&name)))
                && values[3] == packed(total)
                && [1, 2, 3].map(packed).contains(&values[4])
                && ((values[5] == packed(1) && values[6] == packed(0))
                    || (stage == Stage::Structure
                        && values[5] == packed(2)
                        && [0, 1].map(packed).contains(&values[6]))),
            "Unexpected {stage:?} operator at {index} ({name})"
        );
        let layout = (values[5], values[6]);
        if index == 0 || (index >= 57 && (index - 57).is_multiple_of(3)) {
            pair = Some(layout);
        }
        ensure!(pair == Some(layout), "Mixed branch positions in one step");
        ensure!(
            values[HEADER..]
                .iter()
                .all(|word| f32::from_le_bytes(*word).is_finite()),
            "Nonfinite structure operator output"
        );
    }
    Ok(())
}

#[cfg(feature = "native-encoder")]
mod native {
    use super::HEADER;
    use super::RECORD_BYTES;
    use super::Stage;
    use super::dimensions;
    use super::extras;
    use super::packed;
    use super::rows;
    use crate::file_io;
    use crate::reference::request::CaptureMode;
    use crate::reference::trace_comparison::capture;
    use eyre::Result;
    use eyre::ensure;
    use std::path::Path;
    use teamy_cancellation::CancellationScope;

    pub(crate) struct Operators {
        pub glb: String,
        pub digest: String,
        pub conditioning: String,
        stage: Stage,
        bytes: Vec<u8>,
    }

    pub(crate) struct Row<'a> {
        pub samples: &'a [u8],
        pub activation: Option<[u8; 32]>,
        pub attention: Option<(&'static str, [[u8; 32]; 3])>,
        pub dtype: &'static str,
        pub batch: usize,
        pub slot: usize,
        pub step: usize,
    }

    impl Operators {
        pub(crate) fn read(
            root: &Path,
            conditioning: &Path,
            stage: Stage,
            cancel: &CancellationScope,
        ) -> Result<Self> {
            let (glb, data) = capture(root, cancel)?;
            let (image, packet) = match stage {
                Stage::Structure if data.mode == CaptureMode::Structure => (0, 8),
                Stage::Shape1024 if data.is_sparse() => (1, 8),
                Stage::Texture if data.is_sparse() => (1, 9),
                _ => {
                    eyre::bail!("Use the operator capture for the requested stage");
                }
            };
            let condition = data.bytes(image);
            let input = file_io::read_limited(conditioning, condition.len(), cancel)?;
            ensure!(input == condition, "Use the captured conditioning bytes");
            let conditioning = file_io::digest(condition, cancel)?;
            let bytes = data.bytes(packet).to_vec();
            let digest = file_io::digest(&bytes, cancel)?;
            Ok(Self {
                glb,
                digest,
                conditioning,
                stage,
                bytes,
            })
        }

        pub(crate) fn len(&self) -> usize {
            rows(self.stage)
        }

        pub(crate) fn row(&self, index: usize, actual: &str, elements: usize) -> Result<Row<'_>> {
            ensure!(index < self.len(), "Too many native observations");
            let (label, total) = dimensions(index, self.stage);
            ensure!(
                label == actual && total == elements,
                "Expected {label} with {total} elements, received {actual} with {elements}"
            );
            let width = self.bytes.len() / self.len();
            let (data, extension) =
                self.bytes[index * width..(index + 1) * width].split_at(RECORD_BYTES);
            let mut activation = None;
            let mut attention = None;
            if let Some(meta) = extras(index, extension)? {
                activation = Some(meta[..32].try_into()?);
                if meta[32] > 0 {
                    let backend =
                        ["math", "flash", "efficient", "cudnn"][usize::from(meta[32] - 1)];
                    attention = Some((backend, meta[33..].as_chunks::<32>().0.try_into()?));
                }
            }
            let header = data.as_chunks::<4>().0;
            let dtype = if header[4] == packed(1) {
                "f32"
            } else if header[4] == packed(2) {
                "bf16"
            } else {
                "f16"
            };
            Ok(Row {
                samples: &data[4 * HEADER..],
                activation,
                attention,
                dtype,
                batch: 1 + usize::from(header[5] == packed(2)),
                slot: usize::from(header[6] == packed(1)),
                step: if index < 57 { 1 } else { 2 + (index - 57) / 3 },
            })
        }
    }
}
#[cfg(feature = "native-encoder")]
pub(crate) use native::Operators;

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn reject_cross_stage_or_invalid_sparse_observations() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            for stage in [Stage::Shape1024, Stage::Texture] {
                let mut bytes = vec![0u8; rows(stage) * EXTENDED * 4];
                for (index, row) in bytes
                    .as_chunks_mut::<{ EXTENDED * 4 }>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    let (name, count) = dimensions(index, stage);
                    row.as_chunks_mut::<4>().0[..HEADER].copy_from_slice(
                        &[2, index, usize::from(tag(&name)), count, 2, 1, 0].map(packed),
                    );
                }
                validate_stage(&bytes, stage, &scope)?;
                assert!(validate(&bytes, &scope).is_err());
                assert!(validate_stage(&bytes, Stage::Shape512, &scope).is_err());
                let wrong = if stage == Stage::Texture {
                    Stage::Shape1024
                } else {
                    Stage::Texture
                };
                assert!(validate_stage(&bytes, wrong, &scope).is_err());
                bytes.as_chunks_mut::<4>().0[5] = packed(2);
                assert!(validate_stage(&bytes, stage, &scope).is_err());
            }
            Ok(())
        })
    }

    #[test]
    fn reject_mixed_branches_stale_rows_nonfinite_and_incomplete_probes() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut matrix = vec![0u8; COUNT * RECORD_BYTES];
            for (i, r) in matrix
                .as_chunks_mut::<RECORD_BYTES>()
                .0
                .iter_mut()
                .enumerate()
            {
                let (label, n) = expected(i);
                let words = r.as_chunks_mut::<4>().0;
                words[..HEADER]
                    .copy_from_slice(&[1, i, usize::from(tag(&label)), n, 2, 2, 1].map(packed));
            }
            validate(&matrix, &scope)?;
            let mut extended = Vec::with_capacity(COUNT * EXTENDED * 4);
            for (index, row) in matrix.as_chunks::<RECORD_BYTES>().0.iter().enumerate() {
                extended.extend(packed(2));
                extended.extend_from_slice(&row[4..]);
                let mut meta = [[0u8; 4]; EXTRA];
                meta[0] = packed(255);
                if matches!(index, 11 | 19) {
                    meta[32] = packed(2);
                    meta[33] = packed(128);
                }
                extended.extend_from_slice(meta.as_flattened());
            }
            validate(&extended, &scope)?;
            for (at, change) in [
                (0, packed(1)),
                (COLUMNS, packed(256)),
                (COLUMNS, (-0.0f32).to_le_bytes()),
                (COLUMNS, 0.25f32.to_le_bytes()),
                (COLUMNS, f32::NAN.to_le_bytes()),
                (COLUMNS + 32, packed(2)),
                (COLUMNS + 33, packed(1)),
                (EXTENDED * 11 + COLUMNS + 32, packed(0)),
                (EXTENDED * 19 + COLUMNS + 32, packed(5)),
            ] {
                let mut bad = extended.clone();
                bad.as_chunks_mut::<4>().0[at] = change;
                let _ = validate(&bad, &scope).expect_err("Reject ambiguous digest framing");
            }
            assert!(validate(&matrix[4..], &scope).is_err());
            for (at, changed) in [
                (1, packed(4)),
                (2, packed(0)),
                (3, packed(21)),
                (4, packed(0)),
                (5, packed(3)),
                (6, packed(0)),
                (HEADER, f32::NAN.to_le_bytes()),
            ] {
                let mut bad = matrix.clone();
                bad.as_chunks_mut::<4>().0[at] = changed;
                assert!(validate(&bad, &scope).is_err());
            }
            scope.request_cancel("probe check");
            assert!(validate(&matrix, &scope).is_err());
            Ok(())
        })
    }
}
