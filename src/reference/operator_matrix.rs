//! Fixed synthetic structure observation protocol. An optional ninth packet
//! contains 1,024 spaced components at each inspected operator. Python sends
//! one CPU buffer after prediction. No operator name becomes a file path.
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

fn tag(name: &str) -> u16 {
    let digest = Sha256::digest(name.as_bytes());
    u16::from_le_bytes([digest[0], digest[1]])
}

#[expect(
    clippy::cast_precision_loss,
    reason = "All fixed dimensions are exactly representable. The largest is 18 × 2²⁰."
)]
fn packed(n: usize) -> [u8; 4] {
    (n as f32).to_le_bytes()
}

pub(crate) fn validate(bytes: &[u8], cancel: &CancellationScope) -> Result<()> {
    ensure!(
        bytes.len() == COUNT * RECORD_BYTES,
        "Invalid structure operator packet length"
    );
    let mut pair = None;
    for (index, row) in bytes.as_chunks::<RECORD_BYTES>().0.iter().enumerate() {
        cancel.bail_if_cancelled()?;
        let (name, total) = expected(index);
        let values = row.as_chunks::<4>().0;
        ensure!(
            values[0] == packed(1)
                && values[1] == packed(index)
                && values[2] == packed(usize::from(tag(&name)))
                && values[3] == packed(total)
                && [1, 2, 3].map(packed).contains(&values[4])
                && ((values[5] == packed(1) && values[6] == packed(0))
                    || (values[5] == packed(2) && [0, 1].map(packed).contains(&values[6]))),
            "Unexpected structure operator at {index} ({name})"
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
    use super::COUNT;
    use super::HEADER;
    use super::RECORD_BYTES;
    use super::expected;
    use super::packed;
    use crate::file_io;
    use crate::reference::trace_comparison::capture;
    use eyre::Result;
    use eyre::ensure;
    use std::path::Path;
    use teamy_cancellation::CancellationScope;

    pub(crate) struct Operators {
        pub glb: String,
        pub digest: String,
        pub conditioning: String,
        bytes: Vec<u8>,
    }

    pub(crate) struct Row<'a> {
        pub samples: &'a [u8],
        pub dtype: &'static str,
        pub batch: usize,
        pub slot: usize,
        pub step: usize,
    }

    impl Operators {
        pub(crate) fn read(
            root: &Path,
            conditioning: &Path,
            cancel: &CancellationScope,
        ) -> Result<Self> {
            let (glb, data) = capture(root, cancel)?;
            ensure!(
                data.operators,
                "Capture a synthetic reference with --operators"
            );
            let condition = data.bytes(0);
            let input = file_io::read_limited(conditioning, condition.len(), cancel)?;
            ensure!(
                input == condition,
                "Use the captured structure conditioning file"
            );
            let conditioning = file_io::digest(condition, cancel)?;
            let bytes = data.bytes(8).to_vec();
            let digest = file_io::digest(&bytes, cancel)?;
            Ok(Self {
                glb,
                digest,
                conditioning,
                bytes,
            })
        }

        pub(crate) fn row(&self, index: usize, actual: &str, elements: usize) -> Result<Row<'_>> {
            ensure!(index < COUNT, "Too many native structure observations");
            let (label, total) = expected(index);
            ensure!(
                label == actual && total == elements,
                "Expected {label} with {total} elements, received {actual} with {elements}"
            );
            let data = &self.bytes[index * RECORD_BYTES..(index + 1) * RECORD_BYTES];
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
