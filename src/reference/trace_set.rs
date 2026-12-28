use super::operator_matrix;
use super::trace_part::TracePart;
use crate::file_io;
use eyre::Result;
use eyre::bail;
use eyre::ensure;
use eyre::eyre;
use std::path::Path;
use teamy_cancellation::CancellationScope;

const SEQUENCE: [&str; 8] = [
    "conditioning-512",
    "conditioning-1024",
    "structure",
    "occupancy-32",
    "shape512",
    "occupancy-64",
    "shape1024",
    "texture",
];

#[derive(Default)]
pub(super) struct TraceSet {
    packets: Vec<(TracePart, Vec<u8>)>,
    coarse: usize,
    fine: usize,
    pub(super) operators: bool,
}

impl TraceSet {
    pub(super) fn new(operators: bool) -> Self {
        Self {
            operators,
            ..Self::default()
        }
    }
    fn expected(&self, n: usize) -> Result<&'static str> {
        if n == SEQUENCE.len() && self.operators {
            return Ok("structure-operators");
        }
        SEQUENCE
            .get(n)
            .copied()
            .ok_or_else(|| eyre!("Too many caddy trace frames"))
    }
    pub(super) fn read(
        root: &Path,
        parts: Vec<TracePart>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(matches!(parts.len(), 8 | 9), "Incomplete capture");
        let mut result = Self::new(parts.len() == 9);
        for (index, part) in parts.into_iter().enumerate() {
            ensure!(
                part.name == result.expected(index)?,
                "Unexpected trace entry"
            );
            part.check_frame(Some(part.size))?;
            let data = file_io::read_limited(&root.join(part.filename()), part.size, cancel)?;
            result.push(part, data, cancel)?;
        }
        Ok(result)
    }
    pub(super) fn bytes(&self, index: usize) -> &[u8] {
        &self.packets[index].1
    }
    pub fn push(
        &mut self,
        part: TracePart,
        bytes: Vec<u8>,
        cancel: &CancellationScope,
    ) -> Result<()> {
        let n = self.packets.len();
        let expected = self.expected(n)?;
        ensure!(part.name == expected, "Expected caddy trace {expected}");
        part.check_frame(Some(bytes.len()))?;
        ensure!(
            file_io::digest(&bytes, cancel)? == part.sha256,
            "Caddy trace digest mismatch"
        );
        if n == 8 {
            ensure!(
                part.dtype == "torch.float32"
                    && matches!(
                        part.shape.as_slice(),
                        [
                            operator_matrix::COUNT,
                            operator_matrix::COLUMNS | operator_matrix::EXTENDED
                        ]
                    )
                    && part.size == part.shape[0] * part.shape[1] * 4,
                "Unexpected synthetic operator matrix"
            );
            operator_matrix::validate(&bytes, cancel)?;
        } else if matches!(n, 3 | 5) {
            let side: usize = if n == 3 { 32 } else { 64 };
            ensure!(
                part.shape == [side; 3]
                    && bytes.len() == side.pow(3)
                    && matches!(part.dtype.as_str(), "torch.int32" | "torch.int64")
                    && bytes.iter().all(|&v| v <= 1),
                "Invalid caddy grid"
            );
            let count = bytes.iter().filter(|&&v| v != 0).count();
            let limit = if n == 3 { 16_000 } else { 32_768 };
            ensure!(
                (1..=limit).contains(&count),
                "Sparse grid too large or empty"
            );
            if n == 3 {
                self.coarse = count;
            } else {
                self.fine = count;
            }
        } else {
            let expected = match n {
                0 => vec![1, 1029, 1024],
                1 => vec![1, 4101, 1024],
                2 => vec![1, 32, 16, 16, 16],
                4 => vec![1, 32, self.coarse, 1],
                6 | 7 => vec![1, 32, self.fine, 1],
                _ => {
                    bail!("Unexpected caddy trace position");
                }
            };
            ensure!(
                part.shape == expected
                    && bytes.len() == 4 * expected.into_iter().product::<usize>()
                    && matches!(
                        part.dtype.as_str(),
                        "torch.float32" | "torch.float16" | "torch.bfloat16"
                    ),
                "Unexpected shape or dtype for {} ({:?}, {})",
                part.name,
                part.shape,
                part.dtype
            );
            for chunk in bytes.chunks(256 * 1024) {
                cancel.bail_if_cancelled()?;
                ensure!(
                    chunk
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|word| f32::from_le_bytes(*word).is_finite()),
                    "Nonfinite caddy prediction"
                );
            }
        }
        self.packets.push((part, bytes));
        Ok(())
    }
    pub fn complete(&self) -> bool {
        self.packets.len() == SEQUENCE.len() + usize::from(self.operators)
    }

    pub fn publish(self, root: &Path, cancel: &CancellationScope) -> Result<Vec<TracePart>> {
        ensure!(self.complete(), "Incomplete caddy trace");
        self.packets
            .into_iter()
            .map(|(part, bytes)| {
                file_io::write_new(&root.join(part.filename()), &bytes, cancel)?;
                Ok(part)
            })
            .collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    use tempfile::tempdir;

    fn packet(
        name: &str,
        shape: &[usize],
        data: &[u8],
        cancel: &CancellationScope,
    ) -> Result<TracePart> {
        Ok(TracePart {
            name: name.to_owned(),
            shape: shape.to_vec(),
            dtype: if name.starts_with("occupancy-") {
                "torch.int32"
            } else {
                "torch.float32"
            }
            .to_owned(),
            size: data.len(),
            sha256: file_io::digest(data, cancel)?,
            torch_version: "2.11.0+cu128".to_owned(),
        })
    }

    #[test]
    fn only_complete_finite_ordered_captures_can_be_published() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut capture = TraceSet::default();
            let path = tempdir()?;
            for (n, shape) in [
                vec![1, 1029, 1024],
                vec![1, 4101, 1024],
                vec![1, 32, 16, 16, 16],
                vec![32; 3],
                vec![1, 32, 3, 1],
                vec![64; 3],
                vec![1, 32, 7, 1],
                vec![1, 32, 7, 1],
            ]
            .into_iter()
            .enumerate()
            {
                assert!(!capture.complete());
                let count = shape.iter().product::<usize>();
                let mut bytes = if n == 3 || n == 5 {
                    vec![0; count]
                } else {
                    vec![0; count * 4]
                };
                if n == 3 || n == 5 {
                    let active = if n == 3 { 3 } else { 7 };
                    bytes[..active].fill(1);
                }
                let part = packet(SEQUENCE[n], &shape, &bytes, &scope)?;
                let mut wrong = part.clone();
                wrong.name = "../sample".to_owned();
                let _ = capture
                    .push(wrong, Vec::new(), &scope)
                    .expect_err("arbitrary name");
                if n == 6 {
                    let mut wrong = part.clone();
                    wrong.shape[2] = 6;
                    let _ = capture
                        .push(wrong, bytes.clone(), &scope)
                        .expect_err("wrong grid count");
                    let mut broken = bytes.clone();
                    broken[..4].copy_from_slice(&f32::NAN.to_le_bytes());
                    let _ = capture
                        .push(part.clone(), broken.clone(), &scope)
                        .expect_err("wrong hash");
                    let _ = capture
                        .push(
                            packet(SEQUENCE[n], &shape, &broken, &scope)?,
                            broken,
                            &scope,
                        )
                        .expect_err("nonfinite");
                }
                if n == 3 {
                    let mut broken = bytes.clone();
                    broken[0] = 2;
                    let _ = capture
                        .push(
                            packet(SEQUENCE[n], &shape, &broken, &scope)?,
                            broken,
                            &scope,
                        )
                        .expect_err("not a mask");
                    let mut wrong = part.clone();
                    wrong.dtype = "torch.float32".to_owned();
                    let _ = capture
                        .push(wrong, bytes.clone(), &scope)
                        .expect_err("wrong grid type");
                }
                capture.push(part.clone(), bytes, &scope)?;
                let _ = capture
                    .push(part, Vec::new(), &scope)
                    .expect_err("duplicate");
            }
            assert!(capture.complete());
            let parts = capture.publish(path.path(), &scope)?;
            assert_eq!(parts.len(), 8);
            assert_eq!(
                path.path().join("texture.f32").metadata()?.len(),
                7 * 32 * 4
            );
            assert_eq!(
                path.path().join("occupancy-32.u8").metadata()?.len(),
                32 * 32 * 32
            );
            Ok(())
        })
    }
}
