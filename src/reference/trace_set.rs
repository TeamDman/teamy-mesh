use super::contour_observation;
use super::decoder_layers;
use super::decoder_observation;
use super::operator_matrix;
use super::request::CaptureMode;
use super::solid_observation;
use super::trace_part::TracePart;
use crate::file_io;
use crate::model::Stage;
use eyre::Result;
use eyre::bail;
use eyre::ensure;
use eyre::eyre;
use sha2::Digest;
use sha2::Sha256;
use std::path::Path;
use teamy_cancellation::CancellationScope;

pub(super) const ARCHIVE: &str = "3f755f4904eea426fe0b4f9b946664213d7ea4ea8f858704ea3e2d74beff9514";
pub(super) const PAYLOAD: &str = "33afe78d8d28da2fd0e1fd65e619c689551e3c99d764d3b89149728df13a383c";
const PAYLOAD_BYTES: usize = 222_953_088;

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

const UPDATES: [&str; 8] = [
    "shape1024-state-01",
    "shape1024-euler-01",
    "texture-state-01",
    "texture-euler-01",
    "texture-state-05",
    "texture-euler-05",
    "texture-state-09",
    "texture-euler-09",
];

#[derive(Default)]
pub(super) struct TraceSet {
    packets: Vec<(TracePart, Vec<u8>)>,
    coarse: usize,
    fine: usize,
    pub(super) mode: CaptureMode,
    pub(super) partition: bool,
}

impl TraceSet {
    pub(super) fn with_mode(mode: CaptureMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }
    pub(super) fn with_partition() -> Self {
        Self {
            mode: CaptureMode::Contour,
            partition: true,
            ..Self::default()
        }
    }
    pub(super) fn part(&self, index: usize) -> &TracePart {
        &self.packets[index].0
    }
    pub(super) fn new(operators: bool) -> Self {
        Self {
            mode: if operators {
                CaptureMode::Structure
            } else {
                CaptureMode::Terminal
            },
            ..Self::default()
        }
    }
    pub(super) fn sparse() -> Self {
        Self {
            mode: CaptureMode::Sparse,
            ..Self::default()
        }
    }
    pub(super) fn with_steps() -> Self {
        Self {
            mode: CaptureMode::Steps,
            ..Self::default()
        }
    }
    pub(super) fn is_sparse(&self) -> bool {
        matches!(self.mode, CaptureMode::Sparse | CaptureMode::Steps)
    }
    fn expected(&self, n: usize) -> Result<&'static str> {
        if self.partition && n >= 20 {
            return solid_observation::NAMES
                .get(n - 20)
                .copied()
                .ok_or_else(|| eyre!("Unexpected partition recording"));
        }
        if self.mode == CaptureMode::Contour && n >= 8 {
            return contour_observation::NAMES
                .get(n - 8)
                .copied()
                .ok_or_else(|| eyre!("Unexpected contour recording"));
        }
        if self.mode == CaptureMode::DecoderLayers && n >= 8 {
            return decoder_layers::NAMES
                .get(n - 8)
                .copied()
                .ok_or_else(|| eyre!("Unexpected decoder layer digest"));
        }
        if self.mode == CaptureMode::Decoders && n >= 8 {
            return decoder_observation::NAMES
                .get(n - 8)
                .copied()
                .ok_or_else(|| eyre!("Unexpected decoder observation"));
        }
        if self.mode == CaptureMode::Steps && n >= 10 {
            return UPDATES
                .get(n - 10)
                .copied()
                .ok_or_else(|| eyre!("Unexpected sparse update"));
        }
        if self.is_sparse() && n >= SEQUENCE.len() {
            return match n {
                8 => Ok("shape1024-operators"),
                9 => Ok("texture-operators"),
                _ => Err(eyre!("Unexpected sparse diagnostic frame")),
            };
        }
        if n == SEQUENCE.len() && self.mode == CaptureMode::Structure {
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
        let mut result = match parts.len() {
            8 => Self::default(),
            9 => Self::new(true),
            10 if parts[8].name == decoder_layers::NAMES[0] => {
                Self::with_mode(CaptureMode::DecoderLayers)
            }
            10 => Self::sparse(),
            18 => Self::with_steps(),
            20 => Self::with_mode(CaptureMode::Contour),
            30 => Self::with_partition(),
            33 => Self::with_mode(CaptureMode::Decoders),
            _ => {
                bail!("Incomplete capture");
            }
        };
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
    /// Move the eight original inference records into a new contour trace.
    /// The container receives only packed XYZ cells, points, triangles and
    /// material channels. Pin both sides of the transfer independently.
    pub(super) fn into_export(
        mut self,
        partition: bool,
        cancel: &CancellationScope,
    ) -> Result<(Self, Vec<u8>)> {
        ensure!(
            self.complete() && self.mode == CaptureMode::Decoders,
            "Supply a complete --capture decoders recording"
        );
        let mut data = Vec::new();
        data.try_reserve_exact(PAYLOAD_BYTES)?;
        let mut archive = Sha256::new();
        for (i, (meta, bytes)) in self.packets.iter().enumerate() {
            ensure!(
                i < 25 || meta.dtype == "torch.bfloat16",
                "Expected original BF16 materials"
            );
            for chunk in bytes.chunks(256 * 1024) {
                cancel.bail_if_cancelled()?;
                archive.update(chunk);
                if i >= 12 {
                    ensure!(
                        chunk.len() <= PAYLOAD_BYTES - data.len(),
                        "Synthetic export exceeds its byte bound"
                    );
                    data.extend_from_slice(chunk);
                }
            }
        }
        ensure!(
            data.len() == PAYLOAD_BYTES
                && file_io::digest(&data, cancel)? == PAYLOAD
                && format!("{:x}", archive.finalize()) == ARCHIVE,
            "Use the qualified synthetic decoder capture"
        );
        self.packets.truncate(SEQUENCE.len());
        self.mode = CaptureMode::Contour;
        self.partition = partition;
        Ok((self, data))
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
        self.validate(n, &part, &bytes, cancel)?;
        self.packets.push((part, bytes));
        if self.complete() {
            let validated = match self.mode {
                CaptureMode::Contour => contour_observation::check_layout(self, cancel),
                CaptureMode::Decoders => decoder_observation::check_layout(self, cancel),
                _ => Ok(()),
            };
            if let Err(reason) = validated {
                let _ = self.packets.pop();
                return Err(reason);
            }
        }
        Ok(())
    }

    fn validate(
        &mut self,
        n: usize,
        part: &TracePart,
        bytes: &[u8],
        cancel: &CancellationScope,
    ) -> Result<()> {
        if self.partition && n >= 20 {
            solid_observation::check(self, part, bytes, n - 20, cancel)?;
        } else if n >= 8 && self.mode == CaptureMode::Contour {
            ensure!(self.fine == 13_469, "Unexpected contour input extent");
            contour_observation::check(self, part, bytes, n - 8, cancel)?;
        } else if n >= 8 && self.mode == CaptureMode::DecoderLayers {
            ensure!(self.fine == 13_469, "Unexpected layer probe extent");
            let _ = decoder_layers::decode(part, bytes, n == 9, cancel)?;
        } else if n >= 8 && self.mode == CaptureMode::Decoders {
            ensure!(self.fine == 13_469, "Unexpected decoder input extent");
            decoder_observation::check_page(part, bytes, n - 8, cancel)?;
        } else if n >= 10 && self.mode == CaptureMode::Steps {
            ensure!(
                self.fine == 13_469
                    && part.dtype == "torch.float32"
                    && part.shape == [4, 2, 32, self.fine]
                    && part.size == 4 * 2 * 32 * self.fine * 4,
                "Unexpected sparse update dimensions"
            );
            finite(bytes, cancel)?;
        } else if n >= 8 && self.is_sparse() {
            let stage = if n == 8 {
                Stage::Shape1024
            } else {
                Stage::Texture
            };
            let count = operator_matrix::rows(stage);
            ensure!(
                self.fine == 13_469
                    && part.dtype == "torch.float32"
                    && part.shape == [count, operator_matrix::EXTENDED]
                    && part.size == count * operator_matrix::EXTENDED * 4,
                "Unexpected sparse operator matrix"
            );
            operator_matrix::validate_stage(bytes, stage, cancel)?;
        } else if n == 8 {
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
            operator_matrix::validate(bytes, cancel)?;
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
            finite(bytes, cancel)?;
        }
        Ok(())
    }
    pub fn complete(&self) -> bool {
        self.packets.len()
            == SEQUENCE.len()
                + usize::from(self.mode == CaptureMode::Structure)
                + 2 * usize::from(self.is_sparse())
                + UPDATES.len() * usize::from(self.mode == CaptureMode::Steps)
                + decoder_layers::NAMES.len() * usize::from(self.mode == CaptureMode::DecoderLayers)
                + solid_observation::NAMES.len() * usize::from(self.partition)
                + contour_observation::NAMES.len() * usize::from(self.mode == CaptureMode::Contour)
                + decoder_observation::NAMES.len() * usize::from(self.mode == CaptureMode::Decoders)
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
pub(super) fn finite(bytes: &[u8], cancel: &CancellationScope) -> Result<()> {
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
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn export_replay_requires_the_fixed_decoder_capture() -> Result<()> {
        let empty = TraceSet::with_mode(CaptureMode::Decoders);
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let Err(error) = empty.into_export(false, &cancel) else {
                return Err(eyre!("Incomplete decoder capture accepted"));
            };
            assert!(error.to_string().contains("complete"));
            Ok(())
        })
    }
    #[test]
    fn update_observations_are_opt_in_and_fixed_in_order() -> Result<()> {
        let observation = TraceSet::with_steps();
        assert_eq!(observation.expected(9)?, "texture-operators");
        for (at, &label) in UPDATES.iter().enumerate() {
            assert_eq!(observation.expected(at + 10)?, label);
            let _ = TraceSet::sparse()
                .expected(at + 10)
                .expect_err("updates not requested");
        }
        let _ = observation.expected(18).expect_err("too many packets");
        Ok(())
    }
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

    fn contour_sample(index: usize, missing: bool) -> (Vec<usize>, Vec<u8>, &'static str) {
        let integer = "torch.int32";
        let float = "torch.float32";
        let words = |items: &[u32]| {
            items
                .iter()
                .copied()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        match index {
            0 => (
                vec![4],
                words(&[contour_observation::SCALE.to_bits(), 0, 0, 0]),
                float,
            ),
            1 => (vec![1], words(&[0]), integer),
            2 => {
                let last = if missing { 16_772 } else { 16_771 };
                (
                    vec![8],
                    words(&[0, 1, 129, 130, 16_641, 16_642, 16_770, last]),
                    integer,
                )
            }
            3 => (vec![8], words(&[1_f32.to_bits(); 8]), float),
            4 | 6 | 8 | 10 => (vec![3, 3], vec![0; 36], float),
            _ => (vec![20_000, 3], words(&[0, 1, 2]).repeat(20_000), integer),
        }
    }

    #[test]
    fn contour_capture_needs_all_eight_corners_and_bounded_indices() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            for missing in [false, true] {
                let mut set = TraceSet::with_mode(CaptureMode::Contour);
                set.fine = 13_469;
                for name in SEQUENCE {
                    set.packets
                        .push((packet(name, &[1], &[0], &scope)?, vec![0]));
                }
                for (i, &name) in contour_observation::NAMES.iter().enumerate() {
                    let (shape, bytes, dtype) = contour_sample(i, missing);
                    let mut part = packet(name, &shape, &bytes, &scope)?;
                    part.dtype = dtype.to_owned();
                    if i == 5 {
                        let mut bad = bytes.clone();
                        bad[8] = 3;
                        let mut invalid = packet(name, &shape, &bad, &scope)?;
                        invalid.dtype = dtype.to_owned();
                        let error = set
                            .push(invalid, bad, &scope)
                            .expect_err("past the last vertex");
                        assert!(error.to_string().contains("triangle"));
                        assert_eq!(set.expected(8 + i)?, name);
                    }
                    let pushed = set.push(part, bytes, &scope);
                    if i == 11 && missing {
                        let error = pushed.expect_err("missing corner");
                        assert!(error.to_string().contains("lacks a corner"));
                    } else {
                        pushed?;
                    }
                }
                assert_eq!(set.complete(), !missing);
            }
            Ok(())
        })
    }

    fn decoder_sample(i: usize) -> (Vec<usize>, Vec<u8>, &'static str) {
        match i {
            0 => {
                let mut masks = vec![0; 13_469];
                masks[0] = 1;
                (vec![13_469], masks, "torch.uint8")
            }
            1..=2 => (vec![1], vec![1], "torch.uint8"),
            3 => (vec![1], vec![255], "torch.uint8"),
            4 => {
                let cells = [
                    0_u32, 1_048_576, 1024, 1_049_600, 1, 1_048_577, 1025, 1_049_601,
                ];
                (
                    vec![8],
                    cells.into_iter().flat_map(u32::to_le_bytes).collect(),
                    "torch.int32",
                )
            }
            5..=8 => (vec![2, 3], vec![0; 24], "torch.float32"),
            9..=16 => (vec![1, 3], vec![0; 12], "torch.int32"),
            _ => (vec![1, 6], vec![0; 24], "torch.bfloat16"),
        }
    }

    #[test]
    fn invalid_indices_cannot_complete_a_decoder_capture() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            for invalid in [false, true] {
                let mut set = TraceSet::with_mode(CaptureMode::Decoders);
                set.fine = 13_469;
                for (i, &name) in SEQUENCE.iter().enumerate() {
                    // Focus on the new pages. The standard packets have their own test below.
                    let mut bytes = vec![0; if i == 5 { 64 * 64 * 64 } else { 1 }];
                    if i == 5 {
                        bytes[..set.fine].fill(1);
                    }
                    set.packets
                        .push((packet(name, &[bytes.len()], &bytes, &scope)?, bytes));
                }
                for (i, &name) in decoder_observation::NAMES.iter().enumerate() {
                    let (shape, mut bytes, kind) = decoder_sample(i);
                    if invalid && i == 16 {
                        bytes[8] = 8;
                    }
                    let mut part = packet(name, &shape, &bytes, &scope)?;
                    part.dtype = kind.to_owned();
                    let pushed = set.push(part, bytes, &scope);
                    if invalid && i + 1 == decoder_observation::NAMES.len() {
                        let error = pushed.expect_err("out of bounds");
                        assert!(error.to_string().contains("vertex index"));
                    } else {
                        pushed?;
                    }
                }
                assert_eq!(set.complete(), !invalid);
                if invalid {
                    assert_eq!(set.expected(set.packets.len())?, "material-7");
                } else {
                    let _ = set.expected(set.packets.len()).expect_err("too many pages");
                }
            }
            Ok(())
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
