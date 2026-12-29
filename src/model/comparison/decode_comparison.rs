use super::cells::Cells;
use super::faces;
use super::latent_match::LatentMatch;
use super::packet::Packet;
use super::sample_error::SampleError;
use super::saved_pair::SavedPair;
use crate::file_io;
use crate::model::Precision;
use crate::reference::DecoderObservation;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use std::path::Path;
use teamy_cancellation::CancellationScope;

/// Diagnostic comparison of two sparse decodes sharing weights and root masks.
/// Exact ordinal connectivity and subdivision masks remain mandatory for a pass.
#[derive(Clone, Debug, Facet, PartialEq)]
pub struct DecodeComparison {
    /// Version from the isolated packet. Absent for a native peer.
    pub torch_version: Option<String>,
    /// CPU for a detail fixture, CUDA for the pre-export caddy observation.
    /// Absent for a native peer and receipts from older builds.
    #[facet(default,skip_serializing_if=Option::is_none)]
    pub reference_device: Option<String>,
    /// Evaluation precision. Both native material and surface passes must agree.
    #[facet(default)]
    pub native_precision: Precision,
    #[facet(default)]
    pub matching_latents: LatentMatch,
    /// Output-only check. A strict pass also requires identical latent inputs.
    #[facet(default)]
    pub outputs_match: bool,
    pub reference_cells: usize,
    pub native_cells: usize,
    pub shared_cells: usize,
    /// Child decisions differing at parents shared by both decoders.
    pub bit_differences: [usize; 4],
    /// Zero-based level, reference parent ordinal and child index.
    pub first_difference: Option<[u32; 3]>,
    pub reference_triangles: usize,
    pub native_triangles: usize,
    /// Identical pairs of triangles after cell mapping. Winding and diagonal matter.
    pub matching_pairs: usize,
    /// Same four cells and winding with the other diagonal. These pairs
    /// still fail the strict comparison.
    #[facet(default)]
    pub changed_diagonal_pairs: usize,
    pub identical_indices: bool,
    pub positions: SampleError,
    pub materials: SampleError,
    pub passed: bool,
}

impl DecodeComparison {
    /// Read saved native decoder receipts and an isolated reference packet.
    /// No model or device is loaded. A valid measurement may have `passed=false`.
    ///
    /// # Errors
    /// Rejects malformed packets, mismatched inputs, nonfinite values and cancellation.
    pub fn read(
        surface: &Path,
        appearance: &Path,
        reference: &Path,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let run = SavedPair::open(surface, appearance, cancel)?;
        ensure!(
            run.shape.precision == Precision::F32,
            "CPU detail packets require a float32 control"
        );
        let bytes = file_io::read_limited(reference, 256 * 1024 * 1024, cancel)?;
        let packet = Packet::read(&bytes, &run.shape, &run.paint, cancel)?;
        Self::compare(&run, packet, LatentMatch::Both, Some("cpu"), cancel)
    }

    /// Compare a saved native surface and appearance with a verified
    /// pre-export CUDA observation of the synthetic caddy.
    ///
    /// # Errors
    /// Rejects incompatible weights, masks, captures, outputs or cancellation.
    pub fn captured(
        surface: &Path,
        appearance: &Path,
        capture: &Path,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let run = SavedPair::open(surface, appearance, cancel)?;
        let recorded = DecoderObservation::read(capture, &run.shape, &run.paint, cancel)?;
        ensure!(
            run.shape.occupancy_sha256 == recorded.mask
                && run.levels[0].len() == recorded.levels[0].len(),
            "Cannot align decoded cells under different root masks"
        );
        let packet = Packet {
            version: Some(recorded.torch_version),
            positions: &recorded.positions,
            faces: &recorded.faces,
            levels: recorded.levels.each_ref().map(Vec::as_slice),
            materials: &recorded.materials,
        };
        Self::compare(
            &run,
            packet,
            Self::matching_inputs(&run, &recorded.shape, &recorded.texture),
            Some("cuda"),
            cancel,
        )
    }

    fn matching_inputs(run: &SavedPair<'_>, shape: &str, texture: &str) -> LatentMatch {
        match (
            run.shape.latent_sha256 == shape,
            run.paint.latent_sha256 == texture,
        ) {
            (true, true) => LatentMatch::Both,
            (true, false) => LatentMatch::ShapeOnly,
            (false, true) => LatentMatch::TextureOnly,
            (false, false) => LatentMatch::Neither,
        }
    }

    /// Compare two native decoder outputs by their common root cell and
    /// successive child indices. Changed input latents always fail strict
    /// comparison, even if the measured outputs happen to agree.
    ///
    /// # Errors
    /// Rejects incompatible weights, grids, receipts, payloads and cancellation.
    pub fn peers(
        surface: &Path,
        appearance: &Path,
        peer_surface: &Path,
        peer_appearance: &Path,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let run = SavedPair::open(surface, appearance, cancel)?;
        let peer = SavedPair::open(peer_surface, peer_appearance, cancel)?;
        ensure!(
            run.shape.weights.expected_sha256 == peer.shape.weights.expected_sha256
                && run.paint.weights.expected_sha256 == peer.paint.weights.expected_sha256
                && run.shape.occupancy_sha256 == peer.shape.occupancy_sha256
                && run.levels[0].len() == peer.levels[0].len(),
            "Cannot align decodes with different weights or occupancy"
        );
        let packet = Packet {
            version: None,
            levels: peer.levels.each_ref().map(Vec::as_slice),
            positions: &peer.positions(cancel)?,
            materials: &peer.materials(cancel)?,
            faces: &peer.indices(cancel)?,
        };
        Self::compare(
            &run,
            packet,
            Self::matching_inputs(&run, &peer.shape.latent_sha256, &peer.paint.latent_sha256),
            None,
            cancel,
        )
    }

    fn compare(
        run: &SavedPair<'_>,
        packet: Packet<'_>,
        matching_latents: LatentMatch,
        reference_device: Option<&str>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let cells = Cells::read(packet.levels, &run.levels, cancel)?;
        let native_cells = run.shape.output_cells;
        let reference_cells = cells.reference.len();
        ensure!(
            cells.native.len() == native_cells,
            "Inconsistent final cell count"
        );
        let native_triangles = run.triangles;
        let positions = SampleError::compare::<3>(
            &cells,
            packet.positions,
            &run.positions(cancel)?,
            0.00002,
            cancel,
        )?;
        let materials = SampleError::compare::<6>(
            &cells,
            packet.materials,
            &run.materials(cancel)?,
            0.003,
            cancel,
        )?;
        let indices = run.indices(cancel)?;
        let reference_triangles = packet.faces.len() / 12;
        let (matching_pairs, changed_diagonal_pairs) =
            faces::matching(&cells, packet.faces, &indices, cancel)?;
        let identical_indices = packet.faces == indices;
        let outputs_match = cells.first.is_none()
            && identical_indices
            && positions.above_limit == 0
            && materials.above_limit == 0;
        Ok(Self {
            torch_version: packet.version,
            native_precision: run.shape.precision,
            reference_device: reference_device.map(str::to_owned),
            matching_latents,
            outputs_match,
            reference_cells,
            native_cells,
            shared_cells: cells.shared,
            bit_differences: cells.differences,
            first_difference: cells.first,
            reference_triangles,
            native_triangles,
            matching_pairs,
            changed_diagonal_pairs,
            identical_indices,
            positions,
            materials,
            passed: outputs_match && matching_latents == LatentMatch::Both,
        })
    }
}
