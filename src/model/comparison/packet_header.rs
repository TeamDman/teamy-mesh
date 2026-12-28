use super::packet_entry::PacketEntry;
use crate::file_io;
use crate::model::DecodeReport;
use crate::model::Precision;
use crate::model::Role;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use std::collections::BTreeMap;
use teamy_cancellation::CancellationScope;

#[derive(Facet)]
pub(super) struct PacketHeader {
    pub(super) version: String,
    pub(super) device: String,
    // The original small fixture predated the group field.
    #[facet(default)]
    pub(super) group: String,
    pub(super) files: BTreeMap<String, PacketEntry>,
    inputs: BTreeMap<String, PacketEntry>,
    weights: BTreeMap<String, String>,
}

impl PacketHeader {
    pub(super) fn load<'a>(
        &self,
        rest: &mut &'a [u8],
        name: &str,
        columns: usize,
        limit: usize,
        cancel: &CancellationScope,
    ) -> Result<&'a [u8]> {
        let entry = self
            .files
            .get(name)
            .ok_or_else(|| eyre!("Missing {name}"))?;
        let rows = entry.shape.first().copied().unwrap_or_default();
        ensure!((1..=limit).contains(&rows), "Invalid row count for {name}");
        let valid = if columns == 1 {
            entry.shape == [rows] && entry.size == rows
        } else {
            entry.shape == [rows, columns] && entry.size == rows * columns * 4
        };
        ensure!(
            valid && entry.size <= rest.len(),
            "Incorrect packet shape for {name}"
        );
        let (bytes, next) = rest.split_at(entry.size);
        ensure!(
            file_io::digest(bytes, cancel)? == entry.sha256,
            "Packet checksum failed for {name}"
        );
        *rest = next;
        Ok(bytes)
    }

    pub(super) fn check(
        &self,
        shape: &DecodeReport,
        paint: &DecodeReport,
        rows: usize,
    ) -> Result<()> {
        let mask = self
            .inputs
            .get("mask-64.u8")
            .ok_or_else(|| eyre!("Missing mask"))?;
        ensure!(
            mask.sha256 == shape.occupancy_sha256
                && mask.shape == [64, 64, 64]
                && mask.size == 262_144,
            "Different occupancy masks"
        );
        for (role, kind, report) in [
            ("shape", Role::Shape, shape),
            ("texture", Role::Texture, paint),
        ] {
            let weight = self
                .weights
                .get(role)
                .ok_or_else(|| eyre!("Missing weight digest"))?;
            let input = self
                .inputs
                .get(&format!("{role}.f32"))
                .ok_or_else(|| eyre!("Missing input"))?;
            ensure!(
                report.precision == Precision::F32
                    && report.weights.role == kind
                    && report.weights.verified_sha256.as_ref() == Some(weight)
                    && report.weights.expected_sha256 == *weight
                    && [weight, &input.sha256]
                        .into_iter()
                        .all(|v| v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()))
                    && input.sha256 == report.latent_sha256
                    && input.shape == [32, rows]
                    && input.size == 128 * rows,
                "Mismatched {role} precision, weights or input"
            );
        }
        Ok(())
    }
}
