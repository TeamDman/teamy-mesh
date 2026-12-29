use super::native_job::NativeJob;
use crate::file_io;
use crate::reconstruction::AssemblyInput;
use crate::reconstruction::AssemblySession;
use crate::sdk::MaterialSampling;
use crate::sdk::Variant;
use eyre::Result;
use eyre::ensure;
use std::path::Path;
use std::path::PathBuf;
use teamy_cancellation::CancellationScope;
use tempfile::TempDir;

/// Only the most recent completed sparse pair can be rebaked. No disk cache scan or
/// persistent key is needed. Dropping the resident instance removes this directory.
pub(super) struct DecodedMesh {
    _directory: TempDir,
    image_sha256: String,
    seed: u32,
    variant: Variant,
    surface: PathBuf,
    appearance: PathBuf,
    occupancy: PathBuf,
    occupancy_sha256: String,
    receipts: [String; 2],
    pub(super) session: AssemblySession,
}
fn digest(folder: &Path, cancel: &CancellationScope) -> Result<String> {
    file_io::digest(
        &file_io::read_limited(&folder.join("decode.json"), 1024 * 1024, cancel)?,
        cancel,
    )
}

impl DecodedMesh {
    pub(super) fn record(
        job: &NativeJob<'_>,
        directory: TempDir,
        surface: PathBuf,
        appearance: PathBuf,
        mask: &Path,
    ) -> Result<Self> {
        // The job workspace is retired after delivery. Retain just the
        // 64³ root occupancy beside the two private, digest-bound decodes.
        let bytes = file_io::read_limited(mask, 64 * 64 * 64, job.cancel)?;
        ensure!(
            bytes.len() == 64 * 64 * 64 && bytes.iter().all(|&bit| bit <= 1),
            "Invalid resident material grid"
        );
        let occupancy_sha256 = file_io::digest(&bytes, job.cancel)?;
        let occupancy = file_io::write_new(
            &directory.path().join("occupancy-64.u8"),
            &bytes,
            job.cancel,
        )?;
        let receipts = [
            digest(&surface, job.cancel)?,
            digest(&appearance, job.cancel)?,
        ];
        Ok(Self {
            _directory: directory,
            image_sha256: job.input_sha256.to_owned(),
            seed: job.settings.seed,
            variant: job.settings.variant,
            surface,
            appearance,
            occupancy,
            occupancy_sha256,
            receipts,
            session: AssemblySession::default(),
        })
    }
    /// A failed export should discard an invalid pair, never the unchanged
    /// weights that produced it. A cancelled computation retires both.
    pub(super) fn recover(
        slot: &mut Option<Self>,
        cancel: &CancellationScope,
        export_only: bool,
    ) -> bool {
        let valid = slot.as_ref().is_some_and(|entry| {
            !cancel.is_cancelled()
                && entry
                    .verified(MaterialSampling::Vertex, cancel)
                    .is_ok_and(|pair| pair.still_valid(cancel))
        });
        if !valid {
            *slot = None;
        }
        !cancel.is_cancelled() && (valid || export_only)
    }
    pub(super) fn matches(&self, job: &NativeJob<'_>) -> bool {
        self.image_sha256 == job.input_sha256
            && self.seed == job.settings.seed
            && self.variant == job.settings.variant
    }
    pub(super) fn verified(
        &self,
        sampling: MaterialSampling,
        cancel: &CancellationScope,
    ) -> Result<AssemblyInput> {
        ensure!(
            self.receipts
                == [
                    digest(&self.surface, cancel)?,
                    digest(&self.appearance, cancel)?
                ],
            "Resident decoder receipts changed"
        );
        let bytes = file_io::read_limited(&self.occupancy, 64 * 64 * 64, cancel)?;
        ensure!(
            file_io::digest(&bytes, cancel)? == self.occupancy_sha256,
            "Resident material grid changed"
        );
        let surface = self.surface.clone();
        let appearance = self.appearance.clone();
        Ok(match sampling {
            MaterialSampling::Vertex => AssemblyInput::Decoded {
                surface,
                appearance,
            },
            MaterialSampling::Volume => AssemblyInput::Volume {
                surface,
                appearance,
                occupancy: self.occupancy.clone(),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::Progress;
    use crate::sdk::Settings;
    use crate::worker::Reporter;
    use std::collections::BTreeMap;
    use std::fs;
    use teamy_cancellation::CancellationToken;
    use tempfile::tempdir;

    #[test]
    fn decoded_reuse_keys_privacy_and_receipt_integrity() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let dir = tempdir()?;
            let pair = tempdir()?;
            let original = pair.path().to_owned();
            let surface = pair.path().join("surface");
            let texture = pair.path().join("texture");
            for folder in [&surface, &texture] {
                fs::create_dir(folder)?;
                fs::write(folder.join("decode.json"), b"{}")?;
            }
            let reporter = Reporter::new(Progress::default(), dir.path());
            let mut job = NativeJob {
                session: None,
                root: dir.path(),
                recovery: None,
                input_sha256: "synthetic",
                settings: Settings::default(),
                reporter: &reporter,
                cancel: &scope,
                seconds: BTreeMap::new(),
            };
            let mask = dir.path().join("mask.u8");
            let bits = vec![1; 64 * 64 * 64];
            fs::write(&mask, &bits)?;
            let cache = DecodedMesh::record(&job, pair, surface, texture.clone(), &mask)?;
            fs::write(&mask, b"source changed after delivery")?;
            job.settings.texture = 512;
            job.settings.remesh = 64;
            job.settings.triangles = 8000;
            assert!(cache.matches(&job));
            assert!(matches!(
                cache.verified(MaterialSampling::Vertex, &scope)?,
                AssemblyInput::Decoded { .. }
            ));
            job.settings.material_sampling = MaterialSampling::Volume;
            assert!(cache.matches(&job));
            let AssemblyInput::Volume { occupancy, .. } =
                cache.verified(MaterialSampling::Volume, &scope)?
            else {
                return Err(eyre::eyre!("Expected a material volume"));
            };
            assert_ne!(occupancy, mask);
            assert_eq!(fs::read(&occupancy)?, bits);
            fs::write(&occupancy, b"changed")?;
            let _ = cache
                .verified(MaterialSampling::Volume, &scope)
                .expect_err("modified occupancy");
            fs::write(&occupancy, &bits)?;
            job.settings.seed = 43;
            assert!(!cache.matches(&job));
            job.settings.seed = 42;
            job.settings.variant = Variant::Stock;
            assert!(!cache.matches(&job));
            job.settings.variant = Variant::Turbo;
            job.input_sha256 = "different";
            assert!(!cache.matches(&job));
            fs::write(texture.join("decode.json"), b"changed")?;
            let _ = cache
                .verified(MaterialSampling::Vertex, &scope)
                .expect_err("tampered receipt");
            let mut slot = Some(cache);
            assert!(DecodedMesh::recover(&mut slot, &scope, true));
            assert!(slot.is_none());
            assert!(!original.exists());
            assert!(!DecodedMesh::recover(&mut slot, &scope, false));
            Ok(())
        })
    }
}
