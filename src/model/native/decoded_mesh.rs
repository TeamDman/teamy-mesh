use super::native_job::NativeJob;
use crate::file_io;
use crate::reconstruction::AssemblyInput;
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
    receipts: [String; 2],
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
    ) -> Result<Self> {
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
            receipts,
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
                    .verified(cancel)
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
    pub(super) fn verified(&self, cancel: &CancellationScope) -> Result<AssemblyInput> {
        ensure!(
            self.receipts
                == [
                    digest(&self.surface, cancel)?,
                    digest(&self.appearance, cancel)?
                ],
            "Resident decoder receipts changed"
        );
        Ok(AssemblyInput::Decoded {
            surface: self.surface.clone(),
            appearance: self.appearance.clone(),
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
                root: dir.path(),
                recovery: None,
                input_sha256: "synthetic",
                settings: Settings::default(),
                reporter: &reporter,
                cancel: &scope,
                seconds: BTreeMap::new(),
            };
            let cache = DecodedMesh::record(&job, pair, surface, texture.clone())?;
            job.settings.texture = 512;
            job.settings.remesh = 64;
            job.settings.triangles = 8000;
            assert!(cache.matches(&job));
            let _ = cache.verified(&scope)?;
            job.settings.seed = 43;
            assert!(!cache.matches(&job));
            job.settings.seed = 42;
            job.settings.variant = Variant::Stock;
            assert!(!cache.matches(&job));
            job.settings.variant = Variant::Turbo;
            job.input_sha256 = "different";
            assert!(!cache.matches(&job));
            fs::write(texture.join("decode.json"), b"changed")?;
            let _ = cache.verified(&scope).expect_err("tampered receipt");
            let mut slot = Some(cache);
            assert!(DecodedMesh::recover(&mut slot, &scope, true));
            assert!(slot.is_none());
            assert!(!original.exists());
            assert!(!DecodedMesh::recover(&mut slot, &scope, false));
            Ok(())
        })
    }
}
