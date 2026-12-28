use super::comparison::values;
use crate::file_io;
use crate::model::Precision;
use crate::model::Stage;
use crate::sdk::Variant;
use eyre::Result;
use eyre::WrapErr;
use eyre::ensure;
use facet::Facet;
use sha2::Digest;
use sha2::Sha256;
use std::path::Path;
use std::path::PathBuf;
use teamy_cancellation::CancellationScope;
use teamy_cancellation::CancellationToken;

/// The metadata is written last. An interrupted tensor transfer is never a checkpoint.
/// Each descriptor refers only to the adjacent .f32 file with the same stem.
#[derive(Debug, Clone, PartialEq, Eq, Facet)]
pub struct SampleCheckpoint {
    pub format: u32,
    pub stage: Stage,
    pub variant: Variant,
    pub seed: u32,
    pub precision: Precision,
    /// A CUDA checkpoint must never be resumed on the CPU, or vice versa.
    #[facet(default)]
    pub cuda: bool,
    pub conditioning_sha256: String,
    pub occupancy_sha256: Option<String>,
    pub shape_sha256: Option<String>,
    pub weights_sha256: String,
    pub tokens: usize,
    pub completed: usize,
    pub latent_sha256: String,
}
impl SampleCheckpoint {
    pub(super) fn read(&self, path: &Path, cancel: &CancellationScope) -> Result<(usize, Vec<u8>)> {
        ensure!(
            path.extension().is_some_and(|s| s == "json"),
            "Expected a step JSON descriptor"
        );
        let payload = file_io::read_limited(path, 8192, cancel)?;
        let check: Self = facet_json::from_slice(&payload)?;
        let count = self.tokens * 32 * 4;
        let bytes = file_io::read_limited(&path.with_extension("f32"), count, cancel)?;
        self.verify(&check, &bytes)?;
        Ok((check.completed, bytes))
    }

    pub(super) fn verify(&self, check: &Self, bytes: &[u8]) -> Result<()> {
        let mut expected = self.clone();
        expected.completed = check.completed;
        expected.latent_sha256.clone_from(&check.latent_sha256);
        ensure!(
            *check == expected,
            "Checkpoint mismatch. Recheck stage, variant, seed, precision, weights and all inputs"
        );
        ensure!(
            bytes.len() == self.tokens * 32 * 4
                && values(bytes).all(f64::is_finite)
                && format!("{:x}", Sha256::digest(bytes)) == check.latent_sha256,
            "Damaged checkpoint tensor"
        );
        Ok(())
    }
    pub(super) fn destination(folder: &Path, step: usize) -> PathBuf {
        folder.join(format!("step-{step:02}.json"))
    }

    pub(super) fn preflight(folder: &Path, first: usize, last: usize) -> Result<()> {
        ensure!(
            !folder.try_exists()? || folder.is_dir(),
            "Output must be a directory"
        );
        for n in first..=last {
            let path = Self::destination(folder, n);
            ensure!(
                !path.try_exists()? && !path.with_extension("f32").try_exists()?,
                "Step {n} already exists. Choose an unused output directory or explicitly resume"
            );
        }
        Ok(())
    }

    pub(super) fn write(
        &mut self,
        folder: &Path,
        n: usize,
        bytes: &[u8],
        cancel: &CancellationScope,
    ) -> Result<PathBuf> {
        ensure!(
            bytes.len() == self.tokens * 32 * 4 && values(bytes).all(f64::is_finite),
            "Invalid sampler output at step {n}"
        );
        let mut next = self.clone();
        next.completed = n;
        next.latent_sha256 = format!("{:x}", Sha256::digest(bytes));
        let descriptor = Self::destination(folder, n);
        ensure!(
            !descriptor.try_exists()?,
            "Step {n} descriptor already exists"
        );
        let metadata = facet_json::to_string(&next)?;
        file_io::write_new(&descriptor.with_extension("f32"), bytes, cancel)?;
        // Finish the tiny commit record after a successful payload publish, even if
        // cancellation arrives in between. Never delete or replace anyone else's file.
        let path=CancellationToken::new().with_scope(|commit|file_io::write_new(&descriptor,metadata.as_bytes(),&commit))
            .wrap_err_with(||format!("Step {n} tensor retained without a commit record. Resume the previous step into a new directory"))?;
        *self = next;
        Ok(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn resume_requires_every_field_and_adjacent_intact_data() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let tmp = tempfile::tempdir()?;
            let folder = tmp.path();
            let original = SampleCheckpoint {
                format: 1,
                cuda: false,
                stage: Stage::Shape512,
                variant: Variant::Turbo,
                seed: 42,
                precision: Precision::F32,
                conditioning_sha256: "test".into(),
                occupancy_sha256: Some("xyz".into()),
                shape_sha256: None,
                weights_sha256: "params".into(),
                tokens: 2,
                completed: 0,
                latent_sha256: String::new(),
            };
            let mut checkpoint = original.clone();
            let input = vec![0; 256];
            SampleCheckpoint::preflight(folder, 1, 4)?;
            let metadata = checkpoint.write(folder, 1, &input, &scope)?;
            assert_eq!(original.read(&metadata, &scope)?, (1, input.clone()));
            let _ = SampleCheckpoint::preflight(folder, 1, 2).expect_err("existing step");
            SampleCheckpoint::preflight(folder, 2, 4)?;
            let _ = checkpoint
                .write(folder, 1, &input, &scope)
                .expect_err("no overwrite");
            let mut changed = original.clone();
            changed.seed += 1;
            let _ = changed.read(&metadata, &scope).expect_err("seed mismatch");
            changed = original.clone();
            changed.cuda = true;
            let _ = changed
                .read(&metadata, &scope)
                .expect_err("device mismatch");
            changed = original.clone();
            changed.precision = Precision::Bf16;
            let _ = changed
                .read(&metadata, &scope)
                .expect_err("precision mismatch");
            changed = original.clone();
            changed.conditioning_sha256.push('x');
            let _ = changed
                .read(&metadata, &scope)
                .expect_err("conditioning mismatch");
            fs::write(metadata.with_extension("f32"), vec![1; 256])?;
            let _ = original
                .read(&metadata, &scope)
                .expect_err("modified latent");
            let _ = checkpoint
                .write(folder, 2, &[255; 256], &scope)
                .expect_err("NaN");
            assert!(!SampleCheckpoint::destination(folder, 2).try_exists()?);
            Ok(())
        })
    }
}
