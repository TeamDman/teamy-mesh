//! One private, atomic packet per native flow in an explicit retry chain.
//! The ordinary standalone JSON/F32 format and no-overwrite rules are unchanged.
use super::SampleCheckpoint;
use super::Sampling;
use crate::file_io;
use crate::model::Stage;
use crate::sdk::retry_sharing;
use eyre::Result;
use eyre::WrapErr;
use eyre::ensure;
use eyre::eyre;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;
use tempfile::NamedTempFile;

const HEADER_LIMIT: usize = 8192;

pub(super) fn commit(
    path: &Path,
    check: &SampleCheckpoint,
    bytes: &[u8],
    cancel: &CancellationScope,
) -> Result<()> {
    cancel.bail_if_cancelled()?;
    let folder = path
        .parent()
        .ok_or_else(|| eyre!("Missing recovery folder"))?;
    let header = facet_json::to_string(check)?;
    ensure!(
        header.len() <= HEADER_LIMIT && !header.contains('\n'),
        "Invalid recovery metadata"
    );
    let mut next = NamedTempFile::new_in(folder)?;
    next.write_all(header.as_bytes())?;
    next.write_all(b"\n")?;
    for part in bytes.chunks(256 * 1024) {
        cancel.bail_if_cancelled()?;
        next.write_all(part)?;
    }
    next.as_file().sync_all()?;
    cancel.bail_if_cancelled()?;
    // Close the staging handle before replacement. Windows indexers can
    // temporarily deny replace access to either side of the rename.
    let temporary = next.into_temp_path();
    retry_sharing(|| fs::rename(&temporary, path)).wrap_err("Saving the latest native step")?;
    Ok(())
}

fn validated(
    path: &Path,
    expected: &SampleCheckpoint,
    last: usize,
    cancel: &CancellationScope,
) -> Result<(usize, Vec<u8>)> {
    ensure!(
        path.symlink_metadata()?.is_file(),
        "Invalid recovery record"
    );
    let mut packet =
        file_io::read_limited(path, HEADER_LIMIT + 1 + expected.tokens * 32 * 4, cancel)?;
    let split = packet
        .iter()
        .take(HEADER_LIMIT + 1)
        .position(|x| *x == b'\n')
        .ok_or_else(|| eyre!("Missing recovery header"))?;
    let check: SampleCheckpoint = facet_json::from_slice(&packet[..split])?;
    ensure!(
        check.completed > 0 && check.completed <= last,
        "Invalid recovery step"
    );
    let bytes = packet.split_off(split + 1);
    expected.verify(&check, &bytes)?;
    cancel.bail_if_cancelled()?;
    Ok((check.completed, bytes))
}

pub(super) fn path_for(folder: &Path, stage: Stage) -> PathBuf {
    folder.join(format!("flow-{stage:?}.resume"))
}

impl Sampling {
    /// The caller has independently regenerated the conditioning and any
    /// occupancy/shape dependencies. Only a digest-compatible, finite tensor
    /// can authorize skipping a network evaluation.
    pub(super) fn recover(
        &mut self,
        folder: &Path,
        cancel: &CancellationScope,
    ) -> Result<Option<PathBuf>> {
        cancel.bail_if_cancelled()?;
        let path = path_for(folder, self.plan.stage);
        self.recovery = Some(path.clone());
        if !path.try_exists()? {
            return Ok(None);
        }
        let (completed,bytes)=validated(&path,&self.checkpoint,self.last,cancel)
            .wrap_err("Cannot reuse a damaged or incompatible native checkpoint. Submit a fresh job to start over")?;
        if completed == self.last {
            let descriptor = self
                .checkpoint
                .write(&self.output, completed, &bytes, cancel)?;
            return Ok(Some(descriptor.with_extension("f32")));
        }
        self.state = Tensor::f_from_data_size(
            &bytes,
            &[1, 32, i64::try_from(self.checkpoint.tokens)?],
            Kind::Float,
        )?;
        self.checkpoint.completed = completed;
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Precision;
    use crate::model::native::SampleRequest;
    use crate::sdk::Variant;
    use teamy_cancellation::CancellationToken;
    use tempfile::tempdir;

    #[test]
    fn retry_restores_partial_state_and_a_completed_flow_without_a_network() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let dir = tempdir()?;
            let root = dir.path();
            let conditioning = root.join("condition.f32");
            let occupancy = root.join("mask.u8");
            fs::write(&conditioning, vec![0; 1029 * 1024 * 4])?;
            let mut cells = vec![0; 32 * 32 * 32];
            cells[8] = 1;
            cells[144] = 1;
            fs::write(&occupancy, cells)?;
            let request = SampleRequest {
                stage: Stage::Shape512,
                variant: Variant::Turbo,
                seed: 42,
                precision: Precision::F32,
                conditioning,
                occupancy: Some(occupancy),
                shape: None,
                output: root.join("scratch"),
                until: None,
                resume: None,
            };
            let mut cold = Sampling::prepare(&request, &scope)?;
            assert!(cold.recover(root, &scope)?.is_none());
            assert_eq!(cold.checkpoint.completed, 0);
            let path = cold.recovery.as_ref().unwrap();
            let bytes = 0..64_u16;
            let bytes = bytes
                .flat_map(|i| f32::from(i).to_le_bytes())
                .collect::<Vec<_>>();
            let mut saved = cold.checkpoint.clone();
            saved.completed = 2;
            saved.latent_sha256 = file_io::digest(&bytes, &scope)?;
            commit(path, &saved, &bytes, &scope)?;
            let mut partial = Sampling::prepare(&request, &scope)?;
            assert!(partial.recover(root, &scope)?.is_none());
            assert_eq!(partial.checkpoint.completed, 2);
            let mut restored = vec![0; 256];
            partial.state.f_copy_data_u8(&mut restored, 64)?;
            assert_eq!(restored, bytes);
            saved.completed = cold.last;
            commit(path, &saved, &bytes, &scope)?;
            let mut done = Sampling::prepare(&request, &scope)?;
            let latent = done.recover(root, &scope)?.unwrap();
            assert_eq!(done.checkpoint, saved);
            assert_eq!(fs::read(latent)?, bytes);
            let unrelated = tempdir()?;
            let mut fresh = Sampling::prepare(
                &SampleRequest {
                    output: unrelated.path().join("fresh"),
                    ..request
                },
                &scope,
            )?;
            assert!(fresh.recover(unrelated.path(), &scope)?.is_none());
            assert_eq!(fresh.checkpoint.completed, 0);
            Ok(())
        })
    }

    #[cfg(windows)]
    #[test]
    fn retries_a_temporary_windows_sharing_violation() -> Result<()> {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;
        use std::thread;
        use std::time::Duration;
        let directory = tempdir()?;
        let path = directory.path().join("test.resume");
        fs::write(&path, b"old record")?;
        let file = OpenOptions::new().read(true).share_mode(1).open(&path)?;
        let reader = thread::spawn(move || {
            thread::sleep(Duration::from_millis(85));
            drop(file);
        });
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut check = expected_step();
            let bytes = vec![0; 256];
            check.completed = 1;
            check.latent_sha256 = file_io::digest(&bytes, &scope)?;
            commit(&path, &check, &bytes, &scope)?;
            assert_eq!(validated(&path, &expected_step(), 4, &scope)?, (1, bytes));
            Ok(())
        })?;
        reader.join().unwrap();
        Ok(())
    }

    fn expected_step() -> SampleCheckpoint {
        SampleCheckpoint {
            format: 1,
            cuda: false,
            evaluation: None,
            stage: Stage::Shape512,
            variant: Variant::Turbo,
            seed: 42,
            precision: Precision::F32,
            conditioning_sha256: "test".into(),
            occupancy_sha256: Some("mask".into()),
            shape_sha256: None,
            weights_sha256: "pinned".into(),
            tokens: 2,
            completed: 0,
            latent_sha256: String::new(),
        }
    }

    #[test]
    fn atomic_retry_preserves_last_validated_step_on_cancellation() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let directory = tempdir()?;
            let path = directory.path().join("flow-Shape512.resume");
            let expected = expected_step();
            let mut check = expected.clone();
            for completed in 1..=2_u8 {
                let bytes = vec![completed; 256];
                check.completed = usize::from(completed);
                check.latent_sha256 = file_io::digest(&bytes, &scope)?;
                commit(&path, &check, &bytes, &scope)?;
                assert_eq!(
                    validated(&path, &expected, 4, &scope)?,
                    (check.completed, bytes)
                );
            }
            CancellationToken::new().with_scope(|cancelled| -> Result<()> {
                cancelled.request_cancel("Synthetic interruption");
                assert!(commit(&path, &check, &[0; 256], &cancelled).is_err());
                Ok(())
            })?;
            assert_eq!(validated(&path, &expected, 4, &scope)?.0, 2);
            let _ = validated(&path, &expected, 1, &scope).unwrap_err();
            let mut wrong = expected.clone();
            wrong.seed += 1;
            let _ = validated(&path, &wrong, 4, &scope).unwrap_err();
            let mut data = fs::read(&path)?;
            *data.last_mut().unwrap() ^= 1;
            fs::write(&path, data)?;
            let _ = validated(&path, &expected, 4, &scope).unwrap_err();
            fs::write(&path, b"interrupted")?;
            let _ = validated(&path, &expected, 4, &scope).unwrap_err();
            Ok(())
        })
    }
}
