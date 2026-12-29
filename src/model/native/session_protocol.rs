//! Bound one private device process to a single supervised generation.
//! Only the four known stage request types can cross this channel.
use super::DecodeRequest;
use super::SampleRequest;
use super::cuda_dense::Request;
use super::cuda_mailbox::endpoint;
use super::cuda_stage::CudaStage;
use crate::file_io;
use crate::model::DecodeTarget;
use crate::model::Stage;
use crate::sdk::Client;
use crate::sdk::JobId;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet::Facet;
use std::path::Path;
use std::path::PathBuf;
use teamy_cancellation::CancellationScope;

pub(super) const ORDER: [CudaStage; 9] = [
    CudaStage::Dino,
    CudaStage::Flow(Stage::Structure),
    CudaStage::DecodeStructure,
    CudaStage::Flow(Stage::Shape512),
    CudaStage::Decode(DecodeTarget::Cascade),
    CudaStage::Flow(Stage::Shape1024),
    CudaStage::Decode(DecodeTarget::Surface),
    CudaStage::Flow(Stage::Texture),
    CudaStage::Decode(DecodeTarget::Texture),
];

pub(crate) enum SessionTask {
    Encode { image: PathBuf, output: PathBuf },
    Structure { latent: PathBuf, output: PathBuf },
    Sample(SampleRequest),
    Decode(DecodeRequest),
}

#[derive(Debug, Facet)]
pub(super) struct Call {
    pub(super) position: usize,
    pub(super) scratch: String,
    pub(super) sha256: String,
}

#[derive(Debug, Facet)]
pub(super) struct Reply {
    pub(super) position: usize,
    pub(super) pid: u32,
    pub(super) sha256: String,
}

pub(super) fn scratch(home: &Path, leaf: &str, prefix: &str) -> Result<PathBuf> {
    let suffix = leaf
        .strip_prefix(prefix)
        .ok_or_else(|| eyre!("Wrong CUDA scratch prefix"))?;
    ensure!(
        !suffix.is_empty()
            && suffix.len() <= 64
            && suffix.bytes().all(|v| v.is_ascii_alphanumeric()),
        "Invalid CUDA scratch name"
    );
    let path = home.join(leaf);
    ensure!(
        path.parent() == Some(home) && path.symlink_metadata()?.is_dir(),
        "Invalid CUDA session directory"
    );
    Ok(path)
}

pub(super) fn leaf(root: &Path) -> Result<&str> {
    root.file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| eyre!("Invalid CUDA scratch directory"))
}

pub(super) fn request(
    root: &Path,
    stage: CudaStage,
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    let file = endpoint(root, stage, "request");
    ensure!(file.symlink_metadata()?.is_file(), "Invalid stage request");
    file_io::read_limited(&file, 64 * 1024, cancel)
}

impl Call {
    pub(super) fn new(root: &Path, stage: CudaStage, cancel: &CancellationScope) -> Result<Self> {
        let position = ORDER
            .iter()
            .position(|s| *s == stage)
            .ok_or_else(|| eyre!("Unknown CUDA stage"))?;
        Ok(Self {
            position,
            scratch: leaf(root)?.into(),
            sha256: file_io::digest(&request(root, stage, cancel)?, cancel)?,
        })
    }

    /// A completed sampler can be restored by the parent. Decoders and
    /// image conditioning always run in order even on a resumed job.
    pub(super) fn next(&self, start: usize) -> Result<CudaStage> {
        let stage = *ORDER
            .get(self.position)
            .ok_or_else(|| eyre!("Unknown CUDA pass"))?;
        ensure!(
            ORDER
                .get(start..self.position)
                .is_some_and(|gap| gap.iter().all(|s| matches!(s, CudaStage::Flow(_)))),
            "Stale or out-of-order CUDA session request"
        );
        Ok(stage)
    }

    pub(super) fn task(
        &self,
        owner: &Supervisor<'_>,
        stage: CudaStage,
        root: &Path,
        cancel: &CancellationScope,
    ) -> Result<SessionTask> {
        let bytes = request(root, stage, cancel)?;
        ensure!(
            file_io::digest(&bytes, cancel)? == self.sha256,
            "CUDA session request changed"
        );
        match stage {
            CudaStage::Dino | CudaStage::DecodeStructure => {
                let r: Request = facet_json::from_slice(&bytes)?;
                ensure!(
                    r.owner == *owner.id && r.output == root,
                    "Invalid dense stage owner"
                );
                if stage == CudaStage::Dino {
                    ensure!(
                        r.input == owner.client.job_dir(owner.id)?.join("source"),
                        "Invalid image source"
                    );
                    Ok(SessionTask::Encode {
                        image: r.input,
                        output: r.output,
                    })
                } else {
                    ensure!(
                        r.input == root.join("flow-Structure/step-12.f32"),
                        "Invalid structure input"
                    );
                    Ok(SessionTask::Structure {
                        latent: r.input,
                        output: r.output,
                    })
                }
            }
            CudaStage::Flow(flow) => {
                let r: SampleRequest = facet_json::from_slice(&bytes)?;
                let (side, mask) = match flow {
                    Stage::Structure => (512, None),
                    Stage::Shape512 => (512, Some(root.join("occupancy-32.u8"))),
                    Stage::Shape1024 | Stage::Texture => {
                        (1024, Some(root.join("decode-Cascade/occupancy-64.u8")))
                    }
                };
                let shape =
                    (flow == Stage::Texture).then(|| root.join("flow-Shape1024/step-04.f32"));
                ensure!(
                    r.stage == flow
                        && r.output == root.join(stage.output())
                        && r.occupancy == mask
                        && r.shape == shape
                        && r.conditioning == root.join(format!("conditioning-{side}.f32"))
                        && r.until.is_none()
                        && r.resume.is_none(),
                    "Invalid session sampler paths"
                );
                Ok(SessionTask::Sample(r))
            }
            CudaStage::Decode(target) => {
                let r: DecodeRequest = facet_json::from_slice(&bytes)?;
                let (mask, latent) = match target {
                    DecodeTarget::Cascade => ("occupancy-32.u8", "flow-Shape512/step-04.f32"),
                    DecodeTarget::Surface => (
                        "decode-Cascade/occupancy-64.u8",
                        "flow-Shape1024/step-04.f32",
                    ),
                    DecodeTarget::Texture => {
                        ("decode-Cascade/occupancy-64.u8", "flow-Texture/step-12.f32")
                    }
                };
                let guide = (target == DecodeTarget::Texture)
                    .then(|| root.join("decode-Surface/subdivisions.bin"));
                ensure!(
                    r.target == target
                        && r.output == root.join(stage.output())
                        && r.occupancy == owner.root.join(mask)
                        && r.latent == owner.root.join(latent)
                        && r.guide == guide,
                    "Invalid session decoder paths"
                );
                Ok(SessionTask::Decode(r))
            }
        }
    }
}

pub(super) struct Supervisor<'a> {
    pub(super) client: &'a Client,
    pub(super) id: &'a JobId,
    pub(super) root: &'a Path,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Precision;
    use crate::sdk::Variant;
    use crate::sdk::replace;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn stage_digest_and_exact_inputs_both_must_match() -> Result<()> {
        let home = tempfile::tempdir()?;
        let client = Client::at(home.path())?;
        let folder = tempfile::Builder::new()
            .prefix(".native-")
            .tempdir_in(client.home())?;
        let root = folder.path();
        let id = JobId::new();
        let owner = Supervisor {
            client: &client,
            id: &id,
            root,
        };
        let mut request = SampleRequest {
            stage: Stage::Texture,
            variant: Variant::Turbo,
            seed: 42,
            precision: Precision::Bf16,
            conditioning: root.join("conditioning-1024.f32"),
            occupancy: Some(root.join("decode-Cascade/occupancy-64.u8")),
            shape: Some(root.join("flow-Shape1024/step-04.f32")),
            output: root.join("flow-Texture"),
            until: None,
            resume: None,
        };
        let stage = CudaStage::Flow(request.stage);
        let path = endpoint(root, stage, "request");
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            replace(&path, &request)?;
            let call = Call::new(root, stage, &scope)?;
            let task = call.task(&owner, stage, root, &scope)?;
            assert!(matches!(task,SessionTask::Sample(s) if s==request));
            request.seed = 43;
            replace(&path, &request)?;
            assert!(call.task(&owner, stage, root, &scope).is_err());
            request.shape = Some(root.join("different.f32"));
            replace(&path, &request)?;
            let swapped = Call::new(root, stage, &scope)?;
            assert!(swapped.task(&owner, stage, root, &scope).is_err());
            Ok(())
        })
    }

    #[test]
    fn only_samplers_can_be_skipped_for_resume() {
        let mut record = Call {
            position: 0,
            scratch: String::new(),
            sha256: String::new(),
        };
        for start in 0..=10 {
            for n in 0..=10 {
                record.position = n;
                let ok = n < ORDER.len()
                    && (n == start || (n == start + 1 && matches!(start, 1 | 3 | 5 | 7)));
                assert_eq!(record.next(start).is_ok(), ok);
            }
        }
        record.position = usize::MAX;
        let _ = record.next(0).expect_err("unrepresentable position");
    }

    #[test]
    fn scratch_is_one_private_directory() -> Result<()> {
        let home = tempfile::tempdir()?;
        let dir = tempfile::Builder::new()
            .prefix(".native-")
            .tempdir_in(home.path())?;
        let path = leaf(dir.path())?;
        assert_eq!(scratch(home.path(), path, ".native-")?, dir.path());
        for name in [
            ".native-",
            ".decoded-abc",
            ".native-../other",
            ".native-abc\\..\\path",
            ".native-abc:xyz",
            "..",
            "file",
        ] {
            let _ =
                scratch(home.path(), name, ".native-").expect_err("input outside the native root");
        }
        Ok(())
    }
}
