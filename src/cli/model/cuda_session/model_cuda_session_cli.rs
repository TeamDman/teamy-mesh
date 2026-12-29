use crate::cli::output::CliOutput;
#[cfg(feature = "native-encoder")]
use crate::model::native::SessionTask;
#[cfg(feature = "native-encoder")]
use crate::model::native::serve_session;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Run one job's supervised CUDA stages. Requires the active worker's private channel.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
pub struct ModelCudaSessionArgs {
    /// The active generation's private scratch name.
    #[facet(args::named)]
    pub root: String,
}

impl ModelCudaSessionArgs {
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        eyre::ensure!(!self.root.is_empty(), "Missing private CUDA scratch");
        #[cfg(not(feature = "native-encoder"))]
        eyre::bail!("The supervised CUDA session requires the optional native executable");
        #[cfg(feature = "native-encoder")]
        {
            serve_session(&self.root, |task| dispatch(task, cancel), cancel)?;
            Ok(CliOutput::none())
        }
    }
}

#[cfg(feature = "native-encoder")]
fn dispatch(task: SessionTask, cancel: &CancellationScope) -> Result<Vec<u8>> {
    use crate::cli::model::decode::ModelDecodeArgs;
    use crate::cli::model::encode::ModelEncodeArgs;
    use crate::cli::model::sample::ModelSampleArgs;
    use crate::cli::model::structure::ModelStructureArgs;
    use crate::cli::output::OutputFormat;
    use crate::model::Precision;
    use std::path::PathBuf;

    let path = |p: PathBuf| {
        p.into_os_string()
            .into_string()
            .map_err(|_invalid_path| eyre::eyre!("Invalid session path"))
    };
    let output = match task {
        SessionTask::Encode { image, output } => ModelEncodeArgs {
            image: path(image)?,
            output: Some(path(output)?),
            cuda: true,
            evaluation: None,
            resolution: None,
            trace: None,
            compare: None,
            storage: None,
            attention: None,
        }
        .invoke(cancel)?,
        SessionTask::Structure { latent, output } => ModelStructureArgs {
            latent: Some(path(latent)?),
            output: Some(path(output)?),
            fixture: false,
            cuda: true,
            resolution: Some(32),
            precision: Some(Precision::F32),
            compare: None,
        }
        .invoke(cancel)?,
        SessionTask::Sample(r) => ModelSampleArgs {
            stage: Some(r.stage),
            variant: Some(r.variant),
            seed: Some(r.seed),
            precision: Some(r.precision),
            cuda: true,
            operators: None,
            evaluation: None,
            attention_study: false,
            warp_study: false,
            conditioning: path(r.conditioning)?,
            occupancy: r.occupancy.map(path).transpose()?,
            shape: r.shape.map(path).transpose()?,
            output: path(r.output)?,
            until: None,
            resume: None,
        }
        .invoke(cancel)?,
        SessionTask::Decode(r) => ModelDecodeArgs {
            target: r.target,
            occupancy: path(r.occupancy)?,
            latent: path(r.latent)?,
            guide: r.guide.map(path).transpose()?,
            output: path(r.output)?,
            precision: Some(r.precision),
            cuda: true,
            stream: true,
            cache_neighbors: true,
            layer_reference: None,
            batch: None,
        }
        .invoke(cancel)?,
    };
    let mut bytes = Vec::new();
    output.emit_to(&mut bytes, Some(OutputFormat::Json), false, cancel)?;
    Ok(bytes)
}
