use crate::cli::output::CliOutput;
use crate::model::Precision;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Decode the dense occupancy stage from a sampled latent or a fixed synthetic test vector.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelStructureArgs {
    /// Contiguous little-endian float32, shape [1,8,16,16,16] or [1,32,16,16,16].
    #[facet(args::named)]
    pub latent: Option<String>,
    /// Deterministic non-image test vector. Mutually exclusive with --latent.
    #[facet(args::named, default)]
    pub fixture: bool,
    /// Explicitly run guarded native CUDA convolutions.
    #[facet(args::named, default)]
    pub cuda: bool,
    /// Occupancy side, either 32 (default) or 64.
    #[facet(args::named)]
    pub resolution: Option<u32>,
    /// Compute in f32 (default) or bf16.
    #[facet(args::named)]
    pub precision: Option<Precision>,
    /// Optional directory for logits-64.f32 and occupancy-32.u8 or occupancy-64.u8.
    #[facet(args::named)]
    pub output: Option<String>,
    /// Directory of corresponding reference tensors to compare.
    #[facet(args::named)]
    pub compare: Option<String>,
}
impl ModelStructureArgs {
    #[cfg(not(feature = "native-encoder"))]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        cancel.bail_if_cancelled()?;
        let _ = self;
        eyre::bail!(
            "Use teamy-mesh-native with feature native-encoder and LibTorch 2.11.0. See scripts/Use-MeshTorch.ps1."
        );
    }
    #[cfg(feature = "native-encoder")]
    pub(crate) fn invoke(self, cancel: &CancellationScope) -> Result<CliOutput> {
        use crate::model::native::DenseFiles;
        use crate::model::native::StructureDecoder;
        use crate::model::native::StructureLatent;
        use crate::model::native::require_cpu;
        use crate::sdk::Client;
        use crate::sdk::Progress;
        use eyre::ensure;
        use std::path::Path;
        let precision = self.precision.unwrap_or_default();
        if !self.cuda {
            require_cpu()?;
        }
        tch::set_num_threads(1);
        let side = self.resolution.unwrap_or(32);
        ensure!(matches!(side, 32 | 64), "Choose a 32 or 64 voxel side");
        let input = match (&self.latent, self.fixture) {
            (Some(path), false) => StructureLatent::open(Path::new(path), cancel)?,
            (None, true) => StructureLatent::fixture(),
            _ => {
                eyre::bail!("Choose exactly one of --latent or --fixture");
            }
        };
        if let Some(folder) = &self.output {
            let root = Path::new(folder);
            ensure!(
                (!root.try_exists()? || root.is_dir())
                    && !root.join("logits-64.f32").try_exists()?
                    && !root.join(format!("occupancy-{side}.u8")).try_exists()?,
                "Choose an unused output destination"
            );
        }
        if let Some(folder) = &self.compare {
            let root = Path::new(folder);
            ensure!(
                root.join("logits-64.f32").metadata()?.len() == 64 * 64 * 64 * 4
                    && root.join(format!("occupancy-{side}.u8")).metadata()?.len()
                        == u64::from(side).pow(3),
                "Reference dimensions do not match this structure test"
            );
        }
        let observe = |p: &Progress| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Native structure");
        let client = Client::local()?;
        let mut result = if self.cuda {
            let files = DenseFiles {
                input: self.latent.as_deref(),
                output: self.output.as_deref(),
                compare: self.compare.is_some(),
            };
            files.structure(&client, &input, side, precision, observe, cancel)?
        } else {
            StructureDecoder::load(&client, observe, cancel)?
                .decode(&input, side, precision, observe, cancel)?
        };
        if let Some(dir) = self.compare {
            result.compare(Path::new(&dir), cancel)?;
        }
        if let Some(dir) = self.output {
            result.save(Path::new(&dir), cancel)?;
        }
        Ok(CliOutput::facet(result.report))
    }
}
