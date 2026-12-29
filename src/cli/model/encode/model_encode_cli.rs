use crate::cli::output::CliOutput;
use crate::model::Attention;
use crate::model::DinoEvaluation;
use crate::model::DinoStorage;
use arbitrary::Arbitrary;
use eyre::Result;
use facet::Facet;
use figue as args;
use teamy_cancellation::CancellationScope;

/// Encode a local transparent PNG with the pinned native-encoder build.
#[derive(Facet, Arbitrary, Debug, PartialEq)]
#[facet(rename_all = "kebab-case")]
pub struct ModelEncodeArgs {
    /// Transparent source PNG.
    #[facet(args::named)]
    pub image: String,
    /// Explicitly qualify the f16 parameter storage and f32 SDPA graph on guarded CUDA.
    #[facet(args::named, default)]
    pub cuda: bool,
    /// Explicit CUDA caddy comparison. phase moves rotary angles to the GPU.
    /// frequency moves the inverse-frequency buffer too. pixels tests image
    /// normalization alone. inputs combines phase and pixels. channels-last
    /// also preserves interleaved strides for the patch convolution.
    #[facet(args::named)]
    pub evaluation: Option<DinoEvaluation>,
    /// One of 512 or 1024. Omit to run both on the same resident encoder.
    #[facet(args::named)]
    pub resolution: Option<u32>,
    /// Write new conditioning-512.f32 and/or conditioning-1024.f32 in this directory.
    #[facet(args::named)]
    pub output: Option<String>,
    /// Optional folder for sampled intermediate activation diagnostics (contains image features).
    #[facet(args::named)]
    pub trace: Option<String>,
    /// Directory of corresponding little-endian raw float32 reference sequences.
    #[facet(args::named)]
    pub compare: Option<String>,
    /// Model parameter rounding. f16 follows the reference. f32 preserves the full checkpoint.
    #[facet(args::named)]
    pub storage: Option<DinoStorage>,
    /// Either sdpa (default) or explicit for direct matrix operations.
    #[facet(args::named)]
    pub attention: Option<Attention>,
}

impl ModelEncodeArgs {
    #[cfg(feature = "native-encoder")]
    fn validate_outputs(&self, sides: &[u32]) -> Result<()> {
        use eyre::ensure;
        use std::path::Path;
        let filename = |side: u32| format!("conditioning-{side}.f32");
        for &side in sides {
            ensure!(matches!(side, 512 | 1024), "Resolution must be 512 or 1024");
            if let Some(dir) = &self.output {
                ensure!(
                    !Path::new(dir).try_exists()? || Path::new(dir).is_dir(),
                    "Expected an encoding output directory"
                );
                ensure!(
                    !Path::new(dir).join(filename(side)).try_exists()?,
                    "Output for {side} already exists"
                );
            }
            if let Some(dir) = &self.trace {
                let path = Path::new(dir);
                ensure!(
                    !path.try_exists()? || path.is_dir(),
                    "Expected a trace output directory"
                );
                ensure!(
                    !path.join(format!("trace-{side}.json")).try_exists()?,
                    "Trace output for {side} already exists"
                );
            }
            if let Some(dir) = &self.compare {
                ensure!(
                    Path::new(dir).join(filename(side)).is_file(),
                    "Reference sequence for {side} is missing"
                );
            }
        }
        Ok(())
    }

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
        use crate::asset::SourceImage;
        use crate::model::native::DenseFiles;
        use crate::model::native::Encoder;
        use crate::model::native::Encoding;
        use crate::model::native::require_cpu;
        use crate::sdk::Client;
        use crate::sdk::Progress;
        use eyre::ensure;
        use std::path::Path;
        let storage = self.storage.unwrap_or_default();
        let attention = self.attention.unwrap_or_default();
        ensure!(
            self.evaluation.is_none() || (self.cuda && self.compare.is_some()),
            "Use --evaluation only with --cuda and --compare"
        );
        if self.cuda {
            ensure!(
                storage == DinoStorage::F16 && attention == Attention::Sdpa && self.trace.is_none(),
                "CUDA conditioning requires f16 parameter storage with sdpa and no activation trace"
            );
        } else {
            require_cpu()?;
        }
        tch::set_num_threads(1);
        let source = SourceImage::open(Path::new(&self.image), cancel)?;
        let sides = self
            .resolution
            .map_or_else(|| vec![512, 1024], |side| vec![side]);
        let filename = |side: u32| format!("conditioning-{side}.f32");
        self.validate_outputs(&sides)?;
        let observe = |p: &Progress| tracing::info!(phase=%p.phase,elapsed_ms=p.elapsed_ms,progress=%p.label(),"Native conditioning");
        let client = Client::local()?;
        let inputs = sides
            .iter()
            .map(|&s| source.prepare(s, cancel))
            .collect::<Result<Vec<_>>>()?;
        let (weights, features, gpu_stage) = if self.cuda {
            let files = DenseFiles {
                input: Some(&self.image),
                output: self.output.as_deref(),
                compare: self.compare.is_some(),
            };
            let (w, f, g) = files.encode(&client, &inputs, self.evaluation, observe, cancel)?;
            (w, f, Some(g))
        } else {
            let encoder = Encoder::load_with_storage(&client, storage, observe, cancel)?;
            let mut features = Vec::new();
            for prepared in &inputs {
                let side = prepared.report.resolution;
                let trace = self
                    .trace
                    .as_ref()
                    .map(|path| Path::new(path).join(format!("trace-{side}.json")));
                features.push(encoder.encode_with_trace(
                    prepared,
                    attention,
                    trace.as_deref(),
                    observe,
                    cancel,
                )?);
            }
            (encoder.weights().clone(), features, None)
        };
        let mut sequences = Vec::new();
        for mut result in features {
            let side = result.report.preparation.resolution;
            if let Some(dir) = &self.compare {
                result.compare(&Path::new(dir).join(filename(side)), cancel)?;
            }
            if let Some(dir) = &self.output {
                result.save(&Path::new(dir).join(filename(side)), cancel)?;
            }
            sequences.push(result.report);
        }
        Ok(CliOutput::facet(Encoding {
            weights,
            gpu_stage,
            sequences,
        }))
    }
}
