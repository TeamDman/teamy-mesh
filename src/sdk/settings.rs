use super::Backend;
use super::Contour;
use super::Exporter;
use super::KandinskySettings;
use super::MaterialSampling;
use super::ModelProfile;
use super::Postprocess;
use super::Reduction;
use super::UvMode;
use super::Variant;
use crate::reconstruction::AssemblyRequest;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
/// The measured 1024 cascade is fixed. Remesh resolution and texture resolution are independent.
#[derive(Clone, Copy, Debug, Facet, PartialEq, Eq)]
pub struct Settings {
    #[facet(default)]
    pub profile: ModelProfile,
    /// Separate settings preserve both models' controls when switching families.
    #[facet(default)]
    pub kandinsky: KandinskySettings,
    pub variant: Variant,
    pub exporter: Exporter,
    pub seed: u32,
    pub triangles: u32,
    pub texture: u32,
    pub remesh: u32,
    #[facet(default)]
    pub postprocess: Postprocess,
    #[facet(default)]
    pub contour: Contour,
    #[facet(default)]
    pub reduction: Reduction,
    #[facet(default)]
    pub material_sampling: MaterialSampling,
    #[facet(default)]
    pub uv_mode: UvMode,
    pub resolution: u32,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            profile: ModelProfile::default(),
            kandinsky: KandinskySettings::default(),
            variant: Variant::Turbo,
            exporter: Exporter::Hybrid,
            seed: 42,
            triangles: 20000,
            texture: 1024,
            remesh: 128,
            postprocess: Postprocess::None,
            contour: Contour::Tetrahedra,
            reduction: Reduction::Quadric,
            material_sampling: MaterialSampling::Vertex,
            uv_mode: UvMode::Planar,
            resolution: 1024,
        }
    }
}
impl Settings {
    /// Select the exporter for a new job after an explicit backend choice.
    #[must_use]
    pub const fn for_backend(mut self, backend: Backend) -> Self {
        if matches!(self.profile, ModelProfile::Kandinsky3d) {
            return self;
        }
        match (backend, self.exporter) {
            (
                Backend::NativeCpu
                | Backend::NativeCuda
                | Backend::NativeCudaFull
                | Backend::NativeCudaBf16
                | Backend::NativeCudaBf16Vae
                | Backend::NativeCudaSession,
                _,
            ) => {
                self.exporter = Exporter::Rust;
            }
            (Backend::Reference, Exporter::Rust) => {
                self.exporter = Exporter::Hybrid;
                self.postprocess = Postprocess::None;
                self.contour = Contour::Tetrahedra;
                self.reduction = Reduction::Quadric;
                self.material_sampling = MaterialSampling::Vertex;
                self.uv_mode = UvMode::Planar;
            }
            _ => {}
        }
        self
    }

    /// # Errors
    /// Reject combinations which would silently substitute a different exporter.
    pub fn validate_for(self, backend: Backend) -> Result<Self> {
        self.validate()?;
        ensure!(
            backend.generates(),
            "Inspection workers do not generate meshes"
        );
        self.profile.require_worker(backend)?;
        if self.profile == ModelProfile::Kandinsky3d {
            return Ok(self);
        }
        ensure!(
            self.for_backend(backend).exporter == self.exporter,
            "Choose --exporter rust for native workers, or hybrid, native or voyager for reference"
        );
        ensure!(
            !backend.cuda() || self.variant == Variant::Turbo,
            "Native CUDA supports Turbo weights only. Select Turbo or switch to native-cpu"
        );
        if self.exporter == Exporter::Rust {
            AssemblyRequest::check_budget(self.triangles, self.texture, self.remesh)?;
        }
        Ok(self)
    }

    /// Advance within the generator's nonnegative signed seed range.
    pub const fn advance_seed(&mut self) {
        self.seed = self.seed.wrapping_add(1) & 0x7fff_ffff;
    }

    /// # Errors
    /// Reject settings outside the qualified worker interface.
    pub fn validate(self) -> Result<Self> {
        if self.profile == ModelProfile::Kandinsky3d {
            ensure!(
                i32::try_from(self.seed).is_ok(),
                "Seed must fit a nonnegative 32-bit signed integer"
            );
            ensure!(
                (1_000..=1_500_000).contains(&self.kandinsky.triangles),
                "Kandinsky3D accepts 1,000 to 1,500,000 triangles"
            );
            return Ok(self);
        }
        ensure!(
            self.uv_mode == UvMode::Planar || self.exporter == Exporter::Rust,
            "Choose --exporter rust for PEC UV charts"
        );
        ensure!(
            self.material_sampling == MaterialSampling::Vertex || self.exporter == Exporter::Rust,
            "Choose --exporter rust to sample the decoder material volume"
        );
        ensure!(
            self.reduction == Reduction::Quadric || self.exporter == Exporter::Rust,
            "Choose --exporter rust for midpoint or checked reduction"
        );
        ensure!(
            self.contour == Contour::Tetrahedra || self.exporter == Exporter::Rust,
            "Choose --exporter rust for dual contouring"
        );
        ensure!(
            self.postprocess == Postprocess::None || self.exporter == Exporter::Rust,
            "Choose --exporter rust for native component trimming or smoothing"
        );
        ensure!(
            self.resolution == 1024,
            "Only the 512 to 1024 cascade is qualified. Set remesh separately"
        );
        ensure!(
            matches!(self.remesh, 64 | 128 | 256 | 512),
            "Remesh grid must be 64, 128, 256 or 512"
        );
        ensure!(
            matches!(self.texture, 512 | 1024 | 2048 | 4096),
            "Texture size must be 512, 1024, 2048 or 4096"
        );
        ensure!(
            i32::try_from(self.seed).is_ok(),
            "Seed must fit a nonnegative 32-bit signed integer"
        );
        ensure!(
            self.triangles > 0 && i32::try_from(self.triangles).is_ok(),
            "Target triangle count must be between 1 and 2147483647"
        );
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::Preset;
    #[test]
    fn backend_and_exporter_must_agree() -> Result<()> {
        let gpu = Settings::default();
        let cpu = gpu.for_backend(Backend::NativeCpu);
        assert_eq!(cpu.exporter, Exporter::Rust);
        assert_eq!(cpu.uv_mode, UvMode::Planar);
        let native = Settings {
            uv_mode: UvMode::Pec,
            ..cpu
        }
        .validate_for(Backend::NativeCpu)?;
        assert_eq!(native.for_backend(Backend::Reference), gpu);
        let _ = Settings {
            uv_mode: UvMode::Pec,
            ..gpu
        }
        .validate()
        .expect_err("reference does not accept native UV settings");
        for backend in [
            Backend::NativeCuda,
            Backend::NativeCudaFull,
            Backend::NativeCudaBf16,
            Backend::NativeCudaBf16Vae,
            Backend::NativeCudaSession,
        ] {
            assert!(backend.generates() && backend.native() && backend.cuda());
            assert_eq!(gpu.for_backend(backend), cpu);
            assert_eq!(cpu.validate_for(backend)?, cpu);
            let _ = Settings {
                variant: Variant::Stock,
                ..cpu
            }
            .validate_for(backend)
            .expect_err("CUDA requires Turbo");
            let json = facet_json::to_string(&backend)?;
            assert_eq!(json, format!("\"{}\"", backend.name()));
            assert_eq!(facet_json::from_str::<Backend>(&json)?, backend);
        }
        assert!(!Backend::NativeCpu.cuda());
        assert!(!Backend::Reference.cuda());
        let _ = cpu
            .validate_for(Backend::Reference)
            .expect_err("GPU cannot run the Rust exporter");
        let _ = gpu
            .validate_for(Backend::NativeCpu)
            .expect_err("No silent Python fallback");
        let _ = cpu
            .validate_for(Backend::Inspect)
            .expect_err("Inspection only");
        for (preset, expected) in [
            (Preset::Preview, (8000, 64, 512)),
            (Preset::Iterate, (20000, 128, 1024)),
            (Preset::Detail, (32000, 256, 2048)),
        ] {
            let p = preset.apply(cpu).validate_for(Backend::NativeCpu)?;
            assert_eq!((p.triangles, p.remesh, p.texture), expected);
            assert_eq!(p.seed, cpu.seed);
            assert_eq!(p.exporter, Exporter::Rust);
        }
        Ok(())
    }
}
