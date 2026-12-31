use super::Backend;
use super::Variant;
use arbitrary::Arbitrary;
use eyre::Result;
use eyre::ensure;
use facet::Facet;

/// Model family, independent of execution device, precision or TRELLIS.2 weights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Facet, Arbitrary)]
#[repr(u8)]
pub enum ModelProfile {
    /// TRELLIS.2 Turbo or Stock, including older sessions without a profile.
    #[default]
    #[facet(rename = "trellis-2")]
    Trellis2,
    /// `Kandinsky3D` two-stage geometry and six-view texturing.
    #[facet(rename = "kandinsky3d")]
    Kandinsky3d,
}
impl ModelProfile {
    pub const ALL: [Self; 2] = [Self::Trellis2, Self::Kandinsky3d];

    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Trellis2 => "TRELLIS.2",
            Self::Kandinsky3d => "Kandinsky3D",
        }
    }

    #[must_use]
    pub const fn model(self, variant: Variant) -> &'static str {
        match self {
            Self::Trellis2 => variant.model(),
            Self::Kandinsky3d => "kandinsky3d",
        }
    }

    #[must_use]
    pub const fn supports(self, backend: Backend) -> bool {
        backend.generates()
            && (matches!(backend, Backend::NativeKandinsky) == matches!(self, Self::Kandinsky3d))
    }

    pub(crate) fn require_worker(self, backend: Backend) -> Result<()> {
        ensure!(
            self.supports(backend),
            "{} needs a compatible generation worker. Choose {} in Setup.",
            self.title(),
            match self {
                Self::Trellis2 => "a TRELLIS.2 worker",
                Self::Kandinsky3d => "native-kandinsky",
            }
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::Settings;
    use crate::sdk::Task;
    #[test]
    fn legacy_defaults_and_explicit_identity_survive_reload() -> Result<()> {
        let defaults = Settings::default();
        let json = facet_json::to_string(&defaults)?;
        let legacy = json.replace("\"profile\":\"trellis-2\",", "");
        assert_ne!(json, legacy);
        assert_eq!(facet_json::from_str::<Settings>(&legacy)?, defaults);
        let other = Settings {
            profile: ModelProfile::Kandinsky3d,
            ..defaults
        };
        assert_eq!(Task::GenerateMesh.model(&other), "kandinsky3d");
        assert_eq!(other.validate_for(Backend::NativeKandinsky)?, other);
        let _ = defaults
            .validate_for(Backend::NativeKandinsky)
            .expect_err("Reject invalid input");
        assert_eq!(other.kandinsky.triangles, 600_000);
        assert_eq!(Task::InspectMesh.model(&other), "native-glb");
        let explicit = facet_json::to_string(&other)?;
        assert_eq!(facet_json::from_str::<Settings>(&explicit)?, other);
        let _ = facet_json::from_str::<Settings>(&explicit.replace("kandinsky3d", "unknown"))
            .expect_err("Unknown profiles are invalid");
        for backend in [
            Backend::NativeCudaSession,
            Backend::NativeCpu,
            Backend::Reference,
        ] {
            assert_eq!(other.for_backend(backend), other);
            let _ = other
                .validate_for(backend)
                .expect_err("No other generator may claim a Kandinsky job");
        }
        Ok(())
    }
}
