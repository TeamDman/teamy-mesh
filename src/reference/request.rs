use crate::sdk::Backend;
use crate::sdk::Exporter;
use crate::sdk::Settings;
use crate::sdk::Variant;
use arbitrary::Arbitrary;
use facet::Facet;
/// Opt-in observations for a dedicated synthetic caddy capture.
#[derive(Arbitrary, Clone, Copy, Debug, Default, Eq, Facet, PartialEq)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum CaptureMode {
    #[default]
    Terminal,
    Structure,
    Sparse,
    Steps,
    /// Mesh, guide and material arrays at the two decoder outputs.
    Decoders,
    /// Hash both sparse decoder activation streams before postprocessing.
    DecoderLayers,
    /// Record the final signed field and four geometry stages.
    Contour,
}
/// Wire contract of the isolated reference. Native exporter choices stay
/// in the owner and cannot change the strict synthetic capture recipe.
#[derive(Facet, Debug)]
pub(super) struct Recipe {
    variant: Variant,
    exporter: Exporter,
    seed: u32,
    triangles: u32,
    texture: u32,
    remesh: u32,
    resolution: u32,
}

impl TryFrom<Settings> for Recipe {
    type Error = eyre::Report;

    fn try_from(settings: Settings) -> eyre::Result<Self> {
        let settings = settings.validate_for(Backend::Reference)?;
        Ok(Self {
            variant: settings.variant,
            exporter: settings.exporter,
            seed: settings.seed,
            triangles: settings.triangles,
            texture: settings.texture,
            remesh: settings.remesh,
            resolution: settings.resolution,
        })
    }
}

#[derive(Facet, Debug)]
pub(super) struct Request {
    pub settings: Recipe,
    pub length: usize,
    pub capture: Option<CaptureMode>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdk::Contour;
    use crate::sdk::Postprocess;
    #[test]
    fn reference_request_keeps_the_exact_seven_field_caddy_recipe() -> eyre::Result<()> {
        let settings = Settings::default();
        let header = facet_json::to_string(&Recipe::try_from(settings)?)?;
        assert_eq!(
            header,
            r#"{"variant":"turbo","exporter":"hybrid","seed":42,"triangles":20000,"texture":1024,"remesh":128,"resolution":1024}"#
        );
        let _ = Recipe::try_from(Settings {
            contour: Contour::Dual,
            ..settings
        })
        .expect_err("dual contouring belongs to the native exporter");
        let _ = Recipe::try_from(Settings {
            postprocess: Postprocess::Trim,
            ..settings
        })
        .expect_err("trimming belongs to the native exporter");
        Ok(())
    }

    #[test]
    fn a_normal_job_never_opts_into_a_capture() -> eyre::Result<()> {
        for (mode, label) in [
            (None, "null"),
            (Some(CaptureMode::Terminal), r#""terminal""#),
            (Some(CaptureMode::Structure), r#""structure""#),
            (Some(CaptureMode::Sparse), r#""sparse""#),
            (Some(CaptureMode::Steps), r#""steps""#),
            (Some(CaptureMode::Contour), r#""contour""#),
            (Some(CaptureMode::Decoders), r#""decoders""#),
            (Some(CaptureMode::DecoderLayers), r#""decoder-layers""#),
        ] {
            let request = Request {
                settings: Settings::default().try_into()?,
                length: 32,
                capture: mode,
            };
            let message = facet_json::to_string(&request)?;
            assert!(message.contains(&format!(r#""capture":{label}"#)));
        }
        Ok(())
    }
}
