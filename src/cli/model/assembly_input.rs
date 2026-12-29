use crate::reconstruction::AssemblyInput;
use eyre::Result;
use eyre::bail;

pub(super) fn select(
    glb: Option<String>,
    surface: Option<String>,
    appearance: Option<String>,
    occupancy: Option<String>,
) -> Result<AssemblyInput> {
    Ok(match (glb, surface, appearance, occupancy) {
        (Some(glb), None, None, None) => AssemblyInput::Glb(glb.into()),
        (None, Some(surface), Some(appearance), Some(occupancy)) => AssemblyInput::Volume {
            surface: surface.into(),
            appearance: appearance.into(),
            occupancy: occupancy.into(),
        },
        (None, Some(surface), Some(appearance), None) => AssemblyInput::Decoded {
            surface: surface.into(),
            appearance: appearance.into(),
        },
        _ => {
            bail!(
                "Supply --glb alone or both --surface and --appearance with optional --occupancy"
            );
        }
    })
}
