use super::ModelProfile;
use super::Variant;
use facet::Facet;

/// Static support is distinct from a worker currently being available.
#[derive(Clone, Debug, Facet, PartialEq, Eq)]
pub struct ProfileInfo {
    pub profile: ModelProfile,
    pub title: String,
    pub models: Vec<String>,
    pub generation_supported: bool,
    pub backends: Vec<String>,
    pub textured: bool,
    pub input_command: Option<String>,
}
impl ProfileInfo {
    #[must_use]
    pub fn all() -> Vec<Self> {
        ModelProfile::ALL
            .into_iter()
            .map(|profile| {
                let (models, input_command) = match profile {
                    ModelProfile::Trellis2 => (
                        vec![
                            Variant::Turbo.model().to_owned(),
                            Variant::Stock.model().to_owned(),
                        ],
                        None,
                    ),
                    ModelProfile::Kandinsky3d => (
                        vec!["kandinsky3d".to_owned()],
                        Some("model kandinsky-prepare".to_owned()),
                    ),
                };
                Self {
                    profile,
                    title: profile.title().to_owned(),
                    models,
                    generation_supported: true,
                    backends: match profile {
                        ModelProfile::Trellis2 => vec![
                            "reference",
                            "native-cpu",
                            "native-cuda",
                            "native-cuda-full",
                            "native-cuda-bf16",
                            "native-cuda-bf16-vae",
                            "native-cuda-session",
                        ],
                        ModelProfile::Kandinsky3d => vec!["native-kandinsky"],
                    }
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
                    textured: true,
                    input_command,
                }
            })
            .collect()
    }
}
