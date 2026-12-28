use facet::Facet;
/// Actual sigma pair, network time and effective guidance for a single Euler update.
#[derive(Clone, Copy, Debug, Facet, PartialEq)]
pub struct EulerStep {
    pub sigma: f32,
    pub next_sigma: f32,
    pub timestep: f32,
    pub guidance: f32,
}
