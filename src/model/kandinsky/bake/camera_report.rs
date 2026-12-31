use facet::Facet;

#[derive(Debug, Default, Facet)]
pub struct CameraReport {
    pub accepted: usize,
    pub outside_camera: usize,
    pub position_mismatch: usize,
    pub visibility_tolerance: f32,
    pub skipped: bool,
}
