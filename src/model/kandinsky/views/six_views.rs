use super::SIDE;
use super::align::align;
use super::camera::Camera;
use super::camera::Vec3;
use super::pass::Pass;
use super::solid::Solid;
use crate::asset::Asset;
use crate::asset::SourceImage;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use image::RgbaImage;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

/// Native, six-view texture conditions in the model's 3-by-2 tile order.
#[derive(Debug)]
pub struct SixViews {
    pub(super) normal: Vec<Vec3>,
    pub(super) position: Vec<Vec3>,
    pub(super) depth: Vec<f32>,
    pub(super) cosine: Vec<f32>,
    pub(super) matrix: Vec<[f32; 12]>,
    pub(super) aligned: RgbaImage,
}
impl SixViews {
    /// Produce six axis-aligned projections in memory without a DCC process.
    ///
    /// # Errors
    /// The subject must be visible and fit the bounded raster budget.
    pub fn render(
        image: &SourceImage,
        mesh: &Asset,
        mut notify: impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let start = Instant::now();
        let mut report = Progress {
            phase: "Kandinsky3D texture views".into(),
            eta_basis: EtaBasis::Items,
            items_total: Some(6),
            ..Progress::default()
        };
        notify(&report);
        let solid = Solid::new(mesh, cancel)?;
        let n = 6 * SIDE * SIDE;
        let mut position = Vec::with_capacity(n);
        let mut normal = Vec::with_capacity(n);
        let mut depth = Vec::with_capacity(n);
        let mut cosine = Vec::with_capacity(n);
        let mut matrix = Vec::with_capacity(6);
        for camera in Camera::six() {
            let pass = Pass::render(&solid, &camera, cancel)?;
            position.extend(pass.position);
            normal.extend(pass.normal);
            depth.extend(pass.depth);
            cosine.extend(pass.cosine);
            matrix.push(camera.matrix());
            report.items_done += 1;
            report.measure(start.elapsed());
            notify(&report);
        }
        let aligned = align(image, &depth, cancel)?;
        Ok(Self {
            normal,
            position,
            depth,
            cosine,
            matrix,
            aligned,
        })
    }
}
