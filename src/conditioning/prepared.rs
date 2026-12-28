use super::Preparation;
use crate::file_io;
use eyre::Result;
use image::RgbImage;
use std::io::Cursor;
use std::path::Path;
use teamy_cancellation::CancellationScope;

#[derive(Debug)]
pub struct Prepared {
    pub report: Preparation,
    pub pixels: RgbImage,
}
impl Prepared {
    /// # Errors
    /// Reports cancellation or a failed non-overwriting PNG publication.
    pub fn save(mut self, destination: &Path, cancel: &CancellationScope) -> Result<Preparation> {
        cancel.bail_if_cancelled()?;
        let mut bytes = Cursor::new(Vec::new());
        self.pixels.write_to(&mut bytes, image::ImageFormat::Png)?;
        self.report.output = Some(file_io::write_new(
            destination,
            &bytes.into_inner(),
            cancel,
        )?);
        Ok(self.report)
    }
}
