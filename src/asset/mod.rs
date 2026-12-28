mod export_part;
mod export_receipt;
pub use export_part::ExportPart;
pub use export_receipt::ExportReceipt;
mod asset;
mod component;
mod disjoint_set;
mod glb;
mod inspection;
mod material_samples;
mod source_image;
mod topology;
mod vector;
pub use asset::Asset;
pub use component::Component;
use eyre::Result;
use eyre::ensure;
use image::DynamicImage;
use image::ImageDecoder;
use image::codecs::png::PngDecoder;
pub use inspection::Inspection;
pub use material_samples::MaterialSamples;
pub use source_image::SourceImage;
use std::io::Cursor;
pub(crate) use vector::add;
pub(crate) use vector::cross;
pub(crate) use vector::dot;
pub(crate) use vector::normalize;
pub(crate) use vector::scale;
pub(crate) use vector::sub;

pub(crate) fn png(bytes: &[u8]) -> Result<DynamicImage> {
    let decoder = PngDecoder::new(Cursor::new(bytes))?;
    let (w, h) = decoder.dimensions();
    ensure!(
        w <= 4096 && h <= 4096 && w > 0 && h > 0,
        "Expected a PNG up to 4096 pixels per side"
    );
    ensure!(!decoder.is_apng()?, "Animated PNG is unsupported");
    Ok(DynamicImage::from_decoder(decoder)?)
}

pub(crate) fn encode_png(image: &image::RgbaImage) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    image.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}
