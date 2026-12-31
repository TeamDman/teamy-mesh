mod export_part;
mod export_receipt;
pub use export_part::ExportPart;
pub use export_receipt::ExportReceipt;
mod asset;
mod bare;
mod color_key;
mod component;
mod corner;
mod cutout;
mod cutout_report;
pub use color_key::ColorKey;
pub use corner::Corner;
pub use cutout::Cutout;
pub use cutout_report::CutoutReport;
mod disjoint_set;
pub(crate) use disjoint_set::DisjointSet;
mod face_pair;
pub use face_pair::FacePair;
mod geometry;
#[cfg(test)]
mod geometry_tests;
mod glb;
pub(crate) use geometry::pack_glb;
mod inspection;
mod material_samples;
mod overlap_bounds;
mod overlap_counts;
mod overlap_index;
mod overlap_kind;
mod overlap_node;
mod overlap_report;
mod triangle_intersection;
pub(crate) use overlap_bounds::OverlapBounds;
pub use overlap_counts::OverlapCounts;
pub(crate) use overlap_node::OverlapNode;
pub use overlap_report::OverlapReport;
pub(crate) use triangle_intersection::contact;
mod source_image;
mod topology;
pub(crate) use topology::collapsed_uv;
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
