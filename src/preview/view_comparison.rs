use super::Camera;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use image::RgbaImage;
use std::path::PathBuf;
use teamy_cancellation::CancellationScope;

/// Per-view statistics. Both fitted projections use the same camera and
/// shading. Silhouettes use nonzero alpha. RGB error uses their intersection.
#[derive(Clone, Debug, PartialEq, Facet)]
pub struct ViewComparison {
    pub width: u32,
    pub height: u32,
    pub shared_pixels: u32,
    pub union_pixels: u32,
    pub different_pixels: u32,
    pub silhouette_iou: Option<f64>,
    pub mean_rgb_error: Option<f64>,
}

impl ViewComparison {
    /// # Errors
    /// Requires equally sized, nonempty RGBA views within the preview bounds.
    pub fn measure(
        current: &RgbaImage,
        other: &RgbaImage,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let (width, height) = current.dimensions();
        ensure!(
            other.dimensions() == (width, height)
                && (1..=8192).contains(&width)
                && (1..=8192).contains(&height),
            "Use two RGBA images of the same supported size"
        );
        let mut shared_pixels = 0_u32;
        let mut union_pixels = 0_u32;
        let mut different_pixels = 0_u32;
        let mut error = 0.0_f64;
        for (row_a, row_b) in current.rows().zip(other.rows()) {
            cancel.bail_if_cancelled()?;
            for (a, b) in row_a.zip(row_b) {
                union_pixels += u32::from(a[3] > 0 || b[3] > 0);
                different_pixels += u32::from(a != b);
                if a[3] > 0 && b[3] > 0 {
                    shared_pixels += 1;
                    for i in 0..3 {
                        error += f64::from(a[i].abs_diff(b[i]));
                    }
                }
            }
        }
        // The maximum sum is 8192² × 3 × 255, which fits in 36 bits.
        Ok(Self {
            width,
            height,
            shared_pixels,
            union_pixels,
            different_pixels,
            silhouette_iou: (union_pixels != 0)
                .then(|| f64::from(shared_pixels) / f64::from(union_pixels)),
            mean_rgb_error: (shared_pixels != 0).then(|| error / f64::from(3 * shared_pixels)),
        })
    }

    /// Keep a percentage of the current projection on the left. Statistics
    /// always describe the complete images, independent of the divider.
    ///
    /// # Errors
    /// Rejects invalid percentages, dimensions and interrupted operations.
    pub fn split(
        current: &mut RgbaImage,
        other: &RgbaImage,
        percent: u8,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        ensure!(percent <= 100, "Split must be between 0 and 100");
        let stats = Self::measure(current, other, cancel)?;
        let first = usize::try_from((stats.width * u32::from(percent) + 50) / 100)?;
        for (left, right) in current.rows_mut().zip(other.rows()) {
            cancel.bail_if_cancelled()?;
            for (dst, src) in left.zip(right).skip(first) {
                *dst = *src;
            }
        }
        Ok(stats)
    }
}

#[derive(Clone, Debug, PartialEq, Facet)]
pub struct ComparisonPreview {
    pub output: PathBuf,
    pub camera: Camera,
    pub split: u8,
    pub comparison: ViewComparison,
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn only_shared_pixels_contribute_to_rgb_error() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            let mut current = RgbaImage::new(4, 1);
            let mut peer = current.clone();
            let empty = ViewComparison::measure(&current, &peer, &scope)?;
            assert_eq!((empty.silhouette_iou, empty.mean_rgb_error), (None, None));
            current.put_pixel(0, 0, Rgba([0, 20, 0, 255]));
            peer.put_pixel(3, 0, Rgba([0, 10, 10, 255]));
            let none = ViewComparison::measure(&current, &peer, &scope)?;
            assert_eq!((none.silhouette_iou, none.mean_rgb_error), (Some(0.), None));
            peer.put_pixel(0, 0, Rgba([0, 11, 3, 255]));
            let stats = ViewComparison::split(&mut current, &peer, 50, &scope)?;
            assert_eq!(
                (
                    stats.shared_pixels,
                    stats.union_pixels,
                    stats.different_pixels
                ),
                (1, 2, 2)
            );
            assert_eq!(
                (stats.silhouette_iou, stats.mean_rgb_error),
                (Some(0.5), Some(4.))
            );
            assert_eq!(current.get_pixel(0, 0)[1], 20);
            assert_eq!(current.get_pixel(3, 0)[1], 10);
            let _ =
                ViewComparison::split(&mut current, &peer, 101, &scope).expect_err("out of range");
            let _ = ViewComparison::measure(&current, &RgbaImage::new(5, 1), &scope)
                .expect_err("size mismatch");
            scope.request_cancel("stop the comparison");
            let _ = ViewComparison::measure(&current, &peer, &scope).expect_err("cancelled");
            Ok(())
        })
    }
}
