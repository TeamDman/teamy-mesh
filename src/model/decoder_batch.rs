#[cfg(feature = "native-encoder")]
use crate::model::DecodeTarget;
#[cfg(feature = "native-encoder")]
use crate::sdk::Backend;
use arbitrary::Arbitrary;
use facet::Facet;

/// Controls for the BF16 sparse decoder. The reference
/// chooses its convolution batch from available memory. Each of the observed
/// caddy runs had enough free memory to reach its 512 MiB maximum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet, Arbitrary)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum DecoderBatch {
    /// Gather up to 512 MiB per convolution. Keep the original MLP pages.
    Gather,
    /// As Gather, with 16,384-row residual projections.
    Wide,
    /// Keep 16,384 rows for the final MLP tile by adding zero rows.
    Fixed,
    /// Keep complete residual matrices up to 128 Mi BF16 elements.
    Matrix,
    /// Also project each complete child score grid and final output grid.
    Grid,
}

#[cfg(feature = "native-encoder")]
impl DecoderBatch {
    pub(crate) const fn worker(backend: Backend, target: DecodeTarget) -> Option<Self> {
        if backend.bf16_vae() && !matches!(target, DecodeTarget::Cascade) {
            Some(Self::Grid)
        } else {
            None
        }
    }

    pub(crate) const fn gather_rows(channels: i64) -> i64 {
        // BF16 features and a 3 x 3 x 3 neighborhood. Channel counts come
        // from the verified decoder widths and are checked before use.
        (512 << 20) / (27 * channels * 2)
    }

    pub(crate) const fn residual_rows(self, width: i64) -> i64 {
        match self {
            Self::Gather => 1024,
            Self::Wide | Self::Fixed => 16_384,
            Self::Matrix | Self::Grid => (128 << 20) / width,
        }
    }

    pub(crate) const fn row_limit(self) -> i64 {
        match self {
            Self::Matrix => self.residual_rows(128),
            Self::Grid => (448 << 20) / (64 * 2),
            _ => Self::gather_rows(64),
        }
    }

    pub(crate) const fn pad_final(self, rows: i64, count: i64) -> i64 {
        if matches!(self, Self::Fixed) && rows > 16_384 {
            16_384 - count
        } else {
            0
        }
    }
}

#[cfg(all(feature = "native-encoder", test))]
mod tests {
    use super::*;

    #[test]
    fn only_bf16_vae_details_use_the_whole_grid_profile() {
        for target in [DecodeTarget::Surface, DecodeTarget::Texture] {
            assert_eq!(
                DecoderBatch::worker(Backend::NativeCudaBf16Vae, target),
                Some(DecoderBatch::Grid)
            );
            assert_eq!(DecoderBatch::worker(Backend::NativeCudaBf16, target), None);
        }
        assert_eq!(
            DecoderBatch::worker(Backend::NativeCudaBf16Vae, DecodeTarget::Cascade),
            None
        );
    }

    #[test]
    fn convolution_tiles_round_down_to_the_last_complete_row() {
        for (width, count) in [
            (1024, 9_709),
            (512, 19_418),
            (256, 38_836),
            (128, 77_672),
            (64, 155_344),
        ] {
            assert_eq!(DecoderBatch::gather_rows(width), count);
            assert!(count * width * 54 <= (512 << 20));
            assert!((count + 1) * width * 54 > (512 << 20));
        }
        assert_eq!(DecoderBatch::Gather.residual_rows(1024), 1024);
        assert_eq!(DecoderBatch::Wide.residual_rows(256), 16_384);
    }

    #[test]
    fn padded_rows_preserve_short_grids_and_whole_tiles() {
        let fixed = DecoderBatch::Fixed;
        assert_eq!(fixed.pad_final(13_469, 13_469), 0);
        assert_eq!(fixed.pad_final(217_154, 16_384), 0);
        assert_eq!(fixed.pad_final(217_154, 4_162), 12_222);
        assert_eq!(DecoderBatch::Wide.pad_final(217_154, 4_162), 0);
        assert_eq!(fixed.row_limit(), 155_344);
        assert_eq!(DecoderBatch::Grid.row_limit() * 64 * 2, 448 << 20);
        for width in [128, 256, 512, 1024] {
            let matrix = DecoderBatch::Matrix;
            assert_eq!(matrix.residual_rows(width) * width * 2, 256 << 20);
            assert!(matrix.row_limit() >= matrix.residual_rows(width));
        }
    }
}
