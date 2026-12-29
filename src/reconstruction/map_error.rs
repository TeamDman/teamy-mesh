use facet::Facet;

/// Absolute byte errors in the embedded base color (RGB), metallic and
/// roughness maps, in that order. Material factors are not applied.
#[derive(Clone, Debug, Default, PartialEq, Facet)]
pub struct MapError {
    pub texels: u64,
    pub identical: u64,
    pub differing_channels: [u64; 5],
    pub peak: [u8; 5],
    pub mean_absolute: [f64; 5],
}

impl MapError {
    pub(super) fn compare(&mut self, before: [u8; 5], after: [u8; 5]) {
        self.texels += 1;
        self.identical += u64::from(before == after);
        for (k, (left, right)) in before.into_iter().zip(after).enumerate() {
            let error = left.abs_diff(right);
            self.differing_channels[k] += u64::from(error > 0);
            self.peak[k] = self.peak[k].max(error);
            self.mean_absolute[k] += f64::from(error);
        }
    }

    #[expect(clippy::cast_precision_loss, reason = "At most 4096 squared texels")]
    pub(super) fn finish(&mut self) {
        if self.texels > 0 {
            for value in &mut self.mean_absolute {
                *value /= self.texels as f64;
            }
        }
    }
}
