use facet::Facet;

/// Device storage for streamed, high-resolution self-attention.
/// The same warp reduction, precision and global softmax apply to all layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Facet)]
#[repr(u8)]
#[facet(rename_all = "kebab-case")]
pub enum AttentionLayout {
    /// Query, key and value pages in device memory.
    Qkv,
    /// Also keep the hidden state on the device between layers.
    Residual,
    /// Residual storage and tensor-core lane order for key and value pairs.
    Packed,
    /// Packed key and value pairs with independent guarded query pages in one grid.
    Batched,
}

impl AttentionLayout {
    #[must_use]
    pub const fn keeps_residual(self) -> bool {
        matches!(self, Self::Residual | Self::Packed | Self::Batched)
    }
}
