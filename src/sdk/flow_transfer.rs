use facet::Facet;

/// Measured I/O for one Turbo sampler in a supervised CUDA session.
/// Host bytes are parameters parked for later passes at upload completion.
/// The current pass's upload is already part of the CUDA allocator peak.
#[derive(Clone, Copy, Debug, Facet, PartialEq, Eq)]
pub struct FlowTransfer {
    /// Includes the header. Zero means the session consumed already verified tensors.
    pub file_read_bytes: u64,
    pub uploaded_bytes: u64,
    pub uploaded_tensors: u32,
    pub retained_host_bytes: u64,
}

impl FlowTransfer {
    pub(crate) const FILE: u64 = 10_338_297_744;
    pub(crate) const STRUCTURE: u64 = 2_584_359_952;
    pub(crate) const SHAPE: u64 = 2_584_507_456;
    pub(crate) const TEXTURE: u64 = 2_584_605_760;

    pub(crate) fn valid(self, stage: &str) -> bool {
        // Payload sizes come from the verified Turbo header. A partial
        // retry can skip any completed prefix. A pressure release drops
        // every remaining tensor as one unit.
        let (upload, pending) = match stage {
            "Structure" => (Self::STRUCTURE, Self::SHAPE * 2 + Self::TEXTURE),
            "Shape512" => (Self::SHAPE, Self::SHAPE + Self::TEXTURE),
            "Shape1024" => (Self::SHAPE, Self::TEXTURE),
            "Texture" => (Self::TEXTURE, 0),
            _ => return false,
        };
        self.uploaded_tensors == 640
            && self.uploaded_bytes == upload
            && matches!(self.file_read_bytes, 0 | Self::FILE)
            && (stage != "Structure" || self.file_read_bytes == Self::FILE)
            && (self.retained_host_bytes == 0
                || (self.retained_host_bytes == pending
                    && (stage == "Structure" || self.file_read_bytes == 0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_verified_turbo_upload_accounts_for_the_complete_payload_once() {
        assert_eq!(
            317_120 + FlowTransfer::STRUCTURE + FlowTransfer::SHAPE * 2 + FlowTransfer::TEXTURE,
            FlowTransfer::FILE
        );
        let mut t = FlowTransfer {
            file_read_bytes: FlowTransfer::FILE,
            uploaded_bytes: FlowTransfer::STRUCTURE,
            uploaded_tensors: 640,
            retained_host_bytes: FlowTransfer::SHAPE * 2 + FlowTransfer::TEXTURE,
        };
        assert!(t.valid("Structure"));
        t.file_read_bytes = 0;
        assert!(!t.valid("Structure"));
        t.uploaded_bytes = FlowTransfer::SHAPE;
        assert!(!t.valid("Shape512"));
        t.retained_host_bytes = FlowTransfer::SHAPE + FlowTransfer::TEXTURE;
        assert!(t.valid("Shape512"));
        t.retained_host_bytes = FlowTransfer::TEXTURE;
        assert!(t.valid("Shape1024"));
        t.file_read_bytes = FlowTransfer::FILE;
        assert!(!t.valid("Shape1024"));
        t.retained_host_bytes = 0;
        assert!(t.valid("Shape1024"));
        t.uploaded_bytes = FlowTransfer::TEXTURE;
        assert!(t.valid("Texture"));
        t.file_read_bytes = 0;
        assert!(t.valid("Texture"));
        assert!(!t.valid("DecodeTexture"));
        t.uploaded_tensors -= 1;
        assert!(!t.valid("Texture"));
    }
}
