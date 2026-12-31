use super::super::cuda_pass::CudaPass;
use super::surface::Surface;
use eyre::Result;
use eyre::ensure;
use facet::Facet;
use sha2::Digest;
use sha2::Sha256;
use tch::Device;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// Checksums in decoder coordinates before the export axis permutation.
#[derive(Debug, Clone, Facet)]
pub struct ReductionDigest {
    pub round: u32,
    pub vertices: i64,
    pub faces: i64,
    pub vertices_sha256: String,
    pub faces_sha256: String,
}

impl ReductionDigest {
    pub(super) fn measure(
        round: u32,
        mesh: &Surface,
        pass: &CudaPass,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let digest = |values: &Tensor| -> Result<String> {
            let (n, d) = values.size2()?;
            ensure!(
                d == 3 && values.kind().elt_size_in_bytes() == 4,
                "Unexpected reduction layout"
            );
            let mut hash = Sha256::new();
            let mut data = Vec::new();
            for start in (0..n).step_by(262_144) {
                pass.monitor(cancel)?;
                let count = (n - start).min(262_144);
                let batch = values
                    .f_narrow(0, start, count)?
                    .f_to_device(Device::Cpu)?
                    .f_contiguous()?;
                data.resize(batch.numel() * 4, 0u8);
                batch.f_copy_data_u8(&mut data, batch.numel())?;
                hash.update(&data);
            }
            Ok(format!("{:x}", hash.finalize()))
        };
        Ok(Self {
            round,
            vertices: mesh.vertices.size2()?.0,
            faces: mesh.faces.size2()?.0,
            vertices_sha256: digest(&mesh.vertices)?,
            faces_sha256: digest(&mesh.faces)?,
        })
    }
}
