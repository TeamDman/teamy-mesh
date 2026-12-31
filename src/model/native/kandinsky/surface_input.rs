use super::TensorInfo;
use super::surface::Surface;
use crate::file_io;
use crate::model::kandinsky::Flow;
use eyre::Result;
use eyre::ensure;
use std::path::Path;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

impl Surface {
    pub(super) fn from_files(path: &Path, stage: Flow, cancel: &CancellationScope) -> Result<Self> {
        let name = stage.name();
        let limit = match stage {
            Flow::Coarse => 6_000_000,
            Flow::Detail => 30_000_000,
        };
        let (_, vertices) = TensorInfo::read(
            path,
            &format!("{name}_vertices"),
            &[-1, 3],
            3 * limit,
            cancel,
        )?;
        let n = vertices.size2()?.0;
        ensure!(
            n > 4 && vertices.f_abs()?.f_max()?.f_double_value(&[])? <= 1.,
            "Invalid model vertices"
        );
        let bytes = file_io::read_limited(&path.join(format!("{name}_faces.json")), 4096, cancel)?;
        let info: TensorInfo = facet_json::from_slice(&bytes)?;
        let [m, 3] = info.shape[..] else {
            eyre::bail!("Expected triangle indices");
        };
        ensure!(
            (4..=i64::try_from(limit * 2)?).contains(&m) && info.dtype == "torch.int32",
            "Invalid surface triangles"
        );
        let len = usize::try_from(m)? * 12;
        let data = file_io::read_limited(&path.join(format!("{name}_faces.bin")), len, cancel)?;
        ensure!(
            data.len() == len && file_io::digest(&data, cancel)? == info.sha256,
            "Corrupt surface triangles"
        );
        let faces = Tensor::f_from_data_size(&data, &[m, 3], Kind::Int)?;
        ensure!(
            faces.f_min()?.f_int64_value(&[])? >= 0 && faces.f_max()?.f_int64_value(&[])? < n,
            "Invalid surface indices"
        );
        Ok(Self {
            vertices,
            faces,
            crossings: 0,
            exposed: 0,
            repair: None,
        })
    }
    pub(super) fn upload(&self) -> Result<Self> {
        Ok(Self {
            vertices: self.vertices.f_to_device(Device::Cuda(0))?,
            faces: self.faces.f_to_device(Device::Cuda(0))?,
            crossings: self.crossings,
            exposed: self.exposed,
            repair: self.repair.clone(),
        })
    }
}
