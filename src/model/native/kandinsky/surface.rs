use super::RepairReport;
use super::SurfaceReport;
use super::TensorInfo;
use crate::asset::Asset;
use crate::file_io;
use crate::model::kandinsky::Flow;
use eyre::Result;
use eyre::ensure;
use std::path::Path;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

pub(super) struct Surface {
    pub(super) vertices: Tensor,
    pub(super) faces: Tensor,
    pub(super) crossings: i64,
    pub(super) exposed: i64,
    pub(super) repair: Option<RepairReport>,
}

impl Surface {
    // Training axes are YZX in the glTF export frame. The cyclic
    // permutation preserves handedness and each face's winding.
    pub(super) fn geometry(
        vertices: &Tensor,
        faces: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<Vec<u8>> {
        let (n, cols) = vertices.size2()?;
        let (m, arity) = faces.size2()?;
        ensure!(
            cols == 3 && arity == 3 && (3..=2_000_000).contains(&n) && (1..=2_000_000).contains(&m),
            "Unsupported GLB geometry"
        );
        let mut points = vec![[0_f32; 3]; usize::try_from(n)?];
        let mut ids = vec![[0_i32; 3]; usize::try_from(m)?];
        vertices
            .f_to_device(Device::Cpu)?
            .f_contiguous()?
            .f_copy_data(points.as_flattened_mut(), vertices.numel())?;
        faces
            .f_to_device(Device::Cpu)?
            .f_contiguous()?
            .f_copy_data(ids.as_flattened_mut(), faces.numel())?;
        for (i, p) in points.iter_mut().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            *p = [p[1], p[2], p[0]];
        }
        let mut indices = Vec::with_capacity(ids.len());
        for (i, face) in ids.into_iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            indices.push(face.map(i32::cast_unsigned));
        }
        Asset::encode_geometry(&points, &indices, cancel)
    }
    pub(super) fn write_tensor(
        path: &Path,
        name: &str,
        data: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<TensorInfo> {
        let (rows, channels) = data.size2()?;
        ensure!(
            channels == 3 && (1..=60_000_000).contains(&rows),
            "Invalid triangle surface shape"
        );
        let dtype = match data.kind() {
            Kind::Int => "torch.int32",
            Kind::Float => "torch.float32",
            _ => {
                eyre::bail!("Unexpected surface format");
            }
        };
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(12 * usize::try_from(rows)?)?;
        for start in (0..rows).step_by(262_144) {
            cancel.bail_if_cancelled()?;
            let count = (rows - start).min(262_144);
            let slice = data
                .f_narrow(0, start, count)?
                .f_to_device(Device::Cpu)?
                .f_contiguous()?;
            let offset = bytes.len();
            bytes.resize(offset + slice.numel() * 4, 0);
            slice.f_copy_data_u8(&mut bytes[offset..], slice.numel())?;
        }
        let info = TensorInfo {
            shape: data.size(),
            dtype: dtype.into(),
            sha256: file_io::digest(&bytes, cancel)?,
        };
        file_io::write_new(&path.join(format!("{name}.bin")), &bytes, cancel)?;
        file_io::write_new(
            &path.join(format!("{name}.json")),
            facet_json::to_string(&info)?.as_bytes(),
            cancel,
        )?;
        Ok(info)
    }

    pub(super) fn write(
        &self,
        stage: Flow,
        dest: &Path,
        cancel: &CancellationScope,
    ) -> Result<SurfaceReport> {
        let name = stage.name();
        let vertices =
            Self::write_tensor(dest, &format!("{name}_vertices"), &self.vertices, cancel)?;
        let faces = Self::write_tensor(dest, &format!("{name}_faces"), &self.faces, cancel)?;
        Ok(SurfaceReport {
            crossings: self.crossings,
            exposed: self.exposed,
            repair: self.repair.clone(),
            vertices,
            faces,
        })
    }
}
