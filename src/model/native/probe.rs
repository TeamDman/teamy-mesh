use crate::file_io;
use eyre::Result;
use eyre::ensure;
use std::collections::BTreeMap;
use std::path::Path;
use std::path::PathBuf;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// Opt-in local sample trace for synthetic numerical diagnosis.
pub(super) struct Probe {
    path: Option<PathBuf>,
    values: BTreeMap<String, Vec<f32>>,
}
impl Probe {
    pub(super) fn new(path: Option<&Path>) -> Result<Self> {
        if let Some(path) = path {
            ensure!(!path.try_exists()?, "Trace file already exists");
        }
        Ok(Self {
            path: path.map(Path::to_path_buf),
            values: BTreeMap::new(),
        })
    }
    pub(super) fn capture(&mut self, key: &str, tensor: &Tensor) -> Result<()> {
        if self.path.is_none() {
            return Ok(());
        }
        let sampled = tensor
            .f_to_kind(Kind::Float)?
            .f_reshape([-1])?
            .f_slice(0, 0, None, 257)?
            .f_contiguous()?;
        let mut values = vec![0_f32; sampled.numel()];
        sampled.f_copy_data(&mut values, sampled.numel())?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "Non-finite feature in {key}"
        );
        self.values.insert(key.to_owned(), values);
        Ok(())
    }
    pub(super) fn save(self, cancel: &CancellationScope) -> Result<()> {
        if let Some(path) = self.path {
            let data = facet_json::to_string(&self.values)?;
            file_io::write_new(&path, data.as_bytes(), cancel)?;
        }
        Ok(())
    }
}
