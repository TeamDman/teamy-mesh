use super::super::cuda_pass::CudaPass;
use super::super::kandinsky_headroom;
use super::slab::Slab;
use crate::json::Node;
use crate::model::TensorInfo;
use crate::model::index::typed_layout;
use crate::model::kandinsky::Artifact;
use crate::model::kandinsky::Component;
use crate::sdk::Configuration;
use crate::sdk::EtaBasis;
use crate::sdk::Progress;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use facet_value::Value;
use sha2::Digest;
use sha2::Sha256;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::time::Duration;
use std::time::Instant;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

#[derive(Debug)]
pub(super) struct Parameters {
    pub(super) tensors: HashMap<String, Tensor>,
}

impl Parameters {
    fn header(file: &mut File, spec: &Value, key: &str) -> Result<Vec<u8>> {
        let mut count = [0_u8; 8];
        file.read_exact(&mut count)?;
        let header_bytes = usize::try_from(u64::from_le_bytes(count))?;
        ensure!(
            header_bytes == spec.index("header_bytes")? && header_bytes <= 16 * 1024 * 1024,
            "Wrong safetensors header length for {key}"
        );
        let mut header = vec![0; header_bytes];
        file.read_exact(&mut header)?;
        ensure!(
            format!("{:x}", Sha256::digest(&header)) == spec.field("header_sha256")?.string()?,
            "Header mismatch for {key}"
        );
        Ok(header)
    }
    /// Match the texture checkpoint's explicit BF16 loading policy without
    /// retaining a second full-precision copy of a multi-gigabyte shard.
    fn prepare(value: Tensor, component: Component) -> Result<Tensor> {
        if component == Component::Texture {
            ensure!(
                value.kind() == Kind::Float,
                "Expected float32 texture storage"
            );
            return Ok(value.f_to_kind(Kind::BFloat16)?);
        }
        Ok(value)
    }

    fn check_storage(bytes: u64, component: Component) -> Result<()> {
        if cfg!(windows) {
            let resident = if component == Component::Texture {
                bytes.div_ceil(2)
            } else {
                bytes
            };
            kandinsky_headroom(resident.saturating_add(1 << 30))?;
        }
        Ok(())
    }
    pub(super) fn load(
        config: &Configuration,
        component: Component,
        name: &str,
        cancel: &CancellationScope,
        notify: impl FnMut(&Progress),
    ) -> Result<Self> {
        Ok(Self::load_select(config, component, name, cancel, notify, |_| false, None)?.0)
    }
    fn open(
        config: &Configuration,
        key: &str,
        expected: u64,
        component: Component,
    ) -> Result<File> {
        #[cfg(windows)]
        use std::os::windows::fs::OpenOptionsExt;
        Self::check_storage(expected, component)?;
        let mut options = File::options();
        options.read(true);
        // FILE_SHARE_READ. Retain the very handle whose bytes passed the
        // digest, denying new write and delete handles during replay.
        #[cfg(windows)]
        options.share_mode(1);
        let file = options.open(config.kandinsky_path()?.join(key))?;
        ensure!(
            file.metadata()?.len() == expected,
            "The size of {key} differs from the pinned release"
        );
        Ok(file)
    }
    fn dims(item: &TensorInfo) -> Result<Vec<i64>> {
        Ok(item
            .shape
            .iter()
            .copied()
            .map(i64::try_from)
            .collect::<Result<_, _>>()?)
    }
    fn precision(dtype: &str) -> Result<Kind> {
        match dtype {
            "F32" => Ok(Kind::Float),
            "F16" => Ok(Kind::Half),
            _ => Err(eyre!("Unknown checkpoint precision {dtype}")),
        }
    }

    fn receive(
        file: &mut File,
        payload: &mut [u8],
        hash: &mut Sha256,
        progress: &mut Progress,
        clock: &mut (Instant, Duration),
        notify: &mut impl FnMut(&Progress),
        cancel: &CancellationScope,
    ) -> Result<()> {
        for chunk in payload.chunks_mut(1024 * 1024) {
            cancel.bail_if_cancelled()?;
            file.read_exact(chunk)?;
            hash.update(&*chunk);
            progress.bytes_done += u64::try_from(chunk.len())?;
            let elapsed = clock.0.elapsed();
            if elapsed >= clock.1 {
                if cfg!(windows) {
                    kandinsky_headroom(0)?;
                }
                progress.measure(elapsed);
                notify(progress);
                clock.1 = elapsed + Duration::from_millis(500);
            }
        }
        Ok(())
    }

    pub(super) fn load_select(
        config: &Configuration,
        component: Component,
        name: &str,
        cancel: &CancellationScope,
        mut notify: impl FnMut(&Progress),
        defer: impl Fn(&str) -> bool,
        upload: Option<&CudaPass>,
    ) -> Result<(Self, File, Vec<TensorInfo>)> {
        let mut delayed = Vec::new();
        ensure!(
            cfg!(target_endian = "little"),
            "Little-endian weights required"
        );
        cancel.bail_if_cancelled()?;
        let start = Instant::now();
        let file_info = Artifact::pinned()?
            .into_iter()
            .find(|a| a.group == component && a.name == name)
            .ok_or_else(|| eyre!("Unknown checkpoint"))?;
        let pinned: Value =
            facet_json::from_str(include_str!("../../../../reference/kandinsky/headers.json"))?;
        let key = format!("{}/{}", component.name(), name);
        let spec = pinned.field(&key)?;
        let mut file = Self::open(config, &key, file_info.size, component)?;
        let header = Self::header(&mut file, spec, &key)?;
        let header_bytes = header.len();
        let count = u64::try_from(header_bytes)?.to_le_bytes();
        let dtype = spec.field("dtype")?.string()?;
        let kind = Self::precision(dtype)?;
        let mut hash = Sha256::new();
        hash.update(count);
        hash.update(&header);
        let n = usize::try_from(file_info.size)?
            .checked_sub(header_bytes + 8)
            .ok_or_else(|| eyre!("Weight size underflow"))?;
        let table = typed_layout(&header, n, (dtype, kind.elt_size_in_bytes()), cancel)?;
        ensure!(
            table.len() == spec.index("count")?,
            "Unexpected tensor count for {key}"
        );
        let mut progress = Progress {
            bytes_done: u64::try_from(header_bytes + 8)?,
            bytes_total: Some(file_info.size),
            items_total: Some(u64::try_from(table.len())?),
            phase: format!("Loading {key}"),
            eta_basis: EtaBasis::Bytes,
            ..Progress::default()
        };
        let mut tensors = HashMap::with_capacity(table.len());
        let mut storage = Vec::new();
        let mut clock = (start, Duration::from_millis(500));
        notify(&progress);
        let mut slab = upload
            .map(|pass| Slab::allocate(pass, &table, component, kind, &defer, cancel))
            .transpose()?;
        for mut item in table {
            cancel.bail_if_cancelled()?;
            ensure!(
                item.length > 0 && item.length <= 512 * 1024 * 1024,
                "Unexpected tensor size"
            );
            if storage.len() < item.length {
                storage = vec![0_u8; item.length];
            }
            let payload = &mut storage[..item.length];
            Self::receive(
                &mut file,
                payload,
                &mut hash,
                &mut progress,
                &mut clock,
                &mut notify,
                cancel,
            )?;
            // typed_layout checked the exact dimension product and element size.
            progress.items_done += 1;
            if defer(&item.name) {
                ensure!(
                    component == Component::Texture && kind == Kind::Float && cfg!(windows),
                    "Unsupported deferred parameters"
                );
                item.offset += header_bytes + 8;
                delayed.push(item);
                continue;
            }
            let tensor = Tensor::f_from_data_size(payload, &Self::dims(&item)?, kind)?;
            let tensor = Self::prepare(tensor, component)?;
            let ready = if let Some(packed) = &mut slab {
                packed.upload(&tensor, cancel)?
            } else {
                tensor
            };
            ensure!(
                tensors.insert(item.name, ready).is_none(),
                "Duplicate tensor name"
            );
        }
        ensure!(
            file.read(&mut [0_u8; 1])? == 0 && format!("{:x}", hash.finalize()) == file_info.sha256,
            "SHA-256 mismatch for {key}"
        );
        if let Some(packed) = slab {
            packed.verify(cancel)?;
        }
        progress.measure(start.elapsed());
        notify(&progress);
        cancel.bail_if_cancelled()?;
        Ok((Self { tensors }, file, delayed))
    }

    pub(super) fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| eyre!("Missing Kandinsky tensor {name}"))
    }

    #[cfg(mesh_cuda_warp)]
    pub(super) fn geometry(
        config: &Configuration,
        name: &str,
        cancel: &CancellationScope,
        notify: impl FnMut(&Progress),
        pass: &CudaPass,
    ) -> Result<Self> {
        Ok(Self::load_select(
            config,
            Component::Geometry,
            name,
            cancel,
            notify,
            |_| false,
            Some(pass),
        )?
        .0)
    }

    pub(super) fn place(&mut self, pass: &CudaPass, cancel: &CancellationScope) -> Result<()> {
        pass.before("Kandinsky parameter transfer", cancel)?;
        for (i, tensor) in self.tensors.values_mut().enumerate() {
            pass.monitor(cancel)?;
            *tensor = tensor.f_to_device(Device::Cuda(0))?;
            if i.is_multiple_of(32) {
                pass.block(cancel)?;
            }
        }
        pass.block(cancel)
    }

    pub(super) fn linear(&self, x: &Tensor, name: &str, bias: bool, kind: Kind) -> Result<Tensor> {
        let w = self.get(&format!("{name}.weight"))?.f_to_kind(kind)?;
        let b = if bias {
            Some(self.get(&format!("{name}.bias"))?.f_to_kind(kind)?)
        } else {
            None
        };
        Ok(x.f_to_kind(kind)?.f_linear(&w, b.as_ref())?)
    }

    pub(super) fn norm(&self, x: &Tensor, name: &str, width: i64, eps: f64) -> Result<Tensor> {
        let w = self.get(&format!("{name}.weight"))?;
        let b = self.get(&format!("{name}.bias"))?;
        Ok(x.f_layer_norm([width], Some(w), Some(b), eps, false)?)
    }
}
