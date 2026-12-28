use super::Role;
use super::TensorInfo;
use super::WeightReport;
use crate::json::Node;
use crate::sdk::Configuration;
use crate::sdk::Progress;
use eyre::Result;
use eyre::WrapErr;
use eyre::ensure;
use eyre::eyre;
use facet_value::Value;
use sha2::Digest;
use sha2::Sha256;
use std::fs::File;
use std::io::Read;
use std::time::Duration;
use std::time::Instant;
use teamy_cancellation::CancellationScope;

/// An open file and one validated tensor map. The file is never opened a second
/// time between digesting, reading the payload and constructing native weights.
pub(super) struct Index {
    file: File,
    digest: Sha256,
    report: WeightReport,
    table: Vec<TensorInfo>,
    start: Instant,
}

fn layout(
    header: &[u8],
    bytes: usize,
    role: Role,
    cancel: &CancellationScope,
) -> Result<Vec<TensorInfo>> {
    ensure!(
        header.first() == Some(&b'{'),
        "Missing safetensors dictionary"
    );
    let root: Value = facet_json::from_slice(header)?;
    let fields = root
        .as_object()
        .ok_or_else(|| eyre!("Missing tensor map"))?;
    let (dtype, unit) = role.storage();
    let mut tensors = Vec::new();
    for (key, value) in fields {
        cancel.bail_if_cancelled()?;
        if key.as_str() == "__metadata__" {
            continue;
        }
        ensure!(
            value.field("dtype")?.string()? == dtype,
            "Unexpected dtype for {}",
            key.as_str()
        );
        let shape = value
            .field("shape")?
            .list()?
            .iter()
            .map(Node::uint)
            .collect::<Result<Vec<_>>>()?;
        let length = shape
            .iter()
            .try_fold(unit, |size, &dim| size.checked_mul(dim))
            .ok_or_else(|| eyre!("Tensor shape overflow"))?;
        let offsets = value.field("data_offsets")?.list()?;
        ensure!(offsets.len() == 2, "Expected paired data offsets");
        let offset = offsets[0].uint()?;
        let end = offsets[1].uint()?;
        ensure!(
            end <= bytes && end.checked_sub(offset) == Some(length),
            "Invalid tensor bounds for {}",
            key.as_str()
        );
        tensors.push(TensorInfo {
            name: key.as_str().to_owned(),
            offset,
            length,
            shape,
        });
    }
    tensors.sort_unstable_by_key(|item| (item.offset, item.length));
    let mut position = 0;
    for item in &tensors {
        ensure!(
            item.offset == position,
            "Tensor gap or overlap at {}",
            item.name
        );
        position += item.length;
    }
    ensure!(
        position == bytes,
        "Unindexed bytes at the end of tensor data"
    );
    Ok(tensors)
}

impl Index {
    pub(super) fn open(
        config: &Configuration,
        role: Role,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        let start = Instant::now();
        let manifest: Value = facet_json::from_str(include_str!("../../reference/weights.json"))?;
        let spec = manifest.field(role.name())?;
        let mut file = File::open(config.selected(role.name()))
            .wrap_err_with(|| format!("Opening the local {} cache", role.name()))?;
        let meta = file.metadata()?;
        let file_bytes = meta.len();
        ensure!(
            meta.is_file() && file_bytes == u64::try_from(spec.index("size")?)?,
            "Unexpected {} file length",
            role.name()
        );
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let header_size = u64::from_le_bytes(prefix);
        // Verify tensor dimensions and offsets against the known local header BEFORE
        // accepting their allocation sizes or crossing into a native tensor library.
        let manifest: Value =
            facet_json::from_str(include_str!("../../reference/weight-headers.json"))?;
        let header = manifest.field(role.name())?;
        ensure!(
            header_size == u64::try_from(header.index("bytes")?)? && header_size + 8 <= file_bytes,
            "Unexpected {} header length",
            role.name()
        );
        let header_bytes = header_size + 8;
        let mut bytes = vec![0; usize::try_from(header_size)?];
        file.read_exact(&mut bytes)?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes)) == header.field("sha256")?.string()?,
            "{} header differs from the pinned checkpoint",
            role.name()
        );
        let data_size = file_bytes - header_bytes;
        let table = layout(&bytes, usize::try_from(data_size)?, role, cancel)?;
        ensure!(
            table.len() == role.tensor_count(),
            "Unexpected {} tensor count ({})",
            role.name(),
            table.len()
        );
        let mut digest = Sha256::new();
        digest.update(prefix);
        digest.update(bytes);
        let mut progress = Progress {
            bytes_done: header_bytes,
            bytes_total: Some(file_bytes),
            items_done: 0,
            items_total: Some(u64::try_from(table.len())?),
            phase: "header checked".into(),
            ..Progress::default()
        };
        progress.measure(start.elapsed());
        let (dtype, width) = role.storage();
        let report = WeightReport {
            role,
            repository: spec.field("repo")?.string()?.into(),
            revision: spec.field("revision")?.string()?.into(),
            expected_sha256: spec.field("sha256")?.string()?.into(),
            verified_sha256: None,
            file_bytes,
            header_bytes,
            tensors: table.len(),
            elements: data_size / u64::try_from(width)?,
            dtype: dtype.into(),
            selected: Vec::new(),
            progress,
        };
        Ok(Self {
            file,
            digest,
            report,
            table,
            start,
        })
    }

    fn select(&mut self, prefix: Option<&str>) {
        if let Some(filter) = prefix {
            self.report.selected = self
                .table
                .iter()
                .filter(|item| item.name.starts_with(filter))
                .cloned()
                .collect();
        }
    }

    /// Visit each tensor on the original descriptor, retaining one tensor at a time
    /// only for a caller that explicitly wants to consume its values.
    pub(super) fn stream(
        mut self,
        cancel: &CancellationScope,
        observe: &mut impl FnMut(&Progress),
        prefix: &str,
        mut consume: Option<&mut TensorVisitor<'_>>,
    ) -> Result<WeightReport> {
        let mut scratch = vec![0; 256 * 1024];
        let mut tensor = Vec::new();
        let mut last = Instant::now();
        let progress = &mut self.report.progress;
        progress.phase = "checking weights".into();
        observe(progress);
        for info in &self.table {
            cancel.bail_if_cancelled()?;
            let mut remaining = info.length;
            let selected = consume.is_some() && info.name.starts_with(prefix);
            if selected {
                tensor.clear();
                tensor.try_reserve(info.length)?;
            }
            while remaining > 0 {
                cancel.bail_if_cancelled()?;
                let count = remaining.min(scratch.len());
                let chunk = &mut scratch[..count];
                self.file.read_exact(chunk)?;
                self.digest.update(&*chunk);
                if selected {
                    tensor.extend_from_slice(chunk);
                }
                remaining -= count;
                progress.bytes_done += u64::try_from(count)?;
                if last.elapsed() >= Duration::from_millis(750) {
                    progress.measure(self.start.elapsed());
                    progress.eta_seconds = progress.bytes_per_second.map(|rate| {
                        let bytes = self.report.file_bytes.saturating_sub(progress.bytes_done);
                        byte_seconds(bytes, rate)
                    });
                    observe(progress);
                    last = Instant::now();
                }
            }
            if selected && let Some(visitor) = consume.as_mut() {
                visitor(info, &tensor)?;
            }
            progress.items_done += 1;
        }
        ensure!(
            self.file.read(&mut scratch[..1])? == 0,
            "Weight file grew during verification"
        );
        let sha = format!("{:x}", self.digest.finalize());
        ensure!(
            sha == self.report.expected_sha256,
            "{} digest differs from the qualified local revision",
            self.report.role.name()
        );
        self.report.verified_sha256 = Some(sha);
        progress.phase = "verified".into();
        progress.measure(self.start.elapsed());
        observe(progress);
        Ok(self.report)
    }
}

pub(super) type TensorVisitor<'a> = dyn FnMut(&TensorInfo, &[u8]) -> Result<()> + 'a;
#[expect(
    clippy::cast_precision_loss,
    reason = "A display estimate only. The exact counter is preserved as u64."
)]
fn byte_seconds(bytes: u64, rate: f64) -> f64 {
    bytes as f64 / rate
}

/// Inspect a native header and optionally verify every byte. Neither mode loads a GPU.
/// Prefix selection is explicit so callers do not receive thousands of rows by default.
///
/// # Errors
/// Reports missing files, incompatible headers, a failed requested digest or cancellation.
pub fn inspect(
    config: &Configuration,
    role: Role,
    prefix: Option<&str>,
    verify: bool,
    mut observe: impl FnMut(&Progress),
    cancel: &CancellationScope,
) -> Result<WeightReport> {
    let mut index = Index::open(config, role, cancel)?;
    index.select(prefix);
    if verify {
        index.stream(cancel, &mut observe, "", None)
    } else {
        observe(&index.report.progress);
        Ok(index.report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;
    #[test]
    fn rejects_bad_offsets_overflows_and_wrong_types() {
        CancellationToken::new().with_scope(|scope|->Result<()>{
            let good=r#"{"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"b":{"dtype":"F32","shape":[1],"data_offsets":[24,28]}}"#;
            assert_eq!(layout(good.as_bytes(),28,Role::Dino,&scope)?.len(),2);
            for text in [good.replace("24,28","20,24"),good.replace("24,28","25,29"),good.replace("F32","BF16"),good.replace("2,3","18446744073709551615,3"),good.replace("2,3","2,4")]{
                let _=layout(text.as_bytes(),28,Role::Dino,&scope).expect_err("incoherent model");
            }
            Ok(())
        }).unwrap();
    }
}
