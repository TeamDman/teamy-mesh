use super::dual::Dual;
use super::guide::Guide;
use crate::file_io;
use crate::model::DecodeReport;
use crate::model::DecodeTarget;
use eyre::Result;
use eyre::ensure;
use sha2::Digest;
use sha2::Sha256;
use std::fs;
use std::path::Path;
use teamy_cancellation::CancellationScope;

pub(super) enum Decoded {
    Cascade(Vec<u8>),
    Surface(Dual, Guide),
    Texture(Vec<f32>),
}

fn names(target: DecodeTarget) -> &'static [&'static str] {
    match target {
        DecodeTarget::Cascade => &["occupancy-64.u8"],
        DecodeTarget::Surface => &["vertices.f32", "triangles.u32", "subdivisions.bin"],
        DecodeTarget::Texture => &["materials.f32"],
    }
}

pub(super) fn check_output(target: DecodeTarget, folder: &Path) -> Result<()> {
    ensure!(
        !folder.try_exists()? || folder.is_dir(),
        "Expected an output directory"
    );
    for &name in names(target).iter().chain(["decode.json"].iter()) {
        ensure!(
            !folder.join(name).try_exists()?,
            "Output {name} already exists. Choose another directory"
        );
    }
    Ok(())
}

impl Decoded {
    pub(super) fn save(self, report: &mut DecodeReport, cancel: &CancellationScope) -> Result<()> {
        let folder = report.output.clone();
        fs::create_dir_all(&folder)?;
        let files = names(report.target);
        let mut emit = |key: &str, bytes: &[u8]| -> Result<()> {
            cancel.bail_if_cancelled()?;
            file_io::write_new(&folder.join(key), bytes, cancel)?;
            report
                .files
                .insert(key.to_owned(), format!("{:x}", Sha256::digest(bytes)));
            report.progress.bytes_done += u64::try_from(bytes.len())?;
            Ok(())
        };
        match self {
            Self::Cascade(mask) => {
                report.output_cells = mask.iter().filter(|&&v| v != 0).count();
                ensure!(
                    report.output_cells > 0 && report.output_cells <= 32768,
                    "Degenerate upsampled grid"
                );
                emit(files[0], &mask)?;
            }
            Self::Surface(surface, guide) => {
                report.output_cells = surface.positions.len();
                report.triangles = Some(surface.faces.len());
                let vertices = pack(
                    surface.positions.into_iter().flatten(),
                    f32::to_le_bytes,
                    cancel,
                )?;
                emit(files[0], &vertices)?;
                drop(vertices);
                let faces = pack(
                    surface.faces.into_iter().flatten(),
                    u32::to_le_bytes,
                    cancel,
                )?;
                emit(files[1], &faces)?;
                drop(faces);
                let bits = guide.encode(&report.occupancy_sha256)?;
                emit(files[2], &bits)?;
                report.guide_sha256 = Some(format!("{:x}", Sha256::digest(&bits)));
            }
            Self::Texture(terms) => {
                ensure!(
                    terms.iter().all(|value| value.is_finite()),
                    "Non-finite decoded material"
                );
                report.output_cells = terms.len() / 6;
                emit(
                    files[0],
                    &pack(terms.into_iter(), f32::to_le_bytes, cancel)?,
                )?;
            }
        }
        report.progress.bytes_total = Some(report.progress.bytes_done);
        Ok(())
    }
}

fn pack<T>(
    iter: impl Iterator<Item = T>,
    le: fn(T) -> [u8; 4],
    cancel: &CancellationScope,
) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(iter.size_hint().0.saturating_mul(4))?;
    for (i, v) in iter.enumerate() {
        if i % 32768 == 0 {
            cancel.bail_if_cancelled()?;
        }
        bytes.extend(le(v));
    }
    Ok(bytes)
}
