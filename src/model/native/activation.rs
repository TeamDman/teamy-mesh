use super::stream_control::PAGE;
use super::stream_control::POSITIONS;
use eyre::Result;
use eyre::ensure;
use eyre::eyre;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const GPU: Device = Device::Cuda(0);
const WIDTH: i64 = 1536;

/// Check the live range before every transfer and use a short final page.
pub(super) fn ranges(count: i64) -> Result<impl Iterator<Item = (i64, i64)>> {
    ensure!(
        (1..=i64::try_from(POSITIONS)?).contains(&count),
        "Invalid sparse row count"
    );
    let width = i64::try_from(PAGE)?;
    Ok((0..count)
        .step_by(PAGE)
        .map(move |at| (at, width.min(count - at))))
}

/// The residual between high-resolution blocks. A device state stays
/// split along the row dimension. Only explicit synthetic observations
/// and the final prediction can read the retained pages back as one array.
#[derive(Debug)]
pub(super) enum Activation {
    Host(Tensor),
    Device { rows: i64, pages: Vec<Tensor> },
}

impl Activation {
    fn resident(rows: i64, pages: Vec<Tensor>) -> Result<Self> {
        let expected = ranges(rows)?.map(|(_, count)| count);
        ensure!(
            (1..=2).contains(&pages.len())
                && expected.eq(pages
                    .iter()
                    .map(|t| t.size().get(1).copied().unwrap_or_default())),
            "Mismatched high-resolution page lengths"
        );
        for page in &pages {
            let (batch, _, width) = page.size3()?;
            ensure!(
                batch == 1
                    && width == WIDTH
                    && page.device() == GPU
                    && page.f_kind()? == Kind::BFloat16,
                "Invalid resident activation"
            );
        }
        Ok(Self::Device { rows, pages })
    }

    pub(super) fn attention(rows: i64, parts: &[Tensor]) -> Result<Self> {
        let mut pages = Vec::with_capacity(parts.len());
        for part in parts {
            let (batch, heads, count, width) = part.size4()?;
            ensure!(
                batch == 1 && heads == 12 && width == 128 && (1..=8192).contains(&count),
                "Expected a bounded multi-head page"
            );
            pages.push(part.f_transpose(1, 2)?.f_reshape([1, count, WIDTH])?);
        }
        Self::resident(rows, pages)
    }

    pub(super) fn rows(&self) -> Result<i64> {
        match self {
            Self::Host(tensor) => {
                let (batch, rows, _) = tensor.size3()?;
                ensure!(
                    tensor.device() == Device::Cpu && batch == 1,
                    "Unexpected host activation"
                );
                Ok(rows)
            }
            Self::Device { rows, .. } => Ok(*rows),
        }
    }

    pub(super) fn page(&self, start: i64, count: i64) -> Result<Tensor> {
        let width = i64::try_from(PAGE)?;
        let total = self.rows()?;
        ensure!(
            (0..total).contains(&start) && start % width == 0 && count == width.min(total - start),
            "Invalid activation page bounds"
        );
        match self {
            Self::Host(tensor) => Ok(tensor.f_narrow(1, start, count)?.f_to_device(GPU)?),
            Self::Device { pages, .. } => Ok(pages
                .get(usize::try_from(start / width)?)
                .ok_or_else(|| eyre!("Missing activation page"))?
                .shallow_clone()),
        }
    }

    pub(super) fn host(&self, cancel: &CancellationScope) -> Result<Tensor> {
        cancel.bail_if_cancelled()?;
        match self {
            Self::Host(tensor) => Ok(tensor.shallow_clone()),
            Self::Device { pages, .. } => {
                let mut host = Vec::with_capacity(pages.len());
                for page in pages {
                    cancel.bail_if_cancelled()?;
                    host.push(page.f_to_device(Device::Cpu)?);
                }
                Ok(Tensor::f_cat(&host, 1)?)
            }
        }
    }

    pub(super) fn map(
        &self,
        retain: bool,
        cancel: &CancellationScope,
        mut compute: impl FnMut(i64, &Tensor) -> Result<Tensor>,
    ) -> Result<Self> {
        let rows = self.rows()?;
        let mut output = Vec::new();
        for (at, n) in ranges(rows)? {
            cancel.bail_if_cancelled()?;
            let part = self.page(at, n)?;
            let result = compute(at, &part)?;
            ensure!(result.size3()?.1 == n, "Unexpected activation page length");
            output.push(if retain {
                result
            } else {
                result.f_to_device(Device::Cpu)?
            });
        }
        cancel.bail_if_cancelled()?;
        if retain {
            Self::resident(rows, output)
        } else {
            Ok(Self::Host(Tensor::f_cat(&output, 1)?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_missing_pages_and_host_resident_impersonation() -> Result<()> {
        let _ = Activation::resident(0, Vec::new()).expect_err("accepted empty mesh");
        let _ = Activation::resident(8193, Vec::new()).expect_err("accepted missing pages");
        let input = Tensor::f_zeros([1, 1, WIDTH], (Kind::BFloat16, Device::Cpu))?;
        let _ =
            Activation::resident(1, vec![input.shallow_clone()]).expect_err("accepted host page");
        let host = Activation::Host(input);
        let _ = host.page(0, 2).expect_err("oversized page");
        let _ = host.page(1, 1).expect_err("past end");
        Ok(())
    }
}
