use super::attention::attend;
use super::attention::attend_full;
use crate::model::Attention;
use crate::model::StructureEvaluation;
use eyre::Result;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

/// Owned by one complete flow pass. The optional kernel is never selected
/// automatically or shared across device contexts.
pub(super) enum FlowAttention {
    Chunked,
    Full,
    #[cfg(mesh_cuda_warp)]
    Warp(super::warp::Warp),
}

impl FlowAttention {
    pub(super) fn select(
        evaluation: Option<StructureEvaluation>,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        cancel.bail_if_cancelled()?;
        match evaluation {
            Some(StructureEvaluation::FullAttention) => Ok(Self::Full),
            Some(mode) if mode.uses_warp() => {
                #[cfg(mesh_cuda_warp)]
                {
                    let kernel = super::warp::Warp::open(cancel)?.for_stream(evaluation);
                    kernel.verify(cancel)?;
                    Ok(Self::Warp(kernel))
                }
                #[cfg(not(mesh_cuda_warp))]
                eyre::bail!("Select the optional kernel at build time");
            }
            _ => Ok(Self::Chunked),
        }
    }

    pub(super) fn apply(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        cancel: &CancellationScope,
    ) -> Result<(Tensor, Option<&'static str>)> {
        cancel.bail_if_cancelled()?;
        Ok(match self {
            Self::Chunked => (attend(Attention::Sdpa, q, k, v, cancel)?, None),
            Self::Full => {
                let (output, backend) = attend_full(q, k, v, cancel)?;
                (output, Some(backend))
            }
            #[cfg(mesh_cuda_warp)]
            Self::Warp(kernel) => (kernel.run([q, k, v], 21, cancel)?, Some("warp-21")),
        })
    }

    #[cfg(mesh_cuda_warp)]
    pub(super) fn close(self) -> Result<()> {
        if let Self::Warp(kernel) = self {
            return kernel.close();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn existing_modes_keep_their_backend_and_cancellation_precedes_device_open() -> Result<()> {
        CancellationToken::new().with_scope(|scope| -> Result<()> {
            for mode in [
                None,
                Some(StructureEvaluation::Paired),
                Some(StructureEvaluation::CudaClock),
            ] {
                assert!(matches!(
                    FlowAttention::select(mode, &scope)?,
                    FlowAttention::Chunked
                ));
            }
            assert!(matches!(
                FlowAttention::select(Some(StructureEvaluation::FullAttention), &scope)?,
                FlowAttention::Full
            ));
            for mode in [
                StructureEvaluation::Warp,
                StructureEvaluation::WarpMlp,
                StructureEvaluation::WarpEuler,
                StructureEvaluation::WarpSpatial,
                StructureEvaluation::WarpFrequency,
            ] {
                assert!(mode.pairs_branches() && mode.uses_warp());
            }
            scope.request_cancel("before device");
            assert!(FlowAttention::select(Some(StructureEvaluation::Warp), &scope).is_err());
            Ok(())
        })
    }
}
