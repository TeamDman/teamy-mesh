//! A page layout changes storage and indexing only. Keep the numerical
//! evaluation in the checkpoint unchanged for cold recovery.
use super::session_scope;
use crate::model::SampleCheckpoint;
use crate::model::Stage;
use crate::model::StructureEvaluation;
use crate::sdk::AttentionLayout;
use eyre::Result;

pub(super) struct PagePlan {
    pub kernel: Option<StructureEvaluation>,
    pub layout: Option<AttentionLayout>,
}

impl PagePlan {
    pub(super) fn for_checkpoint(state: &SampleCheckpoint) -> Result<Self> {
        Self::select(state.stage, state.format, state.evaluation)
    }

    fn select(stage: Stage, format: u32, mode: Option<StructureEvaluation>) -> Result<Self> {
        let mut choice = Self {
            kernel: mode,
            layout: None,
        };
        let Some(evaluation) = mode else {
            return Ok(choice);
        };
        if !matches!(stage, Stage::Shape1024 | Stage::Texture) || !evaluation.cache_qkv(format) {
            return Ok(choice);
        }
        let supervised = format == StructureEvaluation::BF16_VAE_FORMAT
            && evaluation == StructureEvaluation::WarpFixedFma
            && session_scope::active(stage.into())?;
        // A session can group independent query pages. The checkpoint keeps
        // the logical v6 recipe so a retry uses the original arithmetic.
        let kernel = if supervised {
            StructureEvaluation::WarpBatchedFma
        } else {
            evaluation
        };
        choice.kernel = Some(kernel);
        choice.layout = Some(match kernel {
            StructureEvaluation::WarpBatchedFma => AttentionLayout::Batched,
            StructureEvaluation::WarpPackedFma => AttentionLayout::Packed,
            _ if kernel.cache_residual(format) => AttentionLayout::Residual,
            _ => AttentionLayout::Qkv,
        });
        Ok(choice)
    }

    pub(super) fn residual(&self) -> bool {
        self.layout.is_some_and(AttentionLayout::keeps_residual)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::StructureEvaluation as Eval;
    use crate::sdk::NativeStage;

    #[test]
    fn supervised_storage_does_not_change_legacy_or_standalone_evaluation() -> Result<()> {
        let high = Stage::Shape1024;
        let fixed = Some(Eval::WarpFixedFma);
        for (mode, expected) in [
            (Eval::WarpCachedFma, AttentionLayout::Qkv),
            (Eval::WarpDeviceFma, AttentionLayout::Residual),
            (Eval::WarpPackedFma, AttentionLayout::Packed),
            (Eval::WarpBatchedFma, AttentionLayout::Batched),
        ] {
            let plan = PagePlan::select(high, 3, Some(mode))?;
            assert_eq!(plan.kernel, Some(mode));
            assert_eq!(plan.layout, Some(expected));
        }
        let standard = || PagePlan::select(high, Eval::BF16_VAE_FORMAT, fixed);
        assert_eq!(standard()?.layout, Some(AttentionLayout::Qkv));
        session_scope::run(NativeStage::Shape1024, || {
            let current = standard()?;
            assert!(current.residual());
            assert_eq!(current.kernel, Some(Eval::WarpBatchedFma));
            assert_eq!(current.layout, Some(AttentionLayout::Batched));
            let packed = PagePlan::select(high, 3, Some(Eval::WarpPackedFma))?;
            assert_eq!(packed.kernel, Some(Eval::WarpPackedFma));
            assert_eq!(packed.layout, Some(AttentionLayout::Packed));
            assert_eq!(
                PagePlan::select(high, Eval::BF16_FORMAT, fixed)?.layout,
                None
            );
            assert_eq!(
                PagePlan::select(Stage::Shape512, 6, Some(Eval::WarpSpatialFma))?.layout,
                None
            );
            assert!(PagePlan::select(Stage::Texture, Eval::BF16_VAE_FORMAT, fixed).is_err());
            Ok(())
        })?;
        session_scope::run(NativeStage::Texture, || {
            let current = PagePlan::select(Stage::Texture, Eval::BF16_VAE_FORMAT, fixed)?;
            assert_eq!(current.kernel, Some(Eval::WarpBatchedFma));
            assert_eq!(current.layout, Some(AttentionLayout::Batched));
            Ok(())
        })?;
        assert_eq!(standard()?.layout, Some(AttentionLayout::Qkv));
        Ok(())
    }
}
