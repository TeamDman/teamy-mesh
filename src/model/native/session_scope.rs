//! Only a call dispatched under the live, recursively owned GPU mutex
//! can advance the allocation limit from one completed pass to another.
use crate::sdk::NativeStage;
use eyre::Result;
use eyre::ensure;
use std::cell::Cell;

thread_local! {
    static ACTIVE:Cell<Option<NativeStage>>=const{Cell::new(None)};
}

struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        ACTIVE.set(None);
    }
}

pub(super) fn run<T>(stage: NativeStage, dispatch: impl FnOnce() -> Result<T>) -> Result<T> {
    ensure!(
        stage != NativeStage::Pipeline && ACTIVE.get().is_none(),
        "Invalid nested CUDA dispatch"
    );
    ACTIVE.set(Some(stage));
    let _restore = Reset;
    dispatch()
}

pub(super) fn active(stage: NativeStage) -> Result<bool> {
    let Some(current) = ACTIVE.get() else {
        return Ok(false);
    };
    ensure!(
        current == stage,
        "CUDA allocation belongs to a different session stage"
    );
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_stage_only_and_clear_after_failure() -> Result<()> {
        let stage = NativeStage::Dino;
        assert!(!active(stage)?);
        run(stage, || {
            assert!(active(stage)?);
            let _ = run(NativeStage::Structure, || Ok(())).expect_err("nested owner");
            assert!(active(stage)?);
            let _ = active(NativeStage::DecodeSurface).expect_err("stage changed");
            Ok(())
        })?;
        let _ = run(NativeStage::Texture, || active(stage)).expect_err("wrong session stage");
        assert!(!active(stage)?);
        let _ = run(NativeStage::Pipeline, || Ok(())).expect_err("not one model");
        Ok(())
    }
}
