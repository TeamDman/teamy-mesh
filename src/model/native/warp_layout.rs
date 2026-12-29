//! Transpose one verified, zero-padded tile page into the order its
//! tensor-core lanes read. Each consecutive group of four BF16 values
//! contains the low and high fragment for one lane.

use eyre::Result;
use eyre::ensure;
use tch::Tensor;

pub(super) fn fragments(key: &Tensor, value: &Tensor) -> Result<(Tensor, Tensor)> {
    let (batch, heads, rows, width) = key.size4()?;
    ensure!(
        batch == 1
            && heads == 3
            && (32..=8192).contains(&rows)
            && rows % 32 == 0
            && width == 128
            && value.size() == key.size()
            && key.f_kind()? == value.f_kind()?
            && key.device() == value.device(),
        "Invalid paired key/value tile"
    );
    let tiles = rows / 32;
    let flat = [batch, heads, rows, width];
    // K order within each tile is channel part, key group, lane,
    // fragment and member of the bfloat16 pair.
    let k = key
        .f_reshape([heads, tiles, 4, 8, 8, 2, 4, 2])?
        .f_permute([0, 1, 4, 2, 3, 6, 5, 7])?
        .f_contiguous()?
        .f_view(flat)?;
    // V swaps the key and channel axes of the operand.
    let v = value
        .f_reshape([heads, tiles, 2, 2, 4, 2, 16, 8])?
        .f_permute([0, 1, 2, 6, 7, 4, 3, 5])?
        .f_contiguous()?
        .f_view(flat)?;
    Ok((k, v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;
    use tch::Kind;

    #[test]
    fn every_packed_lane_gets_the_original_two_words_in_both_tiles() -> Result<()> {
        let rows = 64_usize;
        let sample = Tensor::f_arange(3 * 64 * 128, (Kind::Int64, Device::Cpu))?
            .f_reshape([1, 3, 64, 128])?;
        let (key, value) = fragments(&sample, &sample)?;
        let keys = Vec::<i64>::try_from(key.f_view([-1])?)?;
        let values = Vec::<i64>::try_from(value.f_view([-1])?)?;
        for (at, (&k, &v)) in keys.iter().zip(&values).enumerate() {
            let segment = at / 4096;
            let head = segment / 2;
            let tile = segment % 2;
            let lane = (at / 4) % 32;
            let part = (at / 128) % 32;
            let offset = 8 * ((at / 2) % 2) + 2 * (lane % 4) + at % 2;
            let k_row = tile * 32 + (part % 4) * 8 + lane / 4;
            let k_col = (part / 4) * 16 + offset;
            let v_row = tile * 32 + (part / 16) * 16 + offset;
            let v_col = (part % 16) * 8 + lane / 4;
            assert_eq!(usize::try_from(k)?, (head * rows + k_row) * 128 + k_col);
            assert_eq!(usize::try_from(v)?, (head * rows + v_row) * 128 + v_col);
        }
        let short = sample.f_narrow(2, 0, 63)?;
        let _ = fragments(&short, &short).expect_err("tile needs padding");
        let _ = fragments(&sample, &short).expect_err("inconsistent page");
        Ok(())
    }
}
