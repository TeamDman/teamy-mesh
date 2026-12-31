use super::lattice::Lattice;
use eyre::Result;
use eyre::ensure;
use tch::Device;
use tch::Kind;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

const DEPTH: usize = 16;
const NODES: usize = (1 << (DEPTH + 1)) - 1;

pub(super) struct CoarseTree {
    pub(super) bounds: Tensor,
    pub(super) order: Tensor,
}

fn unpack(key: i32) -> [i32; 3] {
    [key >> 18, (key >> 9) & 511, key & 511]
}
fn pack(p: [i32; 3]) -> i32 {
    (p[0] << 18) | (p[1] << 9) | p[2]
}
fn include(low: &mut [i32; 3], high: &mut [i32; 3], p: [i32; 3]) {
    for i in 0..3 {
        low[i] = low[i].min(p[i]);
        high[i] = high[i].max(p[i]);
    }
}

fn spread(value: i32, lo: i32, hi: i32) -> Result<i64> {
    let unit = f32::from(i16::try_from(value - lo)?) / f32::from(i16::try_from((hi - lo).max(1))?);
    let m = (unit * 1024.).round_ties_even().clamp(0., 1023.);
    // At most ten significant bits. Conversion is exact in this range.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "The rounded value lies in 0..=1023"
    )]
    let n = m as i64;
    Ok((0..10).fold(0, |bits, i| bits | (((n >> i) & 1) << (3 * i))))
}

// A radix tree truncated to depth 16 has exactly the same leaves as
// stopping the original full tree traversal there. Keep the packed key
// as the secondary sort index so that even coincident Morton cells agree.
fn partition(
    nodes: &mut [[i32; 4]],
    keys: &[i32],
    codes: &[i64],
    first: usize,
    index: usize,
    cancel: &CancellationScope,
) -> Result<()> {
    if index.is_multiple_of(512) {
        cancel.bail_if_cancelled()?;
    }
    let mut low = [511; 3];
    let mut high = [0; 3];
    let left = 2 * index + 1;
    if left >= nodes.len() || codes.len() == 1 {
        for &v in codes {
            let i = usize::try_from(v & 0xffff_ffff)?;
            include(&mut low, &mut high, unpack(keys[i]));
        }
    } else {
        let bit = 1_i64 << (63 - (codes[0] ^ codes[codes.len() - 1]).leading_zeros());
        let cut = codes.partition_point(|v| v & bit == 0);
        ensure!(cut > 0 && cut < codes.len(), "Invalid Morton split");
        partition(nodes, keys, &codes[..cut], first, left, cancel)?;
        partition(nodes, keys, &codes[cut..], first + cut, left + 1, cancel)?;
        for child in &nodes[left..=left + 1] {
            include(&mut low, &mut high, unpack(child[2]));
            include(&mut low, &mut high, unpack(child[3]));
        }
    }
    nodes[index] = [
        i32::try_from(first)?,
        i32::try_from(first + codes.len())?,
        pack(low),
        pack(high),
    ];
    Ok(())
}

impl CoarseTree {
    pub(super) fn build(grid: &Lattice, cancel: &CancellationScope) -> Result<Self> {
        let n = usize::try_from(grid.point_keys.size1()?)?;
        ensure!(
            grid.side == 512 && (16..=12_000_000).contains(&n),
            "Invalid coarse support"
        );
        let mut keys = vec![0_i32; n];
        grid.point_keys
            .f_to_device(Device::Cpu)?
            .f_copy_data(&mut keys, n)?;
        let mut low = [511; 3];
        let mut high = [0; 3];
        for chunk in keys.chunks(65536) {
            cancel.bail_if_cancelled()?;
            for &p in chunk {
                include(&mut low, &mut high, unpack(p));
            }
        }
        let mut table = [[0_i64; 512]; 3];
        for (a, row) in table.iter_mut().enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v = spread(i32::try_from(i)?, low[a], high[a])? << (32 + a);
            }
        }
        let mut codes = Vec::with_capacity(n);
        for (i, &v) in keys.iter().enumerate() {
            if i.is_multiple_of(65536) {
                cancel.bail_if_cancelled()?;
            }
            let [x, y, z] = unpack(v);
            let bits = table[0][usize::try_from(x)?]
                | table[1][usize::try_from(y)?]
                | table[2][usize::try_from(z)?];
            codes.push(bits | i64::try_from(i)?);
        }
        let (sorted, order) = Tensor::f_from_slice(&codes)?
            .f_to_device(Device::Cuda(0))?
            .f_sort(0, false)?;
        sorted
            .f_to_device(Device::Cpu)?
            .f_copy_data(&mut codes, n)?;
        let mut nodes = vec![[0_i32; 4]; NODES];
        partition(&mut nodes, &keys, &codes, 0, 0, cancel)?;
        let bounds = Tensor::f_from_slice(nodes.as_flattened())?
            .f_view([-1, 4])?
            .f_to_device(Device::Cuda(0))?;
        Ok(Self {
            bounds,
            order: order.f_to_kind(Kind::Int)?,
        })
    }
}
