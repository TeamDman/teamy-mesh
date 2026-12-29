//! Guarded weight-free diagnostic for the recorded caddy partition.
//! Tetrahedra and cut graph links use one-based neighbors and zero exterior.
use super::trace_part::TracePart;
use super::trace_set::TraceSet;
use eyre::Result;
use eyre::ensure;
use teamy_cancellation::CancellationScope;

pub(super) const NAMES: [&str; 10] = [
    "partition-frame",
    "shell-points",
    "shell-closest",
    "tet-sites",
    "tet-cells-indices",
    "tet-neighbors-indices",
    "tet-flags",
    "cut-neighbors-indices",
    "cut-capacity",
    "cut-terminals",
];
const START: usize = 20;
const PITCH: f32 = 131. / 16_384.;

pub(crate) struct SolidObservation {
    pub(crate) native_delaunay: bool,
    pub(crate) samples: usize,
    pub(crate) shell: Vec<[f32; 3]>,
    pub(crate) closest: Vec<[f32; 3]>,
    pub(crate) sites: Vec<[f64; 3]>,
    pub(crate) cells: Vec<[u32; 4]>,
    pub(crate) neighbors: Vec<[u32; 4]>,
    /// Shell mask, exterior mask, final solid label and distance at centroid.
    pub(crate) flags: Vec<[f32; 4]>,
    pub(crate) links: Vec<[u32; 4]>,
    pub(crate) capacity: Vec<[f32; 4]>,
    pub(crate) terminals: Vec<[f32; 3]>,
}

fn decode<T: Copy, const N: usize, const B: usize>(
    bytes: &[u8],
    convert: fn([u8; B]) -> T,
    cancel: &CancellationScope,
) -> Result<Vec<[T; N]>> {
    let (words, rest) = bytes.as_chunks::<B>();
    let (rows, tail) = words.as_chunks::<N>();
    ensure!(rest.is_empty() && tail.is_empty(), "Partial solid row");
    let mut values = Vec::with_capacity(rows.len());
    for (i, &row) in rows.iter().enumerate() {
        if i.is_multiple_of(8192) {
            cancel.bail_if_cancelled()?;
        }
        values.push(row.map(convert));
    }
    Ok(values)
}

pub(super) fn check(
    set: &TraceSet,
    part: &TracePart,
    data: &[u8],
    index: usize,
    cancel: &CancellationScope,
) -> Result<()> {
    let cols = if matches!(index, 1 | 2 | 3 | 9) { 3 } else { 4 };
    let rows = part.shape[0];
    let (dtype, width) = match index {
        3 => ("torch.float64", 8),
        4 | 5 | 7 => ("torch.int32", 4),
        _ => ("torch.float32", 4),
    };
    ensure!(
        (1..=1_000_000).contains(&rows)
            && part.shape == [rows, cols]
            && part.size == rows * cols * width
            && part.dtype == dtype,
        "Invalid partition shape in {}",
        part.name
    );
    let prior = match index {
        2 => Some(1),
        5 | 6 => Some(4),
        8 | 9 => Some(7),
        _ => None,
    };
    if let Some(earlier) = prior {
        ensure!(
            rows == set.part(START + earlier).shape[0],
            "Inconsistent partition lengths"
        );
    }
    match index {
        0 => ensure!(rows == 1, "Expected one partition frame"),
        3 => {
            ensure!(rows <= 200_000, "Unexpected tetrahedral site count");
            for chunk in data.chunks(64 * 1024) {
                cancel.bail_if_cancelled()?;
                ensure!(
                    chunk
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .all(|w| f64::from_le_bytes(*w).abs() <= 1.0e6),
                    "Invalid site coordinate"
                );
            }
        }
        4 | 5 | 7 => {}
        _ => {
            for chunk in data.chunks(64 * 1024) {
                cancel.bail_if_cancelled()?;
                ensure!(
                    chunk.as_chunks::<4>().0.iter().all(|w| {
                        let value = f32::from_le_bytes(*w);
                        if index <= 2 {
                            value.abs() <= 2.
                        } else {
                            (0.0..=1.0e16).contains(&value)
                        }
                    }),
                    "Invalid partition observation"
                );
            }
        }
    }
    Ok(())
}

pub(super) fn binary(v: f32) -> bool {
    matches!(v.to_bits(), 0 | 0x3f80_0000)
}

impl SolidObservation {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Positive integral site count bounded by 200000 before conversion"
    )]
    pub(super) fn read(set: &TraceSet, cancel: &CancellationScope) -> Result<Self> {
        ensure!(
            set.partition && set.complete(),
            "Expected a partition replay"
        );
        let [eps, fill, samples, kitchen] =
            decode::<f32, 4, 4>(set.bytes(20), f32::from_le_bytes, cancel)?[0];
        ensure!(
            eps.to_bits() == PITCH.to_bits()
                && fill.to_bits() == 20_f32.to_bits()
                && binary(kitchen)
                && (4.0..=200_000.).contains(&samples)
                && samples.fract() == 0.,
            "Unexpected solid partition recipe"
        );
        let result = Self {
            native_delaunay: kitchen != 0.,
            samples: samples as usize,
            shell: decode(set.bytes(21), f32::from_le_bytes, cancel)?,
            closest: decode(set.bytes(22), f32::from_le_bytes, cancel)?,
            sites: decode(set.bytes(23), f64::from_le_bytes, cancel)?,
            cells: decode(set.bytes(24), u32::from_le_bytes, cancel)?,
            neighbors: decode(set.bytes(25), u32::from_le_bytes, cancel)?,
            flags: decode(set.bytes(26), f32::from_le_bytes, cancel)?,
            links: decode(set.bytes(27), u32::from_le_bytes, cancel)?,
            capacity: decode(set.bytes(28), f32::from_le_bytes, cancel)?,
            terminals: decode(set.bytes(29), f32::from_le_bytes, cancel)?,
        };
        result.validate(cancel)?;
        Ok(result)
    }
    fn validate(&self, cancel: &CancellationScope) -> Result<()> {
        ensure!(
            self.samples <= self.sites.len() && self.samples <= self.shell.len(),
            "Unexpected number of sites"
        );
        let mut free = 0;
        for (i, &corners) in self.cells.iter().enumerate() {
            if i.is_multiple_of(2048) {
                cancel.bail_if_cancelled()?;
            }
            let mut distinct = corners;
            distinct.sort_unstable();
            ensure!(
                (distinct[3] as usize) < self.sites.len()
                    && distinct.windows(2).all(|w| w[0] != w[1]),
                "Invalid tetrahedron"
            );
            let neighbors = self.neighbors[i];
            for (slot, &v) in neighbors.iter().enumerate() {
                if v == 0 {
                    continue;
                }
                let id = v as usize - 1;
                ensure!(
                    id < self.cells.len()
                        && id != i
                        && !neighbors[..slot].contains(&v)
                        && self.neighbors[id]
                            .iter()
                            .any(|&back| back as usize == i + 1),
                    "Invalid tetrahedral adjacency"
                );
                for (k, &vertex) in corners.iter().enumerate() {
                    ensure!(
                        self.cells[id].contains(&vertex) == (k != slot),
                        "Unexpected face opposite the tetrahedral vertex"
                    );
                }
            }
            let [shell, outside, solid, distance] = self.flags[i];
            let exterior = if self.native_delaunay {
                corners.iter().any(|&v| v as usize >= self.samples)
            } else {
                neighbors.contains(&0)
            };
            ensure!(
                [shell, outside, solid].into_iter().all(binary)
                    && (outside != 0.) == exterior
                    && (shell != 0.) == (distance < PITCH * 0.95),
                "Partition labels disagree with observations"
            );
            if shell != 0. || exterior {
                ensure!(
                    (solid != 0.) == (shell != 0.),
                    "Fixed partition label changed"
                );
            } else {
                ensure!(
                    free < self.links.len() && self.terminals[free][2].to_bits() == solid.to_bits(),
                    "Invalid free label"
                );
                free += 1;
            }
        }
        ensure!(free == self.links.len(), "Unexpected free cell count");
        for (i, links) in self.links.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            for (slot, &edge) in links.iter().enumerate() {
                if edge == 0 {
                    ensure!(self.capacity[i][slot] == 0., "Cut cost without link");
                } else {
                    let id = edge as usize - 1;
                    ensure!(
                        id < free
                            && id != i
                            && !links[..slot].contains(&edge)
                            && self.links[id].iter().any(|&back| back as usize == i + 1),
                        "Unexpected graph link"
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use teamy_cancellation::CancellationToken;

    // A central tetrahedron with a separate outer neighbor on each face.
    fn central_cell() -> SolidObservation {
        let sites = vec![
            [0., 0., 0.],
            [0.1, 0., 0.],
            [0., 0.1, 0.],
            [0., 0., 0.1],
            [0.1; 3],
            [-0.1, 0., 0.],
            [0., -0.1, 0.],
            [0., 0., -0.1],
        ];
        SolidObservation {
            native_delaunay: false,
            samples: sites.len(),
            shell: vec![[0.; 3]; sites.len()],
            closest: vec![[0.; 3]; sites.len()],
            sites,
            cells: vec![
                [0, 1, 2, 3],
                [4, 1, 2, 3],
                [0, 5, 2, 3],
                [0, 1, 6, 3],
                [0, 1, 2, 7],
            ],
            neighbors: vec![
                [2, 3, 4, 5],
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            flags: vec![
                [0., 0., 0., 0.03],
                [1., 1., 1., 0.],
                [0., 1., 0., 0.03],
                [0., 1., 0., 0.03],
                [0., 1., 0., 0.03],
            ],
            links: vec![[0; 4]],
            capacity: vec![[0.; 4]],
            terminals: vec![[0.01, 0.315, 0.]],
        }
    }
    #[test]
    fn rejects_inconsistent_labels_links_costs_and_neighbors() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            central_cell().validate(&cancel)?;
            let corruptions: [fn(&mut SolidObservation); 10] = [
                |data| data.cells[1][0] = 2,
                |data| data.cells[2][1] = u32::MAX,
                |data| data.neighbors[0].swap(2, 3),
                |data| data.neighbors[0][0] = 0,
                |data| data.flags[1][2] = 0.,
                |data| data.flags[2][3] = 0.,
                |data| data.terminals[0][2] = 1.,
                |data| data.capacity[0][2] = 1.,
                |data| data.links[0][0] = 1,
                |data| data.flags[0][1] = 1.,
            ];
            for change in corruptions {
                let mut invalid = central_cell();
                change(&mut invalid);
                let _ = invalid
                    .validate(&cancel)
                    .expect_err("malformed observation");
            }
            cancel.request_cancel("stop solid observation");
            let _ = central_cell()
                .validate(&cancel)
                .expect_err("cancel before checking links");
            Ok(())
        })
    }

    #[test]
    fn rejects_partial_binary_rows() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let bytes = [0_u8; 16];
            let read = |count| decode::<u32, 4, 4>(&bytes[..count], u32::from_le_bytes, &cancel);
            assert_eq!(read(16)?, [[0; 4]]);
            for partial in 1..16 {
                let _ = read(partial).expect_err("partial row");
            }
            Ok(())
        })
    }
}
