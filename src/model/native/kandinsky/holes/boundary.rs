//! Only boundary vertices and their local triangle neighborhoods are
//! transferred. Prevent a cap from reusing an interior diagonal or
//! exceeding the downstream reduction fan limit, including shared rims.
use super::super::super::cuda_pass::CudaPass;
use super::super::incidence::FAN_LIMIT;
use super::super::incidence::Incidence;
use super::super::surface::Surface;
use super::caps::Cap;
use eyre::Result;
use eyre::ensure;
use std::collections::BTreeMap;
use std::collections::HashSet;
use tch::Device;
use tch::Tensor;
use teamy_cancellation::CancellationScope;

#[derive(Default)]
struct Vertex {
    position: [f64; 3],
    faces: usize,
}

#[derive(Default)]
pub(super) struct Boundary {
    points: BTreeMap<i32, Vertex>,
    occupied: HashSet<[i32; 2]>,
}

impl Boundary {
    pub(super) fn read(
        mesh: &Surface,
        indices: &Incidence,
        cycles: &[Vec<i32>],
        pass: &CudaPass,
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut result = Self::default();
        for (i, &id) in cycles.iter().flatten().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            result.points.entry(id).or_default();
        }
        let keys = result.points.keys().copied().collect::<Vec<_>>();
        let mut total = 0_usize;
        for group in keys.chunks(16_384) {
            pass.monitor(cancel)?;
            let ids = Tensor::f_from_slice(group)?.f_to_device(Device::Cuda(0))?;
            let xyz = mesh
                .vertices
                .f_index_select(0, &ids)?
                .f_to_device(Device::Cpu)?;
            let mut local = vec![[0_f32; 3]; group.len()];
            xyz.f_copy_data(local.as_flattened_mut(), xyz.numel())?;
            cancel.bail_if_cancelled()?;
            let first = indices
                .starts
                .f_index_select(0, &ids)?
                .f_to_device(Device::Cpu)?;
            let next = ids.f_add_scalar(1)?.f_clamp_max(indices.n - 1)?;
            let last = indices
                .starts
                .f_index_select(0, &next)?
                .f_to_device(Device::Cpu)?;
            let starts = Vec::<i32>::try_from(&first)?;
            let ends = Vec::<i32>::try_from(&last)?;
            let mut rows = Vec::new();
            for (i, &id) in group.iter().enumerate() {
                let end = if i64::from(id) + 1 == indices.n {
                    i32::try_from(indices.m * 3)?
                } else {
                    ends[i]
                };
                let count = usize::try_from(end - starts[i])?;
                total += count;
                ensure!(
                    (1..=FAN_LIMIT).contains(&count) && total <= 8_388_608,
                    "Oversized boundary neighborhood"
                );
                rows.extend(starts[i]..end);
                result.points.insert(
                    id,
                    Vertex {
                        position: local[i].map(f64::from),
                        faces: count,
                    },
                );
            }
            pass.monitor(cancel)?;
            let offsets = Tensor::f_from_slice(&rows)?.f_to_device(Device::Cuda(0))?;
            let incident = indices.incident.f_index_select(0, &offsets)?;
            let triangles = mesh
                .faces
                .f_index_select(0, &incident)?
                .f_to_device(Device::Cpu)?;
            let mut faces = vec![[0_i32; 3]; rows.len()];
            triangles.f_copy_data(faces.as_flattened_mut(), triangles.numel())?;
            let mut offset = 0;
            for (i, &v) in group.iter().enumerate() {
                if i.is_multiple_of(256) {
                    cancel.bail_if_cancelled()?;
                }
                let end = offset + result.points[&v].faces;
                for &w in faces[offset..end].as_flattened() {
                    if v < w && result.points.contains_key(&w) {
                        result.occupied.insert([v, w]);
                    }
                }
                offset = end;
            }
        }
        Ok(result)
    }

    pub(super) fn positions(
        &self,
        ring: &[i32],
        cancel: &CancellationScope,
    ) -> Result<Vec<[f64; 3]>> {
        let mut result = Vec::with_capacity(ring.len());
        for (i, id) in ring.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            result.push(self.points[id].position);
        }
        Ok(result)
    }

    /// Validate an entire patch before committing any changes to the
    /// degree counts or occupied edges of neighboring loops.
    pub(super) fn reserve(
        &mut self,
        ring: &[i32],
        cap: &Cap,
        cancel: &CancellationScope,
    ) -> Result<bool> {
        let size = ring.len();
        let mut added = vec![0_usize; size];
        let mut chords = Vec::new();
        match cap {
            Cap::Fan(_) => {
                if size > FAN_LIMIT {
                    return Ok(false);
                }
                added.fill(2);
            }
            Cap::Projected(faces) | Cap::Balanced(faces) => {
                for (i, tri) in faces.iter().enumerate() {
                    if i.is_multiple_of(4096) {
                        cancel.bail_if_cancelled()?;
                    }
                    for j in 0..3 {
                        let first = tri[j];
                        let second = tri[(j + 1) % 3];
                        added[first] += 1;
                        if first > second
                            || first + 1 == second
                            || (first == 0 && second + 1 == size)
                        {
                            continue;
                        }
                        let (from, to) = (ring[first], ring[second]);
                        let chord = [from.min(to), from.max(to)];
                        if self.occupied.contains(&chord) {
                            return Ok(false);
                        }
                        chords.push(chord);
                    }
                }
            }
        }
        for (i, id) in ring.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            if added[i] + self.points[id].faces > FAN_LIMIT {
                return Ok(false);
            }
        }
        for (i, &id) in ring.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            self.points.entry(id).or_default().faces += added[i];
        }
        self.occupied.extend(chords);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::Boundary;
    use super::Cap;
    use super::FAN_LIMIT;
    use eyre::Result;
    use teamy_cancellation::CancellationToken;

    #[test]
    fn cap_reservation_rejects_conflicts_without_partial_mutation() -> Result<()> {
        CancellationToken::new().with_scope(|cancel| -> Result<()> {
            let ring = [4, 2, 3, 5];
            let mut boundary = Boundary::default();
            for id in ring {
                boundary.points.entry(id).or_default().faces = 2;
            }
            let cap = Cap::Projected(vec![[0, 2, 1], [0, 3, 2]]);
            boundary.points.entry(5).or_default().faces = FAN_LIMIT;
            assert!(!boundary.reserve(&ring, &cap, &cancel)?);
            assert_eq!(boundary.points[&4].faces, 2);
            boundary.points.entry(5).or_default().faces = 1;
            assert!(boundary.reserve(&ring, &cap, &cancel)?);
            assert_eq!(boundary.points[&4].faces, 4);
            assert!(boundary.occupied.contains(&[3, 4]));
            assert!(!boundary.reserve(&ring, &cap, &cancel)?);
            assert_eq!(boundary.points[&4].faces, 4);
            Ok(())
        })
    }
}
