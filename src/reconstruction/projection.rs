use super::frame::Frame;
use super::nearest::Nearest;
use super::node::Node;
use super::source::Source;
use eyre::Result;
use eyre::ensure;
use std::array::from_fn;
use teamy_cancellation::CancellationScope;

pub(super) struct Projection<'a> {
    source: &'a Source,
    frame: Option<&'a Frame>,
    faces: Vec<u32>,
    nodes: Vec<Node>,
}

impl<'a> Projection<'a> {
    pub(super) fn new(
        source: &'a Source,
        frame: Option<&'a Frame>,
        mut progress: impl FnMut(usize),
        cancel: &CancellationScope,
    ) -> Result<Self> {
        let mut faces: Vec<_> = (0..u32::try_from(source.mesh.faces.len())?).collect();
        let mut nodes = Vec::new();
        Node::build(
            &source.mesh,
            &mut faces,
            0,
            &mut nodes,
            &mut progress,
            cancel,
        )?;
        Ok(Self {
            source,
            frame,
            faces,
            nodes,
        })
    }

    pub(super) fn closest(&self, point: [f32; 3], cancel: &CancellationScope) -> Result<[f32; 3]> {
        let mut nearest = Nearest::default();
        self.search(0, point, &mut nearest, cancel)?;
        ensure!(nearest.distance2.is_finite(), "No source triangle found");
        Ok(self.projected(&nearest))
    }

    fn projected(&self, nearest: &Nearest) -> [f32; 3] {
        let [first, second, third] = nearest.ids.map(|id| self.source.mesh.points[id as usize]);
        let [a, b, c] = nearest.bary;
        from_fn(|i| first[i] * a + second[i] * b + third[i] * c)
    }

    pub(super) fn sample(&self, point: [f32; 3], cancel: &CancellationScope) -> Result<[f32; 5]> {
        let mut nearest = Nearest::default();
        self.search(0, point, &mut nearest, cancel)?;
        ensure!(
            nearest.distance2.is_finite(),
            "No source triangle found for the texture"
        );
        Ok(self.source.material.sample(nearest.ids, nearest.bary, || {
            let p = self.projected(&nearest);
            self.frame.map_or(p, |frame| frame.world(p))
        }))
    }

    fn search(
        &self,
        id: usize,
        point: [f32; 3],
        nearest: &mut Nearest,
        cancel: &CancellationScope,
    ) -> Result<()> {
        nearest.visits += 1;
        if nearest.visits.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
            ensure!(
                nearest.visits < 65536,
                "Excessively overlapping source triangles"
            );
        }
        let node = &self.nodes[id];
        if let Some(right) = node.right {
            let left = id + 1;
            let first = self.nodes[left].distance2(point);
            let second = self.nodes[right].distance2(point);
            let choices = if first <= second {
                [(left, first), (right, second)]
            } else {
                [(right, second), (left, first)]
            };
            for (index, distance) in choices {
                if distance < nearest.distance2 {
                    self.search(index, point, nearest, cancel)?;
                }
            }
        } else {
            for &index in &self.faces[node.start..node.start + node.count] {
                let ids = self.source.mesh.faces[index as usize];
                nearest.project(point, ids, ids.map(|v| self.source.mesh.points[v as usize]));
            }
        }
        Ok(())
    }
}
