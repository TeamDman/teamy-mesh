//! Balanced directed boundaries use a deterministic Euler walk. Conflicting
//! winding falls back to undirected edges, oriented by the incident majority.
use eyre::Result;
use eyre::ensure;
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::HashSet;
use teamy_cancellation::CancellationScope;

type Edge = [i32; 2];

// Record a cycle only when a real edge closes the current path. A dead
// end at an odd-degree junction is left unresolved, without joining the
// two sides of the missing edge or losing another valid cycle.

fn walk(edges: &[Edge], directed: bool, cancel: &CancellationScope) -> Result<Vec<Vec<i32>>> {
    let mut graph = BTreeMap::<i32, Vec<(i32, usize)>>::new();
    for (idx, &[a, b]) in edges.iter().enumerate() {
        if idx.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        graph.entry(a).or_default().push((b, idx));
        if !directed {
            graph.entry(b).or_default().push((a, idx));
        }
    }
    for (index, dest) in graph.values_mut().enumerate() {
        if index.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(dest.len() <= 512, "Unexpected boundary valence");
        dest.sort_unstable_by(|a, b| b.cmp(a));
    }
    let mut used = vec![false; edges.len()];
    let mut loops = Vec::new();
    for root in graph.keys().copied().collect::<Vec<_>>() {
        cancel.bail_if_cancelled()?;
        if graph[&root].is_empty() {
            continue;
        }
        let mut stack = vec![root];
        let mut active = HashMap::from([(root, 0_usize)]);
        let mut visits = 0_usize;
        while let Some(&v) = stack.last() {
            visits += 1;
            if visits.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let next = graph.get_mut(&v).and_then(|adj| {
                while let Some((dst, index)) = adj.pop() {
                    if !used[index] {
                        used[index] = true;
                        return Some(dst);
                    }
                }
                None
            });
            let Some(dst) = next else {
                active.remove(&v);
                stack.pop();
                continue;
            };
            if let Some(&start) = active.get(&dst) {
                if stack.len() >= start + 3 {
                    loops.push(stack[start..].to_vec());
                }
                for (i, removed) in stack.drain(start + 1..).enumerate() {
                    if i.is_multiple_of(4096) {
                        cancel.bail_if_cancelled()?;
                    }
                    active.remove(&removed);
                }
            } else {
                active.insert(dst, stack.len());
                stack.push(dst);
            }
        }
    }
    Ok(loops)
}

pub(super) fn cycles(edges: &[Edge], cancel: &CancellationScope) -> Result<Vec<Vec<i32>>> {
    let mut degrees = HashMap::<i32, i32>::new();
    let mut original = HashSet::new();
    for (i, &[a, b]) in edges.iter().enumerate() {
        if i.is_multiple_of(4096) {
            cancel.bail_if_cancelled()?;
        }
        ensure!(
            a >= 0 && b >= 0 && a != b && !original.contains(&[b, a]) && original.insert([a, b]),
            "Invalid boundary edge"
        );
        *degrees.entry(a).or_default() += 1;
        *degrees.entry(b).or_default() -= 1;
    }
    let directed = degrees.values().all(|&d| d == 0);
    let mut loops = walk(edges, directed, cancel)?;
    if directed && loops.iter().map(Vec::len).sum::<usize>() != edges.len() {
        loops = walk(edges, false, cancel)?;
    }
    let mut covered = HashSet::new();
    let mut result = Vec::new();
    for mut ring in loops {
        cancel.bail_if_cancelled()?;
        let mut direct = 0_usize;
        for (i, &v) in ring.iter().enumerate() {
            if i.is_multiple_of(4096) {
                cancel.bail_if_cancelled()?;
            }
            let w = ring[(i + 1) % ring.len()];
            if original.contains(&[v, w]) {
                direct += 1;
            } else {
                ensure!(original.contains(&[w, v]), "Invalid boundary walk");
            }
            ensure!(
                covered.insert([v.min(w), v.max(w)]),
                "Overlapping boundary cycles"
            );
        }
        if direct * 2 < ring.len() {
            ring[1..].reverse();
        }
        result.push(ring);
    }
    Ok(result)
}
