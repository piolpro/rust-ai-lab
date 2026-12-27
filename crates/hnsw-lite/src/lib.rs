//! Lightweight vector similarity search.
//!
//! * [`FlatIndex`] performs an exact brute-force scan.
//! * [`GraphIndex`] is a single-layer navigable small-world (NSW) graph, the
//!   building block behind HNSW, giving approximate nearest-neighbour search.
//!
//! Both support cosine and inner-product (dot) similarity. Scores are
//! similarities, so **higher is better**.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

/// Similarity metric used to rank neighbours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    /// Cosine similarity in `[-1, 1]`. Zero vectors score `0`.
    Cosine,
    /// Raw inner product.
    Dot,
}

/// Errors for invalid index operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexError {
    /// A vector's length does not match the index dimension.
    DimensionMismatch { expected: usize, got: usize },
    /// The dimension must be at least 1.
    ZeroDimension,
    /// A vector contains NaN or infinity.
    NonFiniteValue,
}

impl std::fmt::Display for IndexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IndexError::DimensionMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {expected}, got {got}")
            }
            IndexError::ZeroDimension => write!(f, "dimension must be at least 1"),
            IndexError::NonFiniteValue => write!(f, "vector contains NaN or infinity"),
        }
    }
}

impl std::error::Error for IndexError {}

/// A search result: the stored id and its similarity to the query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Neighbor {
    pub id: u64,
    pub score: f32,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Computes the similarity between two equal-length vectors.
pub fn similarity(metric: Metric, a: &[f32], b: &[f32]) -> f32 {
    match metric {
        Metric::Dot => dot(a, b),
        Metric::Cosine => {
            let denom = dot(a, a).sqrt() * dot(b, b).sqrt();
            if denom == 0.0 {
                0.0
            } else {
                (dot(a, b) / denom).clamp(-1.0, 1.0)
            }
        }
    }
}

fn check_vector(dim: usize, v: &[f32]) -> Result<(), IndexError> {
    if v.len() != dim {
        return Err(IndexError::DimensionMismatch {
            expected: dim,
            got: v.len(),
        });
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(IndexError::NonFiniteValue);
    }
    Ok(())
}

fn check_dim(dim: usize) -> Result<(), IndexError> {
    if dim == 0 {
        Err(IndexError::ZeroDimension)
    } else {
        Ok(())
    }
}

/// Orders by score descending, then id ascending for deterministic ties.
fn rank(a: &Neighbor, b: &Neighbor) -> Ordering {
    b.score
        .partial_cmp(&a.score)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.id.cmp(&b.id))
}

fn top_k(mut hits: Vec<Neighbor>, k: usize) -> Vec<Neighbor> {
    hits.sort_by(rank);
    hits.truncate(k);
    hits
}

/// Exact nearest-neighbour index using a linear scan.
#[derive(Debug, Clone)]
pub struct FlatIndex {
    dim: usize,
    metric: Metric,
    ids: Vec<u64>,
    data: Vec<f32>,
}

impl FlatIndex {
    pub fn new(dim: usize, metric: Metric) -> Result<Self, IndexError> {
        check_dim(dim)?;
        Ok(Self {
            dim,
            metric,
            ids: Vec::new(),
            data: Vec::new(),
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Adds a vector under the given id. Ids need not be unique.
    pub fn add(&mut self, id: u64, vector: &[f32]) -> Result<(), IndexError> {
        check_vector(self.dim, vector)?;
        self.ids.push(id);
        self.data.extend_from_slice(vector);
        Ok(())
    }

    fn vector(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }

    /// Returns the `k` most similar vectors, best first.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<Neighbor>, IndexError> {
        check_vector(self.dim, query)?;
        let hits = (0..self.ids.len())
            .map(|i| Neighbor {
                id: self.ids[i],
                score: similarity(self.metric, query, self.vector(i)),
            })
            .collect();
        Ok(top_k(hits, k))
    }
}

/// Tuning parameters for [`GraphIndex`].
#[derive(Debug, Clone, Copy)]
pub struct GraphParams {
    /// Target number of neighbours per node (at least 2).
    pub m: usize,
    /// Beam width used while inserting.
    pub ef_construction: usize,
    /// Default beam width used while searching.
    pub ef_search: usize,
}

impl Default for GraphParams {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 64,
            ef_search: 32,
        }
    }
}

/// Candidate ordered so the **worst** score is on top of a max-heap.
#[derive(Debug, Clone, Copy)]
struct WorstFirst(Neighbor);

impl PartialEq for WorstFirst {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for WorstFirst {}
impl PartialOrd for WorstFirst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for WorstFirst {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse rank: worse candidates compare greater.
        rank(&self.0, &other.0)
    }
}

/// Candidate ordered so the **best** score is on top of a max-heap.
#[derive(Debug, Clone, Copy)]
struct BestFirst(Neighbor);

impl PartialEq for BestFirst {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for BestFirst {}
impl PartialOrd for BestFirst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BestFirst {
    fn cmp(&self, other: &Self) -> Ordering {
        rank(&other.0, &self.0)
    }
}

/// Approximate nearest-neighbour index based on a navigable small-world graph.
#[derive(Debug, Clone)]
pub struct GraphIndex {
    dim: usize,
    metric: Metric,
    params: GraphParams,
    ids: Vec<u64>,
    vectors: Vec<Vec<f32>>,
    links: Vec<Vec<usize>>,
}

impl GraphIndex {
    pub fn new(dim: usize, metric: Metric, params: GraphParams) -> Result<Self, IndexError> {
        check_dim(dim)?;
        let m = params.m.max(2);
        let params = GraphParams {
            m,
            ef_construction: params.ef_construction.max(m),
            ef_search: params.ef_search.max(1),
        };
        Ok(Self {
            dim,
            metric,
            params,
            ids: Vec::new(),
            vectors: Vec::new(),
            links: Vec::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn params(&self) -> GraphParams {
        self.params
    }

    /// Inserts a vector and connects it to its nearest existing nodes.
    pub fn add(&mut self, id: u64, vector: &[f32]) -> Result<(), IndexError> {
        check_vector(self.dim, vector)?;
        let new_idx = self.ids.len();
        if new_idx > 0 {
            let found = self.beam_search(vector, self.params.ef_construction);
            let selected = self.select_neighbors(found, self.params.m);
            for n in &selected {
                self.links[*n].push(new_idx);
            }
            self.links.push(selected);
        } else {
            self.links.push(Vec::new());
        }
        self.ids.push(id);
        self.vectors.push(vector.to_vec());

        // Prune over-full neighbour lists of the newly linked nodes.
        let max_links = self.params.m * 2;
        let touched: Vec<usize> = self.links[new_idx].clone();
        for n in touched {
            if self.links[n].len() > max_links {
                let candidates: Vec<Neighbor> = self.links[n]
                    .iter()
                    .map(|&j| Neighbor {
                        id: j as u64,
                        score: similarity(self.metric, &self.vectors[n], &self.vectors[j]),
                    })
                    .collect();
                let kept = self.select_neighbors(candidates, max_links);
                self.links[n] = kept;
            }
        }
        Ok(())
    }

    /// Neighbour selection heuristic: prefer candidates that are closer to the
    /// query than to any already selected neighbour, which keeps links diverse.
    /// `candidates` carry internal node indices in `id` and similarity to `query`.
    fn select_neighbors(&self, candidates: Vec<Neighbor>, m: usize) -> Vec<usize> {
        let mut sorted = candidates;
        sorted.sort_by(rank);
        let mut selected: Vec<usize> = Vec::with_capacity(m);
        let mut rejected: Vec<usize> = Vec::new();
        for c in sorted {
            if selected.len() >= m {
                break;
            }
            let idx = c.id as usize;
            let diverse = selected.iter().all(|&s| {
                let between = similarity(self.metric, &self.vectors[idx], &self.vectors[s]);
                c.score >= between
            });
            if diverse {
                selected.push(idx);
            } else {
                rejected.push(idx);
            }
        }
        for idx in rejected {
            if selected.len() >= m {
                break;
            }
            selected.push(idx);
        }
        selected
    }

    /// Beam search returning up to `ef` candidates (internal indices as ids).
    fn beam_search(&self, query: &[f32], ef: usize) -> Vec<Neighbor> {
        let n = self.ids.len();
        if n == 0 {
            return Vec::new();
        }
        let ef = ef.max(1);
        let mut visited: HashSet<usize> = HashSet::new();
        let mut frontier: BinaryHeap<BestFirst> = BinaryHeap::new();
        let mut results: BinaryHeap<WorstFirst> = BinaryHeap::new();

        // Entry points: node 0 plus a few evenly strided nodes for robustness.
        let stride = (n / 4).max(1);
        let mut entries = vec![0usize];
        let mut e = stride;
        while e < n && entries.len() < 4 {
            entries.push(e);
            e += stride;
        }
        for entry in entries {
            if visited.insert(entry) {
                let cand = Neighbor {
                    id: entry as u64,
                    score: similarity(self.metric, query, &self.vectors[entry]),
                };
                frontier.push(BestFirst(cand));
                results.push(WorstFirst(cand));
                if results.len() > ef {
                    results.pop();
                }
            }
        }

        while let Some(BestFirst(current)) = frontier.pop() {
            if results.len() >= ef {
                if let Some(WorstFirst(worst)) = results.peek() {
                    if rank(&current, worst) == Ordering::Greater {
                        break;
                    }
                }
            }
            for &nb in &self.links[current.id as usize] {
                if !visited.insert(nb) {
                    continue;
                }
                let cand = Neighbor {
                    id: nb as u64,
                    score: similarity(self.metric, query, &self.vectors[nb]),
                };
                let accept = results.len() < ef
                    || results
                        .peek()
                        .is_some_and(|WorstFirst(w)| rank(&cand, w) == Ordering::Less);
                if accept {
                    frontier.push(BestFirst(cand));
                    results.push(WorstFirst(cand));
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }
        results.into_iter().map(|w| w.0).collect()
    }

    /// Approximate search with the default `ef_search`.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<Neighbor>, IndexError> {
        self.search_ef(query, k, self.params.ef_search)
    }

    /// Approximate search with an explicit beam width. Returns external ids.
    pub fn search_ef(&self, query: &[f32], k: usize, ef: usize) -> Result<Vec<Neighbor>, IndexError> {
        check_vector(self.dim, query)?;
        let found = self.beam_search(query, ef.max(k));
        let hits = found
            .into_iter()
            .map(|c| Neighbor {
                id: self.ids[c.id as usize],
                score: c.score,
            })
            .collect();
        Ok(top_k(hits, k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic LCG so tests need no external crates.
    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn vector(&mut self, dim: usize) -> Vec<f32> {
            (0..dim).map(|_| self.next_f32()).collect()
        }
    }

    #[test]
    fn similarity_basics() {
        assert!((similarity(Metric::Dot, &[1.0, 2.0], &[3.0, 4.0]) - 11.0).abs() < 1e-6);
        assert!((similarity(Metric::Cosine, &[1.0, 0.0], &[5.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(similarity(Metric::Cosine, &[1.0, 0.0], &[-1.0, 0.0]) + 1.0 < 1e-6);
        assert_eq!(similarity(Metric::Cosine, &[0.0, 0.0], &[1.0, 1.0]), 0.0);
    }

    #[test]
    fn flat_returns_exact_top_k() {
        let mut idx = FlatIndex::new(2, Metric::Dot).unwrap();
        idx.add(10, &[1.0, 0.0]).unwrap();
        idx.add(20, &[0.0, 1.0]).unwrap();
        idx.add(30, &[2.0, 0.0]).unwrap();
        idx.add(40, &[-1.0, 0.0]).unwrap();
        let hits = idx.search(&[1.0, 0.0], 2).unwrap();
        assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>(), vec![30, 10]);
        assert_eq!(idx.len(), 4);
    }

    #[test]
    fn flat_cosine_ignores_magnitude() {
        let mut idx = FlatIndex::new(2, Metric::Cosine).unwrap();
        idx.add(1, &[10.0, 0.0]).unwrap();
        idx.add(2, &[0.1, 0.1]).unwrap();
        let hits = idx.search(&[1.0, 0.0], 1).unwrap();
        assert_eq!(hits[0].id, 1);
    }

    #[test]
    fn rejects_bad_inputs() {
        assert_eq!(FlatIndex::new(0, Metric::Dot).unwrap_err(), IndexError::ZeroDimension);
        let mut idx = FlatIndex::new(3, Metric::Dot).unwrap();
        assert_eq!(
            idx.add(1, &[1.0, 2.0]).unwrap_err(),
            IndexError::DimensionMismatch { expected: 3, got: 2 }
        );
        assert_eq!(idx.add(1, &[1.0, f32::NAN, 0.0]).unwrap_err(), IndexError::NonFiniteValue);
        idx.add(1, &[1.0, 2.0, 3.0]).unwrap();
        assert!(idx.search(&[1.0], 1).is_err());
    }

    #[test]
    fn k_larger_than_index_returns_all() {
        let mut idx = FlatIndex::new(1, Metric::Dot).unwrap();
        idx.add(1, &[1.0]).unwrap();
        assert_eq!(idx.search(&[1.0], 10).unwrap().len(), 1);
        let g = GraphIndex::new(1, Metric::Dot, GraphParams::default()).unwrap();
        assert!(g.search(&[1.0], 3).unwrap().is_empty());
    }

    fn recall_at_k(metric: Metric, k: usize) -> f32 {
        let dim = 16;
        let n = 600;
        let mut rng = Lcg(42);
        let vectors: Vec<Vec<f32>> = (0..n).map(|_| rng.vector(dim)).collect();
        let mut flat = FlatIndex::new(dim, metric).unwrap();
        let mut graph = GraphIndex::new(dim, metric, GraphParams::default()).unwrap();
        for (i, v) in vectors.iter().enumerate() {
            flat.add(i as u64, v).unwrap();
            graph.add(i as u64, v).unwrap();
        }
        let queries = 30;
        let mut hits = 0usize;
        for _ in 0..queries {
            let q = rng.vector(dim);
            let exact: HashSet<u64> = flat.search(&q, k).unwrap().iter().map(|h| h.id).collect();
            let approx = graph.search(&q, k).unwrap();
            assert_eq!(approx.len(), k);
            hits += approx.iter().filter(|h| exact.contains(&h.id)).count();
        }
        hits as f32 / (queries * k) as f32
    }

    #[test]
    fn graph_recall_cosine() {
        let r = recall_at_k(Metric::Cosine, 10);
        assert!(r >= 0.9, "cosine recall@10 too low: {r}");
    }

    #[test]
    fn graph_recall_dot() {
        let r = recall_at_k(Metric::Dot, 10);
        assert!(r >= 0.9, "dot recall@10 too low: {r}");
    }

    #[test]
    fn graph_results_sorted_descending() {
        let mut rng = Lcg(7);
        let mut g = GraphIndex::new(4, Metric::Cosine, GraphParams::default()).unwrap();
        for i in 0..100 {
            g.add(i, &rng.vector(4)).unwrap();
        }
        let hits = g.search(&rng.vector(4), 5).unwrap();
        assert!(hits.windows(2).all(|w| w[0].score >= w[1].score));
    }
}
