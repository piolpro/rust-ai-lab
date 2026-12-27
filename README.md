# rust-ai-lab

Daily Rust AI engineering monorepo — self-contained AI/ML crates built and maintained in pure Rust.

Each day adds three small, dependency-free crates under [`crates/`](crates/). Every crate ships with unit tests and is checked with Clippy in CI.

## Crates

| Crate | Category | Description | Path |
| --- | --- | --- | --- |
| `bpe-tokenizer` | Tokenization | Minimal byte-level BPE tokenizer with deterministic training, `encode`, `decode`, and vocabulary export. | [`crates/bpe-tokenizer`](crates/bpe-tokenizer) |
| `hnsw-lite` | Vector search | Cosine and dot-product nearest-neighbour search: exact flat scan plus a navigable small-world graph for approximate search. | [`crates/hnsw-lite`](crates/hnsw-lite) |
| `kv-quant` | Quantization | Symmetric group-wise Int8/Int4 quantization and dequantization for LLM KV-cache tensors, with Int4 packing and MSE / max-error metrics. | [`crates/kv-quant`](crates/kv-quant) |

## Quickstart

```bash
git clone https://github.com/piolpro/rust-ai-lab.git
cd rust-ai-lab
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

Run a single crate:

```bash
cargo test -p bpe-tokenizer
```

## Daily Log

### Day 1 — 2026-12-27

- Initialized the Cargo workspace (`resolver = "2"`, `members = ["crates/*"]`).
- Added `bpe-tokenizer`: byte-level BPE training, encoding, decoding, and vocab export.
- Added `hnsw-lite`: exact flat index and graph-based approximate nearest-neighbour index for cosine and dot product.
- Added `kv-quant`: group-wise symmetric Int8/Int4 quantization, Int4 nibble packing, and reconstruction error metrics.
- Added GitHub Actions CI for `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings`.

## License

[MIT](LICENSE) © 2026 piolpro
