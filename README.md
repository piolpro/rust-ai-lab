# rust-ai-lab

Daily Rust AI engineering monorepo — self-contained AI/ML crates built and maintained in pure Rust.

Each day adds three small, dependency-free crates under [`crates/`](crates/). Every crate ships with unit tests and is checked with Clippy in CI.

## Crates

| Crate | Category | Description | Path |
| --- | --- | --- | --- |
| `bpe-tokenizer` | Tokenization | Minimal byte-level BPE tokenizer with deterministic training, `encode`, `decode`, and vocabulary export. | [`crates/bpe-tokenizer`](crates/bpe-tokenizer) |
| `hnsw-lite` | Vector search | Cosine and dot-product nearest-neighbour search: exact flat scan plus a navigable small-world graph for approximate search. | [`crates/hnsw-lite`](crates/hnsw-lite) |
| `kv-quant` | Quantization | Symmetric group-wise Int8/Int4 quantization and dequantization for LLM KV-cache tensors, with Int4 packing and MSE / max-error metrics. | [`crates/kv-quant`](crates/kv-quant) |
| `llm-sampling` | Decoding | Reproducible LLM token sampling: temperature, top-k, top-p (nucleus), and min-p filtering with a seeded SplitMix64 RNG and greedy fallback. | [`crates/llm-sampling`](crates/llm-sampling) |
| `rope-embeddings` | Positional encoding | Rotary position embeddings (RoPE) with interleaved (RoFormer) and half-split (GPT-NeoX / LLaMA) pair layouts and precomputed cos/sin tables. | [`crates/rope-embeddings`](crates/rope-embeddings) |
| `gqa-attention` | Attention | Scaled dot-product attention with causal and sliding-window masks, supporting MHA, MQA, and grouped-query attention (GQA), plus KV-head expansion and KV-cache sizing. | [`crates/gqa-attention`](crates/gqa-attention) |
| `rmsnorm-swiglu` | Transformer layers | RMS normalization and SwiGLU feed-forward networks with batched forward and backward passes. | [`crates/rmsnorm-swiglu`](crates/rmsnorm-swiglu) |
| `lora-adapter` | Fine-tuning | Low-rank adapters for frozen linear layers, with standard and rank-stabilized scaling, adapter gradients, and reversible weight merging. | [`crates/lora-adapter`](crates/lora-adapter) |
| `adamw-cosine` | Optimization | AdamW optimizer with AMSGrad, selective weight decay, global gradient clipping, and linear warmup followed by cosine learning-rate decay. | [`crates/adamw-cosine`](crates/adamw-cosine) |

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

### Day 2 — 2027-01-01

- Added `llm-sampling`: temperature, top-k, top-p, and min-p filtering with deterministic seeded sampling.
- Added `rope-embeddings`: rotary position embeddings with interleaved and half-split layouts.
- Added `gqa-attention`: causal / sliding-window scaled dot-product attention for MHA, MQA, and GQA head layouts.
- Maintenance: fixed a new `clippy::manual_is_multiple_of` lint, committed the updated `Cargo.lock`, and re-verified `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings` with zero warnings.

### Day 3 — 2027-01-02

- Added `rmsnorm-swiglu`: RMSNorm and SwiGLU layers with forward and backward passes.
- Added `lora-adapter`: trainable low-rank linear adapters with reversible inference-time merging.
- Added `adamw-cosine`: AdamW, gradient-norm clipping, and warmup/cosine learning-rate scheduling.
- Maintenance: made `rope-embeddings` return an error instead of overflowing when sequence positions exceed `usize`, leaving the input unchanged, and added a regression test.

## License

[MIT](LICENSE) © 2026 piolpro
