# Qwen Architecture Lab

A small research starter for modifying the computation graph of **Qwen/Qwen3.5-2B**. This is not a fine-tuning project. It reuses the pretrained text weights and gives you an editable decoder loop, a hybrid cache, and a way to measure changes.

## Setup

Python 3.11 or 3.12 recommended. Linux with a CUDA GPU is the preferred environment. CPU works for development but full 2B inference can be very slow. Use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to install the appropriate CUDA build before installing this project.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -U pip
# Install the appropriate PyTorch build first (see link above).
python -m pip install -e '.[dev]'
python -m pytest -q
```

The project targets Transformers **5.11.0**. Its graph and cache code deliberately use that version's interfaces, not the changing `main` branch. Check the upstream implementation before upgrading. The first model command downloads the checkpoint from Hugging Face. The model weights are not part of this repository. Allow several GB of disk space. An 8–12 GB GPU is a reasonable starting point for short BF16 prompts, not a guarantee of fit; CPU FP32 needs about 8 GB for 2B weights alone plus overhead.

### 1. Inspect and validate

```bash
qwen-lab inspect
qwen-lab check --device cuda --dtype bfloat16
qwen-lab generate --chat --prompt 'Explain what a residual connection does.'
```

Use `--device cpu --dtype float32` if no GPU is available. `inspect` loads the real text model and prints its attention types, parameter counts and graph order. `check` compares custom logits with the stock model (when no extra skip edge is used), then compares the last-token logits of a full pass with incremental cached decoding. Tolerances are adjustable (`--atol`, `--rtol`); inspect the reported difference and do not assume top-1 parity implies mathematical equivalence. FP32 checks can use stricter tolerances. Failed checks are a blocker for interpreting inference benchmarks.

### 2. Modify the network

```bash
# Physically remove two original linear-attention layers.
qwen-lab inspect --drop 5,13
qwen-lab check --drop 5,13
qwen-lab generate --drop 5,13 --chat --prompt 'What is the capital of Finland?'

# Swap two original linear-attention layers; retain all 24 layers.
qwen-lab check --order 0,2,1,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23

# Add an edge from layer 3 output to layer 12 input, scaled by 0.1.
qwen-lab check --skip 3:12:0.1
qwen-lab generate --skip 3:12:0.1 --chat --prompt 'Explain gravity in two sentences.'
```

All indices are zero-based. `--drop` and `--order` refer to the original checkpoint; `--skip` refers to positions in the resulting graph. These are illustrative variants, not known good pruning choices. `--order` can both prune and reorder. Keep at least one layer of each attention type. The lab forbids repeated indices because each execution position would need its own cache slot and possibly shared-parameter handling.

### 3. Benchmark inference

```bash
qwen-lab benchmark --prompt-tokens 128 --new-tokens 32 --output results/base.json
qwen-lab benchmark --drop 5,13 --prompt-tokens 128 --new-tokens 32 --output results/drop-2.json
qwen-lab benchmark --skip 3:12:0.1 --prompt-tokens 128 --new-tokens 32 --output results/skip.json
python scripts/compare.py results/base.json results/drop-2.json results/skip.json
```

Run each configuration in a separate process as shown. Use `--no-cache` for a controlled comparison with full-prefix recomputation. Cached and uncached results must not be mixed in a speedup calculation. Benchmark prompt tokens are produced by repeating/truncating the same seed text. Each run generates exactly the requested number of tokens, even if an EOS token is produced. The interactive `generate` command stops at EOS.

Measurements: median time to first token (prefill and first greedy token), decode tokens per second (excluding first token), total latency, and peak CUDA allocated memory (including weights, not CUDA allocator reserve or all GPU usage). CPU peak memory is not measured. The timer synchronizes CUDA around measurement boundaries. Warm-up runs are excluded. Results include all individual runs, hardware, precision, backend, topology, and requested/resolved model revision. Pin `--revision` to the same Hugging Face commit SHA for all runs. Record GPU driver, PyTorch/CUDA build, and optional kernel package versions for formal research. Use longer prompts and several token counts for a serious evaluation.

### 4. Measure quality

```bash
qwen-lab quality --text-file examples/sample.txt --output results/base-quality.json
qwen-lab quality --drop 5,13 --text-file examples/sample.txt --output results/drop-quality.json
```

The supplied text is only a smoke test. Use a held-out corpus and task benchmarks for real quality evaluation. Perplexity is `exp(mean negative log likelihood)`, computed over disjoint token blocks; the first token of each block is excluded. Lower is better for the same corpus, tokenizer, and block size. Full vocabulary logits can require substantial memory; use smaller `--block-size` if needed. Perplexity alone does not measure reasoning or instruction following.

## Where to change the architecture

```text
src/qwen_lab/
  graph.py        # topology, cache indices, explicit forward loop
  loading.py      # text-only pretrained loading and validation
  experiments.py  # greedy decoding, performance, perplexity, parity
  cli.py          # experiment commands and JSON results
```

Start with `run_layers()` in `graph.py`. This is the actual computation graph used in inference. It calls the original Qwen decoder modules, but the routing and extra connections are under your control:

```python
# Conceptual version of run_layers()
for i, layer in enumerate(layers):
    if i == target:
        hidden = hidden + scale * saved
    hidden = layer(hidden, ...)
    if i == source:
        saved = hidden
```

The concrete implementation supplies rotary embeddings, causal masks, and the appropriate cache. To modify attention or the FFN itself, inspect the original classes in the installed Transformers package. You can find their source location with:

```bash
python -c 'import inspect; from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer; print(inspect.getfile(Qwen3_5DecoderLayer))'
```

Subclass or replace the relevant module rather than editing `site-packages`. For a maintained Transformers fork, the generated `modeling_qwen3_5.py` is derived from `modular_qwen3_5.py`; make upstream-style changes in the modular source. This lab does not vendor the upstream package.

## Architecture and cache rules

The 2B text backbone has 24 layers: 18 Gated DeltaNet layers and 6 gated full-attention layers, in groups of three linear and one full. The hidden dimension is 2048. Each layer has a feed-forward network and residual connections. The checkpoint also contains vision weights and MTP weights, which are not used in this lab.

- Static pruning actually removes modules and their parameters, not just a forward hook. Reordering retains the modules and learned weights but changes execution order.
- Both full attention and DeltaNet use layer-indexed cache data. `rewire_layers()` updates indices, `num_hidden_layers`, and `layer_types` before any cache exists.
- The custom graph uses a fresh `DynamicCache` for each request. Never reuse a cache across topology changes. Its full attention entries grow with sequence length; its linear attention entries track convolution/recurrent state.
- The long residual edge stores a tensor only for the current forward pass. It works tokenwise, so no additional history is required by that edge. Validate with `check` after any change.
- Dynamic per-token layer skipping, layer sharing with repeated execution, batched padding, speculative decoding, training, and export are deliberately outside the starter scope. They need additional cache/position handling. Do not silently skip a stateful layer during cached decoding.

### Optional inference kernel optimization

The baseline uses PyTorch SDPA by default for full attention (`--attention eager` selects the reference implementation). Qwen's DeltaNet fast path is separate and can depend on `causal-conv1d` and `flash-linear-attention`. Install compatible builds following the upstream documentation for your GPU and PyTorch version. These are not required dependencies. The CLI reports whether the upstream fast-path symbols are available; this is not a guarantee that every kernel runs on your hardware. Without these packages the model uses reference operations, which can be much slower. Do not compare a fast-kernel variant against a reference-only baseline.

### Suggested research sequence

1. Run baseline parity and performance tests with fixed settings.
2. Test removal of each layer separately. Record perplexity and speed, not just generated text.
3. Try combinations of the least harmful removals. Check cache parity again.
4. Test extra edges or reordering. These often reduce quality and may need recovery training.
5. Profile the remaining bottlenecks with `torch.profiler`. Optimize the measured bottleneck instead of assuming every change improves latency.
6. If needed, train the modified model against the original teacher, then benchmark again. No distillation or training pipeline is included here.

## Tests and limitations

`tests/test_graph.py` uses small PyTorch fake layers to test rewiring, skip connections, greedy decoding, and measurements. `tests/test_tiny_qwen.py` exercises randomly initialized real Qwen hybrid layers with no pretrained download, when Transformers is installed. GitHub Actions runs the CPU tests. The archive was generated in a CPU environment without access to the pinned Transformers package or pretrained weights; the real Qwen smoke tests and checkpoint loading/inference are not verified in that environment. Run the tests and `qwen-lab check` locally before relying on experimental results.

## References

- [Official 2B model card and license](https://huggingface.co/Qwen/Qwen3.5-2B)
- [Checkpoint config](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json)
- [Transformers 5.11 Qwen docs](https://huggingface.co/docs/transformers/v5.11.0/model_doc/qwen3_5)
- [Pinned decoder implementation](https://github.com/huggingface/transformers/blob/v5.11.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py)
- [Pinned cache implementation](https://github.com/huggingface/transformers/blob/v5.11.0/src/transformers/cache_utils.py)
- [ShortGPT](https://arxiv.org/abs/2403.03853), layer pruning research
- [LayerSkip](https://arxiv.org/abs/2404.16710), adaptive depth research

The starter code is a research example, not an official Qwen or Hugging Face project. Upstream models and dependencies retain their own licenses. Review their terms before redistribution. No model weights are redistributed here.
