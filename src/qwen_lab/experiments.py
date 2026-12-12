"""Small reproducible inference and quality measurements."""
from dataclasses import asdict, dataclass
import math
from statistics import median
from time import perf_counter

import torch
import torch.nn.functional as F


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class Timing:
    ttft_ms: float
    decode_ms: float
    total_ms: float
    decode_tokens_per_s: float | None
    peak_allocated_mib: float | None


@torch.inference_mode()
def decode(graph, ids, new_tokens: int, use_cache: bool,
           stop_ids: set[int] | None = None):
    """Greedy, single-request decode; fresh cache per request.

    For benchmark runs stop_ids=None: generate an exact token count, even
    after EOS. For interactive runs, stop after the first EOS.
    """
    if new_tokens < 1:
        raise ValueError("new_tokens must be positive.")
    device = ids.device
    if device.type == "cuda":
        sync(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    logits, cache = graph(ids, use_cache=use_cache)
    token = logits[:, -1:].argmax(dim=-1)
    sync(device)
    first = perf_counter()
    generated = [token]
    prefix = ids
    for _ in range(new_tokens - 1):
        if stop_ids is not None and token.item() in stop_ids:
            break
        if use_cache:
            next_input = token
        else:
            prefix = torch.cat((prefix, token), dim=1)
            next_input = prefix
        logits, cache = graph(next_input, cache=cache, use_cache=use_cache)
        token = logits[:, -1:].argmax(dim=-1)
        generated.append(token)
    sync(device)
    end = perf_counter()
    count = len(generated) - 1
    decode_s = end - first
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    timing = Timing((first - start) * 1000, decode_s * 1000, (end - start) * 1000,
                    count / decode_s if count and decode_s > 0 else None, peak)
    return torch.cat(generated, dim=1), timing


def benchmark(graph, ids, new_tokens: int, use_cache: bool,
              warmups: int, runs: int) -> dict:
    if warmups < 0 or runs < 1 or new_tokens < 2:
        raise ValueError("Benchmark requires warmups >= 0, runs >= 1, new_tokens >= 2.")
    for _ in range(warmups):
        decode(graph, ids, new_tokens, use_cache)
    samples = [asdict(decode(graph, ids, new_tokens, use_cache)[1]) for _ in range(runs)]
    summary = {key: median([s[key] for s in samples]) if samples[0][key] is not None else None
               for key in samples[0]}
    return {"median": summary, "runs": samples, "warmups": warmups}


@torch.inference_mode()
def perplexity(graph, ids: torch.Tensor, block_size: int) -> dict:
    """Token-weighted NLL on disjoint blocks; first token per block unscored."""
    if block_size < 2 or ids.shape[1] < 2:
        raise ValueError("Perplexity requires at least two tokens and block_size >= 2.")
    total_nll = 0.0
    count = 0
    for block in ids.split(block_size, dim=1):
        if block.shape[1] < 2:
            continue
        logits, _ = graph(block, use_cache=False, logits_to_keep=0)
        scores = logits[:, :-1].float().reshape(-1, logits.shape[-1])
        targets = block[:, 1:].reshape(-1)
        total_nll += F.cross_entropy(scores, targets, reduction="sum").item()
        count += targets.numel()
        del logits, scores
    nll = total_nll / count
    return {"scored_tokens": count, "block_size": block_size,
            "mean_nll": nll, "perplexity": math.exp(nll)}


def logit_diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.float().flatten(), b.float().flatten()
    return {"max_abs": (a - b).abs().max().item(),
            "mean_abs": (a - b).abs().mean().item(),
            "cosine": F.cosine_similarity(a, b, dim=0).item(),
            "same_argmax": bool(a.argmax().item() == b.argmax().item())}


@torch.inference_mode()
def check_graph(graph, ids, *, atol: float, rtol: float) -> dict:
    """Compare stock forward (no extra edge) and incremental cache parity.

    Use identical input tokens, not independently sampled continuations.
    A failure is an experimental blocker, not proof of a model quality issue.
    """
    if ids.shape[1] < 2:
        raise ValueError("Check requires at least two input tokens.")
    full, _ = graph(ids, use_cache=False)
    report = {}
    if graph.skip is None:
        stock = graph.model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        report["stock_vs_graph"] = logit_diff(stock, full)
        torch.testing.assert_close(stock, full, atol=atol, rtol=rtol)
    _, cache = graph(ids[:, :-1], use_cache=True)
    incremental, _ = graph(ids[:, -1:], cache=cache, use_cache=True)
    report["full_vs_cached"] = logit_diff(full, incremental)
    torch.testing.assert_close(full, incremental, atol=atol, rtol=rtol)
    return report
