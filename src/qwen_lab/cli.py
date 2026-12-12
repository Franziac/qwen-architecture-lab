"""Command-line entry point for the lab."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform

import torch

from .experiments import benchmark, check_graph, decode, perplexity
from .graph import ResearchGraph, Skip, layer_order, rewire_layers
from .loading import DEFAULT_MODEL, encode, load_model, select_device, select_dtype


def indices(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated integer indices.") from exc


def skip_edge(value: str) -> Skip:
    try:
        source, target, scale = value.split(":")
        return Skip(int(source), int(target), float(scale))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected SOURCE:TARGET:SCALE, e.g. 3:12:0.1.") from exc


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=DEFAULT_MODEL)
    common.add_argument("--revision", default="main", help="Use a commit SHA for reproducibility.")
    common.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    common.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    common.add_argument("--attention", choices=["sdpa", "eager"], default="sdpa")
    topology = common.add_mutually_exclusive_group()
    topology.add_argument("--drop", type=indices, default=(), help="Original zero-based layer IDs to remove.")
    topology.add_argument("--order", type=indices, help="Original layer IDs in the desired order.")
    common.add_argument("--skip", type=skip_edge, help="Extra residual edge; indices in the NEW graph.")
    common.add_argument("--output", type=Path, help="Optional JSON result file.")
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("inspect", parents=[common], help="Print layer types and parameter counts.")
    check = subs.add_parser("check", parents=[common], help="Check native and cached/uncached logits.")
    check.add_argument("--prompt", default="The capital of Finland is")
    check.add_argument("--atol", type=float, default=0.25)
    check.add_argument("--rtol", type=float, default=0.05)
    generate = subs.add_parser("generate", parents=[common])
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--chat", action="store_true", help="Apply the Qwen non-thinking chat template.")
    generate.add_argument("--new-tokens", type=int, default=32)
    generate.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    bench = subs.add_parser("benchmark", parents=[common])
    bench.add_argument("--prompt", default="A transformer processes a sequence of tokens. ")
    bench.add_argument("--prompt-tokens", type=int, default=128)
    bench.add_argument("--new-tokens", type=int, default=32)
    bench.add_argument("--warmups", type=int, default=1)
    bench.add_argument("--runs", type=int, default=3)
    bench.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    quality = subs.add_parser("quality", parents=[common])
    quality.add_argument("--text-file", type=Path, required=True)
    quality.add_argument("--block-size", type=int, default=128)
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.command == "benchmark" and (args.prompt_tokens < 1 or args.new_tokens < 2 or args.runs < 1 or args.warmups < 0):
        parser.error("Invalid benchmark sizes: prompt >= 1, new tokens >= 2, runs >= 1, warmups >= 0.")
    if args.command == "generate" and args.new_tokens < 1:
        parser.error("--new-tokens must be positive.")
    if args.command == "check" and (args.atol < 0 or args.rtol < 0):
        parser.error("Tolerances must be nonnegative.")
    if args.command == "quality" and (not args.text_file.is_file() or args.block_size < 2):
        parser.error("Quality requires an existing text file and block size >= 2.")
    import transformers
    from transformers.models.qwen3_5.modeling_qwen3_5 import is_fast_path_available

    device = select_device(args.device)
    dtype = select_dtype(args.dtype, device)
    model, tokenizer = load_model(args.model, args.revision, device, dtype, args.attention)
    initial_depth = len(model.model.layers)
    order = layer_order(initial_depth, args.drop, args.order)
    rewire_layers(model, order)
    graph = ResearchGraph(model, args.skip).eval()
    result = {
        "command": args.command,
        "model": args.model,
        "revision_requested": args.revision,
        "revision_resolved": getattr(model.config, "_commit_hash", None),
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or platform.machine(),
        "dtype": str(dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "attention": args.attention,
        "delta_fast_path_available": bool(is_fast_path_available),
        "original_depth": initial_depth,
        "layer_order": list(order),
        "skip": asdict(args.skip) if args.skip is not None else None,
        "parameters": sum(p.numel() for p in graph.parameters()),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in graph.parameters()),
    }
    if args.command == "inspect":
        result["layers"] = [
            {"index": i, "original_index": original, "type": layer.layer_type,
             "parameters": sum(p.numel() for p in layer.parameters())}
            for i, (original, layer) in enumerate(zip(order, model.model.layers))
        ]
    elif args.command == "check":
        ids = encode(tokenizer, args.prompt, device)
        result.update(prompt=args.prompt, atol=args.atol, rtol=args.rtol)
        result["checks"] = check_graph(graph, ids, atol=args.atol, rtol=args.rtol)
    elif args.command == "generate":
        ids = encode(tokenizer, args.prompt, device, args.chat)
        eos = model.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos]) - {None}
        tokens, timing = decode(graph, ids, args.new_tokens, args.cache, stop)
        result.update(prompt=args.prompt, cache=args.cache, prompt_tokens=ids.shape[1],
                      generated_tokens=tokens.shape[1], text=tokenizer.decode(tokens[0], skip_special_tokens=True),
                      timing=asdict(timing))
    elif args.command == "benchmark":
        seed = encode(tokenizer, args.prompt, device)
        ids = seed.repeat(1, (args.prompt_tokens + seed.shape[1] - 1) // seed.shape[1])[:, :args.prompt_tokens]
        result.update(prompt_seed=args.prompt, prompt_tokens=args.prompt_tokens,
                      new_tokens=args.new_tokens, cache=args.cache)
        result.update(benchmark(graph, ids, args.new_tokens, args.cache, args.warmups, args.runs))
    elif args.command == "quality":
        import hashlib
        data = args.text_file.read_bytes()
        ids = encode(tokenizer, data.decode("utf-8"), device)
        result.update(text_file=str(args.text_file), text_sha256=hashlib.sha256(data).hexdigest(),
                      **perplexity(graph, ids, args.block_size))
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
