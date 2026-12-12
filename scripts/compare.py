"""Compare benchmark JSON files from identical workloads."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("files", nargs="+", type=Path)
args = parser.parse_args()
rows = [json.loads(p.read_text()) for p in args.files]
keys = ("model", "revision_requested", "revision_resolved", "device", "hardware", "dtype", "torch", "transformers", "attention", "delta_fast_path_available", "prompt_seed", "prompt_tokens", "new_tokens", "cache", "warmups")
for row in rows:
    if row.get("command") != "benchmark" or any(row.get(k) != rows[0].get(k) for k in keys) or len(row["runs"]) != len(rows[0]["runs"]):
        parser.error("Benchmark workloads or environments differ. Compare like with like.")
base = rows[0]["median"]["decode_tokens_per_s"]
print(f"{'Run':<25} {'Layers':>6} {'Params M':>9} {'TTFT ms':>10} {'Decode t/s':>11} {'Speedup':>8} {'MiB peak':>10}")
for path, row in zip(args.files, rows):
    m = row["median"]
    rate = m["decode_tokens_per_s"]
    peak = m["peak_allocated_mib"]
    peak_text = f"{peak:.0f}" if peak is not None else "n/a"
    print(f"{path.stem[:25]:<25} {len(row['layer_order']):>6} {row['parameters']/1e6:>9.1f} {m['ttft_ms']:>10.2f} {rate:>11.2f} {rate/base:>7.2f}x {peak_text:>10}")
