"""Time GRU forward and backward passes on the same data windows on CPU and GPU."""

import argparse
import json
import time

import torch
from torch import nn

from configuration import CACHE, RESULTS, MODEL_NAMES, GRU_DESCRIPTION
from data import ChurnWindows
from models import create_model
from monitoring import GPUMonitor


def measure(base, device, batch, steps, hidden_size, layers):
    torch.manual_seed(42)
    dataset = ChurnWindows(base, base["split"]["train"][:batch])
    x, summary, y = [v.to(device) for v in dataset.__getitems__(list(range(len(dataset))))]
    model = create_model("gru", summary.shape[1], x.shape[2], hidden_size, layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x, summary), y)
        loss.backward()
        optimizer.step()

    for _ in range(3):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with GPUMonitor(RESULTS / f"benchmark_{device}.csv", MODEL_NAMES["gru"]) as monitor:
        for _ in range(steps):
            step()
        if device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    return {"device": device, "batch": len(y), "steps": steps, "seconds": seconds,
            "examples_per_second": len(y) * steps / seconds,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else None,
            "monitoring": monitor.summary()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--gpu-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available():
        raise SystemExit("This Python environment cannot access the NVIDIA GPU.")
    base = torch.load(CACHE / "tensors.pt", weights_only=True, map_location="cpu")
    results = {}
    for device in (["cuda"] if args.gpu_only else ["cpu", "cuda"]):
        results[device] = measure(base, device, args.batch, args.steps, args.hidden_size, args.layers)
        print(json.dumps(results[device], indent=2), flush=True)
    if "cpu" in results:
        results["gpu_speedup"] = results["cpu"]["seconds"] / results["cuda"]["seconds"]
    results["scope"] = "Training on a resident batch, excluding CSV reads, simulation and evaluation."
    results["model_name"] = MODEL_NAMES["gru"]
    results["model_description"] = GRU_DESCRIPTION
    results["precision"] = "Float32 tensors with high matmul precision, allowing TF32 on NVIDIA."
    (RESULTS / "benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
