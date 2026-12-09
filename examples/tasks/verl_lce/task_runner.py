"""Run the pinned verl tests and MI355X benchmark through GEAK's task commands."""

import argparse
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py"
SUITE = ROOT / "tests/utils/kernel/linear_cross_entropy"
TOPK = (1, 129)


def run_performance():
    sys.path.insert(0, str(SUITE))
    from benchmark_linear_cross_entropy import _print_markdown_tables, _run_tp_worker

    args = argparse.Namespace(
        num_tokens=65536,
        vocab_size=129280,
        hidden_size=5120,
        topk=TOPK,
        backends=["triton"],
        temperature=1.0,
        warmup=10,
        iters=20,
        ref_chunk_size=2048,
        seed=42,
    )
    perf, errors = _run_tp_worker(rank=0, tp_size=1, init_file=None, args=args)
    _print_markdown_tables(perf, errors)

    if tuple(record.topk for record in perf) != TOPK or any(
        record.skipped or record.oom or not math.isfinite(record.total_ms) or record.total_ms <= 0
        for record in perf
    ):
        raise SystemExit("Expected valid Triton latencies for both TP=1 cases.")
    if tuple(record.topk for record in errors) != TOPK or any(
        record.skipped
        or record.oom
        or not all(
            math.isfinite(float(metric))
            for pair in (record.lp_err, record.ent_err, record.dh_err, record.dw_err)
            for metric in pair.split(" / ")
        )
        for record in errors
    ):
        raise SystemExit("Expected finite FP32 reference errors for both TP=1 cases.")

    for record in perf:
        print(f"Perf: {record.total_ms:.6f} ms (tp1_topk{record.topk})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compile", "correctness", "performance"))
    args = parser.parse_args()
    if args.mode == "compile":
        compile(SOURCE.read_bytes(), str(SOURCE), "exec")
        return

    import torch
    import triton  # noqa: F401

    if torch.version.hip is None or not torch.cuda.is_available():
        raise SystemExit("This task requires PyTorch with ROCm and a visible AMD GPU.")

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    if args.mode == "correctness":
        import pytest

        raise SystemExit(
            pytest.main([
                "-q",
                str(SUITE / "test_linear_cross_entropy_on_gpu.py"),
                "-k",
                "triton and not tensor_parallel and not tp_bias",
            ])
        )
    run_performance()


if __name__ == "__main__":
    main()
