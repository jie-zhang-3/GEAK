"""TileLang linear_cross_entropy task runner (topk=1 focus) via GEAK task commands."""
import argparse, math, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "verl/workers/kernel/linear_cross_entropy/tilelang/lce_cuda.py"
SUITE = ROOT / "tests/utils/kernel/linear_cross_entropy"
TOPK = (1,)
BACKEND = "tilelang"


def _bench():
    sys.path.insert(0, str(SUITE))
    import benchmark_linear_cross_entropy as b
    return b


def _run(topk, num_tokens=65536, vocab_size=129280, hidden_size=5120, warmup=10, iters=20):
    _run_tp_worker = _bench()._run_tp_worker
    args = argparse.Namespace(
        num_tokens=num_tokens, vocab_size=vocab_size, hidden_size=hidden_size, topk=topk,
        backends=[BACKEND], temperature=1.0, warmup=warmup, iters=iters,
        ref_chunk_size=2048, seed=42,
    )
    perf, errors = _run_tp_worker(rank=0, tp_size=1, init_file=None, args=args)
    return perf, errors


def run_performance():
    perf, errors = _run(TOPK)
    _bench()._print_markdown_tables(perf, errors)
    if tuple(r.topk for r in perf) != TOPK or any(
        r.skipped or r.oom or not math.isfinite(r.total_ms) or r.total_ms <= 0 for r in perf
    ):
        raise SystemExit("Expected valid TileLang latencies for TP=1 topk=1.")
    if tuple(r.topk for r in errors) != TOPK or any(
        r.skipped or r.oom or not all(
            math.isfinite(float(m)) for pair in (r.lp_err, r.ent_err, r.dh_err, r.dw_err) for m in pair.split(" / ")
        ) for r in errors
    ):
        raise SystemExit("Expected finite FP32 reference errors for TP=1 topk=1.")
    for r in perf:
        print(f"Perf: {r.total_ms:.6f} ms (tp1_topk{r.topk})", flush=True)


def run_correctness():
    # Upstream tilelang pytest tests skip on ROCm (auto backend resolves to triton), so correctness is
    # gated on the benchmark's chunked-FP32 reference at reduced shapes that exercise an UNALIGNED
    # vocab and both topk modes (1 and 129). Full-shape errors are also checked by `performance`.
    REL_L2_MAX = 5e-3  # baseline RelL2 ~2.34e-3 on d_hidden/d_weight; ~2x headroom
    LP_ENT_REL_L2_MAX = 1e-5  # baseline logprobs/entropy RelL2 ~7e-8
    shapes = [(8192, 32003, 5120), (4096, 129280, 5120)]
    b = _bench(); bad = []; notes = []

    def check(errors, tag_prefix, topk):
        if tuple(r.topk for r in errors) != (topk,):
            bad.append(f"{tag_prefix} topk{topk}: missing case"); return
        for r in errors:
            tag = f"{tag_prefix} topk{r.topk}"
            if r.skipped or r.oom:
                bad.append(f"{tag}: skipped/oom"); continue
            for field, pair, lim in (("logprobs", r.lp_err, LP_ENT_REL_L2_MAX), ("entropy", r.ent_err, LP_ENT_REL_L2_MAX),
                                     ("d_hidden", r.dh_err, REL_L2_MAX), ("d_weight", r.dw_err, REL_L2_MAX)):
                parts = pair.split(" / ")
                if not all(math.isfinite(float(x)) for x in parts):
                    bad.append(f"{tag} {field}: non-finite {pair}"); continue
                if float(parts[1]) > lim:
                    bad.append(f"{tag} {field}: RelL2 {float(parts[1]):.2e} > {lim:.0e}")

    # HARD gate first: topk=1 (primary objective), all shapes, in this process.
    for (m, v, h) in shapes:
        perf, errors = _run((1,), num_tokens=m, vocab_size=v, hidden_size=h, warmup=1, iters=1)
        b._print_markdown_tables(perf, errors)
        check(errors, f"shape {(m, v, h)}", 1)
    # SOFT gate: topk=129, each in an isolated subprocess (a failed HIP launch leaves a sticky
    # error that would poison this process). The ORIGINAL kernel cannot launch topk=129 on gfx942
    # (the sm90 bwd_dlogits large-topk path requests ~98 KiB dynamic LDS > 64 KiB). If a candidate makes it run,
    # it must be numerically correct; "not runnable" is reported but not fatal.
    import json, subprocess
    for (m, v, h) in shapes:
        tag = f"shape {(m, v, h)}"
        cp = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_case129", str(m), str(v), str(h)],
                            capture_output=True, text=True)
        line = next((l for l in cp.stdout.splitlines() if l.startswith("CASE_JSON ")), None)
        if cp.returncode != 0 or line is None:
            tail = (cp.stderr.strip().splitlines() or ["?"])[-1][:160]
            notes.append(f"{tag} topk129: not runnable on this GPU ({tail})"); continue
        print("\n".join(l for l in cp.stdout.splitlines() if l.startswith("|")), flush=True)
        for e in json.loads(line[len("CASE_JSON "):]):
            for field, pair, lim in (("logprobs", e["lp"], LP_ENT_REL_L2_MAX), ("entropy", e["ent"], LP_ENT_REL_L2_MAX),
                                     ("d_hidden", e["dh"], REL_L2_MAX), ("d_weight", e["dw"], REL_L2_MAX)):
                parts = pair.split(" / ")
                if not all(math.isfinite(float(x)) for x in parts):
                    bad.append(f"{tag} topk129 {field}: non-finite {pair}")
                elif float(parts[1]) > lim:
                    bad.append(f"{tag} topk129 {field}: RelL2 {float(parts[1]):.2e} > {lim:.0e}")
    for n in notes:
        print("NOTE:", n, flush=True)
    if bad:
        raise SystemExit("TileLang correctness FAILED vs chunked-FP32 reference:\n  " + "\n  ".join(bad))
    print("CORRECTNESS OK: TileLang topk=1 within FP32 reference envelope (unaligned + full vocab); topk=129 checked when runnable.", flush=True)


def _case129(m, v, h):
    perf, errors = _run((129,), num_tokens=m, vocab_size=v, hidden_size=h, warmup=1, iters=1)
    _bench()._print_markdown_tables(perf, errors)
    import json
    if any(r.skipped or r.oom for r in errors):
        raise SystemExit("topk129 skipped/oom")
    print("CASE_JSON " + json.dumps([dict(lp=r.lp_err, ent=r.ent_err, dh=r.dh_err, dw=r.dw_err) for r in errors]), flush=True)


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "_case129":
        import torch, tilelang  # noqa: F401
        os.chdir(ROOT); sys.path.insert(0, str(ROOT))
        _case129(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])); return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("compile", "correctness", "performance"))
    a = p.parse_args()
    if a.mode == "compile":
        compile(SOURCE.read_bytes(), str(SOURCE), "exec"); return
    import torch, tilelang  # noqa: F401
    if torch.version.hip is None or not torch.cuda.is_available():
        raise SystemExit("This task requires PyTorch with ROCm and a visible AMD GPU.")
    os.chdir(ROOT); sys.path.insert(0, str(ROOT))
    if a.mode == "correctness":
        run_correctness()
    else:
        run_performance()


if __name__ == "__main__":
    main()
