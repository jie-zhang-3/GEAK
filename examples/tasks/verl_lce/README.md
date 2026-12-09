# verl `linear_cross_entropy` 的 GEAK 优化任务

首轮目标是降低 MI355X 上 Triton 的 `Fwd + Bwd CE+Ent`，同时检查峰值显存和 FP32 参考误差。任务覆盖 TP=1、`topk=1/129`、BF16、`(M, V, H)=(65536, 129280, 5120)`。`topk` 表示传入的查询标签数。GEAK 在同机上测量固定提交的原始 Triton 和候选实现，并用两个 case 的加速比几何平均选择候选。[verl MI355X 原始结果](https://github.com/verl-project/verl/blob/main/verl/workers/kernel/README.md#23-amd-rocm-mi355x)

## 在 MI355X 主机运行

在具备 ROCm 版 PyTorch、Triton、verl 运行依赖、pytest 和 GEAK Codex runtime 的环境中，从 GEAK 仓库根目录执行。`prepare.sh` 从固定提交导出源码和测试，要求目标目录是新目录。它为 AMD 设备选择 HIP `libdevice.tanh`，以便新版 Triton 编译 softcap 路径。性能基准未启用 softcap。GEAK 测量时导入各自工作区里的 verl 源码。

```bash
git clone https://github.com/verl-project/verl.git /tmp/verl-upstream
bash examples/tasks/verl_lce/prepare.sh /tmp/verl-upstream /tmp/verl-lce-tp1

GEAK_FREEZE_HARNESS=1 node interface/runtime/engine/run_workflow.mjs \
  kernel_workflow/kernel_workflow.js --agent codex --args "$(python3 -c '
import json
from pathlib import Path

print(json.dumps(dict(
    kernel_path="/tmp/verl-lce-tp1",
    workflow_dir=str(Path("kernel_workflow").resolve()),
    exp_root=str(Path("exp").resolve()),
    mode="optimize",
    gpu_ids="0",
    gpus_per_job=1,
    budget=4,
    max_rounds=2,
    profile="on",
    task=(
        "Optimize verl Triton linear_cross_entropy on MI355X. Edit only the declared source. "
        "Use the existing task runner and pinned upstream benchmark/test without changing them. "
        "Use the two printed Perf cases as the primary objective. Report forward, both backward "
        "modes, peak GiB, and FP32 reference errors for each case against the on-host baseline. "
        "Preserve API, FP32 reference error envelope, and approximately the original peak memory. "
        "Profile backward d_logits, both GEMMs, and the tail copy before tuning tile sizes and "
        "vocabulary chunk size. Treat full reference computation as setup in performance traces."
    ),
)))
')"
```

`compile` 做 Python 语法检查。`correctness` 跑上游 Triton 单卡测试。`performance` 复用上游的输入生成、分块 FP32 参考和设备事件计时，输出两组总延迟以及前向、两种反向、峰值显存和误差。查阅 GEAK 最终独立复测和 `final_patch.diff` 后，再在同一台机器上用上游完整脚本补测 `--tp 1 --backends eager triton`。

## 首轮定位

- 用 profile 拆分反向的 `d_logits` 重算、`d_hidden`/`d_weight` GEMM 和尾块复制。当前默认按词表切分，每块 9,504 列，完整 TP=1 词表需要 14 块。优先测词表切分和 Triton tile/warp/stage 参数对反向的影响。保留 FP32 `d_hidden` 跨块累加，检查非对齐词表和重复标签。[上游 Triton 源码](https://github.com/verl-project/verl/blob/8fe1cc2a81fb97858342081de4aec0ecb7b3f3cd/verl/workers/kernel/linear_cross_entropy/triton/lce_cuda.py)
- 单卡候选通过后，用四卡上游脚本复测 TP=4 的数值误差和性能。`d_hidden` 的设备间规约计入反向耗时，应按最慢 rank 汇报。GPU 资源和工作负载允许时，可用 `gpus_per_job=4` 单独开一轮 GEAK 调优，并为该轮传入 TP=4 的测试与性能命令。[上游基准脚本](https://github.com/verl-project/verl/blob/8fe1cc2a81fb97858342081de4aec0ecb7b3f3cd/tests/utils/kernel/linear_cross_entropy/benchmark_linear_cross_entropy.py)
