"""
scripts/benchmark_dataloader.py
对比 MLX 版 vs PyTorch 原版数据读取速度。

运行方式（在 CycleGanMlx 根目录）:
    venv311/bin/python scripts/benchmark_dataloader.py
"""
import subprocess, json, statistics, os

# ── 路径配置 ────────────────────────────────────────────────
MLX_ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TORCH_ROOT  = "/Users/naiwenxie/open-source/pytorch-CycleGAN-and-pix2pix"
DATAROOT    = os.path.join(MLX_ROOT, "datasets/monet2photo")

MLX_PYTHON  = os.path.join(MLX_ROOT, "venv311/bin/python")
# PyTorch 原版用它自己的 venv，如果没有则回退到系统 python
TORCH_PYTHON_CANDIDATES = [
    os.path.join(TORCH_ROOT, "venv311/bin/python"),
    os.path.join(TORCH_ROOT, "venv/bin/python"),
]
TORCH_PYTHON = next((p for p in TORCH_PYTHON_CANDIDATES if os.path.exists(p)), None)

LOAD_SIZE   = 286
CROP_SIZE   = 256
BATCH_SIZE  = 4
WARMUP      = 5
N_BATCHES   = 30

ARGS = [DATAROOT, str(LOAD_SIZE), str(CROP_SIZE), str(BATCH_SIZE), str(WARMUP), str(N_BATCHES)]


def run_subprocess(python, script, args, cwd):
    result = subprocess.run(
        [python, script] + args,
        capture_output=True, text=True, cwd=cwd
    )
    if result.returncode != 0:
        print("STDERR:", result.stderr[-2000:])
        raise RuntimeError(f"子进程失败: {script}")
    # 取最后一行 JSON
    last_line = [l for l in result.stdout.strip().splitlines() if l.strip()][-1]
    return json.loads(last_line)


def report(label, data):
    times  = data["times"]
    a_size = data["A_size"]
    b_size = data["B_size"]
    per_img = [t / BATCH_SIZE * 1000 for t in times]
    print(f"\n{'─'*54}")
    print(f"  {label}")
    print(f"{'─'*54}")
    print(f"  trainA={a_size}, trainB={b_size}")
    print(f"  batch_size={BATCH_SIZE}, 测量 batch 数={len(times)}")
    print(f"  平均/batch : {statistics.mean(times)*1000:>7.1f} ms")
    print(f"  中位/batch : {statistics.median(times)*1000:>7.1f} ms")
    print(f"  最快/batch : {min(times)*1000:>7.1f} ms")
    print(f"  最慢/batch : {max(times)*1000:>7.1f} ms")
    print(f"  平均/张    : {statistics.mean(per_img):>7.1f} ms")
    print(f"  吞吐量     : {BATCH_SIZE/statistics.mean(times):>7.1f} 张/s")
    return statistics.mean(times)


if __name__ == "__main__":
    print("=" * 54)
    print("  DataLoader 性能对比: MLX vs PyTorch")
    print(f"  load_size={LOAD_SIZE}, crop_size={CROP_SIZE}")
    print(f"  batch_size={BATCH_SIZE}, 预热={WARMUP}, 测量={N_BATCHES}")
    print("=" * 54)

    # ── MLX ─────────────────────────────────────────────────
    print("\n▶ 测试 MLX 版本 ...")
    mlx_data = run_subprocess(
        MLX_PYTHON,
        os.path.join(MLX_ROOT, "scripts/_bench_mlx.py"),
        ARGS, cwd=MLX_ROOT
    )
    mlx_mean = report("MLX 版本 (CycleGanMlx)", mlx_data)

    # ── PyTorch ─────────────────────────────────────────────
    if TORCH_PYTHON:
        print(f"\n▶ 测试 PyTorch 版本 (python={TORCH_PYTHON}) ...")
        torch_data = run_subprocess(
            TORCH_PYTHON,
            os.path.join(TORCH_ROOT, "scripts/_bench_torch.py"),
            ARGS, cwd=TORCH_ROOT
        )
        torch_mean = report("PyTorch 原版 (pytorch-CycleGAN-and-pix2pix)", torch_data)

        # ── 综合对比 ─────────────────────────────────────────
        ratio  = torch_mean / mlx_mean
        faster = "MLX" if mlx_mean < torch_mean else "PyTorch"
        print(f"\n{'═'*54}")
        print(f"  综合对比")
        print(f"{'═'*54}")
        print(f"  MLX   平均/batch : {mlx_mean*1000:>7.1f} ms  ({BATCH_SIZE/mlx_mean:.0f} 张/s)")
        print(f"  Torch 平均/batch : {torch_mean*1000:>7.1f} ms  ({BATCH_SIZE/torch_mean:.0f} 张/s)")
        if faster == "MLX":
            print(f"  🏆  MLX 快 {ratio:.2f}x")
        else:
            print(f"  🏆  PyTorch 快 {1/ratio:.2f}x")
        print(f"{'═'*54}\n")
    else:
        print("\n⚠️  找不到 PyTorch venv，跳过 PyTorch 测试。")
        print(f"   已检查路径: {TORCH_PYTHON_CANDIDATES}")
