"""MLX 子进程测试 - 完整 IO+预处理+eval 时间"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace
import mlx.core as mx
from data.unaligned_dataset import UnalignedDataset
from data.base_dataset import make_batch_generator

DATAROOT   = sys.argv[1]
LOAD_SIZE  = int(sys.argv[2])
CROP_SIZE  = int(sys.argv[3])
BATCH_SIZE = int(sys.argv[4])
WARMUP     = int(sys.argv[5])
N_BATCHES  = int(sys.argv[6])

opt = SimpleNamespace(
    dataroot=DATAROOT, phase="train",
    load_size=LOAD_SIZE, crop_size=CROP_SIZE,
    no_flip=False, max_dataset_size=float("inf"),
)
dataset = UnalignedDataset(opt)

times = []
gen = make_batch_generator(dataset, batch_size=BATCH_SIZE, shuffle=True)
for i in range(WARMUP + N_BATCHES):
    t0 = time.perf_counter()
    batch = next(gen)           # 磁盘读 + PIL 变换 + numpy→mlx
    mx.eval(batch["A"], batch["B"])  # 触发 MLX 懒执行，确保完成
    elapsed = time.perf_counter() - t0
    if i >= WARMUP:
        times.append(elapsed)

print(json.dumps({"times": times, "A_size": dataset.A_size, "B_size": dataset.B_size}))
