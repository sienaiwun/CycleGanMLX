"""验证步骤 5：速度基准测试"""
import sys
sys.path.insert(0, '.')

from data.unaligned_dataset import UnalignedDataset
from data.base_dataset import make_batch_generator
from types import SimpleNamespace
import mlx.core as mx
import time

opt = SimpleNamespace(
    dataroot="datasets/monet2photo", 
    phase="train",
    load_size=286, 
    crop_size=256, 
    no_flip=False,
    max_dataset_size=float("inf"),
    preprocess='resize_and_crop',
)
dataset = UnalignedDataset(opt)
loader  = make_batch_generator(dataset, batch_size=1, shuffle=True)

N = 50
start = time.time()
for i, batch in enumerate(loader):
    mx.eval(batch['A'], batch['B'])   # 触发 MLX 懒执行
    if i >= N - 1:
        break
elapsed = time.time() - start

ms_per_img = elapsed / N * 1000
print(f"[1] 加载 {N} 个 batch 耗时: {elapsed:.2f}s")
print(f"[2] 平均每张: {ms_per_img:.1f}ms")

if ms_per_img < 50:
    print("✅ 步骤 5 通过（速度达标，< 50ms/张）")
else:
    print(f"⚠️  步骤 5 警告：{ms_per_img:.1f}ms/张 超过 50ms 基准")
    print("    提示：可考虑预先缓存 PIL→numpy 的结果，或减小 load_size")