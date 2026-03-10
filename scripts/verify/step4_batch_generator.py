"""验证步骤 4：Batch 生成器"""
import sys
sys.path.insert(0, '.')

from data.unaligned_dataset import UnalignedDataset
from data.base_dataset import make_batch_generator
from types import SimpleNamespace
import mlx.core as mx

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

# 测试 batch_size=4
loader = make_batch_generator(dataset, batch_size=4, shuffle=True)
batch  = next(iter(loader))
mx.eval(batch['A'], batch['B'])

print(f"[1] batch keys: {list(batch.keys())}")
print(f"[2] batch['A'].shape: {batch['A'].shape}")   # 期望: (4, 3, 256, 256)
print(f"[3] batch['B'].shape: {batch['B'].shape}")   # 期望: (4, 3, 256, 256)

assert batch['A'].shape == (4, 3, 256, 256), "❌ batch A shape 错误"
assert batch['B'].shape == (4, 3, 256, 256), "❌ batch B shape 错误"

# 验证能迭代一个完整 epoch（只计数，不加载图像）
count = sum(1 for _ in make_batch_generator(dataset, batch_size=1, shuffle=False))
print(f"[4] batch_size=1 时每 epoch 共 {count} 个 batch")  # 期望: 6287

print("✅ 步骤 4 通过")