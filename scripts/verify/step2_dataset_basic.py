"""验证步骤 2：Dataset __len__ 和 __getitem__"""
import sys
sys.path.insert(0, '.')

from data.unaligned_dataset import UnalignedDataset
from types import SimpleNamespace
import mlx.core as mx

opt = SimpleNamespace(
    dataroot="datasets/monet2photo",
    phase="train",
    load_size=286,
    crop_size=256,
    no_flip=False,
    max_dataset_size=float("inf"),
)

dataset = UnalignedDataset(opt)
print(f"[1] A 域图片数: {dataset.A_size}")   # 期望: 1072
print(f"[2] B 域图片数: {dataset.B_size}")   # 期望: 6287
print(f"[3] __len__:   {len(dataset)}")       # 期望: 6287

sample = dataset[0]
print(f"[4] 返回 keys: {list(sample.keys())}")

mx.eval(sample['A'], sample['B'])
print(f"[5] A shape: {sample['A'].shape}")
print(f"[6] B shape: {sample['B'].shape}")
print(f"[7] A_path: {sample['A_path']}")
print(f"[8] B_path: {sample['B_path']}")

assert sample['A'].shape == (3, 256, 256), "A shape 错误"
assert sample['B'].shape == (3, 256, 256), "B shape 错误"
assert isinstance(sample['A_path'], str),  "A_path 应为字符串"
assert isinstance(sample['B_path'], str),  "B_path 应为字符串"
print("步骤 2 通过")
