"""验证步骤 3：B 域采样的随机性"""
import sys
sys.path.insert(0, '.')

from data.unaligned_dataset import UnalignedDataset
from types import SimpleNamespace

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

b_paths = [dataset[0]['B_path'] for _ in range(5)]
print(f"[1] 5次取 index=0 的 B_path:")
for p in b_paths:
    print(f"    {p}")

unique_b = len(set(b_paths))
print(f"[2] 唯一路径数: {unique_b}")
assert unique_b > 1, "❌ B 域采样没有随机性！检查 __getitem__ 中是否用了 random.randint"
print("✅ 步骤 3 通过")