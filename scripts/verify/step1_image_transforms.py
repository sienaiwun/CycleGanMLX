"""验证步骤 1：单张图像预处理流水线"""
import sys
sys.path.insert(0, '.')

from data.base_dataset import load_image, resize, random_crop, random_flip, to_mlx_array
import mlx.core as mx

IMG_PATH = "datasets/monet2photo/trainA/00001.jpg"

img = load_image(IMG_PATH)
print(f"[1] 原始尺寸: {img.size}")

img = resize(img, size=286)
print(f"[2] resize 后: {img.size}")

img = random_crop(img, size=256)
print(f"[3] crop 后: {img.size}")

img = random_flip(img)
print(f"[4] flip 后: {img.size}")

arr = to_mlx_array(img)
mx.eval(arr)
print(f"[5] MLX array shape: {arr.shape}")
print(f"[6] dtype: {arr.dtype}")
print(f"[7] min={arr.min().item():.3f}, max={arr.max().item():.3f}")

assert arr.shape == (3, 256, 256), "shape 错误"
assert arr.dtype == mx.float32,    "dtype 错误"
assert arr.min().item() >= -1.01,  "最小值越界"
assert arr.max().item() <=  1.01,  "最大值越界"
print("步骤 1 通过")
