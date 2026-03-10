"""
里程碑 2 - Day 1
data/base_dataset.py

参考原版: pytorch-CycleGAN-and-pix2pix/data/base_dataset.py
主要差异:
  - 不依赖 PyTorch / torchvision
  - 图像变换用纯 PIL + numpy 实现
  - 输出 mlx.core.array 而非 torch.Tensor
  - 额外提供 make_batch_generator() 替代 DataLoader
"""

from abc import ABC, abstractmethod
import random
import numpy as np
import mlx.core as mx
from PIL import Image


# ─────────────────────────────────────────────
# 抽象基类
# ─────────────────────────────────────────────
class BaseDataset(ABC):
    """所有 Dataset 的基类，子类必须实现 __len__ 和 __getitem__。"""

    def __init__(self, opt):
        self.opt = opt

    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    def __getitem__(self, index: int) -> dict:
        pass


# ─────────────────────────────────────────────
# 图像预处理函数
# ─────────────────────────────────────────────
def load_image(path: str) -> Image.Image:
    """从磁盘加载图像并转为 RGB。"""
    return Image.open(path).convert("RGB")


def resize(img: Image.Image, size: int) -> Image.Image:
    """直接拉伸到 size×size（与 CycleGAN 原版行为一致）。"""
    return img.resize((size, size), Image.BICUBIC)


def random_crop(img: Image.Image, size: int) -> Image.Image:
    """从 load_size×load_size 的图像中随机裁剪 size×size。"""
    w, h = img.size
    x = random.randint(0, w - size)
    y = random.randint(0, h - size)
    return img.crop((x, y, x + size, y + size))


def random_flip(img: Image.Image) -> Image.Image:
    """以 50% 概率水平翻转图像。"""
    if random.random() > 0.5:
        return img.transpose(Image.FLIP_LEFT_RIGHT)
    return img


def to_mlx_array(img: Image.Image) -> mx.array:
    """
    PIL Image (HWC, uint8, [0,255])
      -> numpy  (HWC, float32, [-1,1])
      -> mx.array (CHW, float32, [-1,1])
    """
    arr = np.array(img, dtype=np.float32)  # HWC [0,255]
    arr = arr / 127.5 - 1.0               # HWC [-1,1]
    arr = np.transpose(arr, (2, 0, 1))    # CHW [-1,1]
    return mx.array(arr)


def get_transform(opt):
    """
    返回完整预处理函数: resize -> random_crop -> random_flip -> to_mlx_array
    opt 需包含: load_size, crop_size, no_flip
    """
    def transform(path: str) -> mx.array:
        img = load_image(path)
        img = resize(img, opt.load_size)
        img = random_crop(img, opt.crop_size)
        if not opt.no_flip:
            img = random_flip(img)
        return to_mlx_array(img)
    return transform


# ─────────────────────────────────────────────
# Batch 生成器（替代 PyTorch DataLoader）
# ─────────────────────────────────────────────
def make_batch_generator(dataset: BaseDataset, batch_size: int = 1, shuffle: bool = True):
    """
    生成器：每次 yield 一个 batch 字典。
    'A' 和 'B' shape: (batch_size, C, H, W)
    """
    indices = list(range(len(dataset)))
    if shuffle:
        random.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start: start + batch_size]
        samples = [dataset[i] for i in batch_idx]

        batch = {
            "A":      mx.stack([s["A"] for s in samples]),
            "B":      mx.stack([s["B"] for s in samples]),
            "A_path": [s["A_path"] for s in samples],
            "B_path": [s["B_path"] for s in samples],
        }
        yield batch
