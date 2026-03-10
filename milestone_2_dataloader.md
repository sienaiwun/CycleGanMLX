# 📦 里程碑 2：数据加载器

> **目标**：实现 `data/base_dataset.py` 和 `data/unaligned_dataset.py`，  
> 让程序能批量读取 `monet2photo` 数据集并输出标准化的 MLX array。  
> **预计时间**：2 天  
> **参考原版**：`/Users/naiwenxie/open-source/pytorch-CycleGAN-and-pix2pix/data/`

---

## 🧠 背景知识

### 为什么是"非配对"(Unaligned)数据集？

CycleGAN 的核心优势是**不需要配对数据**。也就是说：
- `trainA/` 里的第 1 张莫奈画，不需要对应 `trainB/` 里的第 1 张照片
- 每次取数据时，A 和 B **随机独立采样**，形成伪配对

```
trainA/00010.jpg  ──→  随机取 A       ┐
                                       ├─ 送入模型训练
trainB/2014-08-01.jpg ──→ 随机取 B   ┘
```

### MLX 没有内置 DataLoader

PyTorch 有 `torch.utils.data.DataLoader` 处理批次、shuffle、多线程。  
MLX 没有等价物，需要自己实现一个简单的 batch 生成器：

```python
# PyTorch 方式
loader = DataLoader(dataset, batch_size=1, shuffle=True)
for batch in loader: ...

# MLX 方式（我们要自己实现）
for batch in batch_generator(dataset, batch_size=1, shuffle=True): ...
```

### 数据处理流水线

```
磁盘 JPG 文件
    │
    ▼  PIL.Image.open() → RGB
PIL Image (W×H×3, uint8, 0~255)
    │
    ▼  resize 到 286×286（用 BICUBIC 插值）
PIL Image (286×286×3)
    │
    ▼  随机裁剪 256×256（数据增强）
PIL Image (256×256×3)
    │
    ▼  随机水平翻转（50% 概率）
PIL Image (256×256×3)
    │
    ▼  转 numpy array，归一化到 [-1, 1]
numpy array (3×256×256, float32)   ← 注意：CHW 格式
    │
    ▼  mx.array()
MLX array (3×256×256, float32)
```

> ⚠️ **CHW vs HWC**：  
> - PyTorch / MLX 卷积层期望 `(Batch, Channel, H, W)` — 即 **CHW**  
> - PIL Image 是 `(H, W, Channel)` — 即 **HWC**  
> - 转换时需要 `numpy.transpose(2, 0, 1)` 把 HWC → CHW

---

## 📋 任务分解

### Day 1：实现 `base_dataset.py`

#### 任务 1.1 — 定义抽象基类接口
- [ ] 创建 `BaseDataset` 类（继承 Python 内置 `ABC`，不依赖 PyTorch）
- [ ] 实现 `__init__(self, opt)`：保存 `opt` 和 `dataroot`
- [ ] 声明抽象方法 `__len__` 和 `__getitem__`

#### 任务 1.2 — 实现图像预处理函数
- [ ] `load_image(path) -> PIL.Image`：从路径读取图片并转 RGB
- [ ] `resize(img, size=286) -> PIL.Image`：用 BICUBIC 插值缩放
- [ ] `random_crop(img, size=256) -> PIL.Image`：随机裁剪
- [ ] `random_flip(img) -> PIL.Image`：以 50% 概率水平翻转
- [ ] `to_mlx_array(img) -> mx.array`：PIL → numpy (CHW, float32, [-1,1]) → MLX

#### 任务 1.3 — 实现 batch 生成器
- [ ] `make_batch_generator(dataset, batch_size=1, shuffle=True)`：
  - 生成随机 index 序列（`shuffle=True` 时打乱）
  - 每次 `yield` 一个 batch 的 dict：`{"A": mx.array, "B": mx.array}`
  - 自动处理末尾不足 batch_size 的情况（直接丢弃）

---

### Day 2：实现 `unaligned_dataset.py`

#### 任务 2.1 — 实现文件列表扫描
- [ ] `scan_image_folder(folder_path) -> list[str]`：
  - 扫描目录，返回所有 `.jpg`, `.jpeg`, `.png` 文件的绝对路径
  - 结果排序（保证每次运行顺序一致）

#### 任务 2.2 — 实现 `UnalignedDataset`
- [ ] 继承 `BaseDataset`
- [ ] `__init__`：扫描 `trainA/` 和 `trainB/`，记录路径列表
- [ ] `__len__`：返回 `max(len(A_paths), len(B_paths))`
- [ ] `__getitem__(index)`：
  - 用 `index % A_size` 取 A 域图片（保证不越界）
  - **随机**取 B 域图片（CycleGAN 非配对的关键）
  - 对两张图分别跑完整预处理流水线
  - 返回 `{"A": mx_array, "B": mx_array, "A_path": str, "B_path": str}`

#### 任务 2.3 — 集成测试
- [ ] 运行下方的验证步骤，确保所有 assert 通过

---

## ✅ 验证步骤

> 在 `CycleGanMlx/` 根目录下，激活 venv311 后依次运行：

### 步骤 1：验证单张图像预处理

```python
# 在终端运行：venv311/bin/python -c "..."
# 或在 VSCode 中以 Debug 模式运行 verify_step1.py

from data.base_dataset import load_image, resize, random_crop, random_flip, to_mlx_array
import mlx.core as mx

img = load_image("datasets/monet2photo/trainA/00010.jpg")
print(f"[1] 原始尺寸: {img.size}")           # 期望: (W, H) 任意值

img = resize(img, size=286)
print(f"[2] resize 后: {img.size}")           # 期望: (286, 286)

img = random_crop(img, size=256)
print(f"[3] crop 后: {img.size}")             # 期望: (256, 256)

img = random_flip(img)
print(f"[4] flip 后: {img.size}")             # 期望: (256, 256) 不变

arr = to_mlx_array(img)
print(f"[5] MLX array shape: {arr.shape}")    # 期望: (3, 256, 256)
print(f"[6] dtype: {arr.dtype}")              # 期望: float32
print(f"[7] 值域 min={arr.min().item():.3f}, max={arr.max().item():.3f}")
# 期望: min ≈ -1.0, max ≈ 1.0

assert arr.shape == (3, 256, 256), "❌ shape 错误"
assert arr.dtype == mx.float32,    "❌ dtype 错误"
assert arr.min().item() >= -1.01,  "❌ 最小值越界"
assert arr.max().item() <=  1.01,  "❌ 最大值越界"
print("✅ 步骤 1 通过")
```

---

### 步骤 2：验证数据集 `__len__` 和 `__getitem__`

```python
import sys; sys.path.insert(0, '.')
from data.unaligned_dataset import UnalignedDataset

# 用 SimpleNamespace 模拟 opt 对象（不需要 argparse）
from types import SimpleNamespace
opt = SimpleNamespace(
    dataroot   = "datasets/monet2photo",
    phase      = "train",             # 会拼接成 trainA / trainB
    load_size  = 286,
    crop_size  = 256,
    no_flip    = False,
    max_dataset_size = float("inf"),
)

dataset = UnalignedDataset(opt)
print(f"[1] A 域图片数: {dataset.A_size}")   # 期望: 1074
print(f"[2] B 域图片数: {dataset.B_size}")   # 期望: 6287
print(f"[3] __len__: {len(dataset)}")         # 期望: 6287 (max)

sample = dataset[0]
print(f"[4] 返回 keys: {list(sample.keys())}")
# 期望: ['A', 'B', 'A_path', 'B_path']

import mlx.core as mx
assert sample['A'].shape == (3, 256, 256), "❌ A shape 错误"
assert sample['B'].shape == (3, 256, 256), "❌ B shape 错误"
assert isinstance(sample['A_path'], str),  "❌ A_path 应为字符串"
print(f"[5] A_path: {sample['A_path']}")
print(f"[6] B_path: {sample['B_path']}")
print("✅ 步骤 2 通过")
```

---

### 步骤 3：验证随机性（B 域真的是随机的）

```python
import sys; sys.path.insert(0, '.')
from data.unaligned_dataset import UnalignedDataset
from types import SimpleNamespace

opt = SimpleNamespace(
    dataroot="datasets/monet2photo", phase="train",
    load_size=286, crop_size=256, no_flip=False,
    max_dataset_size=float("inf"),
)
dataset = UnalignedDataset(opt)

# 取同一个 index 两次，B_path 应该不同（随机采样）
b_paths = [dataset[0]['B_path'] for _ in range(5)]
print(f"[1] 5次取 index=0 的 B_path:")
for p in b_paths:
    print(f"    {p}")

unique_b = len(set(b_paths))
print(f"[2] 唯一路径数: {unique_b}")
assert unique_b > 1, "❌ B 域采样没有随机性！"
print("✅ 步骤 3 通过")
```

---

### 步骤 4：验证 batch 生成器

```python
import sys; sys.path.insert(0, '.')
from data.unaligned_dataset import UnalignedDataset
from data.base_dataset import make_batch_generator
from types import SimpleNamespace
import mlx.core as mx

opt = SimpleNamespace(
    dataroot="datasets/monet2photo", phase="train",
    load_size=286, crop_size=256, no_flip=False,
    max_dataset_size=float("inf"),
)
dataset = UnalignedDataset(opt)
loader  = make_batch_generator(dataset, batch_size=4, shuffle=True)

batch = next(iter(loader))
print(f"[1] batch keys: {list(batch.keys())}")
print(f"[2] batch['A'].shape: {batch['A'].shape}")   # 期望: (4, 3, 256, 256)
print(f"[3] batch['B'].shape: {batch['B'].shape}")   # 期望: (4, 3, 256, 256)

assert batch['A'].shape == (4, 3, 256, 256), "❌ batch A shape 错误"
assert batch['B'].shape == (4, 3, 256, 256), "❌ batch B shape 错误"

# 验证能迭代完整个 epoch
count = 0
for b in make_batch_generator(dataset, batch_size=1, shuffle=False):
    count += 1
print(f"[4] batch_size=1 时，每 epoch 共 {count} 个 batch")
# 期望: 6287（与 len(dataset) 一致）
print("✅ 步骤 4 通过")
```

---

### 步骤 5：速度基准测试

```python
import sys; sys.path.insert(0, '.')
from data.unaligned_dataset import UnalignedDataset
from data.base_dataset import make_batch_generator
from types import SimpleNamespace
import mlx.core as mx
import time

opt = SimpleNamespace(
    dataroot="datasets/monet2photo", phase="train",
    load_size=286, crop_size=256, no_flip=False,
    max_dataset_size=float("inf"),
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

print(f"[1] 加载 {N} 个 batch 耗时: {elapsed:.2f}s")
print(f"[2] 平均每张: {elapsed/N*1000:.1f}ms")
# 期望：单张 < 50ms（否则训练会是瓶颈）
print("✅ 步骤 5 通过")
```

---

## 🗂️ 关键实现提示

### 归一化公式
```python
# PIL Image: uint8, [0, 255]  →  float32, [-1.0, 1.0]
array = np.array(img).astype(np.float32) / 255.0   # [0, 1]
array = (array - 0.5) / 0.5                        # [-1, 1]
array = array.transpose(2, 0, 1)                   # HWC → CHW
```

### 处理数据集大小不对等
```python
# A 有 1074 张，B 有 6287 张
# __len__ 返回 max = 6287
# 取 A 时：index % A_size  → 循环使用 A
# 取 B 时：random.randint(0, B_size-1)  → 完全随机
```

### MLX 懒执行注意事项
```python
# mx.array() 不会立即执行，需要 mx.eval() 触发
arr = mx.array(numpy_arr)   # 只是构建计算图
mx.eval(arr)                # 真正执行，数据才写入内存
# 在 batch 生成器里，可以在 yield 之后让调用方决定何时 eval
```

---

## 📁 文件对照表

| 本项目文件 | PyTorch 原版对应 | 主要差异 |
|---|---|---|
| `data/base_dataset.py` | `data/base_dataset.py` | 去掉 PyTorch `data.Dataset` 依赖；用纯 Python ABC；用 numpy/PIL 替代 torchvision.transforms |
| `data/unaligned_dataset.py` | `data/unaligned_dataset.py` | 去掉 `make_dataset` 工具函数，改用自己的 `scan_image_folder`；输出 MLX array |
| `data/base_dataset.py` 中的 `make_batch_generator` | `torch.utils.data.DataLoader` | 手写简单 shuffle + batch 逻辑 |

---

## 🔗 下一步

完成里程碑 2 后，进入 **里程碑 3：网络架构**。  
届时 `make_batch_generator` 的输出 `batch['A']` 会直接送入 `G_A` 网络：

```python
for batch in make_batch_generator(dataset, batch_size=1):
    real_A = batch['A']           # shape: (1, 3, 256, 256)
    fake_B = G_A(real_A)          # ← 里程碑 3 要实现的
```
