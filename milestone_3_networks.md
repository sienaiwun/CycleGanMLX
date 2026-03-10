# 🧠 里程碑 3：网络架构实现计划

> **目标**：用 MLX 实现 CycleGAN 的 Generator 和 Discriminator  
> **预计时间**：3～5 天  
> **参考**：`pytorch-CycleGAN-and-pix2pix/models/networks.py`

---

## 📋 实现步骤总览

| 步骤 | 内容 | 文件 | 预计时间 |
|------|------|------|----------|
| 1 | 基础层：ReflectionPad2d | `models/layers.py` | 0.5 天 |
| 2 | 基础层：InstanceNorm2d | `models/layers.py` | 0.5 天 |
| 3 | ResNet Block | `models/networks.py` | 0.5 天 |
| 4 | ResNet Generator | `models/networks.py` | 1 天 |
| 5 | PatchGAN Discriminator | `models/networks.py` | 1 天 |
| 6 | 权重初始化 | `models/networks.py` | 0.5 天 |
| 7 | 集成测试 | `scripts/verify/step7_*.py` | 0.5 天 |

---

## 📦 Step 1: ReflectionPad2d

### 目标
MLX 没有内置 `ReflectionPad2d`，需要手动实现。

### 原理
```
输入: (B, C, H, W)
ReflectionPad2d(padding=3):
  - 上下左右各填充 3 像素
  - 填充方式：镜像反射
输出: (B, C, H+6, W+6)
```

### 实现位置
`models/layers.py`

### 验证脚本
`scripts/verify/step7_1_reflection_pad.py`

```python
import mlx.core as mx
from models.layers import ReflectionPad2d

# 测试
pad = ReflectionPad2d(padding=3)
x = mx.random.normal((1, 3, 256, 256))
y = pad(x)

# 验证
assert y.shape == (1, 3, 262, 262), f"期望 (1,3,262,262)，实际 {y.shape}"
print("✓ Step 1 通过: ReflectionPad2d")
```

---

## 📦 Step 2: InstanceNorm2d

### 目标
确认 MLX 的 `InstanceNorm` 行为与 PyTorch 一致。

### 原理
```
对每个样本的每个通道独立归一化：
y = (x - mean(x)) / sqrt(var(x) + eps)

PyTorch InstanceNorm2d(affine=False):
  - 无可学习参数 (gamma, beta)
  - 不跟踪 running stats
```

### 实现位置
`models/layers.py`（封装或直接使用 `mlx.nn.InstanceNorm`）

### 验证脚本
`scripts/verify/step7_2_instance_norm.py`

```python
import mlx.core as mx
from models.layers import InstanceNorm2d

# 测试
norm = InstanceNorm2d(num_features=64)
x = mx.random.normal((4, 64, 128, 128))
y = norm(x)

# 验证形状
assert y.shape == x.shape, f"形状不一致"

# 验证归一化效果（每个样本每个通道的均值接近0，方差接近1）
sample_channel = y[0, 0, :, :]  # 第一个样本的第一个通道
mean_val = float(mx.mean(sample_channel))
std_val = float(mx.std(sample_channel))
assert abs(mean_val) < 0.1, f"均值应接近0，实际 {mean_val}"
assert abs(std_val - 1.0) < 0.1, f"标准差应接近1，实际 {std_val}"

print("✓ Step 2 通过: InstanceNorm2d")
```

---

## 📦 Step 3: ResNet Block

### 目标
实现带跳跃连接的残差块。

### 结构
```
输入 x (256 通道)
    │
    ├──────────────────────────────┐ (skip connection)
    │                              │
    ▼                              │
ReflectionPad2d(1)                 │
Conv2d(256→256, k=3)               │
InstanceNorm                       │
ReLU                               │
    │                              │
    ▼                              │
ReflectionPad2d(1)                 │
Conv2d(256→256, k=3)               │
InstanceNorm                       │
    │                              │
    ▼                              │
    + ←────────────────────────────┘
    │
输出 (256 通道)
```

### 实现位置
`models/networks.py` 中的 `ResnetBlock` 类

### 验证脚本
`scripts/verify/step7_3_resnet_block.py`

```python
import mlx.core as mx
from models.networks import ResnetBlock

# 测试
block = ResnetBlock(dim=256, padding_type='reflect', use_dropout=False)
x = mx.random.normal((1, 256, 64, 64))
y = block(x)

# 验证
assert y.shape == x.shape, f"期望 {x.shape}，实际 {y.shape}"
print("✓ Step 3 通过: ResnetBlock")
```

---

## 📦 Step 4: ResNet Generator

### 目标
完整的 9-block ResNet Generator。

### 结构
```
输入: (B, 3, 256, 256)

# 编码器
ReflectionPad2d(3)
Conv2d(3→64, k=7, s=1)    → (B, 64, 256, 256)
InstanceNorm + ReLU

Conv2d(64→128, k=3, s=2, p=1)   → (B, 128, 128, 128)
InstanceNorm + ReLU

Conv2d(128→256, k=3, s=2, p=1)  → (B, 256, 64, 64)
InstanceNorm + ReLU

# 瓶颈层
ResnetBlock × 9                  → (B, 256, 64, 64)

# 解码器
ConvTranspose2d(256→128, k=3, s=2, p=1, op=1) → (B, 128, 128, 128)
InstanceNorm + ReLU

ConvTranspose2d(128→64, k=3, s=2, p=1, op=1)  → (B, 64, 256, 256)
InstanceNorm + ReLU

# 输出
ReflectionPad2d(3)
Conv2d(64→3, k=7, s=1)   → (B, 3, 256, 256)
Tanh
```

### 实现位置
`models/networks.py` 中的 `ResnetGenerator` 类

### 验证脚本
`scripts/verify/step7_4_generator.py`

```python
import mlx.core as mx
from models.networks import ResnetGenerator

# 创建 Generator
G = ResnetGenerator(
    input_nc=3,
    output_nc=3,
    ngf=64,
    n_blocks=9,
    use_dropout=False
)

# 测试
x = mx.random.normal((1, 3, 256, 256))
y = G(x)
mx.eval(y)

# 验证形状
assert y.shape == (1, 3, 256, 256), f"期望 (1,3,256,256)，实际 {y.shape}"

# 验证输出范围（Tanh 输出应在 [-1, 1]）
min_val, max_val = float(y.min()), float(y.max())
assert -1.1 <= min_val <= 1.1 and -1.1 <= max_val <= 1.1, \
    f"输出应在 [-1,1]，实际 [{min_val}, {max_val}]"

# 统计参数量
def count_params(model):
    return sum(p.size for p in model.parameters().values())

params = count_params(G)
print(f"Generator 参数量: {params:,}")  # 约 11M

print("✓ Step 4 通过: ResnetGenerator")
```

---

## 📦 Step 5: PatchGAN Discriminator

### 目标
70×70 感受野的 PatchGAN 判别器。

### 结构
```
输入: (B, 3, 256, 256)

Conv2d(3→64, k=4, s=2, p=1)     → (B, 64, 128, 128)
LeakyReLU(0.2)

Conv2d(64→128, k=4, s=2, p=1)   → (B, 128, 64, 64)
InstanceNorm + LeakyReLU(0.2)

Conv2d(128→256, k=4, s=2, p=1)  → (B, 256, 32, 32)
InstanceNorm + LeakyReLU(0.2)

Conv2d(256→512, k=4, s=1, p=1)  → (B, 512, 31, 31)
InstanceNorm + LeakyReLU(0.2)

Conv2d(512→1, k=4, s=1, p=1)    → (B, 1, 30, 30)
```

### 实现位置
`models/networks.py` 中的 `NLayerDiscriminator` 类

### 验证脚本
`scripts/verify/step7_5_discriminator.py`

```python
import mlx.core as mx
from models.networks import NLayerDiscriminator

# 创建 Discriminator
D = NLayerDiscriminator(
    input_nc=3,
    ndf=64,
    n_layers=3
)

# 测试
x = mx.random.normal((1, 3, 256, 256))
y = D(x)
mx.eval(y)

# 验证形状
assert y.shape == (1, 1, 30, 30), f"期望 (1,1,30,30)，实际 {y.shape}"

# 统计参数量
def count_params(model):
    return sum(p.size for p in model.parameters().values())

params = count_params(D)
print(f"Discriminator 参数量: {params:,}")  # 约 2.7M

print("✓ Step 5 通过: NLayerDiscriminator")
```

---

## 📦 Step 6: 权重初始化

### 目标
使用与 PyTorch 版本一致的权重初始化方法。

### 原版初始化
```python
# PyTorch: Normal(mean=0, std=0.02)
init.normal_(m.weight.data, 0.0, 0.02)
```

### MLX 实现
```python
def init_weights(model, init_type='normal', init_gain=0.02):
    """初始化网络权重"""
    for name, param in model.parameters().items():
        if 'weight' in name:
            if init_type == 'normal':
                # 正态分布初始化
                new_weight = mx.random.normal(param.shape) * init_gain
                param[...] = new_weight
            elif init_type == 'xavier':
                # Xavier 初始化
                ...
```

### 验证脚本
`scripts/verify/step7_6_init_weights.py`

```python
import mlx.core as mx
from models.networks import ResnetGenerator, init_weights

G = ResnetGenerator(input_nc=3, output_nc=3, ngf=64, n_blocks=9)
init_weights(G, init_type='normal', init_gain=0.02)

# 检查某一层权重的统计特性
first_conv_weight = G.parameters()['model.1.weight']  # 第一个 Conv
mean_val = float(mx.mean(first_conv_weight))
std_val = float(mx.std(first_conv_weight))

assert abs(mean_val) < 0.01, f"均值应接近0，实际 {mean_val}"
assert abs(std_val - 0.02) < 0.01, f"标准差应接近0.02，实际 {std_val}"

print("✓ Step 6 通过: 权重初始化")
```

---

## 📦 Step 7: 集成测试

### 目标
完整测试 Generator 和 Discriminator 的配合。

### 验证脚本
`scripts/verify/step7_7_integration.py`

```python
import mlx.core as mx
from models.networks import ResnetGenerator, NLayerDiscriminator

# 加载真实数据
from data.unaligned_dataset import UnalignedDatasetMLX
from types import SimpleNamespace

opt = SimpleNamespace(
    dataroot='./datasets/monet2photo',
    phase='train',
    max_dataset_size=10,
    load_size=286,
    crop_size=256,
    no_flip=True,
    input_nc=3,
    output_nc=3,
    direction='AtoB',
    preprocess='resize_and_crop',
    serial_batches=True,
)

dataset = UnalignedDatasetMLX(opt)
dataloader = dataset.create_dataloader(batch_size=1, shuffle=False, num_epochs=1)

# 创建网络
G_A = ResnetGenerator(3, 3, 64, n_blocks=9)
G_B = ResnetGenerator(3, 3, 64, n_blocks=9)
D_A = NLayerDiscriminator(3, 64, n_layers=3)
D_B = NLayerDiscriminator(3, 64, n_layers=3)

# 测试
batch = next(iter(dataloader))
real_A = batch['A']  # (1, 3, 256, 256)
real_B = batch['B']

# 前向传播
fake_B = G_A(real_A)     # A → B
fake_A = G_B(real_B)     # B → A
rec_A = G_B(fake_B)      # A → B → A (重建)
rec_B = G_A(fake_A)      # B → A → B (重建)

# 判别
pred_real_A = D_A(real_A)
pred_fake_A = D_A(fake_A)
pred_real_B = D_B(real_B)
pred_fake_B = D_B(fake_B)

mx.eval(fake_B, fake_A, rec_A, rec_B)
mx.eval(pred_real_A, pred_fake_A, pred_real_B, pred_fake_B)

# 验证形状
assert fake_B.shape == (1, 3, 256, 256)
assert fake_A.shape == (1, 3, 256, 256)
assert rec_A.shape == (1, 3, 256, 256)
assert rec_B.shape == (1, 3, 256, 256)
assert pred_real_A.shape == (1, 1, 30, 30)
assert pred_fake_A.shape == (1, 1, 30, 30)

print("✓ Step 7 通过: 集成测试")
print("\n网络架构实现完成！可以进入里程碑 4（损失函数）")
```

---

## 🔍 MLX 特殊注意事项

### 1. 数据格式
```
PyTorch: NCHW (batch, channel, height, width) ← 默认
MLX:     NHWC (batch, height, width, channel) ← 默认

需要在网络入口/出口做转换，或统一使用 NCHW
```

### 2. 懒执行
```python
# 创建计算图但不执行
y = G(x)

# 必须显式 eval 才会执行
mx.eval(y)
```

### 3. 卷积 padding
```python
# PyTorch: padding 参数直接写
nn.Conv2d(..., padding=1)

# MLX: 需要确认 padding 行为是否一致
```

---

## ✅ 完成标准

里程碑 3 完成的标志：

- [ ] `models/layers.py` 包含 ReflectionPad2d, InstanceNorm2d
- [ ] `models/networks.py` 包含 ResnetBlock, ResnetGenerator, NLayerDiscriminator
- [ ] 所有 7 个验证脚本通过
- [ ] Generator 输出形状: `(B, 3, 256, 256)`
- [ ] Discriminator 输出形状: `(B, 1, 30, 30)`
- [ ] 参数量与 PyTorch 版本接近（G≈11M, D≈2.7M）

---

## 📎 参考文件

| 文件 | 位置 |
|------|------|
| PyTorch Generator | `pytorch项目/models/networks.py:313-361` |
| PyTorch Discriminator | `pytorch项目/models/networks.py:518-555` |
| PyTorch ResnetBlock | `pytorch项目/models/networks.py:364-421` |
