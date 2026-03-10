# 🎨 CycleGAN — MLX 重写学习路线图

> **目标**：用 Apple 的 [MLX](https://github.com/ml-explore/mlx) 框架，从零重写 CycleGAN，训练 monet2photo 风格迁移任务。  
> **参考原版**：`/Users/naiwenxie/open-source/pytorch-CycleGAN-and-pix2pix`  
> **本项目路径**：`/Users/naiwenxie/open-source/CycleGanMlx`

---

## 📁 项目目录结构

```
CycleGanMlx/
├── ROADMAP.md                  ← 本文件：学习路线图
├── requirements.txt            ← 依赖列表
├── train.py                    ← 训练入口（最后完成）
├── test.py                     ← 推理入口（最后完成）
│
├── data/                       ← 数据加载模块
│   ├── __init__.py
│   ├── base_dataset.py         ← 抽象基类
│   └── unaligned_dataset.py    ← monet2photo 非配对数据集
│
├── models/                     ← 神经网络模块
│   ├── __init__.py
│   ├── networks.py             ← Generator / Discriminator 定义
│   ├── base_model.py           ← 抽象基类
│   └── cycle_gan_model.py      ← CycleGAN 核心：4个网络 + 3种 Loss
│
├── options/                    ← 超参数管理
│   ├── __init__.py
│   ├── base_options.py         ← 公共参数（路径、batch size 等）
│   └── train_options.py        ← 训练专属参数（lr、epoch 等）
│
├── util/                       ← 工具函数
│   ├── __init__.py
│   ├── image_pool.py           ← 历史图像缓冲池（防止模式崩溃）
│   ├── util.py                 ← 图像格式转换等
│   └── visualizer.py           ← TensorBoard 可视化
│
├── scripts/
│   └── train_monet2photo.sh    ← 一键训练脚本
│
├── checkpoints/                ← 权重保存目录（训练时自动生成）
├── datasets/
│   └── monet2photo/            ← 软链接 → pytorch 项目的数据集
│       ├── trainA/             ← 莫奈画作 ~1074 张
│       ├── trainB/             ← 真实照片 ~6287 张
│       ├── testA/
│       └── testB/
└── venv311/                    ← Python 3.11 虚拟环境（mlx + tensorboard）
```

---

## 🗺️ 学习分解：7 个里程碑

### ✅ 里程碑 0：环境准备（已完成）
**目标**：MLX 环境可用，数据集就绪

- [x] 创建 `venv311`（Python 3.11, arm64）
- [x] 安装 `mlx`, `Pillow`, `numpy`, `tqdm`, `tensorboard`
- [x] 软链接 `datasets/monet2photo` → 已有数据集
- [ ] 验证：`venv311/bin/python -c "import mlx.core as mx; print(mx.default_device())"`  
  → 期望输出：`Device(gpu, 0)`

---

### 📌 里程碑 1：理解 MLX 基础（1～2 天）
**目标**：会用 MLX 写前向传播和反向传播

**关键概念**：

| PyTorch | MLX 等价 |
|---|---|
| `torch.Tensor` | `mlx.core.array` |
| `nn.Module` | `mlx.nn.Module` |
| `optimizer.zero_grad()` | 不需要（MLX 用函数式梯度） |
| `loss.backward()` | `mx.grad(loss_fn)(params)` |
| `model.to('mps')` | 默认使用 GPU（统一内存） |

**练习**：
1. 用 MLX 写一个简单的线性回归，手动计算梯度
2. 用 `mlx.nn.Conv2d` 实现一个 3 层 CNN，跑 forward pass
3. 阅读：[MLX 官方示例 - MNIST](https://github.com/ml-explore/mlx-examples/tree/main/mnist)

**参考文件**（原项目）：  
→ 暂无需看，先专注 MLX 文档

---

### 📌 里程碑 2：数据加载器（2 天）
**目标**：`data/` 模块可以批量加载 monet/photo 图像

**要实现的文件**：
- `data/base_dataset.py` — 定义 `__len__`, `__getitem__` 接口
- `data/unaligned_dataset.py` — 分别读 trainA / trainB，随机配对

**关键细节**：
- 图像 resize 到 `286×286`，再随机裁剪到 `256×256`（数据增强）
- 像素值归一化到 `[-1, 1]`（对应 Tanh 激活输出范围）
- MLX **没有内置 DataLoader**，需手写 batch 生成器或用 `numpy` 桥接

**对照原版**：  
→ `pytorch项目/data/unaligned_dataset.py`

**验证**：能打印出 `real_A.shape == (1, 3, 256, 256)` 的 MLX array

---

### 📌 里程碑 3：网络架构（3～5 天）⭐ 核心难点
**目标**：用 MLX 实现 Generator 和 Discriminator

#### 3a. Generator（ResNet 结构）
```
输入(3,256,256)
  → Conv(64) + InstanceNorm + ReLU      ← 编码器开始
  → Conv(128) + InstanceNorm + ReLU
  → Conv(256) + InstanceNorm + ReLU
  → ResBlock × 9                         ← 瓶颈（保持语义）
  → ConvTranspose(128) + InstanceNorm + ReLU  ← 解码器
  → ConvTranspose(64)  + InstanceNorm + ReLU
  → Conv(3) + Tanh                       ← 输出图像
```

#### 3b. Discriminator（PatchGAN 结构）
```
输入(3,256,256)
  → Conv(64)  + LeakyReLU(0.2)          ← 无 InstanceNorm
  → Conv(128) + InstanceNorm + LeakyReLU
  → Conv(256) + InstanceNorm + LeakyReLU
  → Conv(512) + InstanceNorm + LeakyReLU
  → Conv(1)                              ← 输出 30×30 patch 真假概率
```

**MLX 注意事项**：
- `mlx.nn.InstanceNorm` 需确认参数与 PyTorch 一致
- MLX 的权重初始化：用 `nn.init.glorot_uniform()` 或手动赋值

**对照原版**：  
→ `pytorch项目/models/networks.py` 中 `ResnetGenerator`, `NLayerDiscriminator`

**验证**：`G(real_A).shape == (1, 3, 256, 256)`，`D(real_A).shape == (1, 1, 30, 30)`

---

### 📌 里程碑 4：损失函数（1～2 天）⭐ 核心理解
**目标**：实现 CycleGAN 的 3 种 Loss

#### CycleGAN Loss 公式

```
总 Loss = λ_adv * L_GAN + λ_cycle * L_cycle + λ_idt * L_identity
```

| Loss 名称 | 公式 | 作用 |
|---|---|---|
| **对抗损失 L_GAN** | `E[(D(G(x)) - 1)²]`（LSGAN） | 让 G 骗过 D |
| **循环一致性 L_cycle** | `E[‖F(G(x)) - x‖₁]` | 保证内容不变（最重要！） |
| **身份损失 L_identity** | `E[‖G(y) - y‖₁]` | 防止色调偏移 |

**MLX 实现要点**：
- `L_GAN` 用 MSE（不是 BCE）— 这是 LSGAN 变体
- `L_cycle` 权重默认 `λ=10`（远大于对抗 loss）
- 需要 **4 套 optimizer**（G_A, G_B, D_A, D_B 各自独立更新）

**对照原版**：  
→ `pytorch项目/models/cycle_gan_model.py` 中 `backward_G`, `backward_D_A`, `backward_D_B`

---

### 📌 里程碑 5：训练循环（2～3 天）
**目标**：`train.py` 可以跑通一个 epoch

**MLX 训练模式（与 PyTorch 不同！）**：

```python
# PyTorch 方式（命令式）
loss.backward()
optimizer.step()

# MLX 方式（函数式）
loss_and_grad_fn = mx.value_and_grad(model, loss_fn)
loss, grads = loss_and_grad_fn(model, x)
optimizer.update(model, grads)
mx.eval(model.parameters(), optimizer.state)  # ← 必须显式 eval！
```

**训练循环结构**：
```
for epoch in range(n_epochs):
    for real_A, real_B in dataloader:
        # 1. 生成假图
        fake_B = G_A(real_A)
        fake_A = G_B(real_B)
        
        # 2. 更新 D_A, D_B（固定 G）
        update_discriminator(D_A, real_A, fake_A)
        update_discriminator(D_B, real_B, fake_B)
        
        # 3. 更新 G_A, G_B（固定 D）
        update_generators(G_A, G_B, D_A, D_B, real_A, real_B)
    
    # 每隔 N epoch 保存权重
    save_checkpoint(epoch)
```

**对照原版**：  
→ `pytorch项目/train.py`, `pytorch项目/models/cycle_gan_model.py`

---

### 📌 里程碑 6：可视化与调试（贯穿全程）
**目标**：训练过程可监控，结果可查看

**TensorBoard 集成**：
```python
from torch.utils.tensorboard import SummaryWriter
# 用 numpy 桥接 MLX array
writer.add_scalar('Loss/G', float(loss_G), step)
writer.add_image('fake_B', np.array(fake_B[0]), step)
```

**Image Pool（防模式崩溃）**：
- 保存最近 50 张生成图，随机抽取给 D 训练
- 防止 D 只关注最新生成的图像
- 对照：`pytorch项目/util/image_pool.py`

**验证指标**：
- D_A loss ≈ 0.3～0.6（过低说明 D 太强，过高说明没在学）
- G loss ≈ 0.5～2.0
- cycle loss 持续下降
- 约 50～100 epoch 后，生成图像开始有莫奈风格

---

### 📌 里程碑 7：推理与测试（1 天）
**目标**：加载保存的权重，对单张图片做风格迁移

```bash
# 目标用法
venv311/bin/python test.py \
    --dataroot ./datasets/monet2photo \
    --checkpoint ./checkpoints/monet2photo_mlx/epoch_200.npz \
    --direction AtoB
```

**输出**：`results/monet2photo_mlx/` 下的对比图（输入 | 输出）

---

## ⚙️ 超参数参考

| 参数 | 推荐值 | 说明 |
|---|---|---|
| `batch_size` | 1 | CycleGAN 标准配置 |
| `image_size` | 256 | 训练尺寸 |
| `lr` | 0.0002 | Adam 学习率 |
| `beta1` | 0.5 | Adam 动量参数 |
| `lambda_cycle` | 10.0 | 循环一致性权重 |
| `lambda_identity` | 0.5 | 身份损失权重 |
| `n_epochs` | 100 | 固定 lr 阶段 |
| `n_epochs_decay` | 100 | lr 线性衰减阶段 |
| `pool_size` | 50 | Image Pool 大小 |
| `n_res_blocks` | 9 | ResNet blocks 数量 |

---

## 🔧 开发环境

```bash
# 激活环境
source /Users/naiwenxie/open-source/CycleGanMlx/venv311/bin/activate

# 验证 MLX GPU 可用
python -c "import mlx.core as mx; print(mx.default_device())"

# 启动 TensorBoard
tensorboard --logdir ./checkpoints/monet2photo_mlx/logs

# 运行训练（最终目标）
python train.py --dataroot ./datasets/monet2photo --name monet2photo_mlx
```

---

## 📚 学习资源

| 资源 | 链接 |
|---|---|
| MLX 官方文档 | https://ml-explore.github.io/mlx/ |
| MLX Examples（含训练范例） | https://github.com/ml-explore/mlx-examples |
| CycleGAN 原论文 | https://arxiv.org/abs/1703.10593 |
| PyTorch 参考实现 | `/Users/naiwenxie/open-source/pytorch-CycleGAN-and-pix2pix` |
| PatchGAN 判别器详解 | https://arxiv.org/abs/1611.07004 (pix2pix 论文附录) |

---

## 📊 里程碑进度追踪

| 里程碑 | 描述 | 状态 | 预计时间 |
|---|---|---|---|
| M0 | 环境准备 | ✅ 完成 | — |
| M1 | MLX 基础 | ⬜ 待开始 | 1～2 天 |
| M2 | 数据加载器 | ⬜ 待开始 | 2 天 |
| M3 | 网络架构 | ⬜ 待开始 | 3～5 天 |
| M4 | 损失函数 | ⬜ 待开始 | 1～2 天 |
| M5 | 训练循环 | ⬜ 待开始 | 2～3 天 |
| M6 | 可视化 | ⬜ 贯穿全程 | — |
| M7 | 推理测试 | ⬜ 待开始 | 1 天 |

**总预计时间**：10～15 天（每天 2～3 小时有效编码时间）

---

## 💡 MLX vs PyTorch 关键差异速查

```
┌─────────────────────────────────────────────────────────┐
│  最重要的 3 个差异                                         │
│                                                         │
│  1. 懒执行（Lazy Evaluation）                             │
│     → 必须调用 mx.eval() 才会真正执行计算                   │
│                                                         │
│  2. 函数式梯度（Functional Grad）                          │
│     → 不用 loss.backward()，用 mx.grad(fn)(params)        │
│                                                         │
│  3. 统一内存（Unified Memory）                             │
│     → 无需 .to('mps')，CPU/GPU 共享内存，自动调度           │
└─────────────────────────────────────────────────────────┘
```
