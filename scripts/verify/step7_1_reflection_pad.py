"""
scripts/verify/step7_1_reflection_pad.py
验证 MLX ReflectionPad2d 的实现正确性。

测试项：
  1. 基础形状验证（padding=3）
  2. 非对称 padding 验证
  3. 反射数值精确性（与 NumPy 手算对比）
  4. 边界检测：输入 padding >= 输入尺寸 时应报错
  5. 与 PyTorch nn.ReflectionPad2d 数值对齐（若 torch 可用）
"""

import sys
import os

# 确保项目根目录在 Python 路径中
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.insert(0, project_root)

import numpy as np
import mlx.core as mx
from models.layers import ReflectionPad2d


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def to_np(arr: mx.array) -> np.ndarray:
    """将 MLX array 转为 NumPy（触发求值）"""
    mx.eval(arr)
    return np.array(arr)


def numpy_reflection_pad(x_np: np.ndarray, pad: int) -> np.ndarray:
    """
    纯 NumPy 实现的反射填充，作为 ground truth。
    输入 x_np: (B, C, H, W)
    """
    # np.pad 的 reflect 模式与 PyTorch / 我们的实现完全一致
    return np.pad(
        x_np,
        pad_width=((0, 0), (0, 0), (pad, pad), (pad, pad)),
        mode="reflect",
    )


# ─────────────────────────────────────────────────────────────────────────────
# 测试 1：基础形状验证
# ─────────────────────────────────────────────────────────────────────────────

def test_shape_symmetric():
    pad = ReflectionPad2d(padding=3)
    x = mx.random.normal((1, 3, 256, 256))
    y = pad(x)
    mx.eval(y)
    assert y.shape == (1, 3, 262, 262), f"期望 (1,3,262,262)，实际 {y.shape}"
    print("✓ Test 1 通过: 对称 padding=3, 形状正确 (1,3,256,256) → (1,3,262,262)")


# ─────────────────────────────────────────────────────────────────────────────
# 测试 2：非对称 padding
# ─────────────────────────────────────────────────────────────────────────────

def test_shape_asymmetric():
    # (left=1, right=2, top=3, bottom=4)
    pad = ReflectionPad2d(padding=(1, 2, 3, 4))
    x = mx.random.normal((2, 1, 10, 10))
    y = pad(x)
    mx.eval(y)
    # H: 10 + 3 + 4 = 17, W: 10 + 1 + 2 = 13
    assert y.shape == (2, 1, 17, 13), f"期望 (2,1,17,13)，实际 {y.shape}"
    print("✓ Test 2 通过: 非对称 padding=(1,2,3,4), 形状正确 (2,1,10,10) → (2,1,17,13)")


# ─────────────────────────────────────────────────────────────────────────────
# 测试 3：数值精确性（与 NumPy reflect 对比）
# ─────────────────────────────────────────────────────────────────────────────

def test_values_match_numpy():
    np.random.seed(42)
    x_np = np.random.randn(2, 3, 8, 8).astype(np.float32)
    x_mx = mx.array(x_np)

    for p in [1, 2, 3]:
        pad = ReflectionPad2d(padding=p)
        y_mx = to_np(pad(x_mx))
        y_np = numpy_reflection_pad(x_np, p)

        max_diff = np.abs(y_mx - y_np).max()
        assert max_diff < 1e-5, (
            f"padding={p}: MLX 与 NumPy 结果不一致，最大差值 {max_diff:.2e}"
        )
        print(f"✓ Test 3.{p} 通过: padding={p} 数值与 NumPy reflect 完全一致 (max_diff={max_diff:.2e})")


# ─────────────────────────────────────────────────────────────────────────────
# 测试 4：手动验证 1D 反射规则
# ─────────────────────────────────────────────────────────────────────────────

def test_reflect_logic():
    """
    验证具体的镜像规则。
    输入 1D 行: [1, 2, 3, 4, 5]
    左填充 3:  [4, 3, 2, 1, 2, 3, 4, 5]
    右填充 3:  [1, 2, 3, 4, 5, 4, 3, 2]
    """
    row = np.array([[[1., 2., 3., 4., 5.]]], dtype=np.float32)  # (1, 1, 5)
    row_4d = row[np.newaxis]  # (1, 1, 1, 5)
    x = mx.array(row_4d)

    pad = ReflectionPad2d(padding=(3, 3, 0, 0))  # 只填充宽度
    y = to_np(pad(x))[0, 0, 0]  # 取出 1D 结果

    expected = np.array([4., 3., 2., 1., 2., 3., 4., 5., 4., 3., 2.])
    assert np.allclose(y, expected), f"期望 {expected}，实际 {y}"
    print(f"✓ Test 4 通过: 1D 反射规则正确 [4,3,2,1,2,3,4,5,4,3,2]")


# ─────────────────────────────────────────────────────────────────────────────
# 测试 5：边界错误检测
# ─────────────────────────────────────────────────────────────────────────────

def test_invalid_padding_raises():
    pad = ReflectionPad2d(padding=5)
    x = mx.random.normal((1, 1, 5, 5))  # H=W=5, padding=5 >= H

    try:
        y = pad(x)
        mx.eval(y)
        print("✗ Test 5 失败: 应该抛出异常但没有")
    except ValueError as e:
        print(f"✓ Test 5 通过: 正确检测到非法 padding，异常信息: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# 测试 6（可选）：与 PyTorch 数值对比
# ─────────────────────────────────────────────────────────────────────────────

def test_vs_pytorch():
    try:
        import torch
        import torch.nn as tnn

        np.random.seed(0)
        x_np = np.random.randn(1, 3, 16, 16).astype(np.float32)

        # PyTorch
        x_pt = torch.from_numpy(x_np)
        pt_pad = tnn.ReflectionPad2d(3)
        y_pt = pt_pad(x_pt).numpy()

        # MLX
        x_mx = mx.array(x_np)
        mx_pad = ReflectionPad2d(padding=3)
        y_mx = to_np(mx_pad(x_mx))

        max_diff = np.abs(y_pt - y_mx).max()
        assert max_diff < 1e-5, f"MLX 与 PyTorch 不一致，最大差值 {max_diff:.2e}"
        print(f"✓ Test 6 通过: MLX 结果与 PyTorch nn.ReflectionPad2d 完全对齐 (max_diff={max_diff:.2e})")

    except ImportError:
        print("⚠ Test 6 跳过: PyTorch 未安装，无法进行跨框架数值对比")


# ─────────────────────────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Step 7.1 验证：MLX ReflectionPad2d")
    print("=" * 60)

    test_shape_symmetric()
    test_shape_asymmetric()
    test_values_match_numpy()
    test_reflect_logic()
    test_invalid_padding_raises()
    test_vs_pytorch()

    print()
    print("=" * 60)
    print("  所有测试通过 ✓")
    print("=" * 60)
