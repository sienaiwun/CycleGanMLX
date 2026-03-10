"""
models/layers.py
MLX 自定义层集合 —— 用于替代 PyTorch 中没有直接对应的模块。
"""

import mlx.core as mx
import mlx.nn as nn
from typing import Union, Tuple


def nchw_to_nhwc(x: mx.array) -> mx.array:
    """(N, C, H, W) -> (N, H, W, C)"""
    return mx.transpose(x, (0, 2, 3, 1))


def nhwc_to_nchw(x: mx.array) -> mx.array:
    """(N, H, W, C) -> (N, C, H, W)"""
    return mx.transpose(x, (0, 3, 1, 2))

class ReflectionPad2d(nn.Module):
    """
    反射填充层 (Reflection Padding)
    输入: (N, C, H, W) - NCHW 格式
    输出: (N, C, H + 2*padding, W + 2*padding)
    """
    def __init__(self, padding: int):
        super().__init__()
        self.padding = padding
    
    def __call__(self, x: mx.array) -> mx.array:
        # x: (N, C, H, W) - NCHW 格式
        p = self.padding
        
        # 1. 先处理 W 方向 (axis=3)
        # 左边界反射: 取 x[:,:,:,1:p+1] 然后翻转
        left = x[:, :, :, 1:p+1][:, :, :, ::-1]
        # 右边界反射: 取 x[:,:,:,-p-1:-1] 然后翻转  
        right = x[:, :, :, -p-1:-1][:, :, :, ::-1]
        x = mx.concatenate([left, x, right], axis=3)
        
        # 2. 再处理 H 方向 (axis=2)
        # 上边界反射: 取 x[:,:,1:p+1,:] 然后翻转
        top = x[:, :, 1:p+1, :][:, :, ::-1, :]
        # 下边界反射: 取 x[:,:,-p-1:-1,:] 然后翻转
        bottom = x[:, :, -p-1:-1, :][:, :, ::-1, :]
        x = mx.concatenate([top, x, bottom], axis=2)
        
        return x

class InstanceNorm2d(nn.Module):
    def __init__(self, num_features:int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine

        if self.affine:
            self.weight = mx.ones((num_features,))
            self.bias = mx.zeros((num_features,))

    def __call__(self, x: mx.array) -> mx.array:# N,C ,H,W,
        mean = mx.mean(x, axis = (2, 3), keepdims = True) # N,C,1,1
        var = mx.var(x, axis=  (2, 3), keepdims = True)# N,C,1,1
        x = (x - mean)/ mx.sqrt(var + self.eps)
        if self.affine:
            weight = self.weight.reshape(1, self.num_features, 1, 1)
            bias = self.bias.reshape(1, self.num_features, 1, 1)
            x = x * weight + bias
        return x
    
class Conv2dNCHW(nn.Module):
    """
    NCHW 兼容的 Conv2d 包装器
    输入: (N, C, H, W) - NCHW
    输出: (N, C_out, H', W') - NCHW
    """
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
    
    def __call__(self, x: mx.array) -> mx.array:
        # NCHW -> NHWC -> Conv -> NHWC -> NCHW
        x = nchw_to_nhwc(x)
        x = self.conv(x)
        x = nhwc_to_nchw(x)
        return x
    
class ConvTranspose2dNCHW(nn.Module):
    """
    NCHW 兼容的 ConvTranspose2d 包装器
    输入: (N, C_in, H, W) - NCHW
    输出: (N, C_out, H', W') - NCHW
    
    注意: MLX 的 ConvTranspose2d 没有 output_padding 参数，
          需要手动处理输出尺寸
    """
    def __init__(self, 
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, tuple],
                 stride: Union[int, tuple] = 1,
                 padding: Union[int, tuple] = 0,
                 dilation: Union[int, tuple] = 1,
                 output_padding: Union[int, tuple] = 0,
                 bias: bool = True):
        super().__init__()
        self.output_padding = output_padding
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,  # 修复: 应该是 out_channels
            kernel_size=kernel_size,   
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias
        )
    
    def __call__(self, x: mx.array) -> mx.array:
        # NCHW -> NHWC -> ConvTranspose -> NHWC -> NCHW
        x = nchw_to_nhwc(x)
        x = self.conv_transpose(x)
        
        # 处理 output_padding (如果需要)
        if self.output_padding > 0:
            # 在 H 和 W 维度末尾填充
            x = mx.pad(x, [(0, 0), (0, self.output_padding), (0, self.output_padding), (0, 0)])
        
        x = nhwc_to_nchw(x)
        return x
