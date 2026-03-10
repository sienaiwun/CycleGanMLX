"""
models/networks.py
CycleGAN 网络架构 - Generator 和 Discriminator

注意: MLX Conv2d 使用 NHWC 格式，但为了与 PyTorch 兼容，
      对外接口保持 NCHW 格式，内部做转换。
"""

import mlx.core as mx
import mlx.nn as nn
from models.layers import ReflectionPad2d, InstanceNorm2d, Conv2dNCHW, ConvTranspose2dNCHW



class ResnetBlock(nn.Module):
    def __init__(self,dim, padding_type, norm_layer, use_dropout, use_bias):
        super().__init__()
        self.conv_blocks = self.build_conv_block(dim, padding_type, norm_layer, use_dropout, use_bias)

    def build_conv_block(self, dim, _, norm_layer, __, use_bias): 
        layers = [ReflectionPad2d(1),
                  Conv2dNCHW(dim,dim, kernel_size=3,padding=0, bias=use_bias), 
                  norm_layer(dim), 
                  nn.ReLU(),
                  ReflectionPad2d(1),
                  Conv2dNCHW(dim,dim, kernel_size=3,padding=0, bias=use_bias), 
                  norm_layer(dim)
                  ]


        return nn.Sequential(*layers)

    def __call__(self, x: mx.array)-> mx.array:
        return x+ self.conv_blocks(x)
    
class ResnetGenerator(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=64, norm_layer=InstanceNorm2d, use_dropout=False, n_blocks=6):  
        super().__init__()
        assert n_blocks >= 0
        model = [ReflectionPad2d(3),
                 Conv2dNCHW(input_nc, ngf, kernel_size= 7, padding= 0, bias= True),
                 norm_layer(ngf),
                   nn.ReLU() ]
        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2**i
            model += [Conv2dNCHW(ngf*mult, ngf*mult*2, kernel_size= 3, stride= 2, padding= 1, bias= True),
                    norm_layer(ngf* mult * 2),
                    nn.ReLU()]
            
        mult = 2**n_downsampling
        for i in range(n_blocks):
            model += [ResnetBlock(ngf * mult, padding_type=None, norm_layer=norm_layer, use_dropout=use_dropout, use_bias=True)]
        
        for i in range(n_downsampling):
            mult = 2**(n_downsampling - i)
            model += [ConvTranspose2dNCHW(ngf * mult, int(ngf * mult / 2), kernel_size=3, stride=2, padding=1, output_padding=1, bias=True), 
                      norm_layer(int(ngf * mult / 2)), 
                      nn.ReLU()]
        model += [ReflectionPad2d(3)]
        model += [Conv2dNCHW(ngf, output_nc, kernel_size=7, padding=0)]
        model += [nn.Tanh()]
        self.model = nn.Sequential(*model)


    def __call__(self, x: mx.array) -> mx.array:
        return self.model(x)

class NLayerDiscriminator(nn.Module):
    """
    PatchGAN Discriminator
    输入: (N, C, H, W) - NCHW 格式
    输出: (N, 1, H', W') - 每个 patch 的真假判断
    """
    def __init__(self, input_nc, ndf=64, n_layers=3, norm_layer=InstanceNorm2d):
        super().__init__()
        kw = 4
        padw = 1
        sequence = [
            Conv2dNCHW(input_nc, ndf, kernel_size=kw, stride=2, padding=padw), 
            nn.LeakyReLU(negative_slope=0.2)
        ]
        use_bias = True
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):  # gradually increase the number of filters
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            sequence += [
                Conv2dNCHW(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=use_bias), 
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(negative_slope=0.2)
            ]
        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        sequence += [
            Conv2dNCHW(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=use_bias), 
            norm_layer(ndf * nf_mult), 
            nn.LeakyReLU(negative_slope=0.2)
            ]
        

        sequence += [ Conv2dNCHW(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]  # output 1 channel prediction map
        self.model = nn.Sequential(*sequence)
        
    def __call__(self, x: mx.array) -> mx.array:
        return self.model(x)
    

class GANLoss(nn.Module):
    def __call__(self, prediction, target_is_real):
        if target_is_real:
            target = mx.full(prediction.shape, 1.0)
        else:
            target = mx.full(prediction.shape, 0.0)
        return mx.mean((prediction - target) ** 2)

class L1Loss(nn.Module):
    def __call__(self, prediction, target):
        return mx.mean(mx.abs(prediction - target))