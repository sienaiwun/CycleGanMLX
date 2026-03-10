import os
import time
import mlx.core as mx
import numpy as np
from PIL import Image


class Visualizer:
    """简单的可视化工具，用于打印损失和保存图像"""
    
    def __init__(self, opt):
        self.opt = opt
        self.name = opt.name if hasattr(opt, 'name') else 'experiment'
        
        # 创建保存目录
        self.img_dir = os.path.join(opt.checkpoints_dir if hasattr(opt, 'checkpoints_dir') else './checkpoints', 
                                     self.name, 'images')
        self.log_dir = os.path.join(opt.checkpoints_dir if hasattr(opt, 'checkpoints_dir') else './checkpoints',
                                     self.name)
        os.makedirs(self.img_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 创建 loss 日志文件
        self.log_file = os.path.join(self.log_dir, 'loss_log.txt')
        with open(self.log_file, 'a') as f:
            f.write(f"================ Training Loss ({time.strftime('%c')}) ================\n")
        
        # 用于记录 loss 历史（可用于绘图）
        self.loss_history = {}
    
    def print_current_losses(self, epoch, iters, losses, t_comp=0, t_data=0):
        """打印当前损失到控制台和文件
        
        Args:
            epoch: 当前 epoch
            iters: 当前 epoch 内的迭代次数
            losses: dict，包含各种 loss
            t_comp: 计算时间
            t_data: 数据加载时间
        """
        message = f'(epoch: {epoch}, iters: {iters}, time: {t_comp:.3f}, data: {t_data:.3f}) '
        for k, v in losses.items():
            message += f'{k}: {v:.4f} '
        
        print(message)
        
        # 写入日志文件
        with open(self.log_file, 'a') as f:
            f.write(message + '\n')
    
    def plot_current_losses(self, total_iters, losses):
        """记录损失（可选：后续可以用 matplotlib 绘图）
        
        Args:
            total_iters: 总迭代次数
            losses: dict，包含各种 loss
        """
        for k, v in losses.items():
            if k not in self.loss_history:
                self.loss_history[k] = {'iters': [], 'values': []}
            self.loss_history[k]['iters'].append(total_iters)
            self.loss_history[k]['values'].append(v)
    
    def display_current_results(self, visuals, epoch, total_iters, save_result=True):
        """保存当前可视化结果
        
        Args:
            visuals: dict，包含各种图像 tensor
            epoch: 当前 epoch
            total_iters: 总迭代次数
            save_result: 是否保存图像
        """
        if not save_result:
            return
            
        for label, image_tensor in visuals.items():
            # 取 batch 中的第一张图像
            if len(image_tensor.shape) == 4:
                image = image_tensor[0]  # (C, H, W)
            else:
                image = image_tensor
            
            # 转换为 numpy 并调整范围 [-1, 1] -> [0, 255]
            image_np = np.array(image)
            image_np = (image_np + 1) / 2.0 * 255.0
            image_np = np.clip(image_np, 0, 255).astype(np.uint8)
            
            # 从 (C, H, W) 转换为 (H, W, C)
            if image_np.shape[0] == 3:
                image_np = np.transpose(image_np, (1, 2, 0))
            
            # 保存图像
            img_path = os.path.join(self.img_dir, f'epoch{epoch:03d}_iter{total_iters:06d}_{label}.png')
            Image.fromarray(image_np).save(img_path)
        
        print(f'Saved images to {self.img_dir}')
    
    def save_loss_plot(self):
        """保存 loss 曲线图（需要 matplotlib）"""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            for idx, (name, data) in enumerate(self.loss_history.items()):
                if idx < len(axes):
                    axes[idx].plot(data['iters'], data['values'])
                    axes[idx].set_title(f'Loss: {name}')
                    axes[idx].set_xlabel('Iterations')
                    axes[idx].set_ylabel('Loss')
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.log_dir, 'loss_plot.png'))
            plt.close()
            print(f'Saved loss plot to {self.log_dir}/loss_plot.png')
        except ImportError:
            print('matplotlib not installed, skipping loss plot')
