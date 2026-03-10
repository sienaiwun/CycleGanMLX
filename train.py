# coding: utf-8
import time
import argparse
from data.unaligned_dataset import UnalignedDataset
from data.base_dataset import make_batch_generator
from types import SimpleNamespace
from cyclye_gan_model import CycleGanModel
from util.visualizer import Visualizer


def get_opt():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='CycleGAN Training')
    
    # 数据相关
    parser.add_argument('--dataroot', type=str, default='./datasets/monet2photo', help='数据集路径')
    parser.add_argument('--phase', type=str, default='train', help='train, val, test')
    parser.add_argument('--max_dataset_size', type=float, default=float('inf'), help='最大数据集大小')
    parser.add_argument('--load_size', type=int, default=286, help='加载图像大小')
    parser.add_argument('--crop_size', type=int, default=256, help='裁剪图像大小')
    parser.add_argument('--preprocess', type=str, default='resize_and_crop', help='预处理方式')
    parser.add_argument('--no_flip', action='store_true', help='禁用翻转')
    
    # 网络相关
    parser.add_argument('--input_nc', type=int, default=3, help='输入通道数')
    parser.add_argument('--output_nc', type=int, default=3, help='输出通道数')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=1, help='批量大小')
    parser.add_argument('--lr', type=float, default=0.0002, help='学习率')
    parser.add_argument('--beta1', type=float, default=0.5, help='Adam beta1')
    parser.add_argument('--lambda_A', type=float, default=10.0, help='Cycle loss A 权重')
    parser.add_argument('--lambda_B', type=float, default=10.0, help='Cycle loss B 权重')
    parser.add_argument('--lambda_identity', type=float, default=0.5, help='Identity loss 权重')
    parser.add_argument('--pool_size', type=int, default=50, help='Image pool 大小')
    
    # 训练周期
    parser.add_argument('--n_epochs', type=int, default=100, help='学习率恒定的 epochs')
    parser.add_argument('--n_epochs_decay', type=int, default=100, help='学习率衰减的 epochs')
    parser.add_argument('--epoch_count', type=int, default=1, help='起始 epoch 数')
    
    # 显示和保存频率
    parser.add_argument('--display_freq', type=int, default=2500, help='保存图像频率')
    parser.add_argument('--print_freq', type=int, default=500, help='打印损失频率')
    parser.add_argument('--save_latest_freq', type=int, default=5000, help='保存最新模型频率')
    parser.add_argument('--save_epoch_freq', type=int, default=5, help='每隔多少 epoch 保存')
    
    # 保存和加载
    parser.add_argument('--name', type=str, default='monet2photo', help='实验名称')
    parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints', help='保存目录')
    parser.add_argument('--continue_train', action='store_true', help='继续训练，加载 latest 模型')
    parser.add_argument('--which_epoch', type=str, default='latest', help='加载哪个 epoch 的模型')
    
    opt = parser.parse_args()
    opt.isTrain = True
    
    return opt


if __name__ == "__main__":
    # 获取参数
    opt = get_opt()
    
    # 初始化数据集
    dataset = UnalignedDataset(opt)
    dataset_size = len(dataset)
    print(f"Dataset size: {dataset_size}")
    
    # 动态设置 dataset_size（用于学习率调度）
    opt.dataset_size = dataset_size
    
    # 初始化模型和可视化器
    model = CycleGanModel(opt)
    visualizer = Visualizer(opt)
    
    # 如果继续训练，加载 checkpoint
    if opt.continue_train:
        print(f"Loading model from epoch: {opt.which_epoch}")
        model.load_networks(opt.which_epoch)
    
    # 计算总 epoch 数
    total_epochs = opt.n_epochs + opt.n_epochs_decay
    start_epoch = opt.epoch_count
    total_iters = 0  # 总迭代次数
    
    print(f"Starting training from epoch {start_epoch} to {total_epochs}...")
    print(f"Batch size: {opt.batch_size}")
    print(f"Print frequency: {opt.print_freq}")
    print(f"Display frequency: {opt.display_freq}")
    print("=" * 50)
    
    # 训练循环
    for epoch in range(start_epoch, total_epochs + 1):
        epoch_start_time = time.time()
        epoch_iter = 0  # 当前 epoch 的迭代次数
        
        # 每个 epoch 重新创建 batch generator
        batch_gen = make_batch_generator(dataset, batch_size=opt.batch_size, shuffle=True)
        
        iter_data_time = time.time()
        
        for i, batch in enumerate(batch_gen):
            iter_start_time = time.time()
            t_data = iter_start_time - iter_data_time  # 数据加载时间
            
            total_iters += opt.batch_size
            epoch_iter += opt.batch_size
            
            # 设置输入并优化
            model.set_input(batch)
            model.optimize_parameters()
            
            t_comp = time.time() - iter_start_time  # 计算时间
            
            # 每隔 display_freq 次保存图像
            if total_iters % opt.display_freq == 0:
                visuals = model.get_current_visuals()
                visualizer.display_current_results(visuals, epoch, total_iters, save_result=True)
            
            # 每隔 print_freq 次打印损失
            if total_iters % opt.print_freq == 0:
                losses = model.get_current_losses()
                visualizer.print_current_losses(epoch, epoch_iter, losses, t_comp, t_data)
                visualizer.plot_current_losses(total_iters, losses)
            
            # 每隔 save_latest_freq 次保存最新模型
            if total_iters % opt.save_latest_freq == 0:
                print(f'Saving latest model (epoch {epoch}, total_iters {total_iters})')
                model.save_networks('latest')
            
            iter_data_time = time.time()
        
        # Epoch 结束
        epoch_time = time.time() - epoch_start_time
        print(f'End of epoch {epoch} / {total_epochs} \t Time: {epoch_time:.1f} sec')
        
        # 每隔 save_epoch_freq 个 epoch 保存一次模型
        if epoch % opt.save_epoch_freq == 0:
            print(f'Saving model at the end of epoch {epoch}')
            model.save_networks(epoch)
            model.save_networks('latest')
    
    # 训练结束，保存 loss 曲线和最终模型
    visualizer.save_loss_plot()
    model.save_networks('latest')
    print("Training finished!")