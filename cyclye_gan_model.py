import os
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from models.networks import ResnetGenerator, NLayerDiscriminator, GANLoss, L1Loss
from util.image_pool import ImagePool



class CycleGanModel:
    def  __init__(self, opt):
        self._opt = opt
        self._isTrain = opt.isTrain
        self._netG_A = ResnetGenerator(opt.input_nc, opt.output_nc)
        self._netG_B = ResnetGenerator(opt.output_nc, opt.input_nc)
        if self._isTrain:
            self._netD_A = NLayerDiscriminator(opt.output_nc)
            self._netD_B = NLayerDiscriminator(opt.input_nc)

            self._criterionGAN = GANLoss()
            self._criterionCycle = L1Loss()
            self._criterionIdt = L1Loss()  # Identity loss 也使用 L1
            
            self._lambda_A = opt.lambda_A  # cycle loss 权重
            self._lambda_B = opt.lambda_B
            self._lambda_idt = opt.lambda_identity if hasattr(opt, 'lambda_identity') else 0.5
            
            self._scheduler = self._create_scheduler(opt)

            self._optimizer_G = optim.Adam(
                learning_rate=self._scheduler, 
                betas=[opt.beta1, 0.999]
            )
            self._optimizer_D = optim.Adam(
                learning_rate=self._scheduler, 
                betas=[opt.beta1, 0.999]
            )
            
            # Image Pool - 用于稳定 Discriminator 训练
            self._fake_A_pool = ImagePool(opt.pool_size if hasattr(opt, 'pool_size') else 50)
            self._fake_B_pool = ImagePool(opt.pool_size if hasattr(opt, 'pool_size') else 50)

    def _create_scheduler(self, opt):
        """创建 CycleGAN 风格的学习率调度器"""
        steps_per_epoch = opt.dataset_size // opt.batch_size
        warmup_steps = opt.n_epochs * steps_per_epoch
        decay_steps = opt.n_epochs_decay * steps_per_epoch
        
        scheduler = optim.join_schedules(
            schedules=[
                optim.linear_schedule(init=opt.lr, end=opt.lr, steps=warmup_steps),
                optim.linear_schedule(init=opt.lr, end=0.0, steps=decay_steps)
            ],
            boundaries=[warmup_steps]
        )
        return scheduler

    def set_input(self, input):
        self._real_A = input['A']
        self._real_B = input['B']
    


    def _forward(self):
        """前向传播（不计算梯度）"""
        self._fake_B = self._netG_A(self._real_A)
        self._rec_A = self._netG_B(self._fake_B)
        self._fake_A = self._netG_B(self._real_B) 
        self._rec_B = self._netG_A(self._fake_A)
    
    
    # ==================== Generator Loss ====================
    def _compute_G_loss(self, params_G_A, params_G_B):
        self._netG_A.update(params_G_A)
        self._netG_B.update(params_G_B)
        self._forward()
        
        lambda_idt = self._lambda_idt
        lambda_A = self._lambda_A
        lambda_B = self._lambda_B
        
        # Identity loss
        # G_A 应该保持 B 域图像不变: ||G_A(B) - B||
        # G_B 应该保持 A 域图像不变: ||G_B(A) - A||
        if lambda_idt > 0:
            self._idt_A = self._netG_A(self._real_B)
            loss_idt_A = self._criterionIdt(self._idt_A, self._real_B) * lambda_B * lambda_idt
            
            self._idt_B = self._netG_B(self._real_A)
            loss_idt_B = self._criterionIdt(self._idt_B, self._real_A) * lambda_A * lambda_idt
        else:
            loss_idt_A = mx.array(0.0)
            loss_idt_B = mx.array(0.0)
            self._idt_A = None
            self._idt_B = None
        
        # GAN loss
        loss_G_A = self._criterionGAN(self._netD_A(self._fake_B), True)
        loss_G_B = self._criterionGAN(self._netD_B(self._fake_A), True)

        # Cycle loss
        loss_cycle_A = self._criterionCycle(self._rec_A, self._real_A) * lambda_A
        loss_cycle_B = self._criterionCycle(self._rec_B, self._real_B) * lambda_B

        # Total Generator loss
        loss_G = (loss_G_A + loss_G_B + 
                  loss_cycle_A + loss_cycle_B + 
                  loss_idt_A + loss_idt_B)
        
        # 保存各项 loss 用于打印
        self._loss_G_A = loss_G_A
        self._loss_G_B = loss_G_B
        self._loss_cycle_A = loss_cycle_A
        self._loss_cycle_B = loss_cycle_B
        self._loss_idt_A = loss_idt_A
        self._loss_idt_B = loss_idt_B
        self._loss_G = loss_G
        
        return loss_G
        """计算 Generator 的 loss（用于 mx.grad）
        # 临时更新参数
        self._netG_A.update(params_G_A)
        self._netG_B.update(params_G_B)
        
        # Forward
        fake_B = self._netG_A(self._real_A)
        rec_A = self._netG_B(fake_B)
        fake_A = self._netG_B(self._real_B)
        rec_B = self._netG_A(fake_A)
        
        # GAN loss: G_A 要骗过 D_A，G_B 要骗过 D_B
        loss_G_A = self._criterionGAN(self._netD_A(fake_B), True)
        loss_G_B = self._criterionGAN(self._netD_B(fake_A), True)
        
        # Cycle loss
        loss_cycle_A = self._criterionCycle(rec_A, self._real_A) * self._lambda_A
        loss_cycle_B = self._criterionCycle(rec_B, self._real_B) * self._lambda_B
        
        # 保存生成的图像（用于后续 D 的更新）
        self._fake_B = fake_B
        self._fake_A = fake_A
        
        loss_G = loss_G_A + loss_G_B + loss_cycle_A + loss_cycle_B
        return loss_G
        """


    # ==================== Discriminator Loss ====================
    def _compute_D_A_loss(self, params_D_A, fake_B):
        """计算 D_A 的 loss，fake_B 从外部传入（来自 ImagePool）"""
        self._netD_A.update(params_D_A)
        pred_real = self._netD_A(self._real_B)
        loss_D_real = self._criterionGAN(pred_real, True)

        pred_fake = self._netD_A(mx.stop_gradient(fake_B))
        loss_D_fake = self._criterionGAN(pred_fake, False)
        loss_D_A = (loss_D_real + loss_D_fake) * 0.5
        self._loss_D_A = loss_D_A  # 保存用于打印
        return loss_D_A

        """计算 D_A 的 loss
        self._netD_A.update(params_D_A)
        
        # Real
        pred_real = self._netD_A(self._real_B)
        loss_D_real = self._criterionGAN(pred_real, True)
        
        # Fake (使用 detach 的 fake_B，即不对 G 求梯度)
        pred_fake = self._netD_A(mx.stop_gradient(self._fake_B))
        loss_D_fake = self._criterionGAN(pred_fake, False)
        
        loss_D_A = (loss_D_real + loss_D_fake) * 0.5
        return loss_D_A
        """


    def _compute_D_B_loss(self, params_D_B, fake_A):
        """计算 D_B 的 loss，fake_A 从外部传入（来自 ImagePool）"""
        self._netD_B.update(params_D_B)
        
        # Real
        pred_real = self._netD_B(self._real_A)
        loss_D_real = self._criterionGAN(pred_real, True)
        
        # Fake
        pred_fake = self._netD_B(mx.stop_gradient(fake_A))
        loss_D_fake = self._criterionGAN(pred_fake, False)
        
        loss_D_B = (loss_D_real + loss_D_fake) * 0.5
        self._loss_D_B = loss_D_B  # 保存用于打印
        return loss_D_B

    def optimize_parameters(self):
        """计算 loss，梯度，更新参数"""
        # ========== 更新 Generator ==========
        grad_fn = mx.grad(self._compute_G_loss, argnums=(0, 1))
        grads_G_A, grads_G_B = grad_fn(
            self._netG_A.trainable_parameters(),
            self._netG_B.trainable_parameters()
        )
        self._netG_A.update(self._optimizer_G.apply_gradients(grads_G_A, self._netG_A))
        self._netG_B.update(self._optimizer_G.apply_gradients(grads_G_B, self._netG_B))
       
        # ========== 更新 Discriminator ==========
        # 从 ImagePool 获取 fake 图像（可能是历史图像）
        fake_B = self._fake_B_pool.query(self._fake_B)
        fake_A = self._fake_A_pool.query(self._fake_A)
        
        # D_A: 判断 B 域图像（real_B vs fake_B）
        grad_fn_D_A = mx.grad(self._compute_D_A_loss, argnums=0)  # 只对第一个参数求梯度
        grads_D_A = grad_fn_D_A(self._netD_A.trainable_parameters(), fake_B)
        self._netD_A.update(self._optimizer_D.apply_gradients(grads_D_A, self._netD_A)) 
        
        # D_B: 判断 A 域图像（real_A vs fake_A）
        grad_fn_D_B = mx.grad(self._compute_D_B_loss, argnums=0)
        grads_D_B = grad_fn_D_B(self._netD_B.trainable_parameters(), fake_A)
        self._netD_B.update(self._optimizer_D.apply_gradients(grads_D_B, self._netD_B))
        
        # 强制计算（MLX 是惰性求值）
        mx.eval(self._netG_A.parameters(), self._netG_B.parameters(),
                self._netD_A.parameters(), self._netD_B.parameters())
    
    def get_current_losses(self):
        """返回当前所有 loss 的字典"""
        losses = {
            'G_A': float(self._loss_G_A.item()),
            'G_B': float(self._loss_G_B.item()),
            'cycle_A': float(self._loss_cycle_A.item()),
            'cycle_B': float(self._loss_cycle_B.item()),
            'D_A': float(self._loss_D_A.item()),
            'D_B': float(self._loss_D_B.item()),
        }
        # 如果启用了 identity loss，也返回它
        if self._lambda_idt > 0:
            losses['idt_A'] = float(self._loss_idt_A.item())
            losses['idt_B'] = float(self._loss_idt_B.item())
        return losses
    
    def get_current_visuals(self):
        """返回当前可视化图像的字典"""
        visuals = {
            'real_A': self._real_A,
            'fake_B': self._fake_B,
            'rec_A': self._rec_A,
            'real_B': self._real_B,
            'fake_A': self._fake_A,
            'rec_B': self._rec_B,
        }
        # 如果启用了 identity loss，也返回 identity 图像
        if self._lambda_idt > 0 and self._idt_A is not None:
            visuals['idt_A'] = self._idt_A  # G_A(real_B) ≈ real_B
            visuals['idt_B'] = self._idt_B  # G_B(real_A) ≈ real_A
        return visuals
    
    # ==================== 模型保存与加载 ====================
    def _get_save_dir(self):
        """获取模型保存目录"""
        save_dir = os.path.join(self._opt.checkpoints_dir, self._opt.name)
        os.makedirs(save_dir, exist_ok=True)
        return save_dir
    
    def save_networks(self, epoch):
        """保存所有网络的权重
        
        Args:
            epoch: 当前 epoch 数，或 'latest'
        """
        save_dir = self._get_save_dir()
        
        # 定义要保存的网络
        networks = {'G_A': self._netG_A, 'G_B': self._netG_B}
        if self._isTrain:
            networks['D_A'] = self._netD_A
            networks['D_B'] = self._netD_B
        
        for name, net in networks.items():
            save_filename = f'{epoch}_net_{name}.safetensors'
            save_path = os.path.join(save_dir, save_filename)
            # 使用 tree_flatten 将嵌套参数扁平化为 {key: array} 格式
            flat_params = dict(tree_flatten(net.parameters()))
            mx.save_safetensors(save_path, flat_params)
            print(f'Saved: {save_path}')
    
    def load_networks(self, epoch):
        """加载所有网络的权重
        
        Args:
            epoch: 要加载的 epoch 数，或 'latest'
        """
        save_dir = self._get_save_dir()
        
        # 定义要加载的网络
        networks = {'G_A': self._netG_A, 'G_B': self._netG_B}
        if self._isTrain:
            networks['D_A'] = self._netD_A
            networks['D_B'] = self._netD_B
        
        for name, net in networks.items():
            load_filename = f'{epoch}_net_{name}.safetensors'
            load_path = os.path.join(save_dir, load_filename)
            
            if os.path.exists(load_path):
                weights = mx.load(load_path)
                # load_weights 接受 list of (key, value) 元组
                net.load_weights(list(weights.items()))
                print(f'Loaded: {load_path}')
            else:
                print(f'Warning: {load_path} not found, skipping...')
        
        # 强制计算以确保权重已加载
        mx.eval(self._netG_A.parameters(), self._netG_B.parameters())
        if self._isTrain:
            mx.eval(self._netD_A.parameters(), self._netD_B.parameters())
        
        print(f'Successfully loaded networks from epoch: {epoch}')
