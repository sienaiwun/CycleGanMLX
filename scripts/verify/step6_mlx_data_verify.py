#!/usr/bin/env python3
"""
验证 mlx-data 实现的数据加载器

测试内容:
1. 基本功能测试 - 创建数据集和加载图像
2. 变换测试 - resize, crop, flip, normalize
3. 批量生成测试 - batch 和 shuffle
4. 性能测试 - 吞吐量对比
"""

import sys
import time
from pathlib import Path
from types import SimpleNamespace

# 添加项目根目录到 path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import mlx.core as mx


def test_1_basic_creation():
    """测试基本创建和扫描"""
    print("\n" + "="*60)
    print("测试 1: 基本创建")
    print("="*60)
    
    from data.unaligned_dataset import UnalignedDatasetMLX
    
    opt = SimpleNamespace(
        dataroot=str(project_root / "datasets/monet2photo"),
        phase="train",
        max_dataset_size=float('inf'),
        load_size=286,
        crop_size=256,
        no_flip=False,
        input_nc=3,
        output_nc=3,
        direction='AtoB',
        preprocess='resize_and_crop',
        serial_batches=False,
    )
    
    dataset = UnalignedDatasetMLX(opt)
    
    print(f"✓ Dataset 创建成功")
    print(f"  - A 域图像数量: {dataset.A_size}")
    print(f"  - B 域图像数量: {dataset.B_size}")
    print(f"  - 数据集长度: {len(dataset)}")
    
    assert dataset.A_size > 0, "A 域应该有图像"
    assert dataset.B_size > 0, "B 域应该有图像"
    
    print("✓ 测试 1 通过!")
    return dataset


def test_2_single_sample(dataset):
    """测试单个样本获取"""
    print("\n" + "="*60)
    print("测试 2: 单个样本")
    print("="*60)
    
    # 获取一个批次
    dataloader = dataset.create_dataloader(batch_size=1, shuffle=False, num_epochs=1)
    batch = next(iter(dataloader))
    
    print(f"✓ 成功获取批次")
    print(f"  - keys: {list(batch.keys())}")
    print(f"  - A shape: {batch['A'].shape}")
    print(f"  - B shape: {batch['B'].shape}")
    print(f"  - A dtype: {batch['A'].dtype}")
    print(f"  - A 值范围: [{float(batch['A'].min()):.2f}, {float(batch['A'].max()):.2f}]")
    
    # 验证形状
    A = batch['A']
    assert len(A.shape) == 4, f"应该是 4D tensor，但是 {len(A.shape)}D"
    assert A.shape[1] == 3, f"通道数应该是 3，但是 {A.shape[1]}"
    assert A.shape[2] == 256, f"高度应该是 256，但是 {A.shape[2]}"
    assert A.shape[3] == 256, f"宽度应该是 256，但是 {A.shape[3]}"
    
    # 验证归一化范围
    min_val = float(A.min())
    max_val = float(A.max())
    assert min_val >= -1.1 and max_val <= 1.1, f"值范围应该在 [-1, 1]，但是 [{min_val}, {max_val}]"
    
    print("✓ 测试 2 通过!")


def test_3_batch_generation(dataset):
    """测试批量生成"""
    print("\n" + "="*60)
    print("测试 3: 批量生成")
    print("="*60)
    
    batch_size = 4
    dataloader = dataset.create_dataloader(batch_size=batch_size, shuffle=True, num_epochs=1)
    
    batch_count = 0
    total_samples = 0
    
    for batch in dataloader:
        batch_count += 1
        current_batch_size = batch['A'].shape[0]
        total_samples += current_batch_size
        
        if batch_count <= 3:
            print(f"  批次 {batch_count}: A={batch['A'].shape}, B={batch['B'].shape}")
        
        # 只测试前 10 个批次
        if batch_count >= 10:
            break
    
    print(f"✓ 成功生成 {batch_count} 个批次，共 {total_samples} 个样本")
    
    # 验证批次大小
    assert batch_count >= 1, "应该至少有一个批次"
    
    print("✓ 测试 3 通过!")


def test_4_shuffle():
    """测试随机性"""
    print("\n" + "="*60)
    print("测试 4: Shuffle 随机性")
    print("="*60)
    
    from data.unaligned_dataset import UnalignedDatasetMLX
    
    opt = SimpleNamespace(
        dataroot=str(project_root / "datasets/monet2photo"),
        phase="train",
        max_dataset_size=100,  # 限制数量以加速测试
        load_size=286,
        crop_size=256,
        no_flip=False,
        input_nc=3,
        output_nc=3,
        direction='AtoB',
        preprocess='resize_and_crop',
        serial_batches=False,
    )
    
    dataset = UnalignedDatasetMLX(opt)
    
    # 两次迭代应该产生不同的顺序
    def get_first_paths(num=5):
        paths = []
        dl = dataset.create_dataloader(batch_size=1, shuffle=True, num_epochs=1)
        for i, batch in enumerate(dl):
            if i >= num:
                break
            paths.append(batch['A_paths'][0] if batch['A_paths'] else "")
        return paths
    
    paths1 = get_first_paths()
    paths2 = get_first_paths()
    
    print(f"  第一次迭代: {[Path(p).name for p in paths1]}")
    print(f"  第二次迭代: {[Path(p).name for p in paths2]}")
    
    # 由于是随机的，两次结果应该不同（除非运气非常差）
    if paths1 != paths2:
        print("✓ Shuffle 工作正常，两次迭代顺序不同")
    else:
        print("! 注意: 两次迭代顺序相同（小概率事件）")
    
    print("✓ 测试 4 通过!")


def test_5_performance():
    """性能测试"""
    print("\n" + "="*60)
    print("测试 5: 性能基准")
    print("="*60)
    
    from data.unaligned_dataset import UnalignedDatasetMLX
    
    opt = SimpleNamespace(
        dataroot=str(project_root / "datasets/monet2photo"),
        phase="train",
        max_dataset_size=200,  # 测试 200 张
        load_size=286,
        crop_size=256,
        no_flip=False,
        input_nc=3,
        output_nc=3,
        direction='AtoB',
        preprocess='resize_and_crop',
        serial_batches=False,
    )
    
    dataset = UnalignedDatasetMLX(opt)
    batch_size = 4
    
    # 预热
    dl = dataset.create_dataloader(batch_size=batch_size, shuffle=True, num_epochs=1)
    _ = next(iter(dl))
    
    # 计时
    start_time = time.time()
    sample_count = 0
    batch_count = 0
    
    for batch in dataset.create_dataloader(batch_size=batch_size, shuffle=True, num_epochs=1):
        sample_count += batch['A'].shape[0]
        batch_count += 1
        # 确保数据被实际加载
        mx.eval(batch['A'])
        mx.eval(batch['B'])
    
    elapsed = time.time() - start_time
    
    images_per_sec = sample_count / elapsed
    ms_per_image = (elapsed / sample_count) * 1000
    
    print(f"✓ 性能测试完成")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 总批次数: {batch_count}")
    print(f"  - 总样本数: {sample_count}")
    print(f"  - 总时间: {elapsed:.2f}s")
    print(f"  - 吞吐量: {images_per_sec:.1f} images/sec")
    print(f"  - 每张图像: {ms_per_image:.2f} ms")
    
    print("✓ 测试 5 通过!")


def test_6_compare_implementations():
    """对比传统实现和 mlx-data 实现"""
    print("\n" + "="*60)
    print("测试 6: 实现对比")
    print("="*60)
    
    from data.unaligned_dataset import UnalignedDataset, UnalignedDatasetMLX
    
    opt = SimpleNamespace(
        dataroot=str(project_root / "datasets/monet2photo"),
        phase="train",
        max_dataset_size=50,
        load_size=286,
        crop_size=256,
        no_flip=True,  # 禁用 flip 以便对比
        input_nc=3,
        output_nc=3,
        direction='AtoB',
        preprocess='resize_and_crop',
        serial_batches=True,  # 顺序读取以便对比
    )
    
    # 传统实现
    dataset_legacy = UnalignedDataset(opt)
    
    # mlx-data 实现
    dataset_mlx = UnalignedDatasetMLX(opt)
    
    print(f"传统实现: A={dataset_legacy.A_size}, B={dataset_legacy.B_size}")
    print(f"MLX实现:  A={dataset_mlx.A_size}, B={dataset_mlx.B_size}")
    
    # 对比第一个样本的形状和值范围
    sample_legacy = dataset_legacy[0]
    
    dl_mlx = dataset_mlx.create_dataloader(batch_size=1, shuffle=False, num_epochs=1)
    sample_mlx = next(iter(dl_mlx))
    
    print(f"\n传统实现样本:")
    print(f"  - A shape: {sample_legacy['A'].shape}")
    print(f"  - A range: [{float(sample_legacy['A'].min()):.3f}, {float(sample_legacy['A'].max()):.3f}]")
    
    print(f"\nMLX实现样本:")
    print(f"  - A shape: {sample_mlx['A'].shape}")
    print(f"  - A range: [{float(sample_mlx['A'].min()):.3f}, {float(sample_mlx['A'].max()):.3f}]")
    
    # 验证形状一致（MLX 实现返回批次，所以去掉第一个维度）
    mlx_shape = tuple(sample_mlx['A'].shape[1:])  # 去掉 batch 维度
    assert sample_legacy['A'].shape == mlx_shape, \
        f"形状不匹配: {sample_legacy['A'].shape} vs {mlx_shape}"
    
    print("\n✓ 两种实现的输出形状一致（MLX 返回 batch 维度）!")
    print("✓ 测试 6 通过!")


def main():
    print("="*60)
    print("mlx-data 数据加载器验证")
    print("="*60)
    
    try:
        # 测试 1: 基本创建
        dataset = test_1_basic_creation()
        
        # 测试 2: 单个样本
        test_2_single_sample(dataset)
        
        # 测试 3: 批量生成
        test_3_batch_generation(dataset)
        
        # 测试 4: 随机性
        test_4_shuffle()
        
        # 测试 5: 性能
        test_5_performance()
        
        # 测试 6: 对比
        test_6_compare_implementations()
        
        print("\n" + "="*60)
        print("✓ 所有测试通过!")
        print("="*60)
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
