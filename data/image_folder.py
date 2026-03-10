"""
data/image_folder.py

扫描文件夹获取图片路径列表
参考原版: pytorch-CycleGAN-and-pix2pix/data/image_folder.py

主要差异:
  - 移除 PyTorch Dataset 相关代码（ImageFolder 类）
  - 只保留 make_dataset() 和 is_image_file() 工具函数
"""

from pathlib import Path

IMG_EXTENSIONS = [
    ".jpg",
    ".JPG",
    ".jpeg",
    ".JPEG",
    ".png",
    ".PNG",
    ".ppm",
    ".PPM",
    ".bmp",
    ".BMP",
    ".tif",
    ".TIF",
    ".tiff",
    ".TIFF",
]


def is_image_file(filename: str) -> bool:
    """检查文件是否为支持的图像格式"""
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir_path: str, max_dataset_size: float = float("inf")) -> list[str]:
    """
    扫描目录内所有图像文件，返回排序后的绝对路径列表
    
    Parameters:
        dir_path: 目录路径
        max_dataset_size: 最大返回数量限制
    
    Returns:
        排序后的图像文件路径列表
    """
    images = []
    path = Path(dir_path)
    assert path.is_dir(), f"{dir_path} is not a valid directory"

    for file_path in sorted(path.rglob("*")):
        if file_path.is_file() and is_image_file(file_path.name):
            images.append(str(file_path))
    
    # 处理 infinity 情况
    if max_dataset_size == float("inf"):
        return images
    return images[: min(int(max_dataset_size), len(images))]
