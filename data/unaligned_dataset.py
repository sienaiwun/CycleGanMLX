"""
data/unaligned_dataset.py  (MLX version)
"""

import os
import random
from data.base_dataset import BaseDataset, get_transform

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scan_image_folder(folder_path: str) -> list:
    """Scan all image files in a folder, return sorted absolute paths."""
    paths = []
    for root, _, files in os.walk(folder_path):
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in IMG_EXTENSIONS:
                paths.append(os.path.join(root, fname))
    return sorted(paths)


class UnalignedDataset(BaseDataset):
    """
    Non-paired image dataset (MLX version).
    Domain A: sequential cyclic sampling (index % A_size)
    Domain B: random sampling each time
    """

    def __init__(self, opt):
        super().__init__(opt)

        dir_A = os.path.join(opt.dataroot, f"{opt.phase}A")
        dir_B = os.path.join(opt.dataroot, f"{opt.phase}B")

        self.A_paths = scan_image_folder(dir_A)
        self.B_paths = scan_image_folder(dir_B)

        if opt.max_dataset_size != float("inf"):
            max_size = int(opt.max_dataset_size)
            self.A_paths = self.A_paths[:max_size]
            self.B_paths = self.B_paths[:max_size]

        self.A_size = len(self.A_paths)
        self.B_size = len(self.B_paths)
        self.transform = get_transform(opt)

    def __len__(self) -> int:
        return max(self.A_size, self.B_size)

    def __getitem__(self, index: int) -> dict:
        a_path = self.A_paths[index % self.A_size]
        b_path = self.B_paths[random.randint(0, self.B_size - 1)]
        return {
            "A":      self.transform(a_path),
            "B":      self.transform(b_path),
            "A_path": a_path,
            "B_path": b_path,
        }
