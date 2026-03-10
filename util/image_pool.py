import random
import mlx.core as mx

class ImagePool:
    """
    Image Pool 用于存储历史生成的图像，稳定 GAN 训练。
    
    策略：
    - Pool 未满时：存入图像，返回当前图像
    - Pool 已满时：50% 概率返回历史图像，50% 概率返回当前图像
    """

    def __init__(self, pool_size=50):
        self._pool_size = pool_size
        self._num_imgs = 0
        self._images = []
        
    def query(self, images):
        """
        Args:
            images: shape (N, C, H, W) 的 batch tensor
        Returns:
            shape (N, C, H, W) 的 tensor，可能包含历史图像
        """
        if self._pool_size == 0:
            return images
        
        return_images = []
        batch_size = images.shape[0]
        
        for i in range(batch_size):
            # 取出单张图像，保持 4D shape (1, C, H, W)
            image = images[i:i+1]
            
            if self._num_imgs < self._pool_size:
                # Pool 未满，存入并返回当前图像
                self._num_imgs += 1
                self._images.append(image)
                return_images.append(image)
            else:
                # Pool 已满
                p = random.uniform(0, 1)
                if p > 0.5:
                    # 50% 概率：随机取一张旧图返回，用新图替换
                    random_id = random.randint(0, self._pool_size - 1)
                    tmp = self._images[random_id]
                    self._images[random_id] = image
                    return_images.append(tmp)
                else:
                    # 50% 概率：返回当前图像
                    return_images.append(image)
        
        # 合并成 batch
        return_images = mx.concatenate(return_images, axis=0)
        return return_images


     