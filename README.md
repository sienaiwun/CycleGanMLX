# CycleGAN MLX

A CycleGAN implementation using Apple's [MLX](https://github.com/ml-explore/mlx) framework, optimized for Apple Silicon (M1/M2/M3/M4).

This project enables unpaired image-to-image translation on Mac devices with native GPU acceleration.

## Features

- 🍎 **Native Apple Silicon Support**: Optimized for M-series chips using MLX
- 🔄 **CycleGAN Architecture**: Full implementation with generators and discriminators
- 📊 **Identity Loss**: Preserves color composition during translation
- 💾 **Safetensors Checkpoints**: Safe and efficient model weight storage
- 📈 **Training Visualization**: Loss logging and sample image generation

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.10+
- MLX framework

## Installation

1. Clone the repository:
```bash
git clone https://github.com/sienaiwun/CycleGanMLX.git
cd CycleGanMLX
```

2. Create a virtual environment and install dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Dataset

This project is trained on the **monet2photo** dataset from the CycleGAN paper.

### Download Dataset

Download the monet2photo dataset from [CycleGAN datasets](https://people.eecs.berkeley.edu/~taesung_park/CycleGAN/datasets/):

```bash
mkdir -p datasets
cd datasets
wget https://people.eecs.berkeley.edu/~taesung_park/CycleGAN/datasets/monet2photo.zip
unzip monet2photo.zip
cd ..
```

### Dataset Structure

Place the dataset in the following structure:

```
CycleGanMLX/
├── datasets/
│   └── monet2photo/
│       ├── trainA/    # Monet paintings (~1,074 images)
│       ├── trainB/    # Real photos (~6,287 images)
│       ├── testA/     # Monet test images
│       └── testB/     # Photo test images
├── train.py
├── cyclye_gan_model.py
└── ...
```

## Training

### Basic Training

```bash
python train.py --dataroot ./datasets/monet2photo --name monet2photo
```

### Training Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataroot` | `./datasets/monet2photo` | Path to the dataset |
| `--name` | `monet2photo` | Experiment name |
| `--batch_size` | `1` | Batch size |
| `--lr` | `0.0002` | Learning rate |
| `--n_epochs` | `100` | Number of epochs with constant LR |
| `--n_epochs_decay` | `100` | Number of epochs with decaying LR |
| `--lambda_A` | `10.0` | Cycle consistency loss weight (A→B→A) |
| `--lambda_B` | `10.0` | Cycle consistency loss weight (B→A→B) |
| `--lambda_identity` | `0.5` | Identity loss weight |
| `--continue_train` | `False` | Resume training from latest checkpoint |

### Resume Training

To continue training from a saved checkpoint:

```bash
python train.py --dataroot ./datasets/monet2photo --name monet2photo --continue_train
```

## Model Architecture

- **Generator**: ResNet-based with 9 residual blocks, reflection padding
- **Discriminator**: PatchGAN (70×70 receptive field)
- **Loss Functions**:
  - GAN Loss (LSGAN)
  - Cycle Consistency Loss
  - Identity Loss

## Training Output

During training, the following will be saved to `./checkpoints/<name>/`:

- `latest_net_G_A.safetensors`: Latest Generator A weights
- `latest_net_G_B.safetensors`: Latest Generator B weights
- `latest_net_D_A.safetensors`: Latest Discriminator A weights
- `latest_net_D_B.safetensors`: Latest Discriminator B weights
- `images/`: Sample images generated during training
- `loss_log.txt`: Training loss history

## Project Structure

```
CycleGanMLX/
├── train.py                 # Main training script
├── cyclye_gan_model.py      # CycleGAN model class
├── models/
│   ├── networks.py          # Generator and Discriminator definitions
│   └── layers.py            # Custom MLX layers
├── data/
│   ├── unaligned_dataset.py # Dataset loader for unpaired images
│   └── base_dataset.py      # Base dataset utilities
├── util/
│   ├── image_pool.py        # Image buffer for training stability
│   └── visualizer.py        # Training visualization
├── options/                 # Configuration options
└── requirements.txt         # Python dependencies
```

## References

- [Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks](https://arxiv.org/abs/1703.10593) (Zhu et al., ICCV 2017)
- [MLX Framework](https://github.com/ml-explore/mlx)
- [Original CycleGAN PyTorch](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix)

## License

MIT License
