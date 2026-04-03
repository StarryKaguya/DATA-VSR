# DATA-VSR

Official PyTorch implementation of the ICASSP 2025 paper  
**DATA-VSR: Dynamic Trajectory Attention and Texture Adaptive Rooter for Video Super-Resolution**.

[English](README.md) | [简体中文](README_CN.md)

## Overview

This repository is a cleaned open-source release of our paper code on top of BasicSR.

The paper name and the released implementation names are intentionally mapped as follows:

| Paper concept | Code name in this repo |
| --- | --- |
| DATA-VSR | `RSTE_V2` |
| Training wrapper | `RSTE_Model` |
| Main architecture file | `basicsr/archs/rste_v2_arch.py` |

We keep `network_g.type: RSTE_V2` unchanged in the public configs so the released code stays faithful to the original implementation.

## Main Ideas

### 1. Dynamic Trajectory Attention

The dynamic trajectory attention module is implemented around `LTAM` in
[`basicsr/archs/rste_v2_arch.py`](/opt/data/private/hlf/DATA-VSR/basicsr/archs/rste_v2_arch.py).
The model first predicts dynamic masks from adjacent-frame feature differences and then uses those masks to guide long-range trajectory matching and sparse feature aggregation.

### 2. Texture-Adaptive Router

Texture-aware routing is implemented by combining:

- DCT-based texture mask generation in `generate_TextureMask`
- selective refinement in `SEN`

Complex-texture patches receive stronger refinement, while easier regions follow a cheaper path.

### 3. Sparse Dynamic-Mask Supervision

Mask learning is supervised through the training wrapper and sparsity regularizer:

- [`basicsr/models/rste_model.py`](/opt/data/private/hlf/DATA-VSR/basicsr/models/rste_model.py)
- [`basicsr/losses/sparsity_loss.py`](/opt/data/private/hlf/DATA-VSR/basicsr/losses/sparsity_loss.py)

This keeps the dynamic routing behavior stable while encouraging sparse activation.

## Repository Layout

```text
DATA-VSR/
├── basicsr/
├── options/
│   ├── train/RSTE-Net/train_RSTE_V2_Vimeo.yml
│   ├── train/RSTE-Net/train_RSTE_V2_REDS.yml
│   ├── test/RSTE-Net/test_RSTE_V2_Vimeo90K.yml
│   ├── test/RSTE-Net/test_RSTE_V2_UDM10_BD.yml
│   └── test/RSTE-Net/test_RSTE_V2_REDS4.yml
├── scripts/
│   ├── dist_train.sh
│   └── dist_test.sh
└── experiments/pretrained_models/
    ├── DATA-VSR/
    └── flownet/
```

This release intentionally excludes experiment logs, checkpoints, notebooks, visualization folders, and dataset copies.

## Installation

We locally smoke-checked this release with:

- Python `3.9.13`
- PyTorch `1.13.1`
- torchvision `0.14.1`
- `torch-dct`

Example setup:

```bash
conda create -n datavsr python=3.9 -y
conda activate datavsr

pip install torch==1.13.1 torchvision==0.14.1
pip install -r requirements.txt
python setup.py develop
```

If you already have a working environment, the only project-specific extra dependency compared with many BasicSR setups is `torch-dct`.

If your environment already contains another `basicsr` package, run the commands from the repository root after `python setup.py develop`, or prepend the local path explicitly:

```bash
export PYTHONPATH="$(pwd):${PYTHONPATH}"
```

## Dataset Layout

The provided configs expect the following folder structure:

```text
datasets/
├── REDS/
│   └── train/
│       ├── train_sharp/
│       ├── train_sharp_bicubic/
│       ├── train_sharp_with_val.lmdb
│       └── train_sharp_bicubic_with_val.lmdb
├── UDM10/
│   └── data/UDM10/
│       ├── BDx4/
│       └── GT/
└── Viemo90K/
    └── vimeo_septuplet/
        ├── GT/
        ├── BIx4/
        └── BDx4/
```

Note: the historical config name is `Viemo90K` in this codebase. The public README keeps that spelling so the paths match the released YAML files exactly.

## Checkpoint Placement

This repository does not track `.pth` files in git.

Place the released checkpoints under:

```text
experiments/pretrained_models/DATA-VSR/
├── RSTE_V2_Start.pth
├── RSTE_V2_Vimeo_BD_Start.pth
├── RSTE_V2_Vimeo_BD.pth
├── RSTE_V2_Vimeo_BI.pth
└── RSTE_V2_REDS4.pth
```

Place the SPyNet weight under:

```text
experiments/pretrained_models/flownet/spynet_sintel_final-3d2a1287.pth
```

If you want to train from scratch, set `path.pretrain_network_g: ~` in the corresponding training config.

## Train

Train on Vimeo-90K BD:

```bash
python basicsr/train.py -opt options/train/RSTE-Net/train_RSTE_V2_Vimeo.yml
```

Fine-tune on REDS:

```bash
python basicsr/train.py -opt options/train/RSTE-Net/train_RSTE_V2_REDS.yml
```

For multi-GPU training:

```bash
bash scripts/dist_train.sh 4 options/train/RSTE-Net/train_RSTE_V2_Vimeo.yml
```

## Test

Test on Vimeo-90K BI:

```bash
python basicsr/test.py -opt options/test/RSTE-Net/test_RSTE_V2_Vimeo90K.yml
```

Test on UDM10 BD:

```bash
python basicsr/test.py -opt options/test/RSTE-Net/test_RSTE_V2_UDM10_BD.yml
```

Test on REDS4:

```bash
python basicsr/test.py -opt options/test/RSTE-Net/test_RSTE_V2_REDS4.yml
```

For multi-GPU testing:

```bash
bash scripts/dist_test.sh 4 options/test/RSTE-Net/test_RSTE_V2_REDS4.yml
```

## Citation

If you use this repository, please cite the paper:

```bibtex
@inproceedings{he2025datavsr,
  author    = {Linfeng He and Meiqin Liu and Qi Tang and Chao Yao and Yao Zhao},
  title     = {DATA-VSR: Dynamic Trajectory Attention and Texture Adaptive Rooter for Video Super-Resolution},
  booktitle = {2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2025},
  doi       = {10.1109/ICASSP49660.2025.10890509}
}
```

## Acknowledgement

This release is built on top of [BasicSR](https://github.com/XPixelGroup/BasicSR). We thank the BasicSR authors and contributors for the open-source training and evaluation framework.

## License

This project is released under the [Apache 2.0 license](LICENSE.txt). Additional third-party license notes are included in [LICENSE/README.md](/opt/data/private/hlf/DATA-VSR/LICENSE/README.md).
