# DATA-VSR

这是 ICASSP 2025 论文  
**DATA-VSR: Dynamic Trajectory Attention and Texture Adaptive Rooter for Video Super-Resolution**  
的官方 PyTorch 开源实现。

[English](README.md) | [简体中文](README_CN.md)

## 项目说明

这个仓库是在 BasicSR 框架之上整理出来的论文代码开源版本。

论文名和当前实现名的对应关系如下：

| 论文概念 | 仓库中的实现名 |
| --- | --- |
| DATA-VSR | `RSTE_V2` |
| 训练封装 | `RSTE_Model` |
| 主模型文件 | `basicsr/archs/rste_v2_arch.py` |

为了保持和原始实验代码一致，公开配置中的 `network_g.type` 仍然保留为 `RSTE_V2`。

## 核心创新

### 1. 动态轨迹注意力

动态轨迹注意力主要实现于
[`basicsr/archs/rste_v2_arch.py`](/opt/data/private/hlf/DATA-VSR/basicsr/archs/rste_v2_arch.py)
中的 `LTAM` 模块。模型先通过相邻帧特征差异生成动态掩码，再利用该掩码进行长时轨迹匹配和稀疏特征聚合。

### 2. 纹理自适应路由

纹理自适应机制由两部分组成：

- `generate_TextureMask` 中基于 DCT 的纹理掩码生成
- `SEN` 中对复杂纹理块的选择性增强

这样可以让复杂纹理区域走更强的精细分支，而简单区域保持更轻量的处理路径。

### 3. 动态掩码稀疏监督

动态掩码的训练监督位于：

- [`basicsr/models/rste_model.py`](/opt/data/private/hlf/DATA-VSR/basicsr/models/rste_model.py)
- [`basicsr/losses/sparsity_loss.py`](/opt/data/private/hlf/DATA-VSR/basicsr/losses/sparsity_loss.py)

该设计一方面稳定掩码学习，另一方面通过稀疏约束避免路由过于密集。

## 仓库结构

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

本次开源有意去除了实验日志、训练权重、notebook、可视化结果和本地数据副本。

## 安装

本地已在以下环境做过基础冒烟验证：

- Python `3.9.13`
- PyTorch `1.13.1`
- torchvision `0.14.1`
- `torch-dct`

参考安装方式：

```bash
conda create -n datavsr python=3.9 -y
conda activate datavsr

pip install torch==1.13.1 torchvision==0.14.1
pip install -r requirements.txt
python setup.py develop
```

如果你已经有可用的 BasicSR 环境，这个项目额外需要重点确认的依赖是 `torch-dct`。

如果你的环境里已经装过别的 `basicsr` 包，请在仓库根目录执行 `python setup.py develop` 之后再运行命令，或者显式把当前仓库加入 `PYTHONPATH`：

```bash
export PYTHONPATH="$(pwd):${PYTHONPATH}"
```

## 数据集目录

当前公开配置默认使用如下目录结构：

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

注意：这套历史代码里沿用了 `Viemo90K` 这个目录拼写。为了保证配置文件可直接运行，README 也保持了同样的路径写法。

## 权重放置位置

本仓库不会把 `.pth` 权重直接提交到 git。

请将公开权重放到：

```text
experiments/pretrained_models/DATA-VSR/
├── RSTE_V2_Start.pth
├── RSTE_V2_Vimeo_BD_Start.pth
├── RSTE_V2_Vimeo_BD.pth
├── RSTE_V2_Vimeo_BI.pth
└── RSTE_V2_REDS4.pth
```

请将 SPyNet 权重放到：

```text
experiments/pretrained_models/flownet/spynet_sintel_final-3d2a1287.pth
```

如果你想从头训练，可以把对应训练配置中的 `path.pretrain_network_g` 改成 `~`。

## 训练

Vimeo-90K BD 训练：

```bash
python basicsr/train.py -opt options/train/RSTE-Net/train_RSTE_V2_Vimeo.yml
```

REDS 微调：

```bash
python basicsr/train.py -opt options/train/RSTE-Net/train_RSTE_V2_REDS.yml
```

多卡训练：

```bash
bash scripts/dist_train.sh 4 options/train/RSTE-Net/train_RSTE_V2_Vimeo.yml
```

## 测试

Vimeo-90K BI 测试：

```bash
python basicsr/test.py -opt options/test/RSTE-Net/test_RSTE_V2_Vimeo90K.yml
```

UDM10 BD 测试：

```bash
python basicsr/test.py -opt options/test/RSTE-Net/test_RSTE_V2_UDM10_BD.yml
```

REDS4 测试：

```bash
python basicsr/test.py -opt options/test/RSTE-Net/test_RSTE_V2_REDS4.yml
```

多卡测试：

```bash
bash scripts/dist_test.sh 4 options/test/RSTE-Net/test_RSTE_V2_REDS4.yml
```

## 引用

如果这个仓库对你的研究有帮助，请引用我们的论文：

```bibtex
@inproceedings{he2025datavsr,
  author    = {Linfeng He and Meiqin Liu and Qi Tang and Chao Yao and Yao Zhao},
  title     = {DATA-VSR: Dynamic Trajectory Attention and Texture Adaptive Rooter for Video Super-Resolution},
  booktitle = {2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2025},
  doi       = {10.1109/ICASSP49660.2025.10890509}
}
```

## 致谢

本项目基于 [BasicSR](https://github.com/XPixelGroup/BasicSR) 框架整理与扩展。感谢 BasicSR 作者和社区贡献者提供的开源训练与评测基础设施。

## 许可证

本项目采用 [Apache 2.0 license](LICENSE.txt) 开源。第三方许可证说明见 [LICENSE/README.md](/opt/data/private/hlf/DATA-VSR/LICENSE/README.md)。
