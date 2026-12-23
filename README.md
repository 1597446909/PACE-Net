# PACE-Net

PACE-Net 从原子结构预测钒 K 边的 EXAFS 谱。v15 模型使用 [MACE](https://github.com/ACEsuit/mace) 提取原子环境特征，再结合径向几何、散射路径和顶点散射信息，输出 201 个波数点上的 χ(k)。对大型构型，可按局域环境选取代表位点并加权计算平均谱。

## 安装

在独立的 Python 3.10 或更高版本环境中，进入仓库根目录执行以下命令。训练和全体系预测需要支持 CUDA 的 PyTorch。单点预测也可在 CPU 上运行。

```bash
python -m pip install -e .
```

安装程序会安装 `mace-torch==0.3.17`。本仓库的 Python 包名为 `pace_net`，编码器来自外部依赖 `mace`。请从本仓库根目录运行下面的命令，避免其他目录中的同名包影响导入。

## 单点预测

准备已有的 v15 权重和一个包含吸收位点的 `feff.inp` 文件。以下命令按两列写出 k 和 χ(k)。将 `cpu` 换成 `cuda` 可使用 GPU。

```bash
python -m pace_net.cli.eval_spectrum --model outputs/v15/v15_stage2/best.pt --input feff.inp --output outputs/prediction/predicted_chi.dat --device cpu
```

## 训练

数据集和权重需另行准备。将 `mace-mpa-0-medium.model` 放在仓库根目录，分别将训练、验证和测试样本放入 `pred_demo/train/`、`pred_demo/valid/`、`pred_demo/test/`。每个样本使用独立子目录，包含 `feff.inp` 和 `chi.dat`。

```bash
# 小样本试训，八个阶段各运行一轮
python -m scripts.retrain_v15 --smoke

# 正式训练
python -m scripts.retrain_v15
```

正式训练生成的模型位于 `outputs/v15/v15_stage2/best.pt`。训练配置见 [configs/v15](configs/v15)。

## 全体系平均谱

使用纯钒构型和已有的 v15 权重。聚类参数见 [config.yaml](config.yaml)，输出目录须为新目录。

```bash
python -m scripts.eval_environment_spectrum --model outputs/v15/v15_stage2/best.pt --input frame.xyz --output outputs/average
```

## 测试

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

训练流程测试会生成小型模型和样本。真实数据回归测试使用 `pred_demo/train/struc_1` 至 `struc_30`，未放置训练集时自动跳过。

详见[模型与算法](MODEL_AND_ALGORITHM.md)和[训练与推理指南](SERVER_TRAINING.md)。
