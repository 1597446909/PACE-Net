# PACE-Net

基于 [MACE](https://github.com/ACEsuit/mace) 的 v15 模型预测钒 K 边 EXAFS 谱。单个位点预测从 `feff.inp` 读取原子结构和吸收位点，输出 201 个点的 `k` 和 `χ(k)`。全体系预测对局域环境聚类，计算代表位点的谱并按原子数加权平均。

## 安装

在仓库根目录使用 Python 3.10 或更高版本。训练和全体系预测需要支持 CUDA 的 PyTorch。

```bash
python -m pip install -e .
python -m pip install -r requirements/environment-spectrum.txt
```

## 训练

仓库仅包含源码、配置、测试和文档。请将预训练权重 `mace-mpa-0-medium.model` 放在仓库根目录，将数据分别放入 `pred_demo/train/`、`pred_demo/valid/`、`pred_demo/test/`。每个样本单独建一个子目录，包含 `feff.inp` 和 `chi.dat`。

```bash
# 小样本试训，八个阶段各运行一轮
python -B -m scripts.retrain_v15 --smoke

# 正式训练
python -B -m scripts.retrain_v15
```

正式训练生成的最终权重位于 `outputs/v15/v15_stage2/best.pt`。

## 预测

已有完整 v15 权重时，可直接指定 `--model` 路径。单个位点预测只需结构文件，添加 `--evaluate` 可用同目录的 `chi.dat` 评估结果。

```bash
python -B -m mace.cli.eval_spectrum --model outputs/v15/v15_stage2/best.pt --input pred_demo/train/struc_1/feff.inp --output outputs/prediction/predicted_chi.dat --device cuda

python -B -m scripts.eval_environment_spectrum --model outputs/v15/v15_stage2/best.pt --input frame.xyz --output outputs/average
```

全体系预测参数见 [config.yaml](config.yaml)。详见[训练与推理指南](SERVER_TRAINING.md)、[模型与算法](MODEL_AND_ALGORITHM.md)及 [MACE 许可证](LICENSE.md)。
