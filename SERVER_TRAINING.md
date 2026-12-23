# v15 完整训练

v15 训练与推理使用两份权重：`mace-mpa-0-medium.model` 是训练起点，`outputs/v15/v15_stage2/best.pt` 是服务器同步的最终最优 v15 模型。完整重训从前者开始，不读取历史谱模型、缓存、谱基或训练记录。

## 环境与输入

在项目根目录使用安装了本项目的 Python 环境，以及能够运行 PyTorch 的 CUDA GPU。当前 Windows 验证环境为 `E:\anaconda3\python.exe`、PyTorch 2.7.1+cu126。

服务器环境准备：

```bash
python -m pip install -e .
```

必须保留 `pred_demo/train/`、`pred_demo/valid/`、`pred_demo/test/`、`configs/v15/` 和根目录 MACE 权重。训练、验证、测试按这三个目录固定划分，仅纳入同时存在 `feff.inp` 与 `chi.dat` 的样本。缺少光谱的目录会报告排除数量；有文件但没有有效数值光谱时直接报错。样本 ID 使用 `train/struc_1` 等相对路径，避免不同集合独立编号时混淆。

## 运行

```bash
# 小样本验证：16/4/4，各阶段一轮
python -B -m scripts.retrain_v15 --smoke

# 正式训练
python -B -m scripts.retrain_v15
```

Windows 将 `python` 替换为 `& E:\anaconda3\python.exe`。小样本试训会复制选中的输入到 `tmp/v15_smoke/data/`，不需要创建符号链接的权限。

流程依次训练冻结谱头、完整编码器、Fourier 几何分支、共享核、环境修正、S1，以及完整 v15 的两个阶段。正式阶段最多 300 轮，早停 patience=15；v15 第一阶段学习率 1e-4，第二阶段 1e-5。参数保留在六份阶段 YAML 及准备脚本中。

S1 完成后，`scripts/prepare_v15_retrain.py` 从本次训练集生成路径缓存、谱输出基、归一化尺度和 rank-2 门控初值，再写入两个 v15 阶段使用的配置。训练阶段不读取测试标签；全部训练结束后评估留出测试集。

正式输出目录为 `outputs/v15/`，试训为 `tmp/v15_smoke/`。`status.json` 记录当前阶段；对应的 `<stage>.log` 保存详细日志。存在 `status.json` 时，入口会直接报错，避免覆盖已有运行。

## 结果与推理

完成后，`status.json` 中的 `state` 为 `complete`，最终 checkpoint 为 `v15_stage2/best.pt`。测试结果保存为 `test_metrics.json` 和 `test_predictions.npz`。

```bash
python -B -m scripts.visualize_v15_retrain outputs/v15
python -B -m mace.cli.eval_spectrum --model outputs/v15/v15_stage2/best.pt --input pred_demo/train/struc_1/feff.inp --output outputs/prediction/predicted_chi.dat --device cuda
```

可视化使用本次最终 v15 阶段的训练曲线及最终预测，不读取前置阶段的历史曲线。推理只需完整 checkpoint 和结构输入；加 `--evaluate` 才会读取参考光谱并生成评估结果。

## 全体系分块 MACE 编码

`mace/modules/chunked_encoder.py` 从现有 v15 checkpoint 提取完整 MACE 节点特征。每个空间块包含核心区及 12 Å 边界邻域，支持全周期正交/倾斜晶胞和非周期结构。两层 6 Å 消息传递所需的邻域完整保留；仅输出核心原子，并按输入原子编号写回。模型权重和谱头保持原样。

服务器运行验证和性能测试：

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 小体系：逐原子比较完整的 640 维特征，包含周期、倾斜晶胞、非周期三种情况
.venv/bin/python -B -m scripts.benchmark_chunked_encoder \
  --input MD_for_EXAFS/0GPa/300K/dump.xyz \
  --mode validate --core-size 16 --output outputs/chunk_validation

# 3456 × 7 × 7 × 6 = 1,016,064 原子，实际编码全部原子
.venv/bin/python -B -m scripts.benchmark_chunked_encoder \
  --input MD_for_EXAFS/0GPa/300K/dump.xyz \
  --mode benchmark --repeat 7 7 6 --core-size 24 --check-repeat \
  --output outputs/chunk_million
```

输出目录必须为新目录。`--core-size` 是核心块的目标宽度（Å），`--halo` 默认 12 Å，不能小于编码器层数乘以截断半径。测试使用 FP32；对照容差为 `rtol=1e-4, atol=5e-5`，实际最大误差和相对 L2 误差写入报告。`--check-repeat` 用原周期单胞的整图特征逐一检查所有重复原子，同时确认每个原子只输出一次。

`features.npy` 按原始原子顺序保存全部 640 个节点通道，可用 `np.load(path, mmap_mode="r")` 分块读取；谱头使用的 256 个标量通道索引保存在 `report.json` 的 `scalar_indices` 中。`blocks.jsonl` 记录每块的原子数、边数和耗时；`report.json` 记录总耗时、建图/编码/校验耗时、峰值分配显存和峰值缓存显存。`elapsed_seconds` 包含空间索引、建图、GPU 编码、逐原子校验和特征写盘；`encode_seconds` 统计数据上卡、前向和核心特征返回 CPU，模型加载和预热另列。

## 局域环境聚类与平均 EXAFS

入口为 `scripts/eval_environment_spectrum.py`。当前实现针对 v15 的纯 V 模型；无参考时统一聚类，提供同温压正常 BCC 参考时校准热扰动。整个输入体系都经过 MACE 编码，保留完整 12 Å 感受野；只对选出的真实代表位点计算现有 9 Å 谱头，最后得到所有吸收原子的加权平均谱。

```bash
.venv/bin/python -m pip install -r requirements/environment-spectrum.txt

# 创建热扰动正常参考及两组空位、局部剪切、随机位移测试构型，逐原子计算平均谱对照
.venv/bin/python -B -m scripts.validate_environment_spectrum \
  --output outputs/environment_validation

# 431 × 13 × 14 × 13 = 1,019,746 原子，执行完整流程
.venv/bin/python -B -m scripts.eval_environment_spectrum \
  --input outputs/environment_validation/held_out/structure.xyz \
  --reference outputs/environment_validation/normal_reference.xyz \
  --repeat 13 14 13 --core-size 24 \
  --full-reference outputs/environment_validation/held_out/full_reference.npz \
  --output outputs/environment_million
```

真实构型直接传入 `--input`，省略 `--repeat`；`--reference` 可省略，提供时指向同温压正常 BCC 结构。输入和参考均读取文件的第一帧。沿用上节的线程和 CUDA 内存环境变量。`--full-reference` 仅用于已知周期基胞全部位点谱的重复体系验证。

算法与权重：

1. 从最近 14 个邻居计算排序键长、Q2/Q4/Q6、中心对称性、BCC 径向残差和局域晶格常数。正常参考的 99.5% 分位值乘 1.4 给出热噪声阈值；超过阈值的位点进入畸变层。两层始终分别聚类，不互相合并。
2. 结合几何量与全体系 MACE 的 256 个标量通道；PCA 保留至少 99.5% 方差。通过正常参考阈值的 BCC 位点合为一个正常类，热扰动分布由簇内多个代表覆盖；畸变层用 BIRCH 聚类并合并相近原型。默认 `--cluster-radius 0.8`，减小会增加畸变环境类。特征缩放保留数值噪声下限，避免将对称性零通道的浮点误差放大。
3. 每簇从默认至多 2048 个候选原子中，用核均值选取互补代表，并求非负积分权重；候选上限由 `--candidates-per-cluster` 调整。默认每簇至多 128 个代表，可用 `--representatives-per-cluster` 调整。距离小于 0.03 的近等价环境不重复选点。一个环境类可以保留多个热扰动代表，无需将相似正常晶格继续拆成许多类别。
4. 若簇含 N_c 个原子、簇内代表权重为 α_cj，则最终权重为 `(N_c / N_total) × α_cj`；所有权重非负且和为 1。簇内权重由结构/特征分布确定，预测时不读取全原子参考谱。三条路径分支共享一次 Numba 路径枚举，减少代表位点谱头的 CPU 开销。

输出：`scalar_features.npy` 是按原子编号保存的全体系 256 维特征；`clusters.npz` 保存每个原子的类别/畸变标记、真实代表编号、簇原子数及最终权重；`spectra.npz` 保存代表谱与平均谱；`average_chi.dat` 的两列是 k 和平均 χ(k)。`report.json` 包含各阶段耗时、类别数、代表数、峰值显存与主存；`blocks.jsonl` 保存编码分块耗时。

验证参考使用完整感受野 MACE 和现有谱头逐原子计算得到的平均谱，以 k²χ 的相对 L2 衡量代表压缩误差。验收要求：整体误差 ≤1%，畸变子群平均误差 ≤2%，受控缺陷核心检出率 ≥90%，远离缺陷的正常区域误报率 ≤2%，理想晶格只保留一个类和一个代表。参数在第一组构型选择后固定用于另一组独立扰动构型。

代表预算需要用对应温压的小体系全原子平均谱校准。人工测试使用位移标准差 0.025 Å、默认 128 个代表上限；现有 `0GPa/300K` MD 的热扰动更宽，校准后使用 4096 个候选、1024 个代表上限。对这份 MD 的百万原子运行命令为：

```bash
.venv/bin/python -B -m scripts.eval_environment_spectrum \
  --input MD_for_EXAFS/0GPa/300K/dump.xyz \
  --reference MD_for_EXAFS/0GPa/300K/dump.xyz \
  --repeat 7 7 6 --core-size 24 \
  --candidates-per-cluster 4096 --representatives-per-cluster 1024 \
  --output outputs/environment_million_md
```

### 2026-10-26 周期扩胞基准（局域环境大量重复）

服务器使用 RTX 5090 32 GB、14 核 CPU 配额、FP32。报告保存在服务器及本地的 `outputs/environment_exafs_20261026/`。时间从主流程入口起计，包含读取输入、加载模型、全部原子编码、几何描述、聚类、代表谱计算与结果写盘。

| 对照体系 | 原子数 | 环境类 | 代表位点 | 平均 k²χ 相对 L2 误差 |
|---|---:|---:|---:|---:|
| 人工缺陷校准构型 | 431 | 35 | 201 | 0.639% |
| 独立扰动缺陷构型 | 431 | 35 | 191 | 0.545% |
| 现有 0 GPa / 300 K MD | 3456 | 2 | 884 | 0.775% |

两组人工构型的受控缺陷核心检出率均为 100%；远处正常区域误报率分别为 0%、0.380%。理想 BCC 的 432 个等价原子只形成一个类、一个代表。真实 MD 的两类为一个正常类和一个超出参考阈值的尾部位点。

百万人工缺陷体系由独立扰动构型周期扩胞获得，共 1,019,746 个原子；全部原子实际编码、分类，平均谱以周期基胞的全位点结果对照。共 40 个环境类、194 个代表，整体误差 0.845%，畸变子群误差 0.257%。总耗时 272.49 秒：编码 232.59 秒、几何描述 26.77 秒、聚类/选点 7.63 秒、代表谱 3.96 秒，其余为加载与输出。峰值分配显存 11.95 GiB、缓存显存 14.21 GiB，进程峰值主存 3.25 GiB。

现有 MD 周期扩胞的 1,016,064 个原子也完成了同一流程：共 2 类、884 个代表，整体误差 0.646%。总耗时 302.11 秒：编码 225.73 秒、几何描述 26.04 秒、聚类/选点 42.20 秒、代表谱 6.29 秒。峰值分配显存 11.59 GiB、缓存显存 13.79 GiB，进程峰值主存 3.47 GiB。两份百万原子报告分别位于 `million_defects/report.json` 和 `million_md/report.json`，平均谱保存在各自的 `average_chi.dat`。

融合路径统计与原谱头在常压/高压的六个位点上对照，k²χ 相对差异分别为 4.60×10⁻⁶、9.74×10⁻⁶；既有环境几何、路径特征、checkpoint 回归测试三项通过。`validation_comparison.png`/`.pdf` 展示小体系完整平均与代表平均的曲线及残差。

## 独立随机缺陷百万原子验证

上述周期扩胞保留了小胞内重复的环境，194 个代表位点受这种重复性影响。新的独立基准位于 `outputs/independent_environment_20261026/`。

`scripts/generate_random_defects.py` 在整个 80×80×80 BCC 周期盒内建立 1,024,000 个晶格位置，随后全局随机移除 24,000 个，得到恰好 1,000,000 个 V 原子。每个原子独立叠加标准差 0.04 Å 的热位移；256 个局部剪切区域的中心、方向、半径和强度独立随机，384 个额外随机位移区域也独立分布。缺陷构型没有被平铺；完整周期盒的边长为 238.8 Å。最短原子间距为 1.424 Å，生成和写盘耗时 7.30 秒。

结构的 `defect_tags` 保存空位最近两壳邻域、剪切中心区、强随机位移原子的真值标记；`normal_control` 标记远离缺陷的正常对照区域。聚类只读取坐标和模型特征，不读取这些真值。诊断同时统计各类型全部核心和不与其他类型重叠的独立核心。正常参考另用独立随机数生成，匹配晶格常数和热位移幅度。这是未做能量弛豫的受控缺陷压力测试构型。

在百万体系上，最近 14 个排序键长按 10⁻⁵ Å 量化后得到 1,000,000 个不同描述子。独立核心检出率：空位 100%、剪切 99.966%、随机位移 99.916%；88,475 个正常对照原子的误报率为 0.069%。

可复现命令（使用新的输出目录）：

```bash
# 生成全局随机构型，不使用 --repeat
.venv/bin/python -B -m scripts.generate_random_defects \
  --cells 80 --seed 2026102701 --output outputs/random_defect_benchmark/input

# 两个独立 5359 原子小体系，整图/分块特征及全原子平均谱验证
.venv/bin/python -B -m scripts.validate_random_defects \
  --reference outputs/random_defect_benchmark/input/normal_reference.xyz \
  --normal-representatives 1024 --representatives-per-cluster 256 \
  --candidates-per-cluster 4096 \
  --output outputs/random_defect_benchmark/small_validation

# 全部百万原子重新编码，再聚类、选择代表、预测和加权平均
.venv/bin/python -B -m scripts.eval_environment_spectrum \
  --input outputs/random_defect_benchmark/input/structure.xyz \
  --reference outputs/random_defect_benchmark/input/normal_reference.xyz \
  --core-size 24 --cluster-radius 1.6 \
  --normal-representatives 1024 --representatives-per-cluster 256 \
  --candidates-per-cluster 4096 \
  --output outputs/random_defect_benchmark/prediction

# 在该百万体系上独立计算参考谱，不借用小胞平均谱
.venv/bin/python -B -m scripts.audit_environment_spectrum \
  --input outputs/random_defect_benchmark/input/structure.xyz \
  --prediction outputs/random_defect_benchmark/prediction \
  --samples 131072 --seed 2026102800 \
  --output outputs/random_defect_benchmark/audit
```

`geometry.npy` 记录所有原子的几何描述子，供审计复用。独立参考按缺陷真值、正常/畸变标记和畸变强度分层，无放回抽样；小样本层至少取 512 个，不足时取全层，因此实际样本数可以超过 `--samples`。参考均值按真实层人口加权，协方差包含有限总体修正。报告给出误差点估计、近似 95% 区间，以及由参考均值置信球得到的保守近似 95% 相对误差上界；验收使用后者，要求整体 ≤1%、畸变子群 ≤2%。参考计算单独计时。

初始预算（正常类上限 512、其他簇上限 128）用了 4,300 个代表、39 个类，完整推理 278.29 秒。独立 71,475 位点参考得到整体误差点估计 0.957%，但保守上界为 1.228%，因此没有据此宣布通过。随后增加代表预算，并使用新随机种子的另一组参考验证最终结果。

最终预算为：正常类最多 1024 个代表、每个畸变类最多 256 个代表、每类最多 4096 个候选。两组独立 5359 原子小体系实际选择 2057、2050 个代表，全原子平均谱误差为 0.443%、0.355%，畸变子群误差为 1.009%、0.679%，详见 `selected_budget_validation.json`。整图与分块 MACE 标量特征的最大绝对差异为 1.04×10⁻⁵、1.23×10⁻⁵。初始预算的半径敏感性对照中，半径 0.8 将两组小体系拆成 402、403 类；半径 1.6 仅需 23、30 类并满足精度要求；半径 2.0 在校准体系上产生 3.718% 的畸变子群误差。这个对照用于检查分簇粒度，不能把“正常类只有一个”本身作为不过度分簇的证据。

最终完整推理位于 `prediction_verified/`：全部 1,000,000 个原子重新编码，未复用开发阶段的特征缓存；完整耗时 357.43 秒。分配显存峰值 12.03 GiB，缓存显存峰值 14.30 GiB，进程主存峰值 3.66 GiB。构型生成另需 7.30 秒，两项合计约 6.08 分钟。

百万体系共 39 个统计类（正常 1、畸变 38），最终有非零权重的真实代表位点为 7709 个（正常 804、畸变 6905）。统计类描述一段连续的环境分布，不意味着类内原子局域结构相同。畸变类最近中心距离的最小值为 1.192，高于合并阈值 0.8；没有单原子簇，最小簇含 2 个原子。全部正常与畸变位点分层选点，权重中保留真实类别人口。

| 阶段 | 秒 |
|---|---:|
| 输入与模型加载 | 3.87 |
| 全体系 MACE 编码 | 213.44 |
| 几何描述与正常/畸变判别 | 27.18 |
| 聚类、代表选取与权重求解 | 83.04 |
| 代表谱预测 | 29.86 |
| 完整主流程（含其余输出操作） | 357.43 |

固定最终参数后，以新的随机种子 `2026102800` 从这个百万原子体系中独立抽取 135,716 个位点计算参考谱。最终报告 `audit_final/report.json` 的 `accuracy_target_passed` 为 `true`：

| 平均谱 | k²χ 相对 L2 误差点估计 | 保守近似 95% 上界 | 验收上限 |
|---|---:|---:|---:|
| 全体 1,000,000 个吸收原子 | 0.526% | 0.711% | 1% |
| 476,717 个畸变位点 | 1.201% | 1.677% | 2% |

独立参考计算耗时 464.41 秒，作为精度验证单独记录。以上误差衡量代表加权平均相对当前模型逐位点计算的压缩误差。`independent_validation.png`/`.pdf` 给出实际百万体系切片、分簇半径敏感性、最终平均谱和残差；平均谱数据为 `prediction_verified/average_chi.dat`。

服务器完整目录：`/root/shared-nvme/mace_v15_20261012/outputs/independent_environment_20261026/`。百万原子坐标在 `million/structure.xyz`，全原子标量特征在 `prediction_verified/scalar_features.npy`。本地同步了最终聚类/代表权重、谱、报告及图；百万原子坐标、全量特征与参考抽样逐位点谱保留在服务器。

## 含缺陷与无缺陷 BCC V 的 k / R 空间对比

对照目录为 `outputs/defect_control_20261026/`。无缺陷对照恢复同一 238.8 Å 周期盒的全部 1,024,000 个 BCC 位点，使用缺陷生成器原始随机种子及相同逐晶格位点热位移（每个笛卡尔分量标准差 0.04 Å），不添加空位、局部剪切或额外随机位移。含缺陷构型为删去 24,000 个空位后的 1,000,000 个原子。两者采用同一 v15 checkpoint、完整 MACE 感受野，并按各自吸收原子数取平均；曲线不分别缩放峰高。两份构型均为受控未弛豫结构。

以下为本次运行命令，复算时应换用新的输出目录，并沿用前述线程环境变量：

```bash
.venv/bin/python -B -m scripts.generate_bcc_control \
  --defect-metadata outputs/independent_environment_20261026/million/generation.json \
  --output outputs/defect_control_20261026/control_input

.venv/bin/python -B -m scripts.eval_environment_spectrum \
  --input outputs/defect_control_20261026/control_input/structure.xyz \
  --reference outputs/independent_environment_20261026/million/normal_reference.xyz \
  --core-size 24 --cluster-radius 1.6 \
  --normal-representatives 1024 --representatives-per-cluster 256 \
  --candidates-per-cluster 4096 \
  --output outputs/defect_control_20261026/control_prediction

.venv/bin/python -B -m scripts.plot_defect_control \
  --defect outputs/independent_environment_20261026/prediction_verified \
  --control outputs/defect_control_20261026/control_prediction \
  --output outputs/defect_control_20261026/comparison
```

傅里叶变换复用 `mace.cli.eval_spectrum.fourier_transform`：模型完整 k 网格 0–10 Å⁻¹、k² 加权、Hann 窗、梯形积分，规范为 `FT(R) = integral k² chi(k) Hann(k) exp(2 i k R) dk / sqrt(2 pi)`。R 空间展示该复数变换的幅值，不作散射相位校正；下方差值图为两个幅值相减，而不是差谱的变换幅值。保存 R=0–10 Å 的数据，图中显示 0–8 Å。

`comparison/k_space.dat` 保存 k、两条 χ、两条 k²χ 及差值；`comparison/r_space.dat` 保存 R、两条变换幅值及各自实部和虚部。`comparison/comparison.npz` 保存同一组完整数据；图片为 `comparison/defect_vs_control.png` 和 `.pdf`。

无缺陷对照完整推理耗时 303.63 秒，实际使用 1619 个代表，峰值分配显存 12.39 GiB。几何阈值将 745 个热扰动尾部位点标为畸变（占 0.073%）；对照构型仍未添加任何空位、剪切或额外随机位移，不能把这个阈值标记解释为生成了缺陷。

相对无缺陷对照，含缺陷平均谱的 k²χ 相对 L2 差异为 28.78%，R=0–8 Å 变换幅值的相对 L2 差异为 26.75%。R≈2.1 Å 的主峰高度由 2.036 降至 1.611 Å⁻³，降低约 20.9%。这些是两份模型预测之间的变化量；未相位校正的峰位置不直接作为实际原子间距解释。

无缺陷对照另以随机种子 2026102901 无放回均匀抽取 32,768 个原子，逐位点预测并对照代表平均谱。k²χ 相对 L2 误差为 0.522%，保守近似 95% 上界为 0.734%；协方差包含有限总体修正，置信球使用 4000 次高斯均值抽样。验证耗时 143.82 秒，报告为 `control_check/report.json`，逐位点参考数据留在服务器 `control_check/reference.npz`。含缺陷谱沿用上节通过验证的结果。两组平均谱的近似误差均明显小于本次模型预测的缺陷/对照差异。

## 四种独立缺陷：空位、局部剪切、螺位错、刃位错

输出目录为 `outputs/defect_types_20261026/`。为了容纳两种位错并保持配对对照，五组构型使用同一个定向 BCC V 周期盒：x∥[1,1,1]、y∥[1,-1,0]、z∥[1,1,-2]，边长 248.16824、227.95708、248.59871 Å；基准晶格共 1,057,536 个原子。晶格常数仍为 2.985 Å，每个笛卡尔分量的独立热位移标准差仍为 0.04 Å，所有构型共享同一父晶格位点的热位移（种子 2026103001）。`parent_site` 保留父位点编号。

- 空位：独立随机移除 24,786 个原子，浓度 2.34375%，剩余 1,032,750 个吸收原子。
- 局部剪切：264 个独立随机区域，半径 8–18 Å、剪切系数 0.30–0.50，沿用此前的平滑径向衰减形式；没有空位或额外随机位移区域。
- 螺位错：两条相反的 ½[111] 位错，线方向 [111]，Burgers 矢量大小 2.58509 Å；理想线密度 3.52921×10¹⁵ m⁻²。
- 刃位错：两条相反的 ½[111] 位错，线方向 [1,1,-2]，滑移面 (1,-1,0)，理想线密度 3.53534×10¹⁵ m⁻²。两种位错的理想密度相差约 0.17%。

位错场采用 atomman 的各向异性 Stroh 解及 `Dislocation.dipole_displacement` 周期镜像求和与线性边界修正，12 层镜像；保持共同的固定周期盒，不额外施加均匀平衡应变，也不进行能量弛豫。弹性常数取文献中 BCC V 的 DFT 值 C11=228.7、C12=119.0、C44=43.2 GPa。[弹性参数来源](https://www.sciencedirect.com/science/article/abs/pii/S0022311511005897)；[周期位错场方法](https://www.ctcms.nist.gov/potentials/atomman/tutorial/4.9._Dislocation_configurations_generator.html)。生成方法仅在垂直位错线的相同坐标处复用同一弹性场值，所有原子仍叠加全局独立热位移；没有平铺一个随机缺陷小胞。

OVITO DXA 在完整百万原子构型中分别识别出两条 ½⟨111⟩ 无限周期位错。螺位错的线长加权特征角为 0.405°、0.187°，刃位错为 88.525°、88.010°；正负 Burgers 矢量相配。DXA 实测线密度分别为 3.52942×10¹⁵、3.53827×10¹⁵ m⁻²。周期相对面的最大位移不匹配为 3.63×10⁻⁴ Å（螺）和 1.57×10⁻⁴ Å（刃），最短原子间距分别为 2.212、2.015 Å。[DXA 方法](https://www.ovito.org/docs/current/reference/pipelines/modifiers/dislocation_analysis.html)。原始结果和位错线保存在 `dxa/screw/`、`dxa/edge/`。

为解析占比很小的位错信号，最终谱图使用共享父位点的成对分层参考平均。分层依据为空位是否存在，以及距两种位错线的距离（4、8、16、32 Å）；每个非空层至少抽取 256 个或全取该层。每组按其真实吸收原子数和已知层人口加权；空位处没有吸收原子，其总谱贡献为零，归一化分母使用实际剩余原子数。置信区间由保留五组配对相关性的联合均值协方差、有限总体修正及 1000 次高斯均值抽样得到。所有抽样位点的 MACE 特征来自相应完整百万原子构型。

峰高与峰形分开比较：第一主峰在 R=1.5–3.1 Å 寻找，宽度采用绝对半峰高的左右交点；整体 R 谱形差异则在 1–8 Å 内先拟合一个整体幅度系数，再计算剩余相对 L2 差异。傅里叶约定仍为 k² 加权、0–10 Å⁻¹、Hann 窗及未相位校正。

生成与复现入口为 `scripts/generate_defect_types.py`、`scripts/check_dislocation_types.py`、`scripts/sample_defect_type_spectra.py` 和 `scripts/plot_defect_types.py`。位错生成与 DXA 使用单独的 `.venv-defects` 环境，依赖版本见 `requirements/defect-types.txt`；模型推理与绘图继续使用原 `.venv`。

复现流程如下；更换输出目录即可保留本次结果。`control` 的参考计算先运行，用于创建其余四组共用的 `reference/sampling.npz`。

```bash
.venv/bin/python -m venv .venv-defects
.venv-defects/bin/python -m pip install -r requirements/defect-types.txt
.venv/bin/python -B -m scripts.generate_defect_types \
  --cases control vacancy shear --output outputs/defect_types_reproduction/input
.venv-defects/bin/python -B -m scripts.generate_defect_types \
  --cases screw edge --image-shells 12 --output outputs/defect_types_reproduction/input

for kind in screw edge; do
  .venv-defects/bin/python -B -m scripts.check_dislocation_types \
    --input outputs/defect_types_reproduction/input/$kind/structure.xyz \
    --output outputs/defect_types_reproduction/dxa/$kind
done
for kind in control vacancy shear screw edge; do
  .venv/bin/python -B -m scripts.eval_environment_spectrum \
    --input outputs/defect_types_reproduction/input/$kind/structure.xyz \
    --reference outputs/independent_environment_20261026/million/normal_reference.xyz \
    --core-size 24 --cluster-radius 1.6 --normal-representatives 1024 \
    --representatives-per-cluster 256 --candidates-per-cluster 4096 \
    --output outputs/defect_types_reproduction/prediction/$kind
  .venv/bin/python -B -m scripts.sample_defect_type_spectra \
    --root outputs/defect_types_reproduction --case $kind
done
.venv/bin/python -B -m scripts.plot_defect_types \
  --root outputs/defect_types_reproduction --output outputs/defect_types_reproduction/comparison
```

本次五组均完成全系统编码、聚类、代表预测和参考抽样。参考共 50 层、38,131 个父位点，其中空位组实际预测 35,528 个吸收原子。最终结果如下，变化均相对无缺陷对照：

| 缺陷 | k²χ 相对 L2 差异 | 第一 R 峰高变化 | 第一 R 峰半高宽变化 | 去除整体幅度后的 R 谱形差异 |
| --- | ---: | ---: | ---: | ---: |
| 空位 | 7.886% | −2.426% | −1.072% | 3.285% |
| 局部剪切 | 13.489% | −9.596% | −0.714% | 2.947% |
| 螺位错 | 1.769% | −0.407% | −0.131% | 0.897% |
| 刃位错 | 2.307% | −0.599% | −0.043% | 1.029% |

主峰衰减以局部剪切最大，其近似 95% 抽样置信区间为 −9.855% 至 −9.317%。去除整体幅度后的谱形变化以空位最大：空位 3.250%–3.321%，局部剪切 2.867%–3.031%。刃位错的主峰衰减和整体谱形变化均强于螺位错，但第一峰半高宽变化的绝对值以螺位错更大。四组半高宽均略微减小；此指标描述窗函数处理后的复合 EXAFS 峰，不作为键长分布宽度。置信区间只衡量位点抽样误差，不包含模型预测误差。这里比较的是上述具体缺陷含量和未弛豫构型。

代表平均相对成对参考的 k²χ L2 误差依次为：对照 0.451%、空位 0.389%、剪切 0.607%、螺位错 0.351%、刃位错 0.499%。因此最终细微差谱使用成对参考均值。完整的区间、峰位置和指标定义见 `comparison/report.json`。

| 构型 | 完整模型推理 / 秒 | 额外参考验证 / 秒 |
| --- | ---: | ---: |
| 对照 | 330.30 | 298.02 |
| 空位 | 340.58 | 166.14 |
| 局部剪切 | 459.32 | 183.85 |
| 螺位错 | 376.22 | 164.09 |
| 刃位错 | 347.23 | 154.60 |

完整模型推理包含输入读取、全体系 MACE 编码、几何描述符、聚类和代表任务头预测；生成与 DXA 另计。部分阶段与其他组计算并行，因此以上为本次实际墙钟时间，不作为独占 GPU 性能测量。对照参考使用 6 个任务头准备线程，其余使用 12 个。

最终产物：`comparison/defect_types_k_R.png/.pdf` 为五组 k/R 谱与差谱；`defect_type_metrics.png/.pdf` 为峰高、峰宽及谱形指标；`dislocation_difference_zoom.png/.pdf` 放大两种位错差异并绘制成对逐点 95% 区间。`k_space.dat` 与 `r_space.dat` 的列顺序均为坐标、对照、空位、剪切、螺位错、刃位错；`comparison.npz` 另保存 χ、复数 FT 和联合均值协方差。上述图、数据和报告已同步到本地；百万原子坐标、全原子特征及逐位点参考谱保留在服务器对应目录。


## 无参考单帧推理与 config.yaml

根目录 `config.yaml` 管理聚类与推理超参数。省略 `--reference` 时，对当前帧全部环境统一聚类；提供该参数时，保留正常／畸变分组。每次仍读取输入文件的第一帧。

```bash
.venv/bin/python -B -m scripts.eval_environment_spectrum \
  --input outputs/independent_environment_20261026/million/structure.xyz \
  --config config.yaml \
  --output outputs/exafs_reference_free_example
```

可以复制配置文件修改参数，再通过 `--config` 选择。优先级为显式命令行参数、所选 YAML、程序默认值；自定义文件可只填写部分项。未指定 `--config` 时，读取项目根目录配置，不依赖启动时所在目录。文件路径等任务参数继续由命令行指定。

| 配置项 | 默认值 | 含义 |
|---|---:|---|
| cluster_radius | 0.8 | BIRCH 特征空间半径，无长度单位 |
| fit_samples | 16384 | 拟合样本目标数；有参考模式每个非空组至少取 256 个，受该组人口上限限制 |
| pca_variance | 0.995 | MACE 特征 PCA 累计方差保留比例，须在 0 与 1 之间 |
| equivalence_radius | 0.03 | 代表去重的特征空间距离，无长度单位 |
| representatives_per_cluster | 128 | 每类代表上限 |
| candidates_per_cluster | 2048 | 每类候选上限 |
| normal_representatives | null | 正常类单独上限；只在提供 reference 时可设置 |
| seed | 20261026 | 聚类与候选抽样的随机种子 |
| thermal_quantile | 0.995 | 正常参考分位数，无参考模式不使用 |
| threshold_factor | 1.4 | 正常参考阈值放大因子，无参考模式不使用 |
| core_size | 24.0 | 编码核心块宽度，Å |
| workers | 12 | CPU 邻域查询和谱环境准备线程数 |
| prediction_batch_size | 32 | 谱头每批代表数 |

每个配置项都有对应的命令行选项，例如 `--fit-samples`、`--pca-variance`、`--prediction-batch-size`。入口对未知键、类型和参数范围报错。每次输出的 `effective_config.yaml` 保存实际生效配置，`report.json` 保存配置来源和 `clustering_mode`。

无参考结果包含全部聚类、代表和光谱数据，省略正常／畸变标签及阈值。两种模式都使用现有完整 MACE 特征和谱头。训练配置、模型感受野、谱头截断半径与内部数值容差继续采用原有定义。

### 无参考验收

`scripts.validate_environment_spectrum` 同时检查旧参考模式及两组独立的热扰动、单轴压缩、局部剪切、空位和随机位移构型。先在校准组选择参数，再固定到独立组。整体 k²χ 相对 L2 误差要求 ≤1%。

无参考审计直接从实际输入均匀无放回抽样，无需缺陷标签：

```bash
.venv/bin/python -B -m scripts.audit_environment_spectrum \
  --input outputs/independent_environment_20261026/million/structure.xyz \
  --prediction outputs/exafs_reference_free_example \
  --samples 65536 \
  --output outputs/exafs_reference_free_audit
```

有参考结果继续使用原有缺陷分层审计。审计保存误差报告，验收失败时以非零状态退出。无参考整体误差的近似 95% 上界须 ≤1%。


### 2026-10-28 服务器验收结果

使用根目录默认配置，无需调整聚类半径或代表上限。19 项配置与聚类测试通过；相同缓存输入下，有参考模式修改前后的标签、代表、权重和聚类统计完全一致。两种模式的命令行预测、配置优先级、有效配置保存、无参考审计和旧格式报告审计均通过。

两组各五个小体系中，校准组最大 k²χ 相对 L2 误差为 0.540%，独立组为 0.852%。热扰动、单轴压缩和空位小体系保留了全部位点；剪切和随机位移构型使用较少代表。百万原子验证结果如下：

| 项目 | 结果 |
|---|---:|
| 原子数 | 1,000,000 |
| 类别数 | 986 |
| 代表位点数 | 83,488（8.35%） |
| 编码耗时 | 211.85 s |
| 聚类及代表选取耗时 | 59.81 s |
| 代表光谱耗时 | 275.36 s |
| 总预测耗时 | 576.62 s |
| 峰值 GPU 分配内存 | 12.03 GiB |
| 独立无放回抽样数 | 65,536 |
| 代表压缩误差点估计 | 0.413% |
| 保守近似 95% 误差上界 | 0.811% |
| 验收上限 | 1% |
| 独立审计耗时 | 244.34 s |

总报告为 `outputs/reference_free_20261028/acceptance_report.json`。小体系明细在 `validation/report.json`，大体系预测和审计分别在 `million/report.json` 与 `million_audit/report.json`；预测目录的 `effective_config.yaml` 保存本次参数。
