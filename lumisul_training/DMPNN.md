# 小型 D-MPNN 与轨道贡献加权池化

## 运行和复现

在项目根目录使用安装了 RDKit、PyTorch 和 PyG 的 Python 环境。默认自动选择可用的 CUDA 设备或 CPU。可以在训练命令后加 `--device cpu` 指定 CPU。下方两条训练命令分别执行完整的回归和分类实验，可单独运行。

```powershell
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$python = 'python'

& $python -m lumisul_training train --config configs/dmpnn_absorption_regression.yaml
& $python -m lumisul_training train --config configs/dmpnn_response_classification.yaml
```

两个配置均固定 `backbones: [dmpnn]`。有向键网络采用独立的重原子图表示，需要与原有五种骨干分开训练。原 `mpnn` 仍指 EdgeMPNN。新预设不拼接全局指纹、RDKit 描述符或自动筛选的量化列。

## 输入和回退

- 预设读取 `molecular_data/dataset_multiwfn_E.csv` 中的 `Pre-binding SMILES`，从 SMILES 建图。外部文件为 `molecular_data/new_multiwfn_E/<ID>_nodes.csv` 和 `<ID>_edges.csv`。默认 ID 是从 1 开始的原表数据行号。在表格重排、截取或追加新分子时，建议显式提供 `--id-col` 指向稳定编号。
- [提取命令与文件说明](README.md#6-从-e-波函数重新提取-multiwfn-特征)记录了 E 波函数的选择和核对方法。当前训练输入包含不同计算水平及优化结果。请查阅 `dataset_multiwfn_E.alignment_audit.csv` 核对每一行的计算条件。缺少 E 波函数或净电荷不符的行保留，电子特征留空。
- 检查每张外部图的原子序列和完整的共价键端点、键级。兼容带显式氢的导出和仅重原子导出，键文件每个无向键一行。原子编号从 0 开始。若 SMILES 改写改变了原子顺序，请同步重新导出图。程序不会猜测同元素原子之间的映射。
- 以 20 维原子、8 维键拓扑为基础。额外使用 CM5、电荷 `mwfn_charge`、HOMO 与 LUMO 贡献、二者之差（LUMO 减 HOMO）、Mayer 价态、键长及 Mayer 键级。为各局部特征保留有效性标记，形成 32 维节点与 12 维边。缺失值中位数和尺度仅在每个训练折拟合。
- `local_status` 为 `matched`、`identity_mismatch`、`missing_graph` 或 `disabled`。结构错配或缺图时保留 SMILES 图，局部属性全部按缺失处理。匹配只能核对图拓扑，不足以验证原始量化计算的方法、溶剂、电荷和原子映射。
- `homo_available` 和 `lumo_available` 分别表示两路池化可用性。任一轨道有缺失、负贡献或重原子贡献全零时，整个分子对应通道回退至均值。训练集完全没有可用轨道时，完整预设会提示检查数据或关闭该模块。启用电子输入时，图目录须包含有效文件对。

## 消息与读出

[有向键消息传递](https://arxiv.org/pdf/1904.01561) 从起点原子和键特征初始化。对每条 i→j，汇总到达 i 的消息并扣掉 j→i，防止立即回传。更新步骤共享权重。随后按终点求和并拼接原子输入，得到原子表示 h。

每个分子分别在重原子集合内归一化原始贡献，计算 `H = Σ(w_H · h) / Σw_H` 和 `L = Σ(w_L · h) / Σw_L`。权重单独传递，始终绕开特征缩放和中位数填补。设 μ 为均值池化，M 为最大池化，图级输入为

```text
LayerNorm(concat(μ, M) + W · concat(H − μ, L − μ))
```

W 是无偏置的可学习投影。某个轨道不可用时对应差值恰为零。两路均缺失时只剩均值和最大值读出。轨道贡献是输入物理量，不能直接等同于模型归因或因果效应。

## 训练协议和消融

正式版和快速版均使用规范分子分组，10 个外折、5 个内折，划分种子为 42。原来的小规模配置保留在 [回归快速版](../configs/dmpnn_absorption_regression_quick.yaml) 和 [分类快速版](../configs/dmpnn_response_classification_quick.yaml)。

| 训练设置 | 正式版 | 快速版 |
| --- | --- | --- |
| 每次内层搜索的候选数 | 40 | 3 |
| 每候选、每内折的训练种子数 | 2 | 1 |
| 隐藏维度 | 32、48、64、96、128 | 32、48、64 |
| 消息传递步数 | 2–5 | 2–3 |
| 批大小 | 8、16、32 | 按内折样本量选 16 或 32 |
| Dropout | 0.05–0.35 | 0.10–0.25 |
| 学习率 | 1e-4 至 3e-3 | 4e-4 至 2e-3 |
| 权重衰减 | 1e-6 至 1e-2 | 1e-4 至 5e-3 |
| 训练上限 / 最早检查早停的轮次 / 早停耐心 | 150 / 20 / 30 | 30 / 5 / 12 |
| 重训集成的种子数 | 7 | 3 |

每个外折只在本折训练集做 Optuna 搜索。正式版的前 3 组参数以 48 维 3 步、96 维 4 步和 64 维 3 步为起点，计入 40 组预算。候选之间共享同一内折的随机种子。每个种子独立早停并保存验证集最佳预测，回归在 nm 空间平均预测，分类平均概率。合并各内折的预测后，回归按 MAE、分类按宏平均 F1 选择参数。回归训练使用标准化 eV，响应时间分类以 60 秒为界。

以获选候选的全部内折和种子的最佳轮数中位数取整，决定在全部外层训练数据上重训的轮数。最优轮次允许早于早停检查窗口。7 个模型的预测先集成，每个外折仅评估一次。全数据部署模型另外搜索并重训。无失败且五个内折均可用时，每个任务共进行 11 × 40 × 5 × 2 = 4,400 次内层训练和 11 × 7 = 77 次重训。快速版对应 165 和 33 次。

每完成一个候选就向运行目录的 `inner_trials.jsonl` 追加一条记录，包括阶段、参数、内层指标和按内折及种子排列的最佳轮数。此文件用于监控和核对，不支持断点恢复。可以用 `--n-trials`、`--tuning-seeds`、`--max-epochs`、`--refit-seeds` 覆盖训练预算。消融实验请使用一致的训练预算和分子划分。正式评估请使用 `oof_predictions.csv` 和 `evaluation.json`。

```powershell
# 只关闭轨道加权，保留原子层的 HOMO/LUMO 等局部特征
& $python -m lumisul_training train --config configs/dmpnn_absorption_regression.yaml --no-orbital-pooling --run-name dmpnn-abs-local

# 纯拓扑，训练、预测均不读取图文件
& $python -m lumisul_training train --config configs/dmpnn_absorption_regression.yaml --no-orbital-pooling --no-local-electronic-features --run-name dmpnn-abs-topology
```

## 预测

以下示例使用旧模型和当时配套的 clean 数据检查推理。用 E 数据重新训练后，需将运行目录、输入表和图目录一起替换。新分子需保留对应的 SMILES 列和文件编号。训练集上的部署模型预测不能作为论文泛化指标，论文请使用 `oof_predictions.csv`。

```powershell
$run = 'runs/dmpnn-absorption-reg-20261212-154703'
& $python -m lumisul_training audit --run $run
& $python -m lumisul_training predict --run $run --input molecular_data/dataset_multiwfn_clean.csv --graph-dir molecular_data/new_multiwfn_clean --device cpu --output predictions_dmpnn.csv
```

模型保存为 `final_model.pt`，包含三个成员的权重、缩放器、特征顺序及配置。训练的结构核查摘要位于 `evaluation.json` 的 `directed_inputs`，逐条状态随折外表和新分子预测一起导出。
