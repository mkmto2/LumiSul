# 反应前后双分支 D-MPNN 发射分类

本次比较使用同一套 64 维计算特征。双分支在三种划分下的三分类宏 F1 均高于单分支。核模型在分子十折和骨架五折的宏 F1 最高，双分支与核模型等权融合在分子五折的宏 F1 最高。以下同时报告区分能力和对数损失。代码未单独拟合概率校准器。

## 标签修订

行号从 1 开始，不含表头，与 graph_id 一致。原始工作簿保留不变。以下数据已同步到五张清洗表和[分类训练表](../dmpnn_E_review/dataset_emission_type_cls.csv)。[修订记录](../dmpnn_E_review/curation_log.csv)保留原始工作簿的值，[标签核查表](../dmpnn_E_review/emission_label_audit.csv)区分了研究者确认和沿用的判定规则。

| 行号 | 结合前发射峰 / nm | 结合后发射峰 / nm | 三分类标签 | 分子十折双分支 / 融合预测 |
|---|---:|---|---|---|
| 34 | 836 | 510 | Ratiometric | Ratiometric / Ratiometric |
| 74 | 835 | 530 | Ratiometric | Ratiometric / Ratiometric |
| 114 | 715 | 空白 | Turn-Off | Turn-Off / Turn-Off |
| 126 | 528 | 空白 | Turn-Off | Ratiometric / Turn-Off |

- 第 34 行工作簿为 830 nm，按研究者最新指定的 836 nm 计入。与 74 行共享分子组，两行在三分类十折中都落在第 2 折。更新后 125 个分子组内均无类别冲突。
- 第 114、126 行已在原始工作簿补入 715 和 528 nm。两行结合后仍为空白，沿用项目仅结合前有峰时标为 Turn-Off 的规则。两条不计入经零编码确认的无荧光记录。
- 第 92–102 行在另一份工作簿的结合后发射峰为 0。按研究者确认记录为无荧光，在标签核查表以 post_dark_confirmed 标识。波长表保留空值，避免将 0 nm 当作实测波长。两侧都无正峰时不分配三分类标签。其余沿用原峰记录规则的样本尚未逐篇核实实验强度或比率。
- 三分类顺序为 Ratiometric 79、Turn-Off 19、Turn-On 36。二分类为 Ratiometric 79、Single-Channel 55。所有实验峰位、缺失标记、标签、行号与组号均排除在模型输入特征之外。

## 模型与对照

[双分支模型](../../lumisul_training/models/emission_dual.py)对结合前 SMILES 与产物 post_can_smiles 共用同一套有向键消息传递层。使用计算时的磺酸去质子化规则检查产物，134 条都与给定产物匹配。反应前主分支保留局部电子结构与 HOMO/LUMO 加权池化；为避免反应物局部特征与产物纯拓扑直接相减造成的通道错配，双分支在计算反应差值时对反应物与产物**对称地仅使用共用拓扑通道**（前 20 节点与 8 边通道，关闭局部通道与轨道池化，并复用反应物缩放器前缀以保证未反应原子缩放一致），得到纯结构差值 `delta = post_topo - pre_topo`，经两层投影与小初值 LayerScale 门控（`reaction_scale_init = 0.1`）加回反应物主表征。

单分支、双分支与核基线均严格使用**相同的 64 维全局量化特征**（结合前后各 25 维与 14 个派生变化量），不再混入冗余二维拓扑计数。核基线对结合前后 ECFP4/FCFP4/原子对平均 Tanimoto 核与 64 维标准化 RBF 核做 1:1 组合并拟合类别平衡逻辑回归（`C=4`）。面向新探针时需给出候选产物结构和双侧计算结果，无需额外特征。

[训练脚本](train.py)采用固定防过拟合超参：隐藏维数 48、3 层、dropout 0.2、软化逆频加权交叉熵（幂次 `0.5`）和 `0.05` 标签平滑，AdamW（学习率 `0.0015`、余弦退火至 `0.00015`、权重衰减 `0.01`）。每折独立拟合反应物缩放器并切片复用产物拓扑前缀，3 次初始化各取第 `16、24、32` 轮的概率均值。未依据外折结果挑选轮次或融合权重。

[分折记录](fold_audit.csv)覆盖 80 个成对外折。分子十折的种子为 42。分子和骨架五折各使用种子 13、47、83。分子组按反应前后任一侧共用分子身份合并为 125 组。骨架组进一步按两侧各自的 Murcko 骨架合并，得到 102 组。所有外折的相应训练组与测试组无交集，单、双分支和核模型共用外折。每次先汇总所有折外预测再计算指标，重复五折按三次取均值。

## 结果

| 任务 | 划分 | 单分支宏 F1 | 双分支宏 F1 | 64 维核宏 F1 | 双分支融合宏 F1 | 双分支减单分支（95% 区间） | 融合 ROC-AUC / LogLoss |
|---|---|---:|---:|---:|---:|---|---|
| 三分类 | 分子十折 | 0.5666 | 0.5879 | 0.6188 | 0.5992 | +0.0213 `[+0.0000, +0.0490]` | 0.7783 / 0.7981 |
| 三分类 | 分子五折 × 3 | 0.5654 | 0.5789 | 0.6150 | 0.6204 | +0.0134 `[-0.0146, +0.0426]` | 0.7711 / 0.8034 |
| 三分类 | 骨架五折 × 3 | 0.5494 | 0.5729 | 0.6001 | 0.5667 | +0.0235 `[-0.0029, +0.0553]` | 0.7539 / 0.8292 |
| 二分类 | 分子十折 | 0.6925 | 0.6925 | 0.6433 | 0.6811 | +0.0000 `[-0.0267, +0.0270]` | 0.7478 / 0.5795 |
| 二分类 | 分子五折 × 3 | 0.6893 | 0.6827 | 0.6810 | 0.6907 | -0.0066 `[-0.0173, +0.0022]` | 0.7591 / 0.5733 |
| 二分类 | 骨架五折 × 3 | 0.6723 | 0.6671 | 0.6445 | 0.6649 | -0.0052 `[-0.0201, +0.0092]` | 0.7391 / 0.5878 |

差值按未舍入数据计算。以相应分组为单位，固定折外预测配对重采样 5000 次（ROC-AUC 配对重采样 1000 次），同轮抽样在重复间保持相同权重。区间未包含重新训练或多方案选择的不确定性。三次分折共用同一数据集，尚无独立外测。

- 三分类分子十折单分支正确 86/134，双分支正确 89/134（改对第 4、14、39 行，无新增错例），64 维核模型正确 91/134。双分支对 Ratiometric、Turn-Off、Turn-On 的召回数分别为 64/79、10/19、15/36；融合模型 `dual_mix` 的宏平均一对其余 ROC-AUC 在分子十折、分子五折、骨架五折分别为 `0.7783`、`0.7711`、`0.7539`（其中 Turn-Off AUC 分别为 `0.8709`、`0.8564`、`0.8330`）。
- 骨架三分类中，双分支的宏 F1 在三次重复里都高于单分支，平均差 +0.0235。核模型的宏 F1 为 0.6001，准确率为 66.2%。本组 dual_mix 的 ROC-AUC 最高，为 0.7539。三分类分子十折和分子五折中 single_mix 的 ROC-AUC 分别为 0.7797、0.7729，略高于 dual_mix。完整对照见 [summary.csv](summary.csv)。
- 二分类分子十折的单/双分支准确率均为 `70.9%`（95/134，宏 F1 `0.6925`），`dual_mix` 的 ROC-AUC 为 `0.7478`、LogLoss 为 `0.5795`。

[汇总](summary.csv) · [每次分折结果及混淆矩阵](metrics.csv) · [分类别指标](per_class.csv) · [分类别 ROC-AUC](roc_auc_by_class.csv) · [宏 F1 配对差值](paired.csv) · [ROC-AUC 配对差值](roc_auc_paired.csv) · [十折逐行对照](sample_comparison.csv) · [全部折外预测](oof.csv)

## 训练与推理

在项目根目录用以下命令重建表格、运行成对验证、全量拟合和评估。当前结果已经保存，复跑同一命令会更新此目录的对应文件。双分支使用独立入口，现有单分支 YAML 继续用作特征定义和对照。

```powershell
$python = 'python'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $python -m analysis.dmpnn_E_review.emission_corrections
& $python -m analysis.dmpnn_E_review.build_emission_type_dataset
& $python -m analysis.emission_dual.train --workers 8
& $python -m analysis.emission_dual.evaluate
& $python -m unittest tests.test_emission_dual tests.test_dmpnn tests.test_splits_and_leakage tests.test_stddft_review_fixes tests.test_release_integrity
```

[三分类模型](dual_type.joblib)和[二分类模型](dual_mode.joblib)各自包含全量 134 条训练的双分支与单分支 9 个权重快照、共享拓扑前缀的两侧缩放器、全量 64 维核逻辑回归状态和输入字段。仅加载可信来源的本地模型。外折结果与全量拟合分开保存，论文评估使用 `oof.csv`。

[推理入口](predict.py)要求唯一 `graph_id`、`Pre-binding SMILES`、`post_can_smiles`、[配置](../../configs/dmpnn_emission_type_cls_photophysics.yaml)中前 50 个全局计算字段及匹配的反应前节点和边文件（选择 `--model kernel` 时可不依赖图目录）。14 个变化量自动重算，无需实验峰位或标签。`--model` 支持 `dual`（默认）、`single`、`kernel`、`dual_mix`、`single_mix`。

```powershell
& $python -m analysis.emission_dual.predict candidates.csv type_predictions.csv --task type --model dual_mix --graph-dir candidate_graphs
& $python -m analysis.emission_dual.predict candidates.csv mode_predictions.csv --task mode --model dual_mix --graph-dir candidate_graphs
```
