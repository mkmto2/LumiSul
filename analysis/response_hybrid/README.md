# 快响应筛选 · 复合核和受限的 D-MPNN 修正

在原始文献时间和原骨架五折下，每次选 30 个不同分子，固定复合核平均命中 **25.0** 个快响应分子，嵌套选参复合核命中 **24.8** 个，后者再加受限图修正命中 **24.6** 个，原排序融合命中 **22.4** 个。固定复合核为这批数据上表现最好的方案，嵌套选参版作为默认推理入口。两个版本均可单独用 SMILES 和十项 QC 推理。

本轮只实施复合核加无惩罚截距、限制并验证图修正两项。保留上轮排序模型、分类模型及原始文献时间。响应时间增益、图输入和读出方式未调整。候选方法来自此前对同一批折外数据的分析，以下属于内部复核。即使做了嵌套选参，也仍需独立分子或前瞻性实验确认。

![未见骨架筛选](results/scaffold.png)

## 1. 骨架外测

共 134 条记录、125 个不同分子、102 个骨架组。沿用[原评价函数](../response_rank/report.py)。一次骨架五折在每个测试折选 6 个不同分子，合计 30 个。命中要求时间 ≤60 秒，慢误选按 ≥180 秒统计。NDCG 用原连续增益，在各测试折前 6 个位置计算后平均。分子十折时每折选 3 个。C 表示折内真实时间不同的分子对中排序一致的比例，预测并列计半。时间列是每次入选分子报告时间的几何均值再对五次划分取平均。

| 方案及字段 | 命中 / 30 | NDCG | 慢误选 | C | 命中 / 10 | 时间（秒） |
|---|---:|---:|---:|---:|---:|---:|
| 原排序融合 dmpnn_rank | 22.4 | 0.7017 | 5.4 | 0.604 | 7.8 | 33.5 |
| 原精简版 selected_rank | 22.4 | 0.7035 | 5.2 | 0.601 | 7.6 | 32.6 |
| 旧修正乘 0.25 legacy_quarter | 22.4 | 0.7484 | 4.6 | 0.599 | 8.4 | 29.7 |
| 原指纹 fp_gain | 22.2 | 0.7436 | 3.8 | 0.596 | 8.6 | 31.1 |
| 仅指纹加截距 intercept_fp | 22.4 | 0.7459 | 3.8 | 0.597 | 8.6 | 30.2 |
| **固定复合核 fixed_mix** | **25.0** | **0.8223** | **2.8** | **0.640** | **9.2** | **21.7** |
| 嵌套复合核 nested_mix | 24.8 | 0.7982 | 2.8 | 0.625 | 9.2 | 22.6 |
| 嵌套核加限幅图修正，w=1 bounded | 24.6 | 0.7886 | 2.8 | 0.626 | 8.6 | 23.6 |
| 嵌套核加限幅图修正，折内选 w gated | 24.6 | 0.7926 | 2.8 | 0.627 | 9.0 | 23.0 |

固定复合核的五次命中数为 25、27、25、24、24，旧排序融合为 24、23、23、21、21。嵌套核的五次为 24、26、26、22、26，加入折内选权的图分支后为 24、26、25、22、26。图分支对嵌套核的命中数四平一负。额外图计算未显示稳定增益。慢误选从 5.4 降至 2.8，降幅约 48.1%。

本轮未精确复现附件的全部数值。例如固定核命中数为 25.0，附件为 25.6，嵌套核为 24.8，附件为 25.0。附件未提供完整参数网格、内折种子、QC 核归一与固定岭参数等信息。这里按下述设定复算，未用外测分数追调参数。只缩小旧图修正的结果也单列为事后诊断。

[全部指标及标准差](results/summary.csv) · [逐次结果](results/per_repeat.csv) · [逐折指标](results/per_fold.csv) · [配对变化](results/paired.csv) · [外折参数](results/choices.csv)

## 2. 其他分组与敏感性分析

每个单元格为平均命中数 / NDCG / 慢误选数。配对同折将 35/122、55/88、40/112 及其分组分别放进同一折。较短时间敏感性方案定义见 [short_time.py](../response_spatial/short_time.py)。不同标签或不同分折的基线不互换。

| 方案 | 原排序融合 | 固定复合核 | 嵌套复合核 | 嵌套核加折内选权的图分支 |
|---|---:|---:|---:|---:|
| 原始时间 · 分子十折 | 22.2 / 0.741 / 5.0 | 25.4 / 0.814 / 2.6 | 24.0 / 0.784 / 3.8 | 24.0 / 0.781 / 3.8 |
| 原始时间 · 分子五折 | 20.0 / 0.660 / 6.2 | 24.0 / 0.781 / 3.8 | 23.0 / 0.757 / 4.4 | 23.2 / 0.759 / 4.2 |
| 原始时间 · 骨架五折 · 配对同折 | 23.0 / 0.712 / 4.6 | 25.0 / 0.826 / 2.6 | 24.6 / 0.800 / 3.4 | 24.8 / 0.799 / 3.4 |
| 较短时间 · 骨架五折 · 配对同折 | 22.2 / 0.702 / 4.6 | 25.6 / 0.827 / 2.0 | 24.4 / 0.793 / 3.0 | 23.6 / 0.782 / 3.6 |

**图修正诊断。** 原始时间的骨架五折中，按每次划分的 134 行折外分数计算后取平均。旧修正量标准差为 0.452，与先验得分的相关系数为 0.429。新模型选权后分别为 0.040 和 0.291。修正幅度大幅下降，仍存在正相关。相关性本身不足以确定误差的因果来源。[逐次诊断](results/diagnostics_by_repeat.csv)

| 数据行 | 报告时间（秒） | 原融合入选次数 | 固定复合核 | 嵌套复合核 | 加图选权 |
|---|---|---:|---:|---:|---:|
| 39 | 600 | 5 | 2 | 1 | 1 |
| 100 | 300 | 5 | 3 | 1 | 1 |
| 21、91 | 180、300 | 3 | 4 | 4 | 4 |
| 73 | 300 | 4 | 0 | 0 | 0 |

[逐分子复核](results/scaffold_review.csv) · [逐折分子名次](results/molecule_ranks.csv)。表中的百分位仅供回顾，所有评价均在各自测试折内完成。

## 3. 训练规则与复核

**复合核。** 取 ECFP4、FCFP4、Atom Pair 三个 2,048 位 Tanimoto 核的平均值 T。QC10 为[项目既有的十列](../response_spatial/data.py)，在每次对应训练子集上按列取均值和总体标准差，常量列标准差改为 1，标准化后截断在 ±4。线性核 L(x,z)=x·z/10，RBF 核为 exp(−‖x−z‖²/20)。固定核为 0.75 T + 0.25 L，λ=1。KRR 解满足 (K+λI)α+b1=y 且 1ᵀα=0，截距 b 不惩罚。排序得分为 8(b+K_test α)。300 个外折中最大 |Σα| 约 3.1×10⁻¹⁵。

**嵌套核。** 训练标签保留 60/(60+t)，重复报告取规范分子时间中位数，QC10 取同分子均值。内折采用 GroupKFold，四折重复两次，种子 117、231。QC 权重取 0、0.10、0.25、0.50，λ 取 0.10、0.30、1、3。测试线性和 RBF 核，纯指纹只计一次，共 28 组。目标为各内验证折前 24%（向上取整）命中率和连续 NDCG 的等权平均。同一分子多份文献的命中信用按快响应报告比例计算。

**图修正。** 使用原排序模型的 22 项全局输入、局部电子信息、轨道加权池化与三层网络。修正量 c=0.5 tanh(raw)，损失为原排序损失加 2.0 倍 c 的均方，最后得分为嵌套核得分 + w c。训练内的图先验按四个完整组块交叉拟合，每次重新选核和拟合标准化。选图权重时再剔除图验证块和正在生成先验的块，防止图验证标签间接进入训练。用一次四折、每内折一个初始化和 16、24、32 步快照选择 w，候选为 0、0.25、0.5、0.75、1，同分取较小值。300 个外折中 120 个选到 0。外训练折按原流程进行三个初始化，保留第 32、48、64 步。只用复合核时不调用图网络。

**检查。** 三个数据设置共 300 个外测折、6,030 行折外分数，含 1,200 次内层图拟合和 900 次外层图拟合。与原项目的三组存档基线逐次核对。六次在分子层打乱报告时间与快响应信用后，保持原分折并重新执行嵌套选核，共 600 个外测折，平均 C 为 0.479。这是负对照，不能单独证明零泄露。另已验证截距方程、分组标签扰动、同分子去重、权重限制以及推理不读取时间标签。[置换结果](results/permutation.csv)

## 4. 推理与复现

全量导出时以骨架分组。原始时间共 102 组，嵌套模型选 RBF、QC 权重 0.25、λ=1，可选图权重 0.75。较短时间方案共 101 组，选线性、QC 权重 0.1、λ=1，可选图权重 1。模型的绝对分数只用于降序排列，不表示秒数或概率。

从项目根目录运行。复合核只需 CSV 列 Pre-binding SMILES、orca_qc_homo_ev、orca_qc_lumo_ev、orca_qc_gap_ev、orca_qc_cdft_mu_ev、orca_qc_cdft_eta_ev、orca_qc_cdft_omega_ev、orca_qc_dipole_debye、mol_formal_charge、mol_has_aroh、mol_has_cooh。graph_id 可选，若提供则每行唯一。以下命令使用原始时间版本，改用较短时间可加 `--case shorter`。去掉 `--novel-only` 可保留训练过的分子，分数相同者共享名次。

```powershell
python -m analysis.response_hybrid.model predict --method fixed_mix --input new.csv --top 30 --novel-only --output fixed.csv
python -m analysis.response_hybrid.model predict --method nested_mix --input new.csv --top 30 --novel-only --output nested.csv
```

若使用图修正，仍要提供 graph_id、[图和位点输入](../response_kinetics/data.py)。只加载可信本地 PyTorch 检查点。

```powershell
python -m analysis.response_hybrid.model predict --method gated --input new.csv --graphs new_graphs --sites new_sites/sites.csv --kinetics new_paths/kinetics.csv --top 30 --novel-only --output graph.csv
```

完整复现沿用项目环境及已保存的上一轮特征和基线文件。只训练复合核时运行 `python -m analysis.response_hybrid.model fit --kernel-only` 即可。只复算核的交叉验证时给 train 附加 `--kernel-only`，结果单独保存在 kernel_oof。

```powershell
python -m analysis.response_hybrid.train --workers 10
python -m analysis.response_hybrid.model fit
python -m analysis.response_hybrid.report
python -m analysis.response_hybrid.permutation
python -m analysis.response_hybrid.verify
python -m analysis.response_hybrid.plot
python -m analysis.response_hybrid.explain --pairs 4 --ig-steps 128
```

## 5. SHAP 可解释性与特征结构提取

在 125 个去重规范分子（快响应 $\le 60\text{ s}$ 72 个，慢响应 $> 60\text{ s}$ 53 个）上，对最终导出模型（`fixed_mix`、`nested_mix` 与 `gated` D-MPNN）进行归因分析。正贡献表示提高模型的快响应排序得分。这些关联来自已拟合模型和当前样本，因果机制仍需实验验证。

- **QC10 精确 SHAP 与指纹置换估计（`fixed_mix` 与 `nested_mix`）**：`fixed_mix` 的 10 项量子化学特征采用解析闭式线性 Shapley 值（误差 $1.78\times 10^{-15}$），`nested_mix` 的 RBF QC10 核采用 $2^{10}=1{,}024$ 子集精确枚举 Shapley 值（误差 $2.22\times 10^{-15}$）；三个 2,048 位 Tanimoto 指纹块（ECFP4、FCFP4、AtomPair）采用全背景分层对偶置换 Shapley（每分子抽样 1,000 条路径，全模型 6,154 维加和误差 $2.66\times 10^{-15}$）。
- **无坐标泄露的 D-MPNN 归因（`original_gated.pt`）**：跨 9 个集成快照、128 步积分梯度（完备性误差 $2.76\times 10^{-3}$），所有输入均严格 SE(3) 不变（不含原始 `x/y/z` 坐标）。
- **与较高排序得分相关的特征（`+SHAP`）**：低 LUMO 能级、高概念 DFT 亲电指数 $\omega$、正形式电荷（5/5 骨架折符号一致）、羧酸基团（`-COOH`，7/8 快响应，中位 12.5 s）、*N*-烷基吡啶鎓/喹啉鎓阳离子（`ECFP4_1897`，11/13 快响应，中位 6.0 s）、芳基三取代共轭烯烃（`FCFP4_1018`，15/17 快响应，中位 20.0 s，$p=0.007$）、*N,N*-二乙基苯胺推拉电子给体（`ECFP4_2047`、`FCFP4_546`）及共轭氰基/丙二腈（`FCFP4_675`）。
- **与较低排序得分相关的特征（`-SHAP`）**：酚羟基（`Ar-OH`，10/17 慢响应，中位 120 s，5/5 折负向）、两性离子磺酸根尾部（`-SO3-`，8/12 慢响应，中位 150 s，与阴离子 $\text{HSO}_3^-/\text{SO}_3^{2-}$ 静电排斥）、位阻较大的 3,3-二甲基吲哚鎓核（`ECFP4_1052`、`FCFP4_1045`）、中性芳杂环氧/香豆素并环节点（`FCFP4_1155`、`ECFP4_1604`、`FCFP4_534`）以及过长共轭桥（`AP_632`，13 键跨度，中位 90 s）。

![响应时间 SHAP 与特征结构综合分析](explain/response_time_interpretability_full.png)

[综合大图 PNG](explain/response_time_interpretability_full.png) · [综合矢量图 SVG](explain/response_time_interpretability_full.svg) · [Panel A SHAP 蜂群图](explain/panel_A_shap_beeswarm.png) · [Panel F 提取特征结构](explain/panel_F_extracted_substructures.png) · [QC10 SHAP 汇总](explain/qc10_shap_summary.csv) · [指纹位点 SHAP 与结构映射](explain/fp_bit_shap_summary.csv) · [提取结构清单](explain/extracted_substructures.csv) · [D-MPNN IG 特征重要性](explain/gnn_feature_importance.csv) · [官能团频率统计](explain/substructure_frequency.csv)

[固定复合核](models/original_fixed_mix.npz) · [嵌套复合核](models/original_nested_mix.npz) · [图融合检查点](models/original_gated.pt) · [复合核实现](../../lumisul_training/models/response_hybrid.py) · [图修正](../../lumisul_training/models/response_rank.py) · [训练](train.py) · [导出与推理](model.py) · [SHAP 与特征结构提取](explain.py)
