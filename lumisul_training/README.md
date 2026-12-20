# `lumisul_training` — 无数据泄露的嵌套交叉验证训练框架

`lumisul_training` 是对原 LumiSul 四套独立脚本（指纹回归/分类、GNN 回归/分类及两套推理子目录）的彻底重构与现代化翻新，统一提供**严格无泄露的嵌套交叉验证（Nested CV）**、**现代 3D 分子图网络（PyG 2.6）**、**修复后的分子指纹流水线**、**SHAP 可解释性**、**自包含推理**以及**自动化泄露审计**。

---

## 一、修复的核心数据泄露与旧架构缺陷

| 问题类别 | 旧代码存在的问题 | 新框架（`lumisul_training`）的解决方案 |
| :--- | :--- | :--- |
| **5 折 / 10 折共用数据泄露** | Optuna 在全量数据上做 5 折/10 折调参，随后用同一批数据再做 10 折评估，外层测试集反复参与超参筛选 | **严格嵌套交叉验证**：每个外层折 $f$ 仅在 `outer_train` 上独立运行内层 $K_{\text{inner}}$ 折调参、模型筛选与集成构建，`outer_test` 完全隔离 |
| **按验证集选最优 epoch 泄露** | GNN 外层评估每轮监控外层验证集并取 `best_val_r2`/`best_val_f1` 对应 epoch，同时用外层验证集触发早停和 `ReduceLROnPlateau` | **外层训练集内合理划分验证集 + 按验证集选最优 Epoch**：所有验证监控严格封闭在 `outer_train` 内（默认 `refit_strategy: cv_ensemble` 复用内层 K 折各自按验证集保存最优 Epoch 权重并集成，不浪费任何训练样本；亦支持 `val_split` 按 `val_ratio` 显式划出分组分层验证集），配合验证驱动的 `Warmup + ReduceLROnPlateau` 与早停，`outer_test` 始终完全隔离且仅预测**一次** |
| **全局预处理 / 特征缩放泄露** | 指纹流水线在划分 CV 之前对全量数据做 `StandardScaler.fit_transform`；回归异常值过滤也在全量数据上进行 | 所有缩放器（指纹 `Pipeline`/`ColumnTransformer`、目标缩放 `TransformedTargetRegressor`、图特征 `GraphScaler`）、类别权重及可选异常值过滤均**严格在每折训练集内拟合** |
| **重复分子 / 骨架跨折泄露** | `dataset.csv` 中 `Pre-binding SMILES` 有 9 条重复规范分子，普通 KFold 会将同分子分到训练和测试两侧 | 默认启用 `grouping: molecule`（RDKit 规范 SMILES 分组），同时支持 `grouping: scaffold`（Bemis-Murcko 骨架分组）与 `none`，全程使用 `GroupKFold` / `StratifiedGroupKFold` |
| **集成模型选择与加权泄露** | 先用外层 10 折结果排序选 Top-4 并算权重，再在同一个 10 折上评估 Voting/Stacking | Top-N 模型排序、投票权重计算、Stacking 元学习器（复用内层分组折）全部封闭在各外层折的 `outer_train` 内 |
| **拓扑扭转指纹（TT）严重 Bug** | 旧代码将 `GetNonzeroElements().items()` 按遍历序号 `0..k-1` 填入数组，不同分子的同一列对应完全不同的子结构 | 全面升级至 RDKit 2024 `rdFingerprintGenerator`（`GetMorganGenerator` + 哈希版 `GetTopologicalTorsionGenerator` + `MACCSkeys` + 可选 RDKit 2D 理化描述符） |
| **旧 GNN 架构缺陷** | 回归版 `GlobalAttentionLayer` 并非节点间注意力；`gnn_type='MLP'` 实际构造 `GCNConv`；`GATConv` 丢弃边特征；`try/except` 静默吞异常；`BatchNorm1d` 在单样本 batch 崩溃；直接拼接非 SE(3) 不变的原始 `(x,y,z)` 与 `angle_x/y/z` | 全新 `MolecularGraphNet`：聚焦 **GraphGPS / GINE** 默认搜索（兼容 GATv2 / TransformerConv / EdgeMPNN）并提升默认 `n_trials=50`；全数融合边特征 + 高分辨率共价 RBF 键长编码；**Graphormer-3D 空间距离偏置全局注意力** + **SE(3) 不变 3D 键角/二面角共轭扭转/局部平面性/位阻/MPP/SDP 特征**；**2D/3D 混合融合**（RDKit 32 维共轭/电荷描述符 + MACCS + 可选 `--extra-feature-cols` 外部量子特征）；局部骨干默认启用全局 Virtual Node |
| **物理目标变换、QSAR 基线与阈值校准** | 回归一律在 nm / 原始长尾空间拟合 L2 损失；指纹模型池缺少经典 QSAR 核方法与 ExtraTrees；二分类固定 0.5 阈值 | 新增 `--target-transform ev|log1p|sqrt`（光学波长 $\lambda \leftrightarrow E\text{ (eV)}$、长尾时间 $\log(1+y)$，自动反变换回物理单位评估）；回归损失按主指标自动匹配（MAE 匹配 Huber/L1，RMSE/R² 匹配 MSE），分类支持 Focal Loss 与内层 OOF 无泄露二分类概率阈值校准；新增 **复合 Tanimoto+RBF 核岭回归/SVM**、`ExtraTrees`、`MLP` 及可选 `CatBoost` |
| **仅保存最后一折模型** | 指纹流程只保存第 10 折（90% 数据）训练出的模型，且分类 GNN 缺失 `losses.py` 无法运行 | 外层嵌套 CV 给出无偏泛化评估后，自动在全量数据上运行同等内层选择流程并重训部署模型，导出自包含 `final_model.joblib` / `final_model.pt` |

---

## 二、快速开始

**小型 D-MPNN** 可直接使用 [吸收峰回归](../configs/dmpnn_absorption_regression.yaml) 和 [响应时间分类](../configs/dmpnn_response_classification.yaml) 配置。详见 [局部电子特征、轨道池化、消融实验和预测说明](DMPNN.md)。

在仓库根目录执行（可使用 YAML 配置文件，也可用命令行参数覆盖任意字段）：

### 1. 指纹回归（结合前吸收峰）

```bash
python -m lumisul_training train --config configs/fp_absorption_regression.yaml
```

### 2. 指纹分类（响应时间 `<= 60s` vs `> 60s`）

```bash
python -m lumisul_training train --config configs/fp_response_classification.yaml
```

### 3. 3D 分子图 GNN 回归（结合前吸收峰）

```bash
python -m lumisul_training train --config configs/gnn_absorption_regression.yaml
```

### 4. 3D 分子图 GNN 分类（响应时间）

```bash
python -m lumisul_training train --config configs/gnn_response_classification.yaml
```

### 5. 自定义命令行快速运行示例

```bash
# 仅跑 RF + XGBoost + LightGBM，按 Bemis-Murcko 骨架分组（更严苛的化学泛化测试）
python -m lumisul_training train \
  --model fingerprint --task regression \
  --dataset molecular_data/dataset.csv \
  --smiles "Pre-binding SMILES" \
  --target "Pre-binding Absorption Peak" \
  --grouping scaffold \
  --models rf xgboost lightgbm \
  --outer-folds 10 --inner-folds 5 --n-trials 30 --shap

# 3D/2D 混合 GNN：吸收峰用能量空间 (--target-transform ev) + 默认 gps/gine + 50 trials + 3D 几何/空间注意力偏置
python -m lumisul_training train \
  --model gnn --task regression \
  --dataset molecular_data/dataset.csv \
  --smiles "Pre-binding SMILES" \
  --target "Pre-binding Absorption Peak" \
  --graph-dir molecular_data/new \
  --geometry-mode invariant --use-radius-edges \
  --target-transform ev \
  --backbones gps gine \
  --outer-folds 10 --inner-folds 5 --n-trials 50 --max-epochs 150

# 指纹 + QSAR 强基线（含 Tanimoto 核 & ExtraTrees & 外部 Multiwfn 列）
python -m lumisul_training train \
  --model fingerprint --task regression \
  --dataset molecular_data/dataset.csv \
  --smiles "Pre-binding SMILES" \
  --target "Pre-binding Absorption Peak" \
  --target-transform ev \
  --models krr_tanimoto svr_tanimoto rf et xgboost lightgbm \
  --outer-folds 10 --inner-folds 5 --n-trials 30 --shap
```

### 6. 从 E 波函数重新提取 Multiwfn 特征

在项目根目录运行。项目原表 `dataset.csv` 按 `Pre-binding SMILES` 匹配 `qc_index_smiles.csv`，编号从 2 开始。索引只保留原始 B 表的 p 列和行顺序。重复结构依次按位置和未用的参考行匹配，全程不读吸收峰。图文件仍以数据表中从 1 开始的行号命名。

```powershell
$python = 'python'
& $python -m lumisul_training extract-multiwfn `
  --dataset molecular_data/dataset.csv --qc-dir molecular_data/fchk `
  --qc-index-csv molecular_data/qc_index_smiles.csv --qc-index-smiles-col p --qc-index-start 2 `
  --output-dataset molecular_data/dataset_multiwfn_E.csv `
  --graph-dir molecular_data/new --output-graph-dir molecular_data/new_multiwfn_E `
  --include-unmapped-e --skip-formula-mismatch --skip-charge-mismatch `
  --multiwfn-exe '/path/to/Multiwfn' --workers 4 --timeout 2400
```

- 默认按 `{id}E` 查找格式化检查点，兼容小写 e、.fch 和 .fchk。同编号 EE 优先，例如 64EE 优先于 64E。仅匹配同名 Gaussian 日志。搜索目录为 `fchk`、`fchk/SP_TZVP` 和 `multiwfn_work_E/formchk`。本批 25E、29E、30E 的 .chk 由 Gaussian formchk 转换至最后一个目录。新 .chk 也需先转换。
- 按要求允许不同方法、基组、溶剂和优化任务的 E 波函数。全量来源表和核对表保留计算类型、计算条件、文件哈希、日志终止状态及已知跨电荷几何。水相 wB97XD/TZVP 单点标志仅用于分层核查。两个跳过参数只影响合并到训练数据的记录。电荷不符、无对应样本和备用计算仍保留在全量导出。
- `dataset_multiwfn_E.csv` 和 `new_multiwfn_E/` 分别存储全局特征和训练图。全局量包含前线轨道能、CDFT、偶极矩、轨道重叠、空间分离、电荷和键级统计量、ESP 和 MPI。图中 `mwfn_charge` 默认是 ADCH，`cm5_charge` 也从同一份 E 波函数重新计算。按坐标或匹配的原子序列写入轨道贡献及 Mayer 键级，并更新几何量。缺失的电子量留空。未暴露在分子表面的原子面积为零，其表面静电势留空。
- 同名前缀的 `.alignment_audit.csv` 按样本记录匹配情况，`.sources.csv` 按波函数记录全局特征，`.atoms.csv` 和 `.bonds.csv` 保留原始波函数的原子和 Mayer 键级表，原子编号从 1 开始。训练图的原子编号从 0 开始。`.multiwfn_summary.json` 的任务计数按来源文件统计。
- 任务缓存保存在 `multiwfn_work_E`，按波函数 SHA-256 核对。修改 Multiwfn 设置后可用 `--no-skip-existing` 重算。只需要 D-MPNN 的局部输入时可用 `--tasks charges fmo bond_order` 省去表面分析，建议指定另一套输出路径。要复查旧无后缀输入，显式传入 `--filename-pattern '{id}'` 并去掉 `--include-unmapped-e`。
- 指纹和原 3D GNN 可通过 `--dataset molecular_data/dataset_multiwfn_E.csv --auto-qc-features` 读取全局列，3D GNN 还需传入 `--graph-dir molecular_data/new_multiwfn_E`。D-MPNN 只读取其预设指定的局部物理量，见 [DMPNN.md](DMPNN.md)。

### 7. sTDA / sTD-DFT 批量提取 + $\Delta$-Learning（残差学习）

利用已有基态单点能波函数（`.fchk` / `.molden`），零重跑 DFT 即可批量提取 sTD-DFT 激发态基准与 FMO/CDFT 电子特征，并在能量空间（`--target-transform ev`）训练残差 $\Delta E = E_{\text{exp}} - E_{\text{sTD-DFT}}$：

```bash
# 第一步：从 .fchk / .molden 批量运行 sTD-DFT（自动经 Multiwfn 转 .molden）并合并至新 CSV
# （若暂未安装 stda.exe，可先用 --method qc_only 纯 Python 解析 .fchk/.molden 轨道能与 CDFT）
python -m lumisul_training extract-stddft \
  --dataset molecular_data/dataset.csv \
  --qc-dir molecular_data/fchk \
  --output-dataset molecular_data/dataset_stddft.csv \
  --target "Pre-binding Absorption Peak" \
  --method stddft --functional b3lyp \
  --stda-exe stda --multiwfn-exe Multiwfn --workers 4

# 第二步：指纹/QSAR 或 Hybrid 3D GNN 开启 Delta-Learning（自动输出 baseline_only vs 残差模型对照）
python -m lumisul_training train \
  --config configs/fp_absorption_regression.yaml \
  --dataset molecular_data/dataset_stddft.csv \
  --baseline-col stddft_first_bright_nm \
  --target-transform ev --auto-qc-features --shap

python -m lumisul_training train \
  --config configs/gnn_absorption_regression.yaml \
  --dataset molecular_data/dataset_stddft.csv \
  --baseline-col stddft_first_bright_nm \
  --target-transform ev --auto-qc-features
```

### 8. 新分子推理、SHAP 解释与防泄露审计

```bash
# 指纹模型预测（如果 --input 中包含 --target-col 会自动计算评估指标）
python -m lumisul_training predict \
  --run runs/<your_fp_run> \
  --input new_molecules.csv \
  --output predictions_fp.csv

# GNN 模型预测
python -m lumisul_training predict \
  --run runs/<your_gnn_run> \
  --input new_molecules.csv \
  --graph-dir molecular_data/new \
  --output predictions_gnn.csv

# 对已完成的指纹训练结果补充运行 SHAP 分析（含 MACCS 子结构 SMARTS 映射）
python -m lumisul_training explain --run runs/<your_fp_run>

# 对任意一次运行执行自动化数据泄露与划分完整性审计
python -m lumisul_training audit --run runs/<your_run>
```

---

## 三、单次运行的输出产物

每次训练会在 `runs/<run_name>-<timestamp>/`（或 `--output-dir`）生成完整可复现目录：

- `config.json` / `config.yaml` — 完整解析后的实验配置
- `evaluation.json` — 嵌套 CV 汇总指标、每折内外层划分行号、内层选出的超参数与 GNN epoch 预算、外层单次测试记录
- `audit.json` — 自动运行的防泄露审计报告
- `oof_predictions.csv` — 严格外层 Out-of-Fold 预测明细（含 `row_id`, `data_row`, `group`, `outer_fold`, `observed`, `predicted` 及分类概率）
- `fold_metrics.csv` / `model_comparison.csv` — 每折与多模型/集成对比表
- `final_model.joblib`（指纹）或 `final_model.pt`（GNN） — 自包含部署模型包（含模型权重、缩放器、特征配置、标签映射）
- `plots/` — 散点/残差图、混淆矩阵 + ROC 曲线、多模型对比图、GNN 内层 epoch 选择曲线
- `shap/` — 全局与 MACCS 子结构（含 SMARTS）SHAP 重要性 CSV、汇总 JSON 与可视化图

---

## 四、运行自动化测试（含防泄露金丝雀测试）

```bash
python -m unittest discover -s tests -v
```
