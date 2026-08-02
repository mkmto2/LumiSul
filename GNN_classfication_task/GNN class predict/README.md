# GNN 分类模型推理包

基于 `gnn_cls_project` 训练流程保存的 checkpoint，对新分子数据进行**分类推理**。
支持集成推理（全部 N 折模型平均）和单折推理两种模式，以及带真实标签的验证评估。

---

## 项目结构

```
gnn_cls_predict/
├── config.py      # 推理专用配置（路径、模式、设备等）
├── loader.py      # 新分子加载与 PyG Data 转换
├── predictor.py   # 模型架构定义 + 推理函数（ensemble / single）
├── evaluate.py    # 性能指标计算与结果保存
└── main.py        # 程序入口（支持命令行参数 + config.py 两种配置方式）
```

---

## 模块职责

| 文件 | 职责 | 对外接口 |
|------|------|---------|
| `config.py` | 所有路径与推理参数 | `predict_config`（单例） |
| `loader.py` | 扫描特征文件、加载分子、PyG 转换 | `load_new_molecules`, `molecule_to_pyg` |
| `predictor.py` | 内嵌模型架构、重建模型、单折/集成推理 | `build_model`, `predict_single_fold`, `run_ensemble`, `run_single` |
| `evaluate.py` | 整理结果 DataFrame、计算指标、保存 CSV | `build_result_df`, `compute_metrics`, `save_results` |
| `main.py` | 串联所有步骤，解析命令行参数 | `main()` |

---

## 与原始脚本的关键改动

### 1. 解耦 `from space_cls import ...`
原脚本通过 `sys.path.insert` + `from space_cls import` 导入训练脚本中的模型类。
本版本将 `MLPMessagePassing` / `GlobalGraphAttention` /
`EnhancedMolecularGNNClassifier` 三个类完整内嵌于 `predictor.py`，
**推理包完全独立运行，无需与训练脚本放在同一目录**。

### 2. 分子加载逻辑自包含于 `loader.py`
原脚本复用 `EnhancedMolecularDataset` 实例加载分子；
本版本将扫描文件、读取 CSV、构造 PyG Data 的逻辑独立实现于 `loader.py`，
行为与训练时完全一致（双向边、NaN 填 0、坐标分离等）。

### 3. 两种配置方式
- **命令行参数**：`--checkpoint / --data_dir / --mode` 等，灵活调用
- **`config.py`**：修改后直接 `python main.py`，适合固定流程

命令行参数优先级高于 `config.py`，可混合使用。

### 4. checkpoint 字段自动同步
`main.py` 从 checkpoint 读取 `uses_spatial_coords` / `coords_normalized`，
自动覆盖 `config.py` 中的对应字段，确保推理侧特征构造与训练侧完全一致。

---

## 快速开始

### 方式一：命令行参数

```bash
# 集成预测（推荐）
python main.py \
    --checkpoint enhanced_gnn_cls_cv_final_model.pth \
    --data_dir /path/to/new_molecules \
    --output predictions.csv \
    --mode ensemble

# 单折预测
python main.py \
    --checkpoint enhanced_gnn_cls_cv_final_model.pth \
    --data_dir /path/to/new_molecules \
    --mode single --fold_index 0

# 带真实标签验证
python main.py \
    --checkpoint enhanced_gnn_cls_cv_final_model.pth \
    --data_dir /path/to/new_molecules \
    --mapping_csv /path/to/labels.csv \
    --output predictions.csv
```

### 方式二：修改 `config.py` 后直接运行

```python
# config.py
checkpoint_path = "enhanced_gnn_cls_cv_final_model.pth"
data_dir        = "/path/to/new_molecules"
mapping_csv     = None          # 无真实标签时填 None
output_csv      = "predictions.csv"
mode            = "ensemble"    # 'ensemble' | 'single'
```

```bash
python main.py
```

---

## 输出文件

| 文件 | 内容 |
|------|------|
| `predictions.csv` | 每个分子的预测类别、置信度、各类别概率、折间一致率 |
| `predictions_confusion_matrix.csv` | 混淆矩阵（仅在提供 mapping_csv 时生成） |

### `predictions.csv` 列说明

| 列名 | 说明 |
|------|------|
| `Title` | 分子前缀（对应 `{prefix}_nodes.csv` 的 prefix） |
| `Predicted_Class` | 预测类别（0-based 整型） |
| `Confidence` | 最高类别的 softmax 概率（置信度） |
| `Prob_Class_{c}` | 每个类别 c 的 softmax 概率 |
| `Fold_Agreement` | 各折与最终预测一致的比例（仅 ensemble 模式） |
| `True_Class` | 真实类别（仅在提供 mapping_csv 时出现） |
| `Correct` | 是否预测正确（0/1，仅在提供 mapping_csv 时出现） |

---

## 预测模式说明

### `ensemble`（推荐）
- 加载 checkpoint 中全部 N 折（默认 10 折）模型
- 每折模型使用该折训练集 fit 的 scaler 做 transform
- 各折 softmax 概率取算术平均后输出预测结果
- 输出 `Fold_Agreement`：折间预测类别一致率，越高说明集成越稳定
- 效果等价于 bagging，比单模型更鲁棒

### `single`
- 只使用某一折（由 `--fold_index` / `config.fold_index` 指定）的模型
- `fold_index=0` 为第 1 折，`fold_index=-1`（默认）为最后一折
- 运行前可查看控制台打印的各折验证指标，选择 F1 最高的折

---

## 维护指南

- **模型架构有改动** → 同步更新 `predictor.py` 中的三个类
- **特征构造逻辑有改动** → 同步更新 `loader.py` 中的 `_load_single_molecule` 和 `molecule_to_pyg`
- **标签列名不是 label/class/a** → 修改 `loader.py` 中 `_load_target_dict` 的 `label_col` 查找逻辑
- **增加评估指标** → 在 `evaluate.py` 的 `compute_metrics` 中添加
- **修改输出格式** → 在 `evaluate.py` 的 `build_result_df` 中添加列
