# 虚拟荧光探针批量建库与筛选

在仓库根目录运行以下命令。需要 Python 3.10+、RDKit、pandas、PyYAML，读取 Excel 时还需 openpyxl。推荐使用 Python 3.10+ 虚拟环境中的 `python`（若 PowerShell 中的 `python` 指向 Windows 应用商店，可替换为当前虚拟环境的 Python 解释器路径）。

## 生成候选库

```powershell
python Pre_treatment/molecular_generator.py --limit 0 --output-dir runs/virtual_library
```

默认读取 `molecular_data/dataset_curated.csv` 的 `Pre-binding SMILES` 列。可用 `--input` 和 `--smiles-col` 更换数据。脚本复用项目的表格读取函数，能处理后缀误写为 CSV 的 Excel 文件。默认上限为 3,000 个，`--limit 0` 遍历所有无序片段对，包括相同片段配对。相同输入、软件版本和 `--seed` 可复现遍历顺序。重复使用同一输出目录会更新同名结果文件。

1. 保留唯一含碳组分，去除无碳对离子和原子映射号。多含碳组分、自由基、占位原子和无效行会在 `parents.csv` 标明。
2. 用 [RDKit BRICS](https://www.rdkit.org/docs/source/rdkit.Chem.BRICS.html) 识别可断键。默认每份母体只切一处 7=7 双键，得到两端带 `[7*]=C` 的独立片段。这样可保留取代基以及未切开的荧光骨架。每个新 C=C 的两个碳各来自一个片段。若母体有多处可断双键，会分别切开。
3. 逐对重建 C=C，检查价态、单一连通组分和桥两侧的共轭。要求至少一个芳香环，默认分子量不超过 750 Da、净形式电荷绝对值不超过 2，可用 `--max-mw` 和 `--max-abs-charge` 更改。它们是建库参数，不能据此判定发光、响应或合成可行性。
4. 默认只对新建且可区分 E/Z 的双键取 E，可选 `--stereo Z` 或 `--stereo both`。无 E/Z 区分的桥只输出一次。重新读取导出 SMILES 验证桥位置和构型。排除母体时忽略立体化学，候选间按含立体信息的规范 SMILES 去重。新颖性只相对于此次输入。
5. 组合顺序先遍历不同片段，最后遍历相同片段。有限额时会提前结束，不保证均匀随机抽样。出现生成错误时，可在 `summary.json` 查看计数和前十个片段对的错误信息。

### 定向组合

例如，要求一侧含芳香碳单键相连的中性 O/N，另一侧含带正电的芳香氮、亚胺鎓或腈基。两侧可以互换。以下规则只匹配结构，不能确认实际电子效应或反应位点。

```powershell
python Pre_treatment/molecular_generator.py --pair-smarts 'c-[O,N;X2,X3;+0]' '[$([n+]),$([N+]=C),$(C#N)]' --limit 0 --output-dir runs/virtual_library_focused
```

`--require-smarts` 和 `--exclude-smarts` 作用于完整产物，可重复设置。所有必需模式都应匹配，任一排除模式匹配即舍弃。用单引号保护 PowerShell 中的 SMARTS。

### 扩展片段来源

```powershell
python Pre_treatment/molecular_generator.py --input molecular_data/dataset_curated.csv --smiles-col "Pre-binding SMILES" --cuts extended --stereo both --limit 5000 --seed 42 --output-dir runs/virtual_library_extended
```

`extended` 在原生片段之外，允许使用 BRICS 单键切断后标记为 14 或 16 的芳香碳端。在该位点增加一个 CH 作为新桥的一半，两端均来自这种扩展时得到芳环–CH=CH–芳环。该步骤为自定义重组规则。它能覆盖部分没有原生 7=7 切点的母体，也会扩大搜索空间。

## 结果与追溯

| 文件 | 主要用途 |
| --- | --- |
| `candidates.csv` | 用 `candidate_id` 关联预测，用 `smiles` 计算特征。另含两端片段 ID、新双键的原子编号与构型、分子量、电荷、芳香环数、SA 评分和近邻信息。 |
| `fragments.csv` | `native_rows` 和 `inserted_rows` 分别记录原生和扩展片段的母体行号，多项用竖线分隔。 |
| `parents.csv` | 行号从 1 开始，不计表头。记录原始结构、处理后的结构、状态和可用片段出现次数。 |
| `summary.json` | 输入 SHA-256、RDKit 版本、运行参数、有效母体和片段数量、遍历和过滤统计。 |

`bridge_atom_a` 和 `bridge_atom_b` 对应 `Chem.MolFromSmiles(row.smiles)` 的 **从 0 开始** 的原子编号。重写 SMILES 或重排原子后需要重新映射。若多个片段对生成同一 SMILES，仅保留首次生成路径及其桥。桥位置为建库时的连接位置，活性判断仍需模型或实验。

`nearest_parent_row` 和 `max_parent_tanimoto` 使用半径 2、2048 位的 Morgan 指纹与母体比较，供检查结构相似性。指纹相似度为 1 也可能对应不同结构。若安装了 RDKit Contrib 的 SA_Score，`sa_score` 给出[合成可及性估计](https://pubmed.ncbi.nlm.nih.gov/20298526/)，数值越低通常越容易合成。缺少评分程序或数据时该列留空。该指标只用于初筛，仍需人工核查合成路线和原料。

## 接入四项预测

当前仓库中的吸收峰模型和以 60 秒为界的响应时间分类模型不能直接给出这四个量。尤其是 `<=60` 类别包含恰好 60 秒。请使用对应目标的预测文件，确保发射峰的结合前后状态与研究目标一致。建库过程不生成预测值。

**方式一**　准备包含以下表头的 CSV，每个候选一行。若模型按原子输出概率，需先按模型定义得到目标位点的概率并与候选 ID 对齐。

```csv
candidate_id,emission_nm,response_time_s,response_mode,active_site_probability
```

```powershell
python Pre_treatment/screen_candidates.py --library runs/virtual_library/candidates.csv --predictions predictions.csv --min-site-prob 0.8 --output-dir runs/virtual_screen
```

**方式二**　分别使用四个匹配的 LumiSul 模型导出的 CSV。可用以下命令对只需要 SMILES 的模型推断，替换运行目录和输出名。若模型还需要图文件、量化特征或物理基线，需先按训练时的输入格式准备对应特征。

```powershell
python -m lumisul_training predict --run runs/your_emission_model --input runs/virtual_library/candidates.csv --smiles-col smiles --output emission.csv
python Pre_treatment/screen_candidates.py --library runs/virtual_library/candidates.csv --emission emission.csv --time time.csv --mode mode.csv --site site.csv --site-col prob_class_1 --output-dir runs/virtual_screen
```

发射和时间回归文件分别使用 `predicted` 列，单位分别为 nm 和秒。响应模式使用 `predicted_label`，可通过 `--mode-label` 指定比率型的实际标签。请核对模型类别映射后选择 `--site-col`，示例假定类别 1 表示活性。最大分类置信度可能对应负类，不能用它代替活性概率。所有文件按 `candidate_id` 一对一匹配，缺失、重复、额外 ID 或已有结构字段不一致时停止筛选。

### 默认筛选与排序

三项必需条件为响应时间 **< 60 秒**、响应模式为 `ratiometric`、活性位点概率 **≥ 0.80**。高概率界限是可调示例值。按实际验证结果调整 `--min-site-prob`。

| 输出 | 选取范围 |
| --- | --- |
| `priority.csv` | 满足三项必需条件且预测发射峰 > 500 nm |
| `review.csv` | 满足三项必需条件且预测发射峰在 460–500 nm，含两端 |
| `ranked.csv` | 保留全部候选的预测、各项判断、相对 500 nm 的差值及分组 |
| `screening.json` | 输入路径、筛选参数和分组计数 |

`--threshold-nm`、`--mae-nm`、`--max-seconds` 分别控制发射阈值、复核带宽和响应时间上限。根据提供的 35.9–40.0 nm MAE，默认向下保留 40 nm 的复核区间。MAE 是整体平均误差，无法给出单个分子的置信区间。分组内依次按活性概率降序、SA 评分升序、响应时间升序、发射峰降序和 ID 排序。

## 运行测试

```powershell
python -m unittest discover -s tests -p test_molecular_generator.py -v
```
