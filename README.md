# LumiSul

**Machine learning and physics-informed screening for sulfite-responsive fluorescent probes**

This repository provides the final curated dataset, quantum-chemical feature pipelines, grouped nested cross-validation framework (`lumisul_training`), pretrained models, and reproducible analysis suites accompanying our manuscript on rational design of sulfite ($\text{SO}_3^{2-}/\text{HSO}_3^-$) fluorescent probes.

---

See the [data and model guide](RELEASE_DATA.md) for the new optical runs, response explanations and virtual library predictions.

## Cross-validation results

Optical regression uses nested cross-validation. Emission models use shared held-out folds. Response ranking uses within-fold selection. Site localization compares atom ranks with mapped reaction sites. The scores reflect internal evaluation. Several methods were developed using earlier analyses of this dataset. Independent external validation remains open.

| Task | Model / Pipeline | Validation Protocol | Key Out-of-Fold Metrics | Artifacts |
|---|---|---|---|---|
| **Pre-binding Absorption** ($\lambda_{\text{abs}}^{\text{pre}}$) | FP + sTD-DFT $\Delta$-learning | 10×5 Nested CV (molecule / scaffold) | **$R^2 = 0.6275$, MAE `33.93 nm`** (mol) · **$R^2 = 0.6254$, MAE `35.36 nm`** (scaf) | [`runs/fp-curated-stddft-v2-delta-*`](runs/) |
| **Pre-binding Absorption** ($\lambda_{\text{abs}}^{\text{pre}}$) | D-MPNN + Local Multiwfn + sTD-DFT $\Delta$ | 10×5 Nested CV (molecule) | **$R^2 = 0.6277$, MAE `34.89 nm`** | [`runs/dmpnn-curated-stddft-v2-delta-molecule-20261215-101541`](runs/dmpnn-curated-stddft-v2-delta-molecule-20261215-101541) |
| **Post-binding Absorption** ($\lambda_{\text{abs}}^{\text{post}}$) | FP + Post sTD-DFT Direct | 10×5 Nested CV (`joint_mol_group`, 112 groups) | **$R^2 = 0.7874$, MAE `25.19 nm`** (`n = 120`) | [`runs/fp-post-absorption-stddft-v2-direct-joint-20261216-145814`](runs/fp-post-absorption-stddft-v2-direct-joint-20261216-145814) |
| **Post-binding Absorption** | D-MPNN + post sTD-DFT direct | 10×5 nested CV, 120 rows, 112 joint groups | R² 0.7035 · MAE 28.53 nm | [Run](runs/dmpnn-post-absorption-stddft-v2-direct-joint-20261218-164944/) |
| **Pre-binding Emission** | FP (SMILES only) / FP + sTD-DFT / D-MPNN + sTD-DFT | 10×5 nested CV, 98 rows, 91 molecule groups | R² 0.6178 / 0.5484 / 0.4446 · MAE 32.10 / 33.74 / 34.39 nm | [Runs and configs](RELEASE_DATA.md) |
| **Post-binding Emission** ($\lambda_{\text{em}}^{\text{post}}$) | FP + Post sTD-DFT Direct / Kasha $\Delta$ / D-MPNN | 10×5 Nested CV (`joint_mol_group`, 107 groups) | **Direct FP: $R^2 = 0.6054$, MAE `27.23 nm`** · $\Delta$ FP: $R^2 = 0.5808$ · D-MPNN: $R^2 = 0.5093$ (`n = 115`) | [`runs/fp-post-emission-stddft-v2-direct-joint-20261216-153100`](runs/fp-post-emission-stddft-v2-direct-joint-20261216-153100) |
| **Emission type, three classes** | Dual D-MPNN + 64-feature kernel logistic regression (`dual_mix`) | Molecule 10-fold / molecule 5-fold × 3 / scaffold 5-fold × 3, 134 rows | Macro OvR ROC-AUC **0.7783 / 0.7711 / 0.7539** · Macro-F1 **0.5992 / 0.6204 / 0.5667** | [All models](analysis/emission_dual/summary.csv) |
| **Emission mode, binary** | Dual D-MPNN + 64-feature kernel logistic regression (`dual_mix`) | Same protocols, 134 rows | ROC-AUC **0.7478 / 0.7591 / 0.7391** · log loss 0.5795 / 0.5733 / 0.5878 · molecule 10-fold accuracy **69.4%** | [All models](analysis/emission_dual/summary.csv) |
| **Fast-Response Screening** (6 per fold, 30 per repeat, $\le 60\text{ s}$) | Composite Tanimoto + QC10 Kernel (`fixed_mix` / `nested_mix`) & Gated D-MPNN | 5-fold reactant scaffold CV × 5 repeats (`n = 134`, 125 mol / 102 scaf) | **Fixed: `25.0 / 30` fast hits, mean fold NDCG@6 `0.822`, slow ($\ge 180\text{ s}$) `2.8`** · Nested: `24.8 / 30` | [`analysis/response_hybrid`](analysis/response_hybrid/README.md) |
| **Reaction-site localization** (Orbital-Weighted Fukui $f^+$) | Multiwfn OW-$f^+$ Site Ranking & Association Audit | 94 unique aligned single-site probes | **Site localization: `60/94` (63.8%) Top-1, `91/94` (96.8%) Top-3** · No BH-FDR significant $f^+$ vs time correlation | [`analysis/site_response`](analysis/site_response/README.md) |

---

The three-class kernel-only macro-F1 scores are 0.6188 / 0.6150 / 0.6001. For binary mode, the standalone dual model reaches 70.9% molecule 10-fold accuracy. Fusion averages the two probability vectors with equal weights. No post-hoc probability calibrator was fitted. See the [label definitions and limits](analysis/emission_dual/README.md) and [ranking protocol](analysis/response_hybrid/README.md). Emission types follow recorded peak presence and curated assignments. Blank peaks may also reflect missing reports.

## Repository Layout

```text
LumiSul/
├── lumisul_training/          # Core grouped nested CV, fingerprint, GNN/D-MPNN, SHAP & audit package
├── Pre_treatment/             # BRICS virtual probe library generator & 4-endpoint screening scripts
├── configs/                   # Final YAML experiment configurations (all pointing to curated release data)
├── molecular_data/            # Curated 134-probe datasets (Pre/Post sTD-DFT v2, Multiwfn) & curated 3D/Multiwfn graphs
├── runs/                      # 14 optical regression runs and virtual screening results
├── analysis/
│   ├── dmpnn_E_review/        # Dataset curation, ORCA sTD-DFT pipelines & emission label builder/audit
│   ├── emission_dual/         # Dual D-MPNN + 64-dim kernel emission-type models & OOF results
│   ├── response_hybrid/       # Final composite kernel + gated D-MPNN fast-response ranker, OOF results & SHAP
│   └── site_response/         # 94-molecule sulfite-addition site mapping, OW Fukui analysis & figures
├── tests/                     # Full automated unit, leakage-canary, and release-integrity test suite
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

*(Heavy raw Gaussian `.chk`/`.fch` wavefunctions and raw xTB/ORCA scratch directories are excluded from Git tracking; all derived curated tables, aligned heavy-atom graphs, and trained checkpoints required for full inference and verification are included.)*

---

## Reproduction boundary

Start from the supplied curated CSVs, graph tables and saved fold predictions. The original workbook `molecular_data/dataset.csv` is an Excel workbook with a legacy filename. Use `dataset_curated.csv` for new baseline experiments. The curation and quantum chemistry scripts document earlier stages. Regenerating them requires external software, raw electronic structure files, the uncurated `dataset_multiwfn_E.csv`, its source and alignment tables and the uncurated `new_multiwfn_E/` graphs. The legacy CM5 estimator also needs separate weights and scalers. The supplied predictions and evaluation commands below do not require those raw inputs.

## Installation

The declared Python minimum is 3.10. The local checks used Python 3.11, scikit-learn 1.8.0, RDKit 2024.03.5, NumPy 2.0.1, pandas 2.3.3, SciPy 1.17.1, joblib 1.5.3 and PyTorch Geometric 2.6.1 with a PyTorch 2.12 development build. Package ranges allow other versions. Model loading and reproduction across dependency versions have not been established. Load only trusted checkpoint files.

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

---

## Quickstart: Label-Free Inference

Run from the repository root. The examples below use supplied training rows to check the software. Use saved out-of-fold scores for evaluation. Inputs for new compounds need the same computed features and molecular identifiers. Experimental targets are not required.

### 1. Optical Wavelength Prediction (Pre/Post Absorption and Emission)

```bash
# Pre-binding Absorption (FP + sTD-DFT delta-learning)
python -m lumisul_training predict \
  --run runs/fp-curated-stddft-v2-delta-molecule-20261215-092800 \
  --input molecular_data/dataset_multiwfn_E_curated_stddft_v2.csv \
  --output preds_pre_abs.csv

# Pre-binding Emission (FP, SMILES only)
python -m lumisul_training predict \
  --run runs/fp-pre-emission-smiles-only-molecule-20261218-165403 \
  --input molecular_data/dataset_multiwfn_E_curated_stddft_v2.csv \
  --output preds_pre_em.csv

# Post-binding Absorption (FP + Post sTD-DFT direct)
python -m lumisul_training predict \
  --run runs/fp-post-absorption-stddft-v2-direct-joint-20261216-145814 \
  --input molecular_data/dataset_multiwfn_E_curated_stddft_post_v2.csv \
  --output preds_post_abs.csv

# Post-binding Emission (FP + Post sTD-DFT direct)
python -m lumisul_training predict \
  --run runs/fp-post-emission-stddft-v2-direct-joint-20261216-153100 \
  --input molecular_data/dataset_multiwfn_E_curated_stddft_post_v2.csv \
  --output preds_post_em.csv
```

### 2. Emission-Type Classification (3-Class & Binary)

For the example, use the supplied paired reactant and product table. New pairs require the [computed input fields and matching reactant graphs](analysis/emission_dual/README.md).

```bash
# --model supports: dual (default), single, kernel, dual_mix, single_mix
python -m analysis.emission_dual.predict \
  analysis/dmpnn_E_review/dataset_emission_type_cls.csv type_predictions.csv --task type --model dual_mix \
  --graph-dir molecular_data/new_multiwfn_E_curated

python -m analysis.emission_dual.predict \
  analysis/dmpnn_E_review/dataset_emission_type_cls.csv mode_predictions.csv --task mode --model dual_mix \
  --graph-dir molecular_data/new_multiwfn_E_curated
```

### 3. Fast-Response Probe Ranking (SMILES + 10 Ground-State QC Descriptors)

```bash
python -m analysis.response_hybrid.model predict \
  --method nested_mix --input molecular_data/dataset_multiwfn_E_curated_stddft_v2.csv --top 30 --output fast_ranked.csv

python -m analysis.response_hybrid.model predict \
  --method fixed_mix --input molecular_data/dataset_multiwfn_E_curated_stddft_v2.csv --top 30 --output fast_ranked_fixed.csv
```

Use `--novel-only` with new compounds. It excludes training molecules and would return no rows on the training table above.

### 4. Virtual Library Generation & Multi-Endpoint Screening

```bash
# Reproduce the focused 3,025-candidate library in a separate directory
python Pre_treatment/molecular_generator.py --input molecular_data/dataset_curated.csv --limit 0 --output-dir runs/focused_check --pair-smarts 'c-[O,N;X2,X3;+0]' '[$([n+]),$([N+]=C),$(C#N)]'
# See Pre_treatment/virtual_library.md for 4-endpoint candidate screening
```

---

The library CSV provides structures. Compute the relevant features first before using the models above. Screening requires predictions for the endpoints specified in [the screening guide](Pre_treatment/virtual_library.md).

## Reproducing Training & Audits

Run retraining in a separate checkout to preserve the released model and result files. The saved-fold evaluation and ranking report can be run without retraining.

```bash
# Re-train any optical regression configuration (10x5 strict Nested CV)
python -m lumisul_training train --config configs/fp_post_emission_stddft_v2_direct.yaml
python -m lumisul_training audit --run runs/fp-post-emission-stddft-v2-direct-joint-20261216-153100

# Re-train and evaluate 80 outer splits across both tasks with Dual D-MPNN + 64-dim kernel emission classification
python -m analysis.emission_dual.train --workers 8
python -m analysis.emission_dual.evaluate

# Re-train and evaluate fast-response composite kernel & gated D-MPNN ranking
python -m analysis.response_hybrid.train --workers 8
python -m analysis.response_hybrid.model fit
python -m analysis.response_hybrid.report
python -m analysis.response_hybrid.verify
python -m analysis.response_hybrid.explain --pairs 4 --ig-steps 128
```

---

## Automated Verification & Leakage Tests

The test suite covers grouping, selected leakage checks, model inference, site ranking, virtual screening tables and audits across all 14 optical runs.

```bash
python -m unittest discover -s tests -v
```

---

## License

This project is released under the [MIT License](LICENSE).
