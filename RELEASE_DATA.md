# Guide to the additional data and models

[Project overview](README.md) · [All runs](runs/) · [Response analysis](analysis/response_hybrid/README.md)

## Optical regression

The four runs below extend the original ten. Each run contains its fitted model, configuration, evaluation and out-of-fold (OOF) predictions. The table uses pooled OOF predictions from 10 outer folds with 5 inner folds per training set. MAE is in nm.

| Endpoint | Model | Rows | Groups | R² | MAE | Files |
|---|---|---:|---:|---:|---:|---|
| Pre-binding emission | FP, SMILES only | 98 | 91 | 0.6178 | 32.10 | [Run](runs/fp-pre-emission-smiles-only-molecule-20261218-165403/) · [Config](configs/fp_pre_emission_smiles_only.yaml) |
| Pre-binding emission | FP + sTD-DFT | 98 | 91 | 0.5484 | 33.74 | [Run](runs/fp-pre-emission-stddft-v2-direct-molecule-20261218-165418/) · [Config](configs/fp_pre_emission_stddft_v2_direct.yaml) |
| Pre-binding emission | D-MPNN + local Multiwfn + sTD-DFT | 98 | 91 | 0.4446 | 34.39 | [Run](runs/dmpnn-pre-emission-stddft-v2-direct-molecule-20261218-164956/) · [Config](configs/dmpnn_pre_emission_stddft_v2_direct.yaml) |
| Post-binding absorption | D-MPNN + sTD-DFT | 120 | 112 | 0.7035 | 28.53 | [Run](runs/dmpnn-post-absorption-stddft-v2-direct-joint-20261218-164944/) · [Config](configs/dmpnn_post_absorption_stddft_v2_direct.yaml) |

The 98 pre-binding emission records have 92 distinct input SMILES strings and 91 canonical molecule groups. Post-binding absorption uses joint reactant–product groups. Only rows with an observed peak enter each regression.

## Response explanations

[Six-panel figure](analysis/response_hybrid/explain/response_time_interpretability_full.png) · [Vector figure](analysis/response_hybrid/explain/response_time_interpretability_full.svg) · [Tables](analysis/response_hybrid/explain/) · [Settings and diagnostics](analysis/response_hybrid/explain/explain_meta.json)

The explanation set contains 125 unique molecules, including 72 with response time ≤60 s. The QC10 contributions use exact Shapley calculations. Fingerprint contributions use sampled permutation paths. The graph model uses integrated gradients. These results describe the fitted models and associations in the dataset. Causal effects on reaction rates require experimental validation.

## Virtual screening

[Generated candidates](runs/virtual_library_focused/candidates.csv) · [All predictions](runs/virtual_library_focused_predictions/predictions_all.csv) · [Model and coverage summary](runs/virtual_library_focused_predictions/summary.json)

The prediction table contains 3,025 generated candidates and one supplied structure. Filter the `candidate_id` column by `USER-001` to find the supplied structure. The [prediction script](runs/virtual_library_focused_predictions/run_predictions.py) also writes that row to `predictions_user.csv` when run locally.

Four SMILES-only fingerprint regressors predict absorption and emission before and after binding. All 3,026 candidates have pre-binding estimates. The script uses a heuristic to construct sulfite adducts. It leaves post-binding predictions and wavelength shifts blank for 52 candidates with ambiguous addition sites, leaving 2,974 candidates with post-binding estimates.

The fingerprint ranker (`intercept_fp`) scores each candidate under the [original and shorter-time scenarios](analysis/response_hybrid/README.md). Higher scores indicate a faster predicted response. These model estimates support candidate prioritization. The release excludes external sample tables and their metrics.

## Reproduction

Run from a separate checkout after [installation](README.md#installation). The explanation and screening commands overwrite their generated outputs.

```bash
python -m lumisul_training audit --run runs/fp-pre-emission-smiles-only-molecule-20261218-165403
python -m analysis.response_hybrid.explain --pairs 4 --ig-steps 128
python runs/virtual_library_focused_predictions/run_predictions.py
python -m unittest discover -s tests -p test_release_integrity.py -v
python -m unittest discover -s tests -p test_release_tables.py -v
```
