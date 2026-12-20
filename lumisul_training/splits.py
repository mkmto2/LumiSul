"""Strict nested cross-validation splitters with built-in leakage integrity checks."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import warnings

import numpy as np
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)

from lumisul_training.seeding import derive_seed


@dataclass(frozen=True)
class FoldSplit:
    """Single train/validation or train/test index split."""

    fold_id: int  # 1-based
    train_idx: np.ndarray
    test_idx: np.ndarray


@dataclass(frozen=True)
class NestedFoldPlan:
    """One outer fold plus its strictly isolated inner CV splits (relative to ``outer_train_idx``)."""

    outer_fold: int  # 1-based
    outer_train_idx: np.ndarray
    outer_test_idx: np.ndarray
    inner_splits: list[FoldSplit]

    def inner_global_val_indices(self) -> list[np.ndarray]:
        """Map each inner validation split back to global dataset indices for auditing."""
        return [self.outer_train_idx[s.test_idx] for s in self.inner_splits]

    def inner_global_train_indices(self) -> list[np.ndarray]:
        """Map each inner training split back to global dataset indices for auditing."""
        return [self.outer_train_idx[s.train_idx] for s in self.inner_splits]


def _make_group_kfold_splits(
    n_samples: int,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create shuffled GroupKFold splits compatible across scikit-learn 1.5 - 1.8+."""
    sig = inspect.signature(GroupKFold.__init__)
    dummy = np.zeros(n_samples, dtype=np.int8)
    if "shuffle" in sig.parameters and "random_state" in sig.parameters:
        splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [(tr, te) for tr, te in splitter.split(dummy, groups=groups)]

    # Deterministic group permutation fallback for older scikit-learn versions
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    perm_order = rng.permutation(len(unique_groups))
    group_to_rank = {g: int(r) for g, r in zip(unique_groups, perm_order)}
    ranks = np.asarray([group_to_rank[g] for g in groups], dtype=np.int64)
    order = np.argsort(ranks, kind="mergesort")
    splitter = GroupKFold(n_splits=n_splits)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_pos, te_pos in splitter.split(dummy[order], groups=groups[order]):
        splits.append((np.sort(order[tr_pos]), np.sort(order[te_pos])))
    return splits


def _bin_regression_targets(
    y: np.ndarray,
    groups: np.ndarray | None,
    n_splits: int,
    grouped: bool,
) -> np.ndarray | None:
    """Create quantile-binned pseudo-classes for balanced regression splits.

    When ``grouped=True``, bins are computed on group-mean targets so every sample
    in a group shares the same stratum without breaking group isolation.
    Returns ``None`` if the data cannot be safely stratified into at least 2 bins.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    if len(y_arr) < max(4, n_splits * 2) or float(np.std(y_arr)) <= 1e-12:
        return None

    if grouped and groups is not None:
        unique_groups, inv = np.unique(groups, return_inverse=True)
        n_units = len(unique_groups)
        if n_units < max(4, n_splits * 2):
            return None
        group_means = np.zeros(n_units, dtype=np.float64)
        counts = np.zeros(n_units, dtype=np.float64)
        np.add.at(group_means, inv, y_arr)
        np.add.at(counts, inv, 1.0)
        unit_vals = group_means / np.maximum(counts, 1.0)
    else:
        n_units = len(y_arr)
        inv = None
        unit_vals = y_arr

    max_bins = min(5, max(2, n_units // max(2, n_splits)))
    for n_bins in range(max_bins, 1, -1):
        quantiles = np.linspace(0.0, 100.0, n_bins + 1)[1:-1]
        edges = np.unique(np.percentile(unit_vals, quantiles))
        if len(edges) == 0:
            continue
        unit_bins = np.digitize(unit_vals, bins=edges, right=True).astype(np.int64)
        _, bin_counts = np.unique(unit_bins, return_counts=True)
        if len(bin_counts) >= 2 and int(bin_counts.min()) >= n_splits:
            return unit_bins[inv] if inv is not None else unit_bins
    return None


def make_cv_splits(
    y: np.ndarray,
    groups: np.ndarray | None,
    n_splits: int,
    task: str,
    grouped: bool,
    seed: int,
    allow_reduce_splits: bool = False,
    stratify_regression: bool = True,
) -> list[FoldSplit]:
    """Create reproducible CV splits respecting task stratification and molecule/scaffold grouping."""
    n_samples = len(y)
    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples to split, got {n_samples}.")

    eff_splits = int(n_splits)
    if grouped:
        if groups is None:
            raise ValueError("`groups` must be provided when `grouped=True`.")
        unique_groups = np.unique(groups)
        if eff_splits > len(unique_groups):
            if allow_reduce_splits and len(unique_groups) >= 2:
                warnings.warn(
                    f"Reducing inner CV folds from {eff_splits} to {len(unique_groups)} "
                    f"(number of unique groups).",
                    UserWarning,
                    stacklevel=2,
                )
                eff_splits = len(unique_groups)
            else:
                raise ValueError(
                    f"Requested {eff_splits} grouped folds, but only {len(unique_groups)} unique groups exist."
                )
    else:
        if eff_splits > n_samples:
            if allow_reduce_splits:
                eff_splits = n_samples
            else:
                raise ValueError(
                    f"Requested {eff_splits} folds, but only {n_samples} samples exist."
                )

    dummy_x = np.zeros(n_samples, dtype=np.int8)

    if task == "classification":
        y_int = np.asarray(y, dtype=np.int64)
        classes, counts = np.unique(y_int, return_counts=True)
        if len(classes) < 2:
            raise ValueError("Classification splits require at least 2 distinct classes.")

        if grouped:
            assert groups is not None
            # Count unique groups containing each class
            min_class_groups = min(
                len(np.unique(groups[y_int == cls])) for cls in classes
            )
            if eff_splits > min_class_groups:
                if allow_reduce_splits and min_class_groups >= 2:
                    warnings.warn(
                        f"Reducing inner StratifiedGroupKFold folds from {eff_splits} to "
                        f"{min_class_groups} due to minority class group count.",
                        UserWarning,
                        stacklevel=2,
                    )
                    eff_splits = min_class_groups
                elif min_class_groups < 2:
                    raise ValueError(
                        "Cannot stratify across groups: at least one class appears in fewer than 2 groups."
                    )
            splitter = StratifiedGroupKFold(
                n_splits=eff_splits, shuffle=True, random_state=seed
            )
            raw_splits = [(tr, te) for tr, te in splitter.split(dummy_x, y_int, groups)]
        else:
            min_count = int(counts.min())
            if eff_splits > min_count:
                if allow_reduce_splits and min_count >= 2:
                    warnings.warn(
                        f"Reducing inner StratifiedKFold folds from {eff_splits} to {min_count} "
                        f"due to minority class count.",
                        UserWarning,
                        stacklevel=2,
                    )
                    eff_splits = min_count
                else:
                    raise ValueError(
                        f"Requested {eff_splits} stratified folds, but smallest class has only {min_count} samples."
                    )
            splitter = StratifiedKFold(
                n_splits=eff_splits, shuffle=True, random_state=seed
            )
            raw_splits = [(tr, te) for tr, te in splitter.split(dummy_x, y_int)]
    else:
        strat_bins = (
            _bin_regression_targets(y, groups, eff_splits, grouped)
            if stratify_regression
            else None
        )
        raw_splits: list[tuple[np.ndarray, np.ndarray]] | None = None
        if strat_bins is not None:
            try:
                if grouped:
                    assert groups is not None
                    splitter = StratifiedGroupKFold(
                        n_splits=eff_splits, shuffle=True, random_state=seed
                    )
                    cand = [(tr, te) for tr, te in splitter.split(dummy_x, strat_bins, groups)]
                else:
                    splitter = StratifiedKFold(
                        n_splits=eff_splits, shuffle=True, random_state=seed
                    )
                    cand = [(tr, te) for tr, te in splitter.split(dummy_x, strat_bins)]
                if all(len(tr) > 0 and len(te) > 0 for tr, te in cand):
                    raw_splits = cand
            except ValueError:
                raw_splits = None

        if raw_splits is None:
            if grouped:
                assert groups is not None
                raw_splits = _make_group_kfold_splits(n_samples, groups, eff_splits, seed)
            else:
                splitter = KFold(n_splits=eff_splits, shuffle=True, random_state=seed)
                raw_splits = [(tr, te) for tr, te in splitter.split(dummy_x)]

    folds: list[FoldSplit] = []
    for idx, (tr, te) in enumerate(raw_splits, start=1):
        tr_arr = np.asarray(tr, dtype=np.int64)
        te_arr = np.asarray(te, dtype=np.int64)
        if len(tr_arr) == 0 or len(te_arr) == 0:
            raise ValueError(f"Empty train or test split encountered in fold {idx}.")
        folds.append(FoldSplit(fold_id=idx, train_idx=tr_arr, test_idx=te_arr))
    return folds


def make_train_val_split(
    y: np.ndarray,
    groups: np.ndarray | None,
    val_ratio: float,
    task: str,
    grouped: bool,
    seed: int,
    stratify_regression: bool = True,
) -> FoldSplit:
    """Create a single grouped/stratified (train, val) split strictly inside a training subset."""
    n_samples = len(y)
    if n_samples < 2:
        raise ValueError(f"Need at least 2 samples for train/val split, got {n_samples}.")

    n_splits = max(2, min(10, int(round(1.0 / max(0.05, min(0.45, float(val_ratio)))))))
    folds = make_cv_splits(
        y=y,
        groups=groups,
        n_splits=n_splits,
        task=task,
        grouped=grouped,
        seed=seed,
        allow_reduce_splits=True,
        stratify_regression=stratify_regression,
    )

    if task == "classification":
        total_classes = len(np.unique(np.asarray(y, dtype=np.int64)))
        # Prefer a fold where train has all classes and val has as many classes as possible
        ranked = sorted(
            folds,
            key=lambda f: (
                len(np.unique(y[f.train_idx])) == total_classes,
                len(np.unique(y[f.test_idx])),
                -abs(len(f.test_idx) / n_samples - val_ratio),
            ),
            reverse=True,
        )
        chosen = ranked[0]
    else:
        chosen = min(folds, key=lambda f: abs(len(f.test_idx) / n_samples - val_ratio))

    return FoldSplit(fold_id=1, train_idx=chosen.train_idx, test_idx=chosen.test_idx)


def build_nested_cv_plan(
    y: np.ndarray,
    groups: np.ndarray | None,
    outer_folds: int,
    inner_folds: int,
    task: str,
    grouped: bool,
    seed: int,
    stratify_regression: bool = True,
) -> list[NestedFoldPlan]:
    """Construct and strictly verify a complete outer + inner nested CV plan."""
    outer_splits = make_cv_splits(
        y=y,
        groups=groups,
        n_splits=outer_folds,
        task=task,
        grouped=grouped,
        seed=seed,
        allow_reduce_splits=False,
        stratify_regression=stratify_regression,
    )

    plan: list[NestedFoldPlan] = []
    for outer in outer_splits:
        y_outer_train = y[outer.train_idx]
        g_outer_train = groups[outer.train_idx] if groups is not None else None
        inner_seed = derive_seed(seed, outer.fold_id, 997)
        inner_splits = make_cv_splits(
            y=y_outer_train,
            groups=g_outer_train,
            n_splits=inner_folds,
            task=task,
            grouped=grouped,
            seed=inner_seed,
            allow_reduce_splits=True,
            stratify_regression=stratify_regression,
        )
        plan.append(
            NestedFoldPlan(
                outer_fold=outer.fold_id,
                outer_train_idx=outer.train_idx,
                outer_test_idx=outer.test_idx,
                inner_splits=inner_splits,
            )
        )

    verify_nested_plan_integrity(
        plan=plan,
        n_samples=len(y),
        groups=groups,
        grouped=grouped,
    )
    return plan


def verify_nested_plan_integrity(
    plan: list[NestedFoldPlan],
    n_samples: int,
    groups: np.ndarray | None,
    grouped: bool,
) -> None:
    """Assert zero overlap, exact outer partition, and strict group isolation."""
    all_expected = set(range(n_samples))
    seen_outer_test: list[int] = []

    for fold in plan:
        tr_set = set(fold.outer_train_idx.tolist())
        te_set = set(fold.outer_test_idx.tolist())

        if tr_set & te_set:
            raise AssertionError(
                f"Outer fold {fold.outer_fold}: train/test index overlap detected!"
            )
        if (tr_set | te_set) != all_expected:
            raise AssertionError(
                f"Outer fold {fold.outer_fold}: train U test does not cover all samples!"
            )
        seen_outer_test.extend(fold.outer_test_idx.tolist())

        if grouped and groups is not None:
            tr_groups = set(groups[fold.outer_train_idx].tolist())
            te_groups = set(groups[fold.outer_test_idx].tolist())
            if tr_groups & te_groups:
                raise AssertionError(
                    f"Outer fold {fold.outer_fold}: group leakage between outer train and test!"
                )

        # Verify every inner split is strictly confined inside outer_train
        seen_inner_val: list[int] = []
        for inner in fold.inner_splits:
            in_tr_global = set(fold.outer_train_idx[inner.train_idx].tolist())
            in_val_global = set(fold.outer_train_idx[inner.test_idx].tolist())

            if in_tr_global & in_val_global:
                raise AssertionError(
                    f"Outer {fold.outer_fold} / Inner {inner.fold_id}: train/val overlap!"
                )
            if (in_tr_global | in_val_global) != tr_set:
                raise AssertionError(
                    f"Outer {fold.outer_fold} / Inner {inner.fold_id}: does not partition outer_train!"
                )
            if (in_tr_global & te_set) or (in_val_global & te_set):
                raise AssertionError(
                    f"Outer {fold.outer_fold} / Inner {inner.fold_id}: leaked outer_test sample!"
                )
            if grouped and groups is not None:
                in_tr_g = set(groups[fold.outer_train_idx[inner.train_idx]].tolist())
                in_val_g = set(groups[fold.outer_train_idx[inner.test_idx]].tolist())
                if in_tr_g & in_val_g:
                    raise AssertionError(
                        f"Outer {fold.outer_fold} / Inner {inner.fold_id}: inner group leakage!"
                    )
            seen_inner_val.extend(in_val_global)

        if len(seen_inner_val) != len(tr_set) or set(seen_inner_val) != tr_set:
            raise AssertionError(
                f"Outer fold {fold.outer_fold}: inner validation folds do not partition outer_train!"
            )

    if len(seen_outer_test) != n_samples or set(seen_outer_test) != all_expected:
        raise AssertionError(
            "Outer test folds do not form an exact 1-to-1 partition of the dataset!"
        )
