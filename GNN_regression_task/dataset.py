import os
import copy
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from scipy import stats
from tqdm import tqdm

from config import config


class EnhancedMolecularDataset:
    def __init__(self, data_dir: str, mapping_csv: str):
        self.data_dir    = data_dir
        self.mapping_csv = mapping_csv

        self.scaler_nodes  = None
        self.scaler_edges  = None
        self.scaler_target = None
        self.scaler_coords = None
        self.target_stats: dict = {}

    # ── Target Value Distribution Analysis ──────────────────────────────────────────────

    def analyze_target_distribution(self, targets: list) -> dict:
        targets = np.array(targets)

        stats_dict = {
            'count':    len(targets),
            'mean':     np.mean(targets),
            'std':      np.std(targets),
            'min':      np.min(targets),
            'max':      np.max(targets),
            'median':   np.median(targets),
            'q25':      np.percentile(targets, 25),
            'q75':      np.percentile(targets, 75),
            'skewness': stats.skew(targets),
            'kurtosis': stats.kurtosis(targets),
            '_raw_targets': targets.tolist(),
        }

        if config.outlier_method == 'iqr':
            iqr   = stats_dict['q75'] - stats_dict['q25']
            lb    = stats_dict['q25'] - config.outlier_threshold * iqr
            ub    = stats_dict['q75'] + config.outlier_threshold * iqr
            outliers = np.where((targets < lb) | (targets > ub))[0]
        elif config.outlier_method == 'zscore':
            z_scores = np.abs(stats.zscore(targets))
            outliers = np.where(z_scores > config.outlier_threshold)[0]
        else:  # quantile
            lb = np.percentile(targets, 5)
            ub = np.percentile(targets, 95)
            outliers = np.where((targets < lb) | (targets > ub))[0]

        stats_dict['outliers']      = outliers
        stats_dict['outlier_ratio'] = len(outliers) / len(targets)

        self.target_stats = stats_dict
        return stats_dict

    def create_target_bins(self, targets, n_bins: int = 5):
        targets   = np.array(targets)
        bins      = np.percentile(targets, np.linspace(0, 100, n_bins + 1))
        bin_labels = np.digitize(targets, bins) - 1
        return np.clip(bin_labels, 0, n_bins - 1)

    # ── Scaler Factory ────────────────────────────────────────────────

    def get_robust_scaler(self, scaler_type: str):
        if scaler_type == 'robust':
            return RobustScaler()
        elif scaler_type == 'quantile':
            return QuantileTransformer(output_distribution='normal')
        else:
            return StandardScaler()

    # ── I/O ────────────────────────────────────────────────────────

    def load_target_values(self) -> dict:
        try:
            df = pd.read_csv(self.mapping_csv, sep=None, engine='python',
                             encoding='utf-8-sig')
            title_col  = next((c for c in df.columns if 'title' in c.lower()), 'Title')
            target_col = next((c for c in df.columns if c.lower() == 'a'), 'a')

            target_dict = dict(
                zip(df[title_col].astype(str).str.strip(),
                    df[target_col].astype(float))
            )

            # Analyze target value distribution
            self.analyze_target_distribution(list(target_dict.values()))

            print(f"Successfully loaded target values: {len(target_dict)} molecules")
            print(f"Target stats: mean={self.target_stats['mean']:.4f}, "
                  f"std={self.target_stats['std']:.4f}, "
                  f"skewness={self.target_stats['skewness']:.4f}")
            print(f"Outlier ratio: {self.target_stats['outlier_ratio']:.2%}")
            return target_dict

        except Exception as e:
            print(f"Failed to load target values: {e}")
            return {}

    def find_feature_files(self) -> list:
        pairs = []
        for fname in os.listdir(self.data_dir):
            if fname.endswith('_nodes.csv'):
                prefix     = fname.replace('_nodes.csv', '')
                edges_path = os.path.join(self.data_dir, f'{prefix}_edges.csv')
                nodes_path = os.path.join(self.data_dir, fname)
                if os.path.exists(edges_path):
                    pairs.append((prefix, nodes_path, edges_path))
        print(f"Found {len(pairs)} complete feature file pairs")
        return pairs

    def load_single_molecule(self, nodes_path: str, edges_path: str):
        try:
            nodes_df = pd.read_csv(nodes_path)
            edges_df = pd.read_csv(edges_path)

            coord_cols           = ['x', 'y', 'z']
            available_coord_cols = [c for c in coord_cols if c in nodes_df.columns]

            if config.use_spatial_coords and available_coord_cols:
                coords        = nodes_df[available_coord_cols].values
                feature_cols  = [c for c in nodes_df.columns if c not in coord_cols]
                node_features = (nodes_df[feature_cols].values if feature_cols
                                 else np.array([]).reshape(len(nodes_df), 0))
            else:
                coords        = None
                node_features = nodes_df.drop(coord_cols, axis=1, errors='ignore').values

            node_features = np.nan_to_num(node_features, nan=0.0)
            if coords is not None:
                coords = np.nan_to_num(coords, nan=0.0)

            if len(edges_df) > 0:
                edge_index    = edges_df[['source_atom_idx', 'target_atom_idx']].values.T
                edge_features = edges_df.drop(
                    ['source_atom_idx', 'target_atom_idx'], axis=1
                ).values
                edge_features = np.nan_to_num(edge_features, nan=0.0)
                rev_idx       = edge_index[[1, 0], :]
                edge_index    = np.concatenate([edge_index, rev_idx], axis=1)
                edge_features = np.concatenate([edge_features, edge_features], axis=0)
            else:
                edge_index    = np.array([[], []], dtype=np.int64)
                edge_features = np.array([]).reshape(0, 1)

            return node_features, coords, edge_index, edge_features

        except Exception as e:
            print(f"Failed to load molecule features {nodes_path}: {e}")
            return None, None, None, None

    # ── Outlier Removal ──────────────────────────────────────────────────

    def _remove_outlier_samples(self, data_list: list,
                                 outlier_indices: set) -> list:
        if not outlier_indices:
            return data_list
        print(f"Removing {len(outlier_indices)} outlier samples")
        return [d for i, d in enumerate(data_list) if i not in outlier_indices]

    # ── Dataset Construction ──────────────────────────────────────────────────

    def create_dataset(self, remove_outliers: bool = True) -> list:
        target_dict   = self.load_target_values()
        feature_pairs = self.find_feature_files()

        valid_data        = []
        all_node_features = []
        all_coords        = []
        all_edge_features = []
        targets           = []

        print("Loading molecule data...")
        for prefix, nodes_path, edges_path in tqdm(feature_pairs, desc="Loading data"):
            if prefix not in target_dict:
                continue
            nf, coords, ei, ef = self.load_single_molecule(nodes_path, edges_path)
            if nf is None:
                continue
            valid_data.append({
                'prefix':        prefix,
                'node_features': nf,
                'coords':        coords,
                'edge_index':    ei,
                'edge_features': ef,
                'target':        target_dict[prefix],
            })
            all_node_features.append(nf)
            if coords is not None:
                all_coords.append(coords)
            if len(ef) > 0:
                all_edge_features.append(ef)
            targets.append(target_dict[prefix])

        print(f"Successfully loaded {len(valid_data)} molecules")
        if config.use_spatial_coords:
            print("Spatial coordinates information: Retained and will be used for training")

        # ── Outlier Removal (Controlled centrally by remove_outliers switch) ──
        if remove_outliers:
            if targets:
                outlier_stats     = self.analyze_target_distribution(targets)
                self.target_stats = outlier_stats
            else:
                outlier_stats = self.target_stats

            if len(outlier_stats.get('outliers', [])) > 0:
                outlier_indices   = set(int(i) for i in outlier_stats['outliers'])
                valid_data        = self._remove_outlier_samples(valid_data, outlier_indices)
                all_node_features = [f for i, f in enumerate(all_node_features)
                                     if i not in outlier_indices]
                # all_coords / all_edge_features only contain "non-None / non-empty" subsets,
                # indices do not correspond to global ones → Re-collect from the filtered valid_data
                all_coords        = [d['coords']        for d in valid_data
                                     if d['coords'] is not None]
                all_edge_features = [d['edge_features'] for d in valid_data
                                     if len(d['edge_features']) > 0]
                targets           = [d['target']        for d in valid_data]
        else:
            print("Outlier removal: Disabled (keeping all original data)")

        # ── Preliminary Fit Scaler (Full dataset, only used to infer feature dimensions) ──
        self.scaler_nodes  = self.get_robust_scaler(config.scaler_type)
        self.scaler_edges  = self.get_robust_scaler(config.scaler_type)
        self.scaler_target = self.get_robust_scaler(config.scaler_type)

        if config.use_spatial_coords and config.normalize_coords:
            self.scaler_coords = self.get_robust_scaler(config.scaler_type)

        if all_node_features:
            self.scaler_nodes.fit(np.vstack(all_node_features))

        if all_coords and config.use_spatial_coords and config.normalize_coords:
            combined_coords = np.vstack(all_coords)
            self.scaler_coords.fit(combined_coords)
            print(f"Spatial coordinate scaler fitted: Coordinate dimension={combined_coords.shape[1]}")

        if all_edge_features:
            self.scaler_edges.fit(np.vstack(all_edge_features))

        if targets:
            self.scaler_target.fit(np.array(targets).reshape(-1, 1))

        return valid_data

    # ── Refit Scaler on Training Subset before Each Fold ──────

    def fit_scalers_on_subset(self, molecule_data_list: list):
        train_node_features, train_coords, train_edge_features, train_targets = [], [], [], []

        for mol in molecule_data_list:
            train_node_features.append(mol['node_features'])
            if mol['coords'] is not None:
                train_coords.append(mol['coords'])
            if len(mol['edge_features']) > 0:
                train_edge_features.append(mol['edge_features'])
            train_targets.append(mol['target'])

        self.scaler_nodes  = self.get_robust_scaler(config.scaler_type)
        self.scaler_edges  = self.get_robust_scaler(config.scaler_type)
        self.scaler_target = self.get_robust_scaler(config.scaler_type)

        if config.use_spatial_coords and config.normalize_coords:
            self.scaler_coords = self.get_robust_scaler(config.scaler_type)

        if train_node_features:
            self.scaler_nodes.fit(np.vstack(train_node_features))
        if train_coords and config.use_spatial_coords and config.normalize_coords:
            self.scaler_coords.fit(np.vstack(train_coords))
        if train_edge_features:
            self.scaler_edges.fit(np.vstack(train_edge_features))
        if train_targets:
            self.scaler_target.fit(np.array(train_targets).reshape(-1, 1))

    # ── PyG Data Conversion ───────────────────────────────────────────────

    def create_pyg_data(self, molecule_data: dict) -> Data:
        node_features = self.scaler_nodes.transform(molecule_data['node_features'])

        if config.use_spatial_coords and molecule_data['coords'] is not None:
            coords = molecule_data['coords']
            if config.normalize_coords and self.scaler_coords is not None:
                coords = self.scaler_coords.transform(coords)
            node_features = np.concatenate([node_features, coords], axis=1)

        edge_index = torch.tensor(molecule_data['edge_index'], dtype=torch.long)

        if len(molecule_data['edge_features']) > 0:
            edge_features = self.scaler_edges.transform(molecule_data['edge_features'])
            edge_attr     = torch.tensor(edge_features, dtype=torch.float)
        else:
            edge_attr = torch.empty(0, 1, dtype=torch.float)

        target = self.scaler_target.transform([[molecule_data['target']]])[0, 0]

        return Data(
            x          = torch.tensor(node_features, dtype=torch.float),
            edge_index = edge_index,
            edge_attr  = edge_attr,
            y          = torch.tensor([target], dtype=torch.float),
        )