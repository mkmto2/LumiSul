import os
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from tqdm import tqdm
from scipy import stats

from config import config


class EnhancedMolecularDataset:
    def __init__(self, data_dir, mapping_csv):
        self.data_dir    = data_dir
        self.mapping_csv = mapping_csv
        self.scaler_nodes  = None
        self.scaler_edges  = None
        self.scaler_coords = None
        self.target_stats  = {}
        self.class_counts  = {}

    # ----------------------------------------------------------
    def analyze_target_distribution(self, targets):
        """Analyze the distribution of raw continuous target values (used for pre-binning statistics and outlier detection)."""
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
            '_raw_targets': targets.tolist()
        }

        if config.outlier_method == 'iqr':
            iqr = stats_dict['q75'] - stats_dict['q25']
            lb  = stats_dict['q25'] - config.outlier_threshold * iqr
            ub  = stats_dict['q75'] + config.outlier_threshold * iqr
            outliers = np.where((targets < lb) | (targets > ub))[0]
        elif config.outlier_method == 'zscore':
            z_scores = np.abs(stats.zscore(targets))
            outliers = np.where(z_scores > config.outlier_threshold)[0]
        else:
            lb = np.percentile(targets, 5)
            ub = np.percentile(targets, 95)
            outliers = np.where((targets < lb) | (targets > ub))[0]

        stats_dict['outliers']      = outliers
        stats_dict['outlier_ratio'] = len(outliers) / len(targets)
        self.target_stats = stats_dict
        return stats_dict

    # ----------------------------------------------------------
    def create_target_bins(self, targets, n_bins=None):
        """Bin continuous values into equal-frequency integer class labels (0 ... n_bins-1)."""
        if n_bins is None:
            n_bins = config.n_classes
        targets   = np.array(targets)
        bins      = np.percentile(targets, np.linspace(0, 100, n_bins + 1))
        bins      = np.unique(bins)
        bin_labels = np.digitize(targets, bins[:-1]) - 1
        bin_labels = np.clip(bin_labels, 0, len(bins) - 2)
        return bin_labels

    # ----------------------------------------------------------
    def get_robust_scaler(self, scaler_type):
        if scaler_type == 'robust':
            return RobustScaler()
        elif scaler_type == 'quantile':
            return QuantileTransformer(output_distribution='normal')
        else:
            return StandardScaler()

    # ----------------------------------------------------------
    def load_target_values(self):
        """Load target values and convert them into integer class labels."""
        try:
            df = pd.read_csv(self.mapping_csv, sep=None, engine='python', encoding='utf-8-sig')

            title_col  = next((c for c in df.columns if 'title' in c.lower()), 'Title')
            target_col = next((c for c in df.columns if c.lower() == 'a'), 'a')

            raw_values = df[target_col].astype(float).values
            raw_keys   = df[title_col].astype(str).str.strip().values

            if config.use_label_bins:
                self.analyze_target_distribution(raw_values)
                bin_labels = self.create_target_bins(raw_values, n_bins=config.n_classes)
                target_dict = {k: int(v) for k, v in zip(raw_keys, bin_labels)}
                print(f"Continuous target values have been binned into {config.n_classes} classes with equal frequencies.")
            else:
                target_dict = {k: int(float(v)) for k, v in zip(raw_keys, raw_values)}
                self.target_stats = {'_raw_targets': raw_values.tolist()}

            class_counts = {}
            for v in target_dict.values():
                class_counts[v] = class_counts.get(v, 0) + 1
            self.class_counts = class_counts
            print(f"Successfully loaded target values: {len(target_dict)} molecules")
            print(f"Class distribution: { {k: class_counts[k] for k in sorted(class_counts)} }")
            return target_dict

        except Exception as e:
            print(f"Failed to load target values: {str(e)}")
            return {}

    # ----------------------------------------------------------
    def find_feature_files(self):
        feature_pairs = []
        for file in os.listdir(self.data_dir):
            if file.endswith('_nodes.csv'):
                prefix     = file.replace('_nodes.csv', '')
                edges_file = f'{prefix}_edges.csv'
                nodes_path = os.path.join(self.data_dir, file)
                edges_path = os.path.join(self.data_dir, edges_file)
                if os.path.exists(edges_path):
                    feature_pairs.append((prefix, nodes_path, edges_path))
        print(f"Found {len(feature_pairs)} complete feature file pairs")
        return feature_pairs

    # ----------------------------------------------------------
    def load_single_molecule(self, nodes_path, edges_path):
        try:
            nodes_df = pd.read_csv(nodes_path)
            edges_df = pd.read_csv(edges_path)

            coord_cols           = ['x', 'y', 'z']
            available_coord_cols = [c for c in coord_cols if c in nodes_df.columns]

            if config.use_spatial_coords and available_coord_cols:
                coords        = nodes_df[available_coord_cols].values
                feature_cols  = [c for c in nodes_df.columns if c not in coord_cols]
                node_features = nodes_df[feature_cols].values if feature_cols \
                                else np.array([]).reshape(len(nodes_df), 0)
            else:
                coords        = None
                node_features = nodes_df.drop(coord_cols, axis=1, errors='ignore').values

            if np.isnan(node_features).any():
                node_features = np.nan_to_num(node_features, nan=0.0)
            if coords is not None and np.isnan(coords).any():
                coords = np.nan_to_num(coords, nan=0.0)

            if len(edges_df) > 0:
                edge_index = edges_df[['source_atom_idx', 'target_atom_idx']].values.T
                edge_features = edges_df.drop(
                    ['source_atom_idx', 'target_atom_idx'], axis=1).values
                if np.isnan(edge_features).any():
                    edge_features = np.nan_to_num(edge_features, nan=0.0)
                edge_index_rev = edge_index[[1, 0], :]
                edge_index     = np.concatenate([edge_index, edge_index_rev], axis=1)
                edge_features  = np.concatenate([edge_features, edge_features], axis=0)
            else:
                edge_index    = np.array([[], []], dtype=np.int64)
                edge_features = np.array([]).reshape(0, 1)

            return node_features, coords, edge_index, edge_features

        except Exception as e:
            print(f"Failed to load molecular features from {nodes_path}: {str(e)}")
            return None, None, None, None

    # ----------------------------------------------------------
    def create_dataset(self, remove_outliers=False):
        target_dict   = self.load_target_values()
        feature_pairs = self.find_feature_files()

        valid_data        = []
        all_node_features = []
        all_coords        = []
        all_edge_features = []

        print("Loading molecular data...")
        for prefix, nodes_path, edges_path in tqdm(feature_pairs):
            if prefix not in target_dict:
                continue
            node_features, coords, edge_index, edge_features = \
                self.load_single_molecule(nodes_path, edges_path)
            if node_features is None:
                continue

            valid_data.append({
                'prefix':        prefix,
                'node_features': node_features,
                'coords':        coords,
                'edge_index':    edge_index,
                'edge_features': edge_features,
                'target':        target_dict[prefix]
            })
            all_node_features.append(node_features)
            if coords is not None:
                all_coords.append(coords)
            if len(edge_features) > 0:
                all_edge_features.append(edge_features)

        print(f"Successfully loaded {len(valid_data)} molecules")

        labels = [d['target'] for d in valid_data]
        cc = {}
        for lb in labels:
            cc[lb] = cc.get(lb, 0) + 1
        self.class_counts = cc
        print(f"Final class distribution: { {k: cc[k] for k in sorted(cc)} }")

        # Fit node/edge feature scalers (Global fit only to infer feature dimensions; re-fitted per fold during formal training)
        self.scaler_nodes = self.get_robust_scaler(config.scaler_type)
        self.scaler_edges = self.get_robust_scaler(config.scaler_type)
        if config.use_spatial_coords and config.normalize_coords:
            self.scaler_coords = self.get_robust_scaler(config.scaler_type)

        if all_node_features:
            self.scaler_nodes.fit(np.vstack(all_node_features))
        if all_coords and config.use_spatial_coords and config.normalize_coords:
            self.scaler_coords.fit(np.vstack(all_coords))
            print(f"Spatial coordinates scaler fitted: dimensions={np.vstack(all_coords).shape[1]}")
        if all_edge_features:
            self.scaler_edges.fit(np.vstack(all_edge_features))

        return valid_data

    # ----------------------------------------------------------
    def fit_scalers_on_subset(self, molecule_data_list):
        """Re-fit all feature scalers on a given subset (training set) to prevent data leakage."""
        train_node_features = []
        train_coords        = []
        train_edge_features = []

        for mol in molecule_data_list:
            train_node_features.append(mol['node_features'])
            if mol['coords'] is not None:
                train_coords.append(mol['coords'])
            if len(mol['edge_features']) > 0:
                train_edge_features.append(mol['edge_features'])

        self.scaler_nodes = self.get_robust_scaler(config.scaler_type)
        self.scaler_edges = self.get_robust_scaler(config.scaler_type)
        if config.use_spatial_coords and config.normalize_coords:
            self.scaler_coords = self.get_robust_scaler(config.scaler_type)

        if train_node_features:
            self.scaler_nodes.fit(np.vstack(train_node_features))
        if train_coords and config.use_spatial_coords and config.normalize_coords:
            self.scaler_coords.fit(np.vstack(train_coords))
        if train_edge_features:
            self.scaler_edges.fit(np.vstack(train_edge_features))

    # ----------------------------------------------------------
    def create_pyg_data(self, molecule_data):
        """Convert molecular data into a PyTorch Geometric Data object (Classification Edition)."""
        node_features = self.scaler_nodes.transform(molecule_data['node_features'])

        if config.use_spatial_coords and molecule_data['coords'] is not None:
            coords = molecule_data['coords']
            if config.normalize_coords and self.scaler_coords is not None:
                coords = self.scaler_coords.transform(coords)
            node_features = np.concatenate([node_features, coords], axis=1)

        edge_index = torch.tensor(molecule_data['edge_index'], dtype=torch.long)

        if len(molecule_data['edge_features']) > 0:
            edge_features = self.scaler_edges.transform(molecule_data['edge_features'])
            edge_attr = torch.tensor(edge_features, dtype=torch.float)
        else:
            edge_attr = torch.empty(0, 1, dtype=torch.float)

        label = int(molecule_data['target'])

        return Data(
            x=torch.tensor(node_features, dtype=torch.float),
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=torch.tensor(label, dtype=torch.long)
        )