"""
predict_classification.py
──────────────────────────────────────────────────────────────────────────
Ensemble inference for the Enhanced GNN Molecular CLASSIFIER trained by
the uploaded training script (spc_fixed__2_.py).

That script saves ALL N-fold models + each fold's OWN independently-fitted
scalers into 'classification_final_model.pth', specifically to support
ensemble inference (see its save-block comment about avoiding pickled
nn.Module objects tied to '__main__'). This predictor:

  1. Loads that checkpoint.
  2. Rebuilds the EnhancedGNNModel architecture from the stored best
     hyperparameters. The class is re-declared here (not imported from
     the training script) so this file works regardless of the training
     script's filename/location -- only the state_dicts are needed.
  3. Parses new molecules from '<prefix>_nodes.csv' / '<prefix>_edges.csv'
     pairs using the identical feature-parsing logic as training.
  4. Runs every fold's model (with that fold's own node/edge/coord
     scalers) on the new data and soft-votes: averages the class
     probabilities across all folds (analogous to averaging the target
     value across folds in the regression version).
  5. Maps predicted classes back to the ORIGINAL labels via the checkpoint's
     saved label_mapping / inverse_label_mapping.

Usage:
    python predict_classification.py \
        --data_dir /path/to/new_molecules \
        --checkpoint classification_final_model.pth \
        --output new_classification_predictions.csv
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, DataLoader
from torch_geometric.nn import (GCNConv, GATConv, GraphNorm,
                                 global_mean_pool, global_max_pool, global_add_pool)
from torch_geometric.utils import softmax

DEFAULT_CHECKPOINT = 'classification_final_model.pth'


# ──────────────────────────────────────────────────────────────────────
# Model architecture -- copied verbatim from the training script so the
# state_dicts stored in the checkpoint load correctly without depending
# on that script's exact module path.
# ──────────────────────────────────────────────────────────────────────
class EnhancedGNNModel(nn.Module):
    def __init__(self, node_feature_dim, edge_feature_dim, num_classes,
                 hidden_dim=128, num_layers=3, dropout=0.3,
                 gnn_type='gat', use_edge_features=True,
                 use_global_attention=True, global_attention_layers=2,
                 use_mlp_message_passing=True, num_heads=4,
                 readout_type='mean',
                 use_residual=True, use_jumping_knowledge=True,
                 use_multi_pooling=True, norm_type='graph'):
        super(EnhancedGNNModel, self).__init__()

        self.node_feature_dim = node_feature_dim
        self.edge_feature_dim = edge_feature_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.gnn_type = gnn_type
        self.use_edge_features = use_edge_features and (edge_feature_dim > 0)
        self.use_mlp_message_passing = use_mlp_message_passing
        self.readout_type = readout_type
        self.use_residual = use_residual
        self.use_jumping_knowledge = use_jumping_knowledge
        self.use_multi_pooling = use_multi_pooling
        self.norm_type = norm_type

        if (self.readout_type == 'attention' or self.use_multi_pooling) and not use_global_attention:
            self.use_global_attention = True
        else:
            self.use_global_attention = use_global_attention

        self.node_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, hidden_dim),
        )
        if self.use_edge_features:
            self.edge_encoder = nn.Sequential(
                nn.Linear(edge_feature_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

        self.gnn_layers = nn.ModuleList()
        for i in range(num_layers):
            if gnn_type == 'gat':
                self.gnn_layers.append(
                    GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                            edge_dim=hidden_dim if self.use_edge_features else None,
                            dropout=dropout)
                )
            elif gnn_type == 'gcn':
                self.gnn_layers.append(GCNConv(hidden_dim, hidden_dim))
            else:
                raise ValueError(f"Unsupported GNN type: {gnn_type}")

        if self.norm_type == 'graph':
            self.norms = nn.ModuleList([GraphNorm(hidden_dim) for _ in range(num_layers)])
        else:
            self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)])

        if self.use_global_attention:
            self.global_attention_layers = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1)
                ) for _ in range(global_attention_layers)
            ])

        if self.use_jumping_knowledge:
            self.jk_proj = nn.Sequential(
                nn.Linear(hidden_dim * num_layers, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
            )

        if self.use_multi_pooling:
            pool_multiplier = 3 if self.readout_type == 'attention' else 2
            readout_dim = hidden_dim * pool_multiplier
        else:
            readout_dim = hidden_dim

        head_hidden = max(hidden_dim, 64)
        self.mlp = nn.Sequential(
            nn.Linear(readout_dim, head_hidden),
            nn.BatchNorm1d(head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, head_hidden // 2),
            nn.BatchNorm1d(head_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden // 2, num_classes)
        )

    def _readout(self, x, batch):
        def attention_pool(x, batch):
            attention_weights = []
            for attn_layer in self.global_attention_layers:
                attn_score = attn_layer(x)
                attn_weights = softmax(attn_score, batch)
                attention_weights.append(attn_weights)
            combined_attn = sum(attention_weights) / len(attention_weights)
            return global_add_pool(x * combined_attn, batch)

        if self.use_multi_pooling:
            pooled = [global_mean_pool(x, batch), global_max_pool(x, batch)]
            if self.readout_type == 'attention' and self.use_global_attention:
                pooled.append(attention_pool(x, batch))
            return torch.cat(pooled, dim=1)

        if self.readout_type == 'mean':
            return global_mean_pool(x, batch)
        elif self.readout_type == 'max':
            return global_max_pool(x, batch)
        elif self.readout_type == 'sum':
            return global_add_pool(x, batch)
        elif self.readout_type == 'attention' and self.use_global_attention:
            return attention_pool(x, batch)
        else:
            return global_mean_pool(x, batch)

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        x = self.node_encoder(x)
        x = F.relu(x)

        if self.use_edge_features and edge_attr is not None and edge_attr.numel() > 0:
            edge_attr = self.edge_encoder(edge_attr)
            edge_attr = F.relu(edge_attr)
        else:
            edge_attr = None

        layer_outputs = []
        for i, gnn_layer in enumerate(self.gnn_layers):
            x_in = x
            if self.gnn_type == 'gat' and edge_attr is not None:
                x = gnn_layer(x, edge_index, edge_attr=edge_attr)
            else:
                x = gnn_layer(x, edge_index)

            if self.norm_type == 'graph':
                x = self.norms[i](x, batch)
            else:
                x = self.norms[i](x)

            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

            if self.use_residual:
                x = x + x_in

            layer_outputs.append(x)

        if self.use_jumping_knowledge:
            x = self.jk_proj(torch.cat(layer_outputs, dim=1))

        graph_emb = self._readout(x, batch)
        logits = self.mlp(graph_emb)
        return logits


# ──────────────────────────────────────────────────────────────────────
# Feature parsing -- identical logic to
# EnhancedMolecularDataset.find_feature_files / load_single_molecule
# ──────────────────────────────────────────────────────────────────────

def find_feature_files(data_dir: str):
    pairs = []
    for fname in os.listdir(data_dir):
        if fname.endswith('_nodes.csv'):
            prefix = fname.replace('_nodes.csv', '')
            edges_path = os.path.join(data_dir, f'{prefix}_edges.csv')
            nodes_path = os.path.join(data_dir, fname)
            if os.path.exists(edges_path):
                pairs.append((prefix, nodes_path, edges_path))
    print(f"Found {len(pairs)} complete feature file pairs")
    return pairs


def load_single_molecule(nodes_path: str, edges_path: str, use_spatial_coords: bool):
    try:
        nodes_df = pd.read_csv(nodes_path)
        edges_df = pd.read_csv(edges_path)

        coord_cols = ['x', 'y', 'z']
        available_coord_cols = [c for c in coord_cols if c in nodes_df.columns]

        if use_spatial_coords and available_coord_cols:
            coords = nodes_df[available_coord_cols].values
            feature_cols = [c for c in nodes_df.columns if c not in coord_cols]
            node_features = (nodes_df[feature_cols].values if feature_cols
                              else np.array([]).reshape(len(nodes_df), 0))
        else:
            coords = None
            node_features = nodes_df.drop(coord_cols, axis=1, errors='ignore').values

        if np.isnan(node_features).any():
            node_features = np.nan_to_num(node_features, nan=0.0)
        if coords is not None and np.isnan(coords).any():
            coords = np.nan_to_num(coords, nan=0.0)

        if len(edges_df) > 0:
            edge_index = edges_df[['source_atom_idx', 'target_atom_idx']].values.T
            edge_features = edges_df.drop(['source_atom_idx', 'target_atom_idx'], axis=1).values
            if np.isnan(edge_features).any():
                edge_features = np.nan_to_num(edge_features, nan=0.0)

            edge_index_reversed = edge_index[[1, 0], :]
            edge_index = np.concatenate([edge_index, edge_index_reversed], axis=1)
            edge_features = np.concatenate([edge_features, edge_features], axis=0)
        else:
            edge_index = np.array([[], []], dtype=np.int64)
            edge_features = np.array([]).reshape(0, 1)

        return node_features, coords, edge_index, edge_features

    except Exception as e:
        print(f"Failed to load molecule features {nodes_path}: {e}")
        return None, None, None, None


def build_pyg_data(node_features, coords, edge_index, edge_features,
                    scaler_nodes, scaler_edges, scaler_coords,
                    use_spatial_coords: bool, normalize_coords: bool) -> Data:
    """Mirrors EnhancedMolecularDataset.molecules_to_pyg (transform-only,
    no target/mol_id needed for new samples)."""
    if node_features.size > 0 and scaler_nodes is not None:
        node_features = scaler_nodes.transform(node_features)

    if coords is not None and use_spatial_coords:
        if normalize_coords and scaler_coords is not None:
            coords = scaler_coords.transform(coords)
        node_features = (np.hstack([node_features, coords])
                         if node_features.size > 0 else coords)

    if edge_features.size > 0 and scaler_edges is not None:
        edge_features = scaler_edges.transform(edge_features)

    return Data(
        x=torch.FloatTensor(node_features),
        edge_index=torch.LongTensor(edge_index),
        edge_attr=(torch.FloatTensor(edge_features) if edge_features.size > 0
                   else torch.zeros(edge_index.shape[1], 0)),
    )


def build_model_from_checkpoint(ckpt: dict) -> EnhancedGNNModel:
    p = ckpt['model_config']  # == study.best_params
    return EnhancedGNNModel(
        node_feature_dim         = ckpt['node_feature_dim'],
        edge_feature_dim         = ckpt['edge_feature_dim'],
        num_classes              = ckpt['num_classes'],
        hidden_dim               = p['hidden_dim'],
        num_layers               = p['num_layers'],
        dropout                  = p['dropout'],
        gnn_type                 = p['gnn_type'],
        use_edge_features        = p.get('use_edge_features', True),
        use_global_attention     = p.get('use_global_attention', True),
        global_attention_layers  = p.get('global_attention_layers', 2),
        use_mlp_message_passing  = p.get('use_mlp_message_passing', True),
        num_heads                = p.get('num_heads', 4),
        readout_type             = p.get('readout_type', 'mean'),
        use_residual             = p.get('use_residual', True),
        use_jumping_knowledge    = p.get('use_jumping_knowledge', True),
        use_multi_pooling        = p.get('use_multi_pooling', True),
        norm_type                = p.get('norm_type', 'graph'),
    )


def predict_new_molecules(data_dir: str,
                           checkpoint_path: str = DEFAULT_CHECKPOINT,
                           output_csv: str = 'new_classification_predictions.csv',
                           batch_size: int = 32) -> pd.DataFrame:

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    fold_models = ckpt['fold_models']
    inverse_label_mapping = ckpt['inverse_label_mapping']
    use_spatial_coords = ckpt.get('uses_spatial_coords', True)
    normalize_coords = ckpt.get('coords_normalized', True)
    num_classes = ckpt['num_classes']

    print(f"Checkpoint contains {len(fold_models)} fold models "
          f"(CV mean acc = {ckpt['cv_mean_acc']:.4f} \u00b1 {ckpt['cv_std_acc']:.4f}, "
          f"num_classes = {num_classes})")

    pairs = find_feature_files(data_dir)
    if not pairs:
        print(f"No '<prefix>_nodes.csv' / '<prefix>_edges.csv' pairs found in {data_dir}")
        return None

    prefixes, molecule_features = [], []
    for prefix, nodes_path, edges_path in pairs:
        nf, coords, ei, ef = load_single_molecule(nodes_path, edges_path, use_spatial_coords)
        if nf is None:
            print(f"Skipping {prefix}: failed to parse features")
            continue
        prefixes.append(prefix)
        molecule_features.append((nf, coords, ei, ef))

    if not molecule_features:
        print("No molecule could be parsed successfully.")
        return None
    print(f"Parsed {len(molecule_features)} molecule(s) for prediction")

    model = build_model_from_checkpoint(ckpt).to(device)

    # Per-fold class probabilities, for a soft-voting ensemble
    all_fold_probs = np.zeros((len(fold_models), len(molecule_features), num_classes))

    for f_idx, fm in enumerate(fold_models):
        model.load_state_dict(fm['model_state_dict'])
        model.eval()

        scaler_nodes  = fm['scaler_nodes']
        scaler_edges  = fm['scaler_edges']
        scaler_coords = fm['scaler_coords']

        data_list = [
            build_pyg_data(nf, coords, ei, ef, scaler_nodes, scaler_edges, scaler_coords,
                           use_spatial_coords, normalize_coords)
            for (nf, coords, ei, ef) in molecule_features
        ]
        loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)

        fold_probs = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                logits = model(batch)
                probs = F.softmax(logits, dim=1)
                fold_probs.append(probs.cpu().numpy())
        all_fold_probs[f_idx, :, :] = np.concatenate(fold_probs, axis=0)

        print(f"Fold {fm.get('fold', f_idx + 1)} done "
              f"(this fold's held-out val acc={fm.get('val_acc', float('nan')):.4f})")

    # Soft-voting ensemble: average class probabilities across folds
    ensemble_probs = all_fold_probs.mean(axis=0)
    ensemble_pred_mapped = ensemble_probs.argmax(axis=1)
    ensemble_confidence = ensemble_probs.max(axis=1)
    ensemble_pred_original = [inverse_label_mapping[int(c)] for c in ensemble_pred_mapped]

    # Fraction of folds whose own top prediction agrees with the ensemble
    # choice -- a free, simple stability/uncertainty signal per molecule.
    per_fold_pred = all_fold_probs.argmax(axis=2)  # (n_folds, n_samples)
    fold_agreement = (per_fold_pred == ensemble_pred_mapped[None, :]).mean(axis=0)

    result_df = pd.DataFrame({
        'Title':                  prefixes,
        'Predicted_Label':        ensemble_pred_original,
        'Predicted_Label_Mapped': ensemble_pred_mapped,
        'Confidence':             ensemble_confidence,
        'Fold_Agreement':         fold_agreement,
    })
    for c in range(num_classes):
        original_c = inverse_label_mapping[c]
        result_df[f'Prob_Class_{original_c}'] = ensemble_probs[:, c]

    result_df.to_csv(output_csv, index=False)
    print(f"\nPredictions saved to: {output_csv}")
    print(result_df[['Title', 'Predicted_Label', 'Confidence', 'Fold_Agreement']]
          .to_string(index=False))

    return result_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict class labels for new molecules using the "
                     "trained N-fold ensemble GNN classifier."
    )
    parser.add_argument('--data_dir', type=str, required=True,
                        help="Directory containing the new molecules' "
                             "'<prefix>_nodes.csv' / '<prefix>_edges.csv' files")
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_CHECKPOINT,
                        help="Path to the saved final model checkpoint (.pth)")
    parser.add_argument('--output', type=str, default='new_classification_predictions.csv',
                        help="Where to write the prediction CSV")
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    predict_new_molecules(args.data_dir, args.checkpoint, args.output, args.batch_size)
