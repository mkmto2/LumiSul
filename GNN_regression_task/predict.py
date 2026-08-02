"""
predict.py
──────────────────────────────────────────────────────────────────────────
Ensemble inference script for the Enhanced Molecular GNN.

The training pipeline (main.py -> cross_validation.py -> saving.py) saves
ALL N-fold models together with each fold's INDEPENDENTLY fitted scalers
into 'enhanced_gnn_cv_only_with_coords_final_model.pth', specifically to
support ensemble inference. This script:

  1. Loads that checkpoint.
  2. Rebuilds the model architecture from the stored best hyperparameters.
  3. Parses new molecules from '<prefix>_nodes.csv' / '<prefix>_edges.csv'
     pairs (identical format/logic to EnhancedMolecularDataset.load_single_molecule).
  4. Runs every fold's model (with that fold's own scalers) on the new data.
  5. Averages the N fold predictions (ensemble mean) and reports the
     spread across folds as a simple uncertainty estimate.

Usage:
    python predict.py --data_dir /path/to/new_molecules \
                       --checkpoint enhanced_gnn_cv_only_with_coords_final_model.pth \
                       --output new_predictions.csv
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, DataLoader

from config import config
from model import EnhancedMolecularGNN
from dataset import EnhancedMolecularDataset

DEFAULT_CHECKPOINT = 'enhanced_gnn_cv_only_with_coords_final_model.pth'


def build_pyg_data(node_features, coords, edge_index, edge_features,
                    scaler_nodes, scaler_edges, scaler_coords) -> Data:
    """Mirrors EnhancedMolecularDataset.create_pyg_data, minus the target
    (unknown for new samples) and using a specific fold's fitted scalers."""
    node_features = scaler_nodes.transform(node_features)

    if config.use_spatial_coords and coords is not None:
        c = coords
        if config.normalize_coords and scaler_coords is not None:
            c = scaler_coords.transform(c)
        node_features = np.concatenate([node_features, c], axis=1)

    edge_index_t = torch.tensor(edge_index, dtype=torch.long)

    if len(edge_features) > 0:
        edge_features = scaler_edges.transform(edge_features)
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
    else:
        edge_attr = torch.empty(0, 1, dtype=torch.float)

    return Data(
        x=torch.tensor(node_features, dtype=torch.float),
        edge_index=edge_index_t,
        edge_attr=edge_attr,
    )


def build_model_from_checkpoint(ckpt: dict) -> EnhancedMolecularGNN:
    p = ckpt['model_config']  # == study.best_params
    return EnhancedMolecularGNN(
        node_feature_dim         = ckpt['node_feature_dim'],
        edge_feature_dim         = ckpt['edge_feature_dim'],
        hidden_dim               = p['hidden_dim'],
        num_layers               = p['num_layers'],
        dropout                  = p['dropout'],
        gnn_type                 = p['gnn_type'],
        num_heads                = p.get('num_heads', 8),
        activation               = p['activation'],
        use_batch_norm           = p.get('use_batch_norm', True),
        use_residual             = p.get('use_residual', True),
        use_global_attention     = p.get('use_global_attention', True),
        use_mlp_message_passing  = p.get('use_mlp_message_passing', True),
        global_attention_layers  = p.get('global_attention_layers', 2),
    )


def predict_new_molecules(data_dir: str,
                           checkpoint_path: str = 'D:/data/test/134w',
                           output_csv: str = 'D:/data/test/n.csv',
                           batch_size: int = 32) -> pd.DataFrame:

    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=config.device, weights_only=False)
    fold_models = ckpt['fold_models']
    print(f"Checkpoint contains {len(fold_models)} fold models "
          f"(CV mean R\u00b2 = {ckpt['cv_mean_r2']:.4f} \u00b1 {ckpt['cv_std_r2']:.4f})")

    # Reuse the exact feature-parsing logic used during training.
    loader_helper = EnhancedMolecularDataset(data_dir=data_dir, mapping_csv='')
    pairs = loader_helper.find_feature_files()
    if not pairs:
        print(f"No '<prefix>_nodes.csv' / '<prefix>_edges.csv' pairs found in {data_dir}")
        return None

    prefixes, molecule_features = [], []
    for prefix, nodes_path, edges_path in pairs:
        nf, coords, ei, ef = loader_helper.load_single_molecule(nodes_path, edges_path)
        if nf is None:
            print(f"Skipping {prefix}: failed to parse features")
            continue
        prefixes.append(prefix)
        molecule_features.append((nf, coords, ei, ef))

    if not molecule_features:
        print("No molecule could be parsed successfully.")
        return None
    print(f"Parsed {len(molecule_features)} molecule(s) for prediction")

    model = build_model_from_checkpoint(ckpt).to(config.device)

    all_fold_preds = np.zeros((len(fold_models), len(molecule_features)))

    for f_idx, fm in enumerate(fold_models):
        model.load_state_dict(fm['model_state_dict'])
        model.eval()

        scaler_nodes  = fm['scaler_nodes']
        scaler_edges  = fm['scaler_edges']
        scaler_coords = fm['scaler_coords']
        scaler_target = fm['scaler_target']

        data_list = [
            build_pyg_data(nf, coords, ei, ef, scaler_nodes, scaler_edges, scaler_coords)
            for (nf, coords, ei, ef) in molecule_features
        ]
        loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)

        preds_scaled = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(config.device)
                out = model(batch)
                preds_scaled.append(out.cpu().numpy())
        preds_scaled = np.concatenate(preds_scaled)

        fold_preds = scaler_target.inverse_transform(
            preds_scaled.reshape(-1, 1)).flatten()
        all_fold_preds[f_idx, :] = fold_preds

        print(f"Fold {fm.get('fold', f_idx + 1)} done "
              f"(this fold's held-out val R\u00b2={fm.get('val_r2', float('nan')):.4f})")

    ensemble_mean = all_fold_preds.mean(axis=0)
    ensemble_std  = all_fold_preds.std(axis=0)

    result_df = pd.DataFrame({
        'Title':                       prefixes,
        'Predicted_Value':             ensemble_mean,
        'Prediction_Std_Across_Folds': ensemble_std,
    })
    for f_idx, fm in enumerate(fold_models):
        result_df[f'Fold_{fm.get("fold", f_idx + 1)}_Prediction'] = all_fold_preds[f_idx, :]

    result_df.to_csv(output_csv, index=False)
    print(f"\nPredictions saved to: {output_csv}")
    print(result_df[['Title', 'Predicted_Value', 'Prediction_Std_Across_Folds']]
          .to_string(index=False))

    return result_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict target values for new molecules using the "
                     "trained N-fold ensemble GNN model."
    )
    parser.add_argument('--data_dir', type=str, required=True,
                        help="Directory containing the new molecules' "
                             "'<prefix>_nodes.csv' / '<prefix>_edges.csv' files")
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_CHECKPOINT,
                        help="Path to the saved final model checkpoint (.pth)")
    parser.add_argument('--output', type=str, default='new_predictions.csv',
                        help="Where to write the prediction CSV")
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    predict_new_molecules(args.data_dir, args.checkpoint, args.output, args.batch_size)
