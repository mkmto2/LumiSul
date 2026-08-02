import copy
import numpy as np
import torch
from torch_geometric.data import DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import optuna

from config import config
from model import EnhancedMolecularGNN
from training import get_loss_function, train_epoch, evaluate


# ── Optuna Objective Function ──────────────────────────────────────────────────

def cv_objective(trial, mol_data_list: list,
                 node_feature_dim: int, edge_feature_dim: int,
                 dataset) -> float:

    params = {
        'batch_size':              trial.suggest_categorical('batch_size', [16, 32, 64]),
        'learning_rate':           trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
        'hidden_dim':              trial.suggest_categorical('hidden_dim', [64, 128, 256, 512]),
        'num_layers':              trial.suggest_int('num_layers', 2, 5),
        'dropout':                 trial.suggest_float('dropout', 0.1, 0.5),
        'weight_decay':            trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
        'gnn_type':                trial.suggest_categorical('gnn_type', ['GAT', 'GCN', 'MLP']),
        'activation':              trial.suggest_categorical('activation',
                                       ['relu', 'leaky_relu', 'elu', 'gelu']),
        'scheduler_patience':      trial.suggest_int('scheduler_patience', 10, 25),
        'scheduler_factor':        trial.suggest_float('scheduler_factor', 0.3, 0.8),
        'use_batch_norm':          trial.suggest_categorical('use_batch_norm', [True, False]),
        'use_residual':            trial.suggest_categorical('use_residual', [True, False]),
        'use_global_attention':    trial.suggest_categorical('use_global_attention', [True, False]),
        'use_mlp_message_passing': trial.suggest_categorical('use_mlp_message_passing',
                                       [True, False]),
        'global_attention_layers': trial.suggest_int('global_attention_layers', 1, 3),
    }

    if params['gnn_type'] == 'GAT':
        possible_heads = [h for h in [4, 8, 16] if params['hidden_dim'] % h == 0] or [1]
        params['num_heads'] = trial.suggest_categorical('num_heads', possible_heads)
    else:
        params['num_heads'] = 8

    kfold     = KFold(n_splits=config.n_folds, shuffle=True,
                      random_state=config.cv_random_state)
    cv_scores = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(mol_data_list)):
        try:
            train_mol = [mol_data_list[i] for i in train_idx]
            val_mol   = [mol_data_list[i] for i in val_idx]

            dataset.fit_scalers_on_subset(train_mol)

            train_loader = DataLoader(
                [dataset.create_pyg_data(m) for m in train_mol],
                batch_size=params['batch_size'], shuffle=True)
            val_loader   = DataLoader(
                [dataset.create_pyg_data(m) for m in val_mol],
                batch_size=params['batch_size'], shuffle=False)

            model = EnhancedMolecularGNN(
                node_feature_dim       = node_feature_dim,
                edge_feature_dim       = edge_feature_dim,
                hidden_dim             = params['hidden_dim'],
                num_layers             = params['num_layers'],
                dropout                = params['dropout'],
                gnn_type               = params['gnn_type'],
                num_heads              = params['num_heads'],
                activation             = params['activation'],
                use_batch_norm         = params['use_batch_norm'],
                use_residual           = params['use_residual'],
                use_global_attention   = params['use_global_attention'],
                use_mlp_message_passing = params['use_mlp_message_passing'],
                global_attention_layers = params['global_attention_layers'],
            ).to(config.device)

            optimizer    = torch.optim.Adam(model.parameters(),
                                            lr=params['learning_rate'],
                                            weight_decay=params['weight_decay'])
            scheduler    = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, patience=params['scheduler_patience'],
                factor=params['scheduler_factor'])
            criterion    = get_loss_function(config.loss_type, config.huber_delta)
            best_val_r2  = -float('inf')
            patience_cnt = 0

            for epoch in range(min(config.max_epochs, 50)):
                train_epoch(model, train_loader, optimizer, criterion, config.device)
                _, _, _, val_r2, _, _, _ = evaluate(
                    model, val_loader, criterion, config.device, dataset.scaler_target)
                scheduler.step(val_r2)

                if val_r2 > best_val_r2:
                    best_val_r2  = val_r2
                    patience_cnt = 0
                else:
                    patience_cnt += 1

                if patience_cnt >= min(config.patience, 15):
                    break
                if epoch > 10 and best_val_r2 < -1.0:
                    break

            cv_scores.append(best_val_r2)
            if fold >= 2 and np.mean(cv_scores) < 0.0:
                break

        except Exception as e:
            print(f"Error in fold {fold}: {e}")
            cv_scores.append(-float('inf'))

    valid = [s for s in cv_scores if s != -float('inf')]
    mean_score = np.mean(valid) if valid else -1.0
    if np.isnan(mean_score) or np.isinf(mean_score):
        mean_score = -1.0

    trial.report(mean_score, len(cv_scores))
    if trial.should_prune():
        raise optuna.exceptions.TrialPruned()
    return mean_score


# ── Full Cross-Validation Training ─────────────────────────────────────────────

def train_with_cross_validation_only(mol_data_list: list, best_params: dict,
                                      node_feature_dim: int,
                                      edge_feature_dim: int, dataset) -> dict:
    """
    Returns (Added 'fold_scalers' key):
        fold_results, cv_mean/std_r2/mae/rmse, overall_cv_metrics,
        models, fold_scalers (snapshot of scalers for each fold), total_data_size
    """
    if best_params['gnn_type'] == 'GAT':
        while best_params['hidden_dim'] % best_params.get('num_heads', 8) != 0:
            best_params['num_heads'] = best_params.get('num_heads', 8) - 1
            if best_params['num_heads'] < 1:
                best_params['num_heads'] = 1
                break

    kfold  = KFold(n_splits=config.n_folds, shuffle=True,
                   random_state=config.cv_random_state)

    fold_results         = []
    models               = []
    fold_scalers         = []   
    all_fold_predictions = []
    all_fold_targets     = []

    print(f"\nStarting {config.n_folds}-fold cross-validation training (using full dataset, including spatial coordinates)...")
    print(f"Total dataset size: {len(mol_data_list)} molecules")
    print(f"Node feature dim  : {node_feature_dim} (includes spatial coordinates: x, y, z)")

    for fold, (train_idx, val_idx) in enumerate(kfold.split(mol_data_list)):
        print(f"\n=== Fold {fold + 1} ===")
        print(f"Train size: {len(train_idx)} | Val size: {len(val_idx)}")

        try:
            train_mol = [mol_data_list[i] for i in train_idx]
            val_mol   = [mol_data_list[i] for i in val_idx]

            # [Critical] Refit scaler for each fold on the training subset
            dataset.fit_scalers_on_subset(train_mol)

            train_loader = DataLoader(
                [dataset.create_pyg_data(m) for m in train_mol],
                batch_size=best_params['batch_size'], shuffle=True)
            val_loader   = DataLoader(
                [dataset.create_pyg_data(m) for m in val_mol],
                batch_size=best_params['batch_size'], shuffle=False)

            model = EnhancedMolecularGNN(
                node_feature_dim       = node_feature_dim,
                edge_feature_dim       = edge_feature_dim,
                hidden_dim             = best_params['hidden_dim'],
                num_layers             = best_params['num_layers'],
                dropout                = best_params['dropout'],
                gnn_type               = best_params['gnn_type'],
                num_heads              = best_params.get('num_heads', 8),
                activation             = best_params['activation'],
                use_batch_norm         = best_params.get('use_batch_norm', True),
                use_residual           = best_params.get('use_residual', True),
                use_global_attention   = best_params.get('use_global_attention', True),
                use_mlp_message_passing = best_params.get('use_mlp_message_passing', True),
                global_attention_layers = best_params.get('global_attention_layers', 2),
            ).to(config.device)

            optimizer    = torch.optim.Adam(model.parameters(),
                                            lr=best_params['learning_rate'],
                                            weight_decay=best_params['weight_decay'])
            scheduler    = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, patience=best_params['scheduler_patience'],
                factor=best_params['scheduler_factor'])
            criterion    = get_loss_function(config.loss_type, config.huber_delta)

            train_losses, val_losses          = [], []
            val_r2_scores, val_mae_scores, val_rmse_scores = [], [], []
            best_val_r2   = -float('inf')
            best_val_mae  = float('inf')
            best_val_rmse = float('inf')
            patience_cnt  = 0
            best_model_state    = None
            fold_val_predictions = []
            fold_val_targets     = []

            for epoch in range(config.max_epochs):
                t_loss = train_epoch(model, train_loader, optimizer, criterion,
                                     config.device)
                v_loss, v_mse, v_mae, v_r2, v_rmse, v_preds, v_tgts = evaluate(
                    model, val_loader, criterion, config.device, dataset.scaler_target)

                t_loss = t_loss or 0.0
                v_loss = v_loss or 0.0
                v_r2   = v_r2   if v_r2  is not None else -1.0
                v_mae  = v_mae  or 0.0
                v_rmse = v_rmse or 0.0

                train_losses.append(t_loss)
                val_losses.append(v_loss)
                val_r2_scores.append(v_r2)
                val_mae_scores.append(v_mae)
                val_rmse_scores.append(v_rmse)

                try:
                    scheduler.step(v_loss)
                except Exception as e:
                    print(f"Scheduler update error: {e}")

                if v_r2 > best_val_r2:
                    best_val_r2   = v_r2
                    best_val_mae  = v_mae
                    best_val_rmse = v_rmse
                    patience_cnt  = 0
                    fold_val_predictions = v_preds
                    fold_val_targets     = v_tgts
                    try:
                        best_model_state = {k: v.clone()
                                            for k, v in model.state_dict().items()}
                    except Exception as e:
                        print(f"Error saving model state: {e}")
                else:
                    patience_cnt += 1

                if (epoch + 1) % 20 == 0:
                    print(f"Epoch {epoch+1:3d} | Train: {t_loss:.4f} | "
                          f"Val: {v_loss:.4f} | R²: {v_r2:.4f} | "
                          f"MAE: {v_mae:.4f} | RMSE: {v_rmse:.4f}")

                if patience_cnt >= config.patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

            if best_model_state is not None:
                try:
                    model.load_state_dict(best_model_state)
                except Exception as e:
                    print(f"Error loading best model weights: {e}")

            models.append(model)

            if fold_val_predictions and fold_val_targets:
                all_fold_predictions.extend(fold_val_predictions)
                all_fold_targets.extend(fold_val_targets)

            fold_scalers.append({
                'scaler_nodes':  copy.deepcopy(dataset.scaler_nodes),
                'scaler_edges':  copy.deepcopy(dataset.scaler_edges),
                'scaler_coords': copy.deepcopy(dataset.scaler_coords),
                'scaler_target': copy.deepcopy(dataset.scaler_target),
            })

            fold_results.append({
                'fold':           fold + 1,
                'best_val_r2':    best_val_r2  if best_val_r2  is not None else -1.0,
                'best_val_mae':   best_val_mae  if best_val_mae  is not None else float('inf'),
                'best_val_rmse':  best_val_rmse if best_val_rmse is not None else float('inf'),
                'train_losses':   train_losses,
                'val_losses':     val_losses,
                'val_r2_scores':  val_r2_scores,
                'val_mae_scores': val_mae_scores,
                'val_rmse_scores': val_rmse_scores,
                'val_indices':    val_idx.tolist(),
            })

            print(f"Fold {fold+1} Best | R²: {best_val_r2:.4f} | "
                  f"MAE: {best_val_mae:.4f} | RMSE: {best_val_rmse:.4f}")

        except Exception as e:
            print(f"Error during training fold {fold+1}: {e}")
            import traceback; traceback.print_exc()
            fold_results.append({
                'fold': fold + 1, 'best_val_r2': -1.0,
                'best_val_mae': float('inf'), 'best_val_rmse': float('inf'),
                'train_losses': [], 'val_losses': [],
                'val_r2_scores': [], 'val_mae_scores': [], 'val_rmse_scores': [],
                'val_indices': [],
            })
            fold_scalers.append({'scaler_nodes': None, 'scaler_edges': None,
                                  'scaler_coords': None, 'scaler_target': None})

    # ── Summary Statistics ──
    valid = [r for r in fold_results if r['best_val_r2'] > -1.0]
    if valid:
        r2s   = [r['best_val_r2']   for r in valid]
        maes  = [r['best_val_mae']  for r in valid if r['best_val_mae']  != float('inf')]
        rmses = [r['best_val_rmse'] for r in valid if r['best_val_rmse'] != float('inf')]
        cv_mean_r2   = np.mean(r2s)
        cv_std_r2    = np.std(r2s)
        cv_mean_mae  = np.mean(maes)  if maes  else float('inf')
        cv_std_mae   = np.std(maes)   if maes  else 0.0
        cv_mean_rmse = np.mean(rmses) if rmses else float('inf')
        cv_std_rmse  = np.std(rmses)  if rmses else 0.0
    else:
        cv_mean_r2 = cv_std_r2 = -1.0
        cv_mean_mae = cv_std_mae = float('inf')
        cv_mean_rmse = cv_std_rmse = float('inf')
        r2s = maes = rmses = [-1.0]

    print(f"\n=== Cross-Validation Summary ===")
    print(f"Mean R²  : {cv_mean_r2:.4f} ± {cv_std_r2:.4f}")
    print(f"Mean MAE : {cv_mean_mae:.4f} ± {cv_std_mae:.4f}")
    print(f"Mean RMSE: {cv_mean_rmse:.4f} ± {cv_std_rmse:.4f}")
    print(f"R² Range : [{np.min(r2s):.4f}, {np.max(r2s):.4f}]")

    overall_cv_metrics: dict
    if all_fold_predictions and all_fold_targets:
        try:
            overall_cv_metrics = {
                'r2':   r2_score(all_fold_targets, all_fold_predictions),
                'mae':  mean_absolute_error(all_fold_targets, all_fold_predictions),
                'rmse': np.sqrt(mean_squared_error(all_fold_targets, all_fold_predictions)),
                'mse':  mean_squared_error(all_fold_targets, all_fold_predictions),
                'predictions': all_fold_predictions,
                'targets':     all_fold_targets,
            }
            print(f"\n=== Overall Cross-Validation Performance ===")
            for k in ('r2', 'mae', 'rmse', 'mse'):
                print(f"Overall {k.upper()}: {overall_cv_metrics[k]:.4f}")
        except Exception as e:
            print(f"Error computing overall metrics: {e}")
            overall_cv_metrics = {'r2': -1.0, 'mae': float('inf'),
                                   'rmse': float('inf'), 'mse': float('inf'),
                                   'predictions': [], 'targets': []}
    else:
        overall_cv_metrics = {'r2': -1.0, 'mae': float('inf'),
                               'rmse': float('inf'), 'mse': float('inf'),
                               'predictions': [], 'targets': []}

    return {
        'fold_results':       fold_results,
        'cv_mean_r2':         cv_mean_r2,
        'cv_std_r2':          cv_std_r2,
        'cv_mean_mae':        cv_mean_mae,
        'cv_std_mae':         cv_std_mae,
        'cv_mean_rmse':       cv_mean_rmse,
        'cv_std_rmse':        cv_std_rmse,
        'overall_cv_metrics': overall_cv_metrics,
        'models':             models,
        'fold_scalers':       fold_scalers,   
        'total_data_size':    len(mol_data_list),
    }