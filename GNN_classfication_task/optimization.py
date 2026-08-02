import copy
import numpy as np
import torch
from torch_geometric.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report)
import optuna

from config import config
from models import EnhancedMolecularGNN
from losses import get_loss_function, compute_class_weights
from train_utils import train_epoch, evaluate


# ============================================================
#  Optuna Objective Function
# ============================================================
def cv_objective(trial, mol_data_list, node_feature_dim, edge_feature_dim, dataset):
    """StratifiedKFold Cross-Validation Objective Function (Maximizes macro-F1)."""
    params = {
        'batch_size':         trial.suggest_categorical('batch_size', [16, 32, 64]),
        'learning_rate':      trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True),
        'hidden_dim':         trial.suggest_categorical('hidden_dim', [64, 128, 256, 512]),
        'num_layers':         trial.suggest_int('num_layers', 2, 5),
        'dropout':            trial.suggest_float('dropout', 0.1, 0.5),
        'weight_decay':       trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True),
        'gnn_type':           trial.suggest_categorical('gnn_type', ['GAT', 'GCN', 'MLP']),
        'num_heads':          trial.suggest_categorical('num_heads', [1, 2, 4, 8]),
        'activation':         trial.suggest_categorical('activation', ['relu', 'gelu', 'leaky_relu']),
        'use_batch_norm':     trial.suggest_categorical('use_batch_norm', [True, False]),
        'use_residual':       trial.suggest_categorical('use_residual', [True, False]),
        'use_global_attention':    trial.suggest_categorical('use_global_attention', [True, False]),
        'use_mlp_message_passing': trial.suggest_categorical('use_mlp_message_passing', [True, False]),
        'global_attention_layers': trial.suggest_int('global_attention_layers', 1, 3)
    }

    # Use fewer folds during hyperparameter optimization to accelerate search
    opt_folds = min(5, config.n_folds)
    labels = np.array([m['target'] for m in mol_data_list], dtype=int)
    skf = StratifiedKFold(n_splits=opt_folds, shuffle=True, random_state=config.cv_random_state)

    fold_f1_scores = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        train_mols = [mol_data_list[i] for i in train_idx]
        val_mols   = [mol_data_list[i] for i in val_idx]

        # Prevent data leakage: re-fit scalers on the training split only
        dataset_fold = copy.deepcopy(dataset)
        dataset_fold.fit_scalers_on_subset(train_mols)

        train_pyg = [dataset_fold.create_pyg_data(m) for m in train_mols]
        val_pyg   = [dataset_fold.create_pyg_data(m) for m in val_mols]

        train_loader = DataLoader(train_pyg, batch_size=params['batch_size'], shuffle=True)
        val_loader   = DataLoader(val_pyg, batch_size=params['batch_size'], shuffle=False)

        model = EnhancedMolecularGNN(
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
            hidden_dim=params['hidden_dim'],
            num_layers=params['num_layers'],
            dropout=params['dropout'],
            gnn_type=params['gnn_type'],
            num_heads=params['num_heads'],
            activation=params['activation'],
            use_batch_norm=params['use_batch_norm'],
            use_residual=params['use_residual'],
            use_global_attention=params['use_global_attention'],
            use_mlp_message_passing=params['use_mlp_message_passing'],
            global_attention_layers=params['global_attention_layers'],
            num_classes=config.n_classes
        ).to(config.device)

        class_weights = (compute_class_weights(train_mols, config.n_classes, config.device)
                         if config.use_class_weights else None)
        criterion = get_loss_function(config.loss_type, class_weights, config.label_smoothing)
        optimizer = torch.optim.AdamW(model.parameters(), lr=params['learning_rate'],
                                      weight_decay=params['weight_decay'])

        best_val_f1 = -1.0
        patience_counter = 0

        # Fast training during search stage
        search_max_epochs = min(80, config.max_epochs)
        for epoch in range(1, search_max_epochs + 1):
            train_epoch(model, train_loader, criterion, optimizer, config.device)
            val_metrics = evaluate(model, val_loader, criterion, config.device)
            val_f1 = val_metrics['f1_macro']

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= min(15, config.patience):
                break

        fold_f1_scores.append(best_val_f1)

        # Optuna pruning logic
        trial.report(best_val_f1, fold)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return np.mean(fold_f1_scores)


# ============================================================
#  Formal cross-validation training under the best parameters
# ============================================================
def train_with_cross_validation_only(mol_data_list, best_params, node_feature_dim, edge_feature_dim, dataset):
    """Executes full StratifiedKFold Cross Validation using the optimal parameters found."""
    labels = np.array([m['target'] for m in mol_data_list], dtype=int)
    skf = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=config.cv_random_state)

    fold_results = []
    best_models  = []
    fold_scalers = []

    all_fold_preds   = []
    all_fold_targets = []

    print(f"\n=================== Starting {config.n_folds}-Fold Cross Validation ===================")

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        print(f"\n--- Training Fold {fold + 1}/{config.n_folds} ---")

        train_mols = [mol_data_list[i] for i in train_idx]
        val_mols   = [mol_data_list[i] for i in val_idx]

        # Prevent data leakage: re-fit scalers on the training split only
        dataset_fold = copy.deepcopy(dataset)
        dataset_fold.fit_scalers_on_subset(train_mols)

        fold_scalers.append({
            'scaler_nodes':  dataset_fold.scaler_nodes,
            'scaler_edges':  dataset_fold.scaler_edges,
            'scaler_coords': dataset_fold.scaler_coords
        })

        train_pyg = [dataset_fold.create_pyg_data(m) for m in train_mols]
        val_pyg   = [dataset_fold.create_pyg_data(m) for m in val_mols]

        train_loader = DataLoader(train_pyg, batch_size=best_params['batch_size'], shuffle=True)
        val_loader   = DataLoader(val_pyg, batch_size=best_params['batch_size'], shuffle=False)

        model = EnhancedMolecularGNN(
            node_feature_dim=node_feature_dim,
            edge_feature_dim=edge_feature_dim,
            hidden_dim=best_params['hidden_dim'],
            num_layers=best_params['num_layers'],
            dropout=best_params['dropout'],
            gnn_type=best_params['gnn_type'],
            num_heads=best_params['num_heads'],
            activation=best_params['activation'],
            use_batch_norm=best_params['use_batch_norm'],
            use_residual=best_params['use_residual'],
            use_global_attention=best_params['use_global_attention'],
            use_mlp_message_passing=best_params['use_mlp_message_passing'],
            global_attention_layers=best_params['global_attention_layers'],
            num_classes=config.n_classes
        ).to(config.device)

        class_weights = (compute_class_weights(train_mols, config.n_classes, config.device)
                         if config.use_class_weights else None)
        criterion = get_loss_function(config.loss_type, class_weights, config.label_smoothing)

        optimizer = torch.optim.AdamW(model.parameters(), lr=best_params['learning_rate'],
                                      weight_decay=best_params['weight_decay'])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)

        best_val_f1_macro = -1.0
        best_model_wts    = copy.deepcopy(model.state_dict())
        patience_counter  = 0

        history = {
            'train_losses': [], 'val_losses': [],
            'val_accuracies': [], 'val_f1_macros': [], 'val_f1_weighteds': []
        }

        # Detailed metrics tracking for the current fold
        best_fold_metrics = {'accuracy': 0, 'f1_macro': 0, 'f1_weighted': 0, 'predictions': [], 'targets': []}

        for epoch in range(1, config.max_epochs + 1):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, config.device)
            val_metrics = evaluate(model, val_loader, criterion, config.device)

            history['train_losses'].append(train_loss)
            history['val_losses'].append(val_metrics['loss'])
            history['val_accuracies'].append(val_metrics['accuracy'])
            history['val_f1_macros'].append(val_metrics['f1_macro'])
            history['val_f1_weighteds'].append(val_metrics['f1_weighted'])

            scheduler.step(val_metrics['f1_macro'])

            if val_metrics['f1_macro'] > best_val_f1_macro:
                best_val_f1_macro = val_metrics['f1_macro']
                best_model_wts    = copy.deepcopy(model.state_dict())
                best_fold_metrics = val_metrics
                patience_counter  = 0
            else:
                patience_counter += 1

            if epoch % 10 == 0 or epoch == 1:
                print(f"  Epoch {epoch:03d}/{config.max_epochs} | Train Loss: {train_loss:.4f} | "
                      f"Val Loss: {val_metrics['loss']:.4f} | Val F1-macro: {val_metrics['f1_macro']:.4f}")

            if patience_counter >= config.patience:
                print(f"  Early stopping triggered at epoch {epoch}.")
                break

        print(f"  Fold {fold + 1} Best Val F1-macro: {best_val_f1_macro:.4f} | Accuracy: {best_fold_metrics['accuracy']:.4f}")

        all_fold_preds.extend(best_fold_metrics['predictions'])
        all_fold_targets.extend(best_fold_metrics['targets'])

        model.load_state_dict(best_model_wts)
        best_models.append(model)

        fold_results.append({
            'fold':                 fold + 1,
            'best_val_f1_macro':    best_val_f1_macro,
            'best_val_acc':         best_fold_metrics['accuracy'],
            'best_val_f1_weighted': best_fold_metrics['f1_weighted'],
            'train_losses':        history['train_losses'],
            'val_losses':          history['val_losses'],
            'val_accuracies':      history['val_accuracies'],
            'val_f1_macros':       history['val_f1_macros'],
            'val_f1_weighteds':    history['val_f1_weighteds'],
            'val_indices':         val_idx.tolist()
        })

    # Summary analysis across all folds
    cv_f1_macros    = [r['best_val_f1_macro'] for r in fold_results]
    cv_accuracies   = [r['best_val_acc'] for r in fold_results]
    cv_f1_weighteds = [r['best_val_f1_weighted'] for r in fold_results]

    cv_mean_f1_macro, cv_std_f1_macro = np.mean(cv_f1_macros), np.std(cv_f1_macros)
    cv_mean_acc, cv_std_acc           = np.mean(cv_accuracies), np.std(cv_accuracies)
    cv_mean_f1_wtd, cv_std_f1_wtd     = np.mean(cv_f1_weighteds), np.std(cv_f1_weighteds)

    print(f"\n=================== Cross-Validation Results Summary ===================")
    print(f"CV F1-macro    : {cv_mean_f1_macro:.4f} ± {cv_std_f1_macro:.4f}")
    print(f"CV Accuracy    : {cv_mean_acc:.4f} ± {cv_std_acc:.4f}")
    print(f"CV F1-weighted : {cv_mean_f1_wtd:.4f} ± {cv_std_f1_wtd:.4f}")

    if len(all_fold_targets) > 0:
        try:
            ov_acc    = accuracy_score(all_fold_targets, all_fold_preds)
            ov_f1_mac = f1_score(all_fold_targets, all_fold_preds, average='macro')
            ov_f1_wtd = f1_score(all_fold_targets, all_fold_preds, average='weighted')
            ov_cm     = confusion_matrix(all_fold_targets, all_fold_preds)
            ov_report = classification_report(all_fold_targets, all_fold_preds, digits=4)

            overall_cv_metrics = {
                'accuracy':         ov_acc,
                'f1_macro':         ov_f1_mac,
                'f1_weighted':      ov_f1_wtd,
                'confusion_matrix': ov_cm,
                'report':           ov_report,
                'predictions':     all_fold_preds,
                'targets':         all_fold_targets
            }

            print(f"\n=== Aggregated Overall Cross-Validation Performance ===")
            print(f"Overall Accuracy    : {ov_acc:.4f}")
            print(f"Overall F1-macro    : {ov_f1_mac:.4f}")
            print(f"Overall F1-weighted : {ov_f1_wtd:.4f}")
            print(f"Confusion Matrix:\n{ov_cm}")
            print(f"Classification Report:\n{ov_report}")

        except Exception as e:
            print(f"Error computing aggregated CV metrics: {e}")
            overall_cv_metrics = {
                'accuracy': 0.0, 'f1_macro': 0.0, 'f1_weighted': 0.0,
                'confusion_matrix': np.zeros((config.n_classes, config.n_classes)),
                'report': '', 'predictions': [], 'targets': []
            }
    else:
        overall_cv_metrics = {
            'accuracy': 0.0, 'f1_macro': 0.0, 'f1_weighted': 0.0,
            'confusion_matrix': np.zeros((config.n_classes, config.n_classes)),
            'report': '', 'predictions': [], 'targets': []
        }

    return {
        'fold_results':        fold_results,
        'cv_mean_f1_macro':    cv_mean_f1_macro,
        'cv_std_f1_macro':     cv_std_f1_macro,
        'cv_mean_acc':         cv_mean_acc,
        'cv_std_acc':          cv_std_acc,
        'cv_mean_f1_weighted': cv_mean_f1_wtd,
        'cv_std_f1_weighted':  cv_std_f1_wtd,
        'overall_cv_metrics':  overall_cv_metrics,
        'total_data_size':     len(mol_data_list),
        'models':              best_models,
        'fold_scalers':        fold_scalers
    }