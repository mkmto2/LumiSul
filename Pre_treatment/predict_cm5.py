"""
Step 3: Predict CM5 charges using trained model
Adds CM5 charge to node features
"""

import os
import numpy as np
import pandas as pd
import shutil
import glob
import torch
import torch.nn as nn
import pickle


from config import Config

class CM5ChargeMLP(nn.Module):
    """MLP model for CM5 charge prediction"""
    
    def __init__(self, input_dim, hidden_dims=[512, 256, 128, 64], dropout_rate=0.3):
        super(CM5ChargeMLP, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.network(x).squeeze()


class CM5Predictor:
    """Predict CM5 charges using trained model"""
    
    def __init__(self, model_path, scaler_path):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.model = None
        self.scaler_X = None
        self.scaler_y = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self._load_model()
    
    def _load_model(self):
        """Load model and scalers"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file does not exist: {self.model_path}")
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"Scaler file does not exist: {self.scaler_path}")
        
        # Load scalers
        with open(self.scaler_path, 'rb') as f:
            scalers = pickle.load(f)
        self.scaler_X = scalers['scaler_X']
        self.scaler_y = scalers['scaler_y']
        
        # Load model
        input_dim = self.scaler_X.n_features_in_
        self.model = CM5ChargeMLP(input_dim=input_dim)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        print(f"鉁?Model loaded (input dimension: {input_dim})")
        print(f"鉁?Using device: {self.device}")
    
    def predict(self, features):
        """Predict CM5 charges for given features"""
        # Standardize features
        X_scaled = self.scaler_X.transform(features)
        
        # Predict
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled).to(self.device)
            predictions_scaled = self.model(X_tensor).cpu().numpy()
            predictions = self.scaler_y.inverse_transform(
                predictions_scaled.reshape(-1, 1)
            ).flatten()
        
        return predictions


def main():
    """Main function for Step 3"""
    print("\n" + "="*80)
    print("Step 3: Predict CM5 charges and enhance features")
    print("="*80)
    
    config = Config()
    
    try:
        predictor = CM5Predictor(config.cm5_model_path, config.scaler_path)
    except Exception as e:
        print(f"Error: Unable to load CM5 model - {e}")
        return
    
    os.makedirs(config.final_output_dir, exist_ok=True)
    
    node_files = glob.glob(os.path.join(config.features_input_dir, '*_nodes.csv'))
    
    if not node_files:
        print(f"Error: No node feature files found in {config.features_input_dir}")
        return
    
    print(f"Found {len(node_files)} molecules to process")
    
    success_count = 0
    
    # Correct column order with CM5 charge inserted
    correct_column_order = [
        'atomic_num', 'degree', 'is_aromatic', 'hybridization', 'cm5_charge',
        'x', 'y', 'z',
        'min_dist', 'max_dist', 'mean_dist', 'std_dist', 'median_dist', 'dist_p25', 'dist_p75',
        'min_neighbor_dist', 'max_neighbor_dist', 'mean_neighbor_dist', 'std_neighbor_dist',
        'min_bond_angle', 'max_bond_angle', 'mean_bond_angle', 'std_bond_angle', 'coordination_num'
    ]
    
    for node_file in node_files:
        mol_id = os.path.basename(node_file).replace('_nodes.csv', '')
        output_file = os.path.join(config.final_output_dir, f'{mol_id}_nodes.csv')
        
        if config.skip_existing and os.path.exists(output_file):
            print(f"Skip {mol_id} (enhanced features already exist)")
            success_count += 1
            continue
        
        try:
            df = pd.read_csv(node_file)
            print(f"  Processing {mol_id}: {len(df)} atoms")
            
            features = df.values
            
            # Predict CM5 charges
            cm5_charges = predictor.predict(features)
            
            # Insert CM5 charge column at position 4 (after hybridization)
            df.insert(4, 'cm5_charge', cm5_charges)
            
            # Reorder columns
            df = df[correct_column_order]
            
            # Save enhanced node features
            df.to_csv(output_file, index=False)
            
            # Copy edge and distance files
            for suffix in ['_edges.csv', '_distances.csv']:
                src = os.path.join(config.features_input_dir, f'{mol_id}{suffix}')
                dst = os.path.join(config.final_output_dir, f'{mol_id}{suffix}')
                if os.path.exists(src):
                    shutil.copy2(src, dst)
            
            print(f"  鉁?CM5 charges: mean={cm5_charges.mean():.4f}, std={cm5_charges.std():.4f}")
            success_count += 1
            
        except Exception as e:
            print(f"  Error: Failed to process {mol_id} - {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n" + "="*80)
    print(f"Step 3 completed: {success_count}/{len(node_files)} molecules")
    print(f"Final features saved at: {config.final_output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()
