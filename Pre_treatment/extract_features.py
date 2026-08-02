"""
Step 2: Extract molecular features from XYZ files
Generates node features, edge features, and distance matrices
"""

import os
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.distance import pdist, squareform
import glob


from config import Config

class FeatureExtractor:
    """Extract molecular features from XYZ files"""
    
    @staticmethod
    def extract_from_xyz(xyz_file):
        """Parse XYZ file and extract coordinates"""
        try:
            with open(xyz_file, 'r') as f:
                lines = f.readlines()
            
            num_atoms = int(lines[0].strip())
            atom_coords = []
            atomic_symbols = []
            
            for i in range(2, num_atoms + 2):
                parts = lines[i].split()
                symbol = parts[0]
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                atomic_symbols.append(symbol)
                atom_coords.append([x, y, z])
            
            return atom_coords, atomic_symbols
        except Exception as e:
            print(f"  Error: Failed to parse XYZ file - {e}")
            return None, None
    
    @staticmethod
    def calculate_bond_angle(coord1, coord2, coord3):
        """Calculate bond angle between three atoms"""
        vec1 = np.array(coord1) - np.array(coord2)
        vec2 = np.array(coord3) - np.array(coord2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        cos_angle = np.dot(vec1, vec2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return np.arccos(cos_angle)
    
    @staticmethod
    def extract_atom_environment_features(mol, atom_coords):
        """Extract local environment features for each atom"""
        atom_env_features = []
        
        for atom_idx in range(mol.GetNumAtoms()):
            atom = mol.GetAtomWithIdx(atom_idx)
            neighbors = [n.GetIdx() for n in atom.GetNeighbors()]
            
            if neighbors:
                neighbor_distances = [
                    np.linalg.norm(np.array(atom_coords[atom_idx]) - np.array(atom_coords[n_idx]))
                    for n_idx in neighbors
                ]
                min_neighbor_dist = min(neighbor_distances)
                max_neighbor_dist = max(neighbor_distances)
                mean_neighbor_dist = np.mean(neighbor_distances)
                std_neighbor_dist = np.std(neighbor_distances) if len(neighbor_distances) > 1 else 0.0
            else:
                min_neighbor_dist = max_neighbor_dist = mean_neighbor_dist = std_neighbor_dist = 0.0
            
            bond_angles = []
            if len(neighbors) >= 2:
                for i in range(len(neighbors)):
                    for j in range(i + 1, len(neighbors)):
                        angle = FeatureExtractor.calculate_bond_angle(
                            atom_coords[neighbors[i]],
                            atom_coords[atom_idx],
                            atom_coords[neighbors[j]]
                        )
                        bond_angles.append(angle)
            
            if bond_angles:
                min_bond_angle = min(bond_angles)
                max_bond_angle = max(bond_angles)
                mean_bond_angle = np.mean(bond_angles)
                std_bond_angle = np.std(bond_angles)
            else:
                min_bond_angle = max_bond_angle = mean_bond_angle = std_bond_angle = 0.0
            
            atom_env_features.append([
                min_neighbor_dist, max_neighbor_dist, mean_neighbor_dist, std_neighbor_dist,
                min_bond_angle, max_bond_angle, mean_bond_angle, std_bond_angle,
                len(neighbors)
            ])
        
        return np.array(atom_env_features)
    
    @staticmethod
    def extract_distance_features(atom_coords):
        """Extract distance-based features"""
        coords_array = np.array(atom_coords)
        dist_matrix = squareform(pdist(coords_array))
        distance_features = []
        
        for i in range(len(atom_coords)):
            other_distances = np.delete(dist_matrix[i], i)
            
            if len(other_distances) > 0:
                min_dist = np.min(other_distances)
                max_dist = np.max(other_distances)
                mean_dist = np.mean(other_distances)
                std_dist = np.std(other_distances)
                median_dist = np.median(other_distances)
                percentile_25 = np.percentile(other_distances, 25)
                percentile_75 = np.percentile(other_distances, 75)
            else:
                min_dist = max_dist = mean_dist = std_dist = median_dist = percentile_25 = percentile_75 = 0.0
            
            distance_features.append([
                min_dist, max_dist, mean_dist, std_dist, median_dist, percentile_25, percentile_75
            ])
        
        return dist_matrix, np.array(distance_features)
    
    @staticmethod
    def extract_features(xyz_file, smiles, molecule_id, output_dir):
        """Extract all features from XYZ file"""
        print(f"  Extracting features: {molecule_id}")
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"  Error: Invalid SMILES")
            return False
        
        mol = Chem.AddHs(mol)
        
        atom_coords, atomic_symbols = FeatureExtractor.extract_from_xyz(xyz_file)
        if atom_coords is None or len(atom_coords) != mol.GetNumAtoms():
            print(f"  Error: Atom count mismatch (SMILES: {mol.GetNumAtoms()}, XYZ: {len(atom_coords) if atom_coords else 0})")
            return False
        
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, atom_coords[i])
        mol.AddConformer(conf)
        
        # Extract basic atom features
        atomic_nums = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        atom_features = [
            [
                atomic_nums[i],
                atom.GetDegree(),
                float(atom.GetIsAromatic()),
                float(atom.GetHybridization())
            ]
            for i, atom in enumerate(mol.GetAtoms())
        ]
        
        # Extract distance and environment features
        dist_matrix, distance_features = FeatureExtractor.extract_distance_features(atom_coords)
        env_features = FeatureExtractor.extract_atom_environment_features(mol, atom_coords)
        
        # Combine all node features (without CM5 charge yet)
        feature_matrix = np.column_stack([
            np.array(atom_features),
            np.array(atom_coords),
            distance_features,
            env_features
        ])
        
        # Extract bond/edge features
        bond_type_mapping = {
            Chem.BondType.SINGLE: 1.0,
            Chem.BondType.DOUBLE: 2.0,
            Chem.BondType.TRIPLE: 3.0,
            Chem.BondType.AROMATIC: 1.5
        }
        
        edge_features = []
        for bond in mol.GetBonds():
            start_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()
            coord1 = atom_coords[start_idx]
            coord2 = atom_coords[end_idx]
            bond_vector = np.array(coord2) - np.array(coord1)
            bond_vector_norm = np.linalg.norm(bond_vector)
            
            if bond_vector_norm > 0:
                normalized_vector = bond_vector / bond_vector_norm
                angle_x, angle_y, angle_z = [
                    np.arccos(np.clip(abs(nv), -1.0, 1.0)) for nv in normalized_vector
                ]
            else:
                angle_x = angle_y = angle_z = 0.0
            
            edge_features.append([
                start_idx, end_idx,
                bond_type_mapping.get(bond.GetBondType(), 0.0),
                np.linalg.norm(np.array(coord1) - np.array(coord2)),
                float(bond.GetIsConjugated()),
                float(bond.IsInRing()),
                angle_x, angle_y, angle_z
            ])
        
        # Save features to CSV files
        os.makedirs(output_dir, exist_ok=True)
        
        # Node features (without CM5 charge)
        node_cols = [
            'atomic_num', 'degree', 'is_aromatic', 'hybridization',
            'x', 'y', 'z',
            'min_dist', 'max_dist', 'mean_dist', 'std_dist', 'median_dist', 'dist_p25', 'dist_p75',
            'min_neighbor_dist', 'max_neighbor_dist', 'mean_neighbor_dist', 'std_neighbor_dist',
            'min_bond_angle', 'max_bond_angle', 'mean_bond_angle', 'std_bond_angle', 'coordination_num'
        ]
        
        atom_df = pd.DataFrame(feature_matrix, columns=node_cols)
        atom_df.to_csv(os.path.join(output_dir, f'{molecule_id}_nodes.csv'), index=False)
        
        # Edge features
        edge_cols = [
            'source_atom_idx', 'target_atom_idx', 'bond_type', 'bond_length',
            'is_conjugated', 'is_in_ring', 'angle_x', 'angle_y', 'angle_z'
        ]
        
        edge_df = pd.DataFrame(edge_features, columns=edge_cols)
        edge_df.to_csv(os.path.join(output_dir, f'{molecule_id}_edges.csv'), index=False)
        
        # Distance matrix
        dist_df = pd.DataFrame(dist_matrix)
        dist_df.to_csv(os.path.join(output_dir, f'{molecule_id}_distances.csv'), index=False)
        
        print(f"  鉁?Features saved: {len(atom_df)} atoms, {len(edge_df)} bonds")
        return True


def load_mapping(csv_file):
    """Load SMILES mapping from CSV file"""
    try:
        df = pd.read_csv(csv_file, sep=None, engine='python', encoding='utf-8-sig')
        
        title_col = next((col for col in df.columns if 'title' in col.lower()), df.columns[0])
        smiles_col = next((col for col in df.columns if 'smiles' in col.lower()), df.columns[1])
        
        mapping = {}
        for _, row in df.iterrows():
            title = str(row[title_col]).strip()
            smiles = str(row[smiles_col]).strip()
            mapping[title] = smiles
        
        print(f"鉁?Successfully loaded mapping file: {len(mapping)} records")
        return mapping
    
    except Exception as e:
        print(f"Error: Unable to load mapping file - {e}")
        return {}


def main():
    """Main function for Step 2"""
    print("\n" + "="*80)
    print("Step 2: Extract molecular features from XYZ files")
    print("="*80)
    
    config = Config()
    
    mapping = load_mapping(config.mapping_csv)
    if not mapping:
        print("Error: Unable to load molecular mapping")
        return
    
    xyz_files = glob.glob(os.path.join(config.xyz_input_dir, '*.xyz'))
    if not xyz_files:
        print(f"Error: No XYZ files found in {config.xyz_input_dir}")
        return
    
    print(f"Found {len(xyz_files)} XYZ files")
    
    os.makedirs(config.features_output_dir, exist_ok=True)
    
    success_count = 0
    
    for xyz_file in xyz_files:
        mol_id = os.path.basename(xyz_file).replace('.xyz', '')
        node_file = os.path.join(config.features_output_dir, f'{mol_id}_nodes.csv')
        
        if config.skip_existing and os.path.exists(node_file):
            print(f"Skip {mol_id} (features already exist)")
            success_count += 1
            continue
        
        smiles = mapping.get(mol_id)
        if not smiles:
            print(f"Warning: SMILES not found for {mol_id}")
            continue
        
        if FeatureExtractor.extract_features(
            xyz_file, smiles, mol_id, config.features_output_dir
        ):
            success_count += 1
    
    print(f"\n" + "="*80)
    print(f"鉁?Step 2 completed: {success_count}/{len(xyz_files)} molecules")
    print(f"鉁?Features saved at: {config.features_output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()
