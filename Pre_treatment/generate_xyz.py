"""
Step 1: Generate optimized XYZ files from SMILES
Uses MMFF94 force field and optional xTB optimization
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

try:
    from xtb.interface import Calculator
    from xtb.utils import get_method
    XTB_AVAILABLE = True
except ImportError:
    XTB_AVAILABLE = False
    print("Warning: xtb-python is not installed, will use force field optimization only")


from config import Config

class MoleculeOptimizer:
    """Optimize molecular geometry from SMILES"""
    
    def __init__(self, smiles, molecule_id):
        self.smiles = smiles
        self.molecule_id = molecule_id
        self.mol = None
        
    def smiles_to_3d(self):
        """Convert SMILES to 3D structure"""
        self.mol = Chem.MolFromSmiles(self.smiles)
        if self.mol is None:
            raise ValueError(f"Invalid SMILES string: {self.smiles}")
        
        self.mol = Chem.AddHs(self.mol)
        
        result = AllChem.EmbedMolecule(self.mol, randomSeed=42)
        if result != 0:
            result = AllChem.EmbedMolecule(self.mol, useRandomCoords=True, randomSeed=42)
            if result != 0:
                raise RuntimeError("Unable to generate 3D coordinates")
        
        return self.mol
    
    def mmff_optimization(self, max_iters=1000):
        """Optimize using MMFF94 force field"""
        if self.mol is None:
            self.smiles_to_3d()
        
        print(f"  Performing MMFF94 force field optimization...")
        
        try:
            props = AllChem.MMFFGetMoleculeProperties(self.mol)
            ff = AllChem.MMFFGetMoleculeForceField(self.mol, props)
            ff.Initialize()
            result = ff.Minimize(maxIts=max_iters)
            print(f"  MMFF94 optimization completed, convergence status: {result}")
        except:
            print(f"  MMFF94 failed, using UFF force field...")
            result = AllChem.UFFOptimizeMolecule(self.mol, maxIters=max_iters)
            print(f"  UFF optimization completed, status: {result}")
        
        return self.mol
    
    def save_xyz(self, filename):
        """Save molecule as XYZ file"""
        conf = self.mol.GetConformer()
        atoms = self.mol.GetAtoms()
        
        with open(filename, 'w', newline='\n') as f:
            f.write(f"{self.mol.GetNumAtoms()}\n")
            f.write(f"Generated from SMILES: {self.smiles}\n")
            
            for i, atom in enumerate(atoms):
                pos = conf.GetAtomPosition(i)
                symbol = atom.GetSymbol()
                f.write(f"{symbol:<2s}  {pos.x:15.8f}  {pos.y:15.8f}  {pos.z:15.8f}\n")
    
    def get_coords_and_numbers(self):
        """Get coordinates and atomic numbers"""
        conf = self.mol.GetConformer()
        coords = []
        numbers = []
        
        for i, atom in enumerate(self.mol.GetAtoms()):
            pos = conf.GetAtomPosition(i)
            coords.append([pos.x, pos.y, pos.z])
            numbers.append(atom.GetAtomicNum())
        
        return np.array(coords), np.array(numbers)
    
    def update_coords(self, new_coords):
        """Update molecular coordinates"""
        conf = self.mol.GetConformer()
        for i in range(len(new_coords)):
            conf.SetAtomPosition(i, new_coords[i].tolist())
    
    def xtb_optimization_python(self, charge=0, multiplicity=1, solvent=None, 
                                xtb_method='GFN2-xTB', max_iterations=200, 
                                opt_level='tight'):
        """Optimize using xTB method"""
        if not XTB_AVAILABLE:
            print(f"  Warning: xtb-python is not installed, skipping xtb optimization")
            return False
        
        print(f"  Performing calculation using xtb-python (method: {xtb_method})...")
        
        try:
            coords, numbers = self.get_coords_and_numbers()
            coords_bohr = coords * 1.8897259886
            uhf = multiplicity - 1
            
            method_map = {
                'GFN0-xTB': 'GFN0-xTB',
                'GFN1-xTB': 'GFN1-xTB', 
                'GFN2-xTB': 'GFN2-xTB',
                'GFN-FF': 'GFN-FF'
            }
            
            method_str = method_map.get(xtb_method, 'GFN2-xTB')
            
            try:
                calc = Calculator(
                    get_method(method_str),
                    numbers,
                    coords_bohr,
                    charge=charge,
                    uhf=uhf
                )
            except (TypeError, AttributeError):
                try:
                    calc = Calculator()
                    calc.options.charge = charge
                    calc.options.uhf = uhf
                    calc.setup(numbers, coords_bohr)
                except (TypeError, AttributeError):
                    try:
                        calc = Calculator(numbers, coords_bohr)
                        if hasattr(calc, 'options'):
                            calc.options.charge = charge
                            calc.options.uhf = uhf
                    except Exception as e:
                        print(f"  Error: Unable to initialize Calculator - {e}")
                        return False
            
            if solvent:
                try:
                    if hasattr(calc, 'set_solvent'):
                        calc.set_solvent(solvent)
                        print(f"  Implicit solvent set: {solvent}")
                    elif hasattr(calc, 'options') and hasattr(calc.options, 'solvent'):
                        calc.options.solvent = solvent
                        print(f"  Implicit solvent set: {solvent}")
                except Exception as e:
                    print(f"  Warning: Failed to set solvent ({e}), continuing with gas phase calculation")
            
            success = False
            optimized_coords = coords
            
            if hasattr(calc, 'optimize'):
                try:
                    accuracy_map = {
                        'crude': 1.0,
                        'sloppy': 0.3,
                        'loose': 0.1,
                        'normal': 0.03,
                        'tight': 0.01,
                        'vtight': 0.003,
                        'extreme': 0.001
                    }
                    accuracy = accuracy_map.get(opt_level.lower(), 0.01)
                    
                    print(f"  Performing geometry optimization (accuracy: {opt_level})...")
                    res = calc.optimize(accuracy=accuracy, max_iter=max_iterations)
                    
                    if res:
                        optimized_coords = calc.get_coordinates() / 1.8897259886
                        success = True
                        print(f"  鉁?Geometry optimization converged")
                except Exception as e:
                    print(f"  Warning: Geometry optimization failed ({e})")
            
            if not success:
                try:
                    print(f"  Performing single point energy calculation...")
                    if hasattr(calc, 'singlepoint'):
                        calc.singlepoint()
                    elif hasattr(calc, 'calculate'):
                        calc.calculate()
                    success = True
                    print(f"  鉁?Single point calculation completed")
                except Exception as e:
                    print(f"  Warning: Single point calculation failed ({e})")
                    return False
            
            if success:
                self.update_coords(optimized_coords)
                
                try:
                    if hasattr(calc, 'get_energy'):
                        energy = calc.get_energy()
                        print(f"  Energy: {energy:.6f} Hartree")
                    elif hasattr(calc, 'results') and hasattr(calc.results, 'energy'):
                        energy = calc.results.energy
                        print(f"  Energy: {energy:.6f} Hartree")
                except:
                    pass
                
                return True
            else:
                return False
                
        except Exception as e:
            print(f"  Error: xtb-python runtime exception - {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def optimize(self, output_dir, use_xtb=True, **xtb_kwargs):
        """Complete optimization workflow"""
        print(f"\nOptimizing {self.molecule_id}: {self.smiles}")
        
        try:
            self.smiles_to_3d()
            print(f"  Generated 3D structure: {self.mol.GetNumAtoms()} atoms")
        except Exception as e:
            print(f"  Error: Failed to generate 3D structure - {e}")
            return None
        
        try:
            self.mmff_optimization()
        except Exception as e:
            print(f"  Error: Force field optimization failed - {e}")
            return None
        
        if use_xtb and XTB_AVAILABLE:
            xtb_success = self.xtb_optimization_python(**xtb_kwargs)
            if not xtb_success:
                print(f"  Using MMFF optimization result")
        elif use_xtb and not XTB_AVAILABLE:
            print(f"  Warning: xtb requested but not installed, using MMFF result")
        
        os.makedirs(output_dir, exist_ok=True)
        final_output = os.path.join(output_dir, f'{self.molecule_id}.xyz')
        self.save_xyz(final_output)
        
        print(f"  鉁?Saved as: {final_output}")
        return final_output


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
    """Main function for Step 1"""
    print("\n" + "="*80)
    print("Step 1: Generate XYZ files from SMILES")
    print("="*80)
    
    config = Config()
    
    if config.use_xtb and not XTB_AVAILABLE:
        print("Warning: xtb-python is not installed, will use force field optimization only")
        print("Installation: pip install xtb-python")
    
    mapping = load_mapping(config.mapping_csv)
    if not mapping:
        print("Error: Unable to load molecular mapping")
        return
    
    os.makedirs(config.xyz_output_dir, exist_ok=True)
    
    results = {}
    success_count = 0
    
    for mol_id, smiles in mapping.items():
        xyz_path = os.path.join(config.xyz_output_dir, f'{mol_id}.xyz')
        
        if config.skip_existing and os.path.exists(xyz_path):
            print(f"Skip {mol_id} (already exists)")
            results[mol_id] = xyz_path
            success_count += 1
            continue
        
        optimizer = MoleculeOptimizer(smiles, mol_id)
        result = optimizer.optimize(
            output_dir=config.xyz_output_dir,
            use_xtb=config.use_xtb,
            charge=config.charge,
            multiplicity=config.multiplicity,
            xtb_method=config.xtb_method,
            max_iterations=config.max_iterations,
            opt_level=config.opt_level,
            solvent=config.solvent
        )
        
        if result:
            results[mol_id] = result
            success_count += 1
    
    print(f"\n" + "="*80)
    print(f"Step 1 completed: {success_count}/{len(mapping)} molecules")
    print(f"XYZ files saved at: {config.xyz_output_dir}")
    print("="*80)


if __name__ == "__main__":
    main()
