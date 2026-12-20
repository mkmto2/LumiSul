"""
Configuration file for molecular processing pipeline
"""

class Config:
    # Input / intermediate files and directories
    mapping_csv = 'molecular_data/dataset_curated.csv'  # SMILES mapping file
    xyz_input_dir = 'runs/pretreatment/xyz_files'  # XYZ input (Step 2 reads XYZ files)
    features_input_dir = 'runs/pretreatment/features'  # Features input (Step 3 reads features)
    
    # Output directories
    xyz_output_dir = 'runs/pretreatment/xyz_files'  # XYZ file output
    features_output_dir = 'runs/pretreatment/features'  # Feature file output
    final_output_dir = 'runs/pretreatment/features_with_cm5'  # Final feature output
    
    # Model paths
    cm5_model_path = 'runs/pretreatment/cm5_mlp_model.pth'
    scaler_path = 'runs/pretreatment/feature_scaler.pkl'
    
    # Optimization parameters
    charge = 0
    multiplicity = 1
    xtb_method = 'GFN2-xTB'  # Options: GFN0-xTB, GFN1-xTB, GFN2-xTB
    max_iterations = 200  # Maximum iterations for xtb optimization
    opt_level = 'tight'  # Optimization accuracy: crude, sloppy, loose, lccsd, normal, tight, vtight, extreme
    solvent = None  # Solvent, e.g., 'water', 'acetone', 'chcl3', etc.
    
    # Processing parameters
    use_xtb = True  # Whether to use xtb optimization (False means MMFF only)
    skip_existing = True  # Whether to skip existing files
