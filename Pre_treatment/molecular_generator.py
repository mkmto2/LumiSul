import os
import random  # Added: Used for weighted random sampling
import pandas as pd
from rdkit import Chem
from rdkit.Chem import BRICS


# =====================================================
# 1. Read SMILES
# =====================================================

def load_smiles_from_csv(csv_path, smiles_col="smiles"):
    df = pd.read_csv(csv_path)
    if smiles_col not in df.columns:
        raise ValueError(f"Column '{smiles_col}' does not exist in CSV")

    mols = []
    for smi in df[smiles_col].dropna():
        mol = Chem.MolFromSmiles(str(smi))
        if mol:
            mols.append(mol)

    print(f"Successfully loaded {len(mols)} molecules")
    return mols


# =====================================================
# 2. BRICS Fragmentation
# =====================================================

def extract_brics_fragments(mols):
    fragments = set()
    for mol in mols:
        fs = BRICS.BRICSDecompose(mol)
        fragments.update(fs)

    print(f"Obtained {len(fragments)} BRICS fragments")
    return fragments


# =====================================================
# 3. C=C Linker Module
# =====================================================

def generate_CC_linkers():
    """
    C=C as π-bridge linking units containing two attachment sites (*)
    """
    linkers = [
        "[4*]C=C[5*]",
        "[4*]C=C(C)[5*]",
        "[4*]C=Cc1ccccc1[5*]",
        "[4*]c1ccc(C=C[5*])cc1",
        "[4*]C=C(C)c1ccccc1[5*]",
        "[4*]C=Cc1ccc([5*])cc1",
    ]

    mols = []
    for smi in linkers:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            mols.append(mol)

    print(f"Number of C=C linker modules: {len(mols)}")
    return mols


# =====================================================
# 4. Core Assembly Functions Based on RWMol
# =====================================================

def assemble_three_fragments(frag1, linker, frag2):
    """
    Precise assembly using RWMol: Fragment1 - Linker - Fragment2
    """
    dummies1 = [a.GetIdx() for a in frag1.GetAtoms() if a.GetAtomicNum() == 0]
    dummies_linker = [a.GetIdx() for a in linker.GetAtoms() if a.GetAtomicNum() == 0]
    dummies2 = [a.GetIdx() for a in frag2.GetAtoms() if a.GetAtomicNum() == 0]

    if not dummies1 or len(dummies_linker) < 2 or not dummies2:
        return []

    results = []
    L_d1, L_d2 = dummies_linker[0], dummies_linker[1]

    L_real1 = linker.GetAtomWithIdx(L_d1).GetNeighbors()[0].GetIdx()
    L_real2 = linker.GetAtomWithIdx(L_d2).GetNeighbors()[0].GetIdx()

    for d1 in dummies1:
        f1_real = frag1.GetAtomWithIdx(d1).GetNeighbors()[0].GetIdx()

        for d2 in dummies2:
            f2_real = frag2.GetAtomWithIdx(d2).GetNeighbors()[0].GetIdx()

            offset1 = frag1.GetNumAtoms()
            offset2 = offset1 + linker.GetNumAtoms()

            idx_f1_real = f1_real
            idx_L_real1 = L_real1 + offset1
            idx_L_real2 = L_real2 + offset1
            idx_f2_real = f2_real + offset2

            idx_d1 = d1
            idx_L_d1 = L_d1 + offset1
            idx_L_d2 = L_d2 + offset1
            idx_d2 = d2 + offset2

            combo = Chem.CombineMols(Chem.CombineMols(frag1, linker), frag2)
            rw = Chem.RWMol(combo)

            rw.AddBond(idx_f1_real, idx_L_real1, Chem.BondType.SINGLE)
            rw.AddBond(idx_L_real2, idx_f2_real, Chem.BondType.SINGLE)

            dummies_to_remove = sorted(
                [idx_d1, idx_L_d1, idx_L_d2, idx_d2], reverse=True
            )
            for d_idx in dummies_to_remove:
                rw.RemoveAtom(d_idx)

            mol = rw.GetMol()

            try:
                Chem.SanitizeMol(mol)
                results.append(mol)
            except Exception:
                pass

    return results


def build_with_CC_linker_weighted(
    fragments, 
    linkers, 
    target_frag2_smiles=None, 
    weight_factor=10.0, 
    max_molecules=3000
):
    """
    Generate Fragment1-C=C-Fragment2 molecules using a weighted random sampling strategy.
    :param target_frag2_smiles: List of fragment SMILES to increase weight for (e.g., ['[16*]c1ccccc1', ...])
    :param weight_factor: Weight multiplier for the specified fragment at the frag2 position (default: 10x)
    """
    frag_list = []
    for smi in fragments:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            # Canonicalize SMILES for matching
            canonical_smi = Chem.MolToSmiles(mol)
            frag_list.append((canonical_smi, mol))

    if not frag_list:
        return []

    # Canonicalize the specified target fragment set
    target_set = set()
    if target_frag2_smiles:
        for smi in target_frag2_smiles:
            m = Chem.MolFromSmiles(smi)
            if m:
                target_set.add(Chem.MolToSmiles(m))

    # Build the weight list for frag2
    frag2_mols = [item[1] for item in frag_list]
    weights_frag2 = []
    for smi, mol in frag_list:
        if smi in target_set:
            weights_frag2.append(weight_factor)  # Assign specified weight multiplier
        else:
            weights_frag2.append(1.0)            # Base weight for regular fragments is 1.0

    frag1_mols = [item[1] for item in frag_list]

    generated = []
    seen_smiles = set()
    count = 0
    
    # Limit maximum attempts to prevent infinite loops due to deduplication
    max_attempts = max_molecules * 200
    attempts = 0

    print(f"Start sampling molecules with frag2 weight factor = {weight_factor}...")

    while count < max_molecules and attempts < max_attempts:
        attempts += 1

        # Randomly select Linker and Frag1
        linker = random.choice(linkers)
        frag1 = random.choice(frag1_mols)

        # Select Frag2 using weighted sampling
        frag2 = random.choices(frag2_mols, weights=weights_frag2, k=1)[0]

        new_mols = assemble_three_fragments(frag1, linker, frag2)

        for mol in new_mols:
            if check_CC(mol):
                smi = Chem.MolToSmiles(mol)
                if smi not in seen_smiles:
                    seen_smiles.add(smi)
                    generated.append(mol)
                    count += 1

                    if count >= max_molecules:
                        print(f"Reached maximum molecule generation limit: {max_molecules}")
                        return generated

    print(f"Successfully generated {len(generated)} C=C linked molecules after {attempts} attempts")
    return generated


# =====================================================
# 5. C=C Structure Validation
# =====================================================

def check_CC(mol):
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue

        a1 = bond.GetBeginAtom()
        a2 = bond.GetOtherAtom(a1)

        if a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 6:
            if not a1.GetIsAromatic() and not a2.GetIsAromatic():
                return True

    return False


# =====================================================
# 6. Output
# =====================================================

def save_results(mols, filename):
    results = []
    seen = set()

    for mol in mols:
        smi = Chem.MolToSmiles(mol)
        if smi not in seen:
            seen.add(smi)
            results.append({"smiles": smi})

    df = pd.DataFrame(results)
    df.to_csv(filename, index=False)
    print(f"Exported {len(df)} molecules to {filename}")


# =====================================================
# Main Program
# =====================================================

def main():
    input_csv = "your mapping_csv"
    smiles_column = "p"
    output = "C=C_BRICS_generated.csv"

    # Read parent molecules
    mols = load_smiles_from_csv(input_csv, smiles_column)

    # Extract BRICS fragments
    fragments = extract_brics_fragments(mols)

    # Generate C=C bridge linker modules
    linkers = generate_CC_linkers()

    # -------------------------------------------------
    # [Specify here the list of Fragment2 to be given 10x weight]
    # Enter the SMILES with BRICS dummy atoms that you want to appear frequently as Fragment 2
    # Some fragments may require BRICS annotation.
    # -------------------------------------------------
    target_frag2_smiles = [
        "", 
        ""
    ]

    # Assemble target molecules using weighted random sampling
    products = build_with_CC_linker_weighted(
        fragments=fragments,
        linkers=linkers,
        target_frag2_smiles=target_frag2_smiles,  # Pass in the list of target fragments
        weight_factor=10.0,                       # Set the weight factor to 10x
        max_molecules=3000
    )

    # Save results
    save_results(products, output)


if __name__ == "__main__":
    main()