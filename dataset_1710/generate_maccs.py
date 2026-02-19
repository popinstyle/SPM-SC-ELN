#!/usr/bin/env python3
"""
Generate MACCS keys for drugs from SMILES data.
Output format: DB_ID//MACCS{bit_index}//0_or_1
"""

import pandas as pd
from rdkit import Chem
from rdkit.Chem import MACCSkeys

def generate_maccs_keys(smiles):
    """Generate MACCS keys (167 bits) from SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    maccs = MACCSkeys.GenMACCSKeys(mol)
    return list(maccs)

def main():
    # Read drug SMILES data
    df = pd.read_csv('dataset3/drug_smiles.csv')
    
    # Output file
    output_lines = []
    
    for _, row in df.iterrows():
        drug_id = row['drug_id']
        smiles = row['smiles']
        
        maccs_bits = generate_maccs_keys(smiles)
        
        if maccs_bits is None:
            print(f"Warning: Could not parse SMILES for {drug_id}")
            continue
        
        # MACCS keys have 167 bits (indices 0-166)
        # Only output bits that are 1
        for bit_idx in range(167):
            if maccs_bits[bit_idx] == 1:
                output_lines.append(f"{drug_id}//MACCS{bit_idx}//1")
    
    # Write to output file
    with open('dataset3/dataset4_new.txt', 'w') as f:
        f.write('\n'.join(output_lines))
    
    print(f"Generated MACCS keys for {len(df)} drugs")
    print(f"Total lines written: {len(output_lines)}")
    print("Output saved to dataset3/dataset4_new.txt")

if __name__ == '__main__':
    main()
