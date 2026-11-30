"""Shared 2D descriptor computation for PTGS2 models (985 dims)."""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Pharm2D import Generate, Gobbi_Pharm2D

RDLogger.DisableLog("rdApp.*")


def desc_2d(mol):
    out = {}
    for k, v in Descriptors.CalcMolDescriptors(mol).items():
        if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v):
            out[f"2D_{k}"] = float(v)
    return out


def ecfp(mol):
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=512, useChirality=True)
    return {f"ECFP_{i}": int(b) for i, b in enumerate(fp)}


def pharm(mol):
    try:
        fp = Generate.Gen2DFingerprint(mol, Gobbi_Pharm2D.factory)
        dense = np.zeros(256, dtype=int)
        for b in fp.GetOnBits():
            dense[b % 256] = 1
        return {f"PHARM_{i}": int(v) for i, v in enumerate(dense)}
    except Exception:
        return {f"PHARM_{i}": 0 for i in range(256)}


def featurize(smiles, columns=None):
    """Return a 1-row DataFrame (or None if the SMILES cannot be parsed)."""
    import pandas as pd
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    r = {}
    r.update(desc_2d(m))
    r.update(ecfp(m))
    r.update(pharm(m))
    df = pd.DataFrame([r])
    if columns is not None:
        df = df.reindex(columns=columns).fillna(0.0)
    return df
