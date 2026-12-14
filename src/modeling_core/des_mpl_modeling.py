from __future__ import annotations

import json
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


COMPONENT_CANONICAL_COLS = [
    "component1_canonical",
    "component2_canonical",
    "component3_canonical",
]
CORE_COMPONENT_CANONICAL_COLS = [
    "component1_canonical",
    "component2_canonical",
]
COMPONENT_SMILES_COLS = ["smiles1", "smiles2", "smiles3"]
COMPONENT_FRACTION_COLS = ["x1", "x2", "x3"]
DESCRIPTOR_NAMES = [
    "MolecularWeight",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "RingCount",
    "NumRotatableBonds",
    "HeavyAtomCount",
    "NumHeteroatoms",
    "C",
    "N",
    "O",
    "Cl",
    "Br",
    "FormalCharge",
    "FractionCSP3",
]
REGIME_COMPONENT_COLS = [
    "component1_canonical",
    "component2_canonical",
    "component3_canonical",
]
METAL_ATOMIC_NUMBERS = {
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
    72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
}
ROLE_NAMES = ["water", "organic_salt", "zwitterion", "neutral", "metal_complex"]
ROLE_PAIR_NAMES = [f"{a}__{b}" for a, b in itertools.combinations_with_replacement(ROLE_NAMES, 2)]
DEFAULT_ADDITIVE_GROUPS = {
    "water": {"water"},
    "dmso": {"dimethyl sulfoxide", "dimethylsulfoxide"},
    "meoh": {"methanol"},
}
CONDUCTIVITY_FAMILY_FEATURE_NAMES = [
    "family_quat_ammonium_fraction",
    "family_choline_like_fraction",
    "family_carboxylic_acid_fraction",
    "family_polyol_fraction",
    "family_amide_fraction",
    "family_alcohol_fraction",
    "family_sulfoxide_fraction",
    "family_fatty_chain_fraction",
    "family_amine_fraction",
    "family_water_fraction",
    "family_quat_ammonium_core_pair",
    "family_acid_amide_core_pair",
    "family_acid_alcohol_core_pair",
    "family_choline_acid_core_pair",
    "family_imidazolium_fraction",
    "family_pyrrolidinium_fraction",
    "family_piperidinium_fraction",
    "family_pyridinium_fraction",
    "family_tfsi_fraction",
    "family_bf4_pf6_fraction",
    "family_halide_anion_fraction",
    "family_dicyanamide_fraction",
    "family_il_cation_fraction",
    "family_il_anion_fraction",
    "family_il_pair",
]


@dataclass
class DatasetSpec:
    property_name: str
    target_transform: str
    include_rdkit_descriptors: bool = False
    include_advanced_mixture_features: bool = False


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_master_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def filter_property_rows(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    sub = df[df["property_name"].astype(str).str.lower() == spec.property_name].copy()
    sub["property_value"] = pd.to_numeric(sub["property_value"], errors="coerce")
    sub["temperature_k"] = pd.to_numeric(sub["temperature_k"], errors="coerce")
    for col in COMPONENT_FRACTION_COLS:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    sub["num_components"] = pd.to_numeric(sub["num_components"], errors="coerce")

    mask = (
        sub["property_value"].notna()
        & sub["temperature_k"].notna()
        & sub["smiles1"].notna()
        & sub["smiles2"].notna()
        & sub["component1_canonical"].notna()
        & sub["component2_canonical"].notna()
        & sub["x1"].notna()
        & sub["x2"].notna()
        & sub["num_components"].isin([2, 3])
    )
    sub = sub.loc[mask].copy()

    is_ternary = sub["num_components"].eq(3)
    sub.loc[~is_ternary, "smiles3"] = sub.loc[~is_ternary, "smiles3"].fillna("")
    sub.loc[~is_ternary, "component3_canonical"] = sub.loc[~is_ternary, "component3_canonical"].fillna("")
    sub.loc[~is_ternary, "x3"] = sub.loc[~is_ternary, "x3"].fillna(0.0)

    ternary_mask = is_ternary & (
        sub["smiles3"].isna() | sub["component3_canonical"].isna() | sub["x3"].isna()
    )
    sub = sub.loc[~ternary_mask].copy()

    x_total = sub[COMPONENT_FRACTION_COLS].fillna(0.0).sum(axis=1)
    sub = sub.loc[(x_total >= 0.98) & (x_total <= 1.02)].copy()

    sub = sub.reset_index(drop=True)
    sub["row_id"] = np.arange(len(sub))
    return sub


def remove_modeling_outliers(
    df: pd.DataFrame,
    spec: DatasetSpec,
    *,
    min_group_size: int = 30,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    if df.empty:
        return df.copy(), pd.DataFrame(), {"rows_before": 0, "rows_removed": 0, "rows_after": 0, "method": "none"}

    working = add_regime_columns(df).copy()
    if spec.target_transform == "log10":
        scale_values = np.log10(np.clip(pd.to_numeric(working["property_value"], errors="coerce").to_numpy(dtype=float), 1e-12, None))
        scale_name = "log10_property_value"
        iqr_factor = 3.5
    elif spec.property_name == "conductivity":
        scale_values = np.log1p(np.clip(pd.to_numeric(working["property_value"], errors="coerce").to_numpy(dtype=float), 0.0, None))
        scale_name = "log1p_property_value"
        iqr_factor = 4.0
    else:
        scale_values = pd.to_numeric(working["property_value"], errors="coerce").to_numpy(dtype=float)
        scale_name = "property_value"
        iqr_factor = 4.0

    working["_outlier_scale"] = scale_values
    flags = pd.Series(False, index=working.index, dtype=bool)
    audit_records: List[Dict[str, object]] = []

    grouped = working.groupby(["regime", "num_components"], dropna=False)
    for group_key, grp in grouped:
        if len(grp) < min_group_size:
            continue
        q1 = float(grp["_outlier_scale"].quantile(0.25))
        q3 = float(grp["_outlier_scale"].quantile(0.75))
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr <= 0:
            continue
        lower = q1 - iqr_factor * iqr
        upper = q3 + iqr_factor * iqr
        grp_flags = (grp["_outlier_scale"] < lower) | (grp["_outlier_scale"] > upper)
        flagged = grp.loc[grp_flags].copy()
        if flagged.empty:
            continue
        flags.loc[flagged.index] = True
        for _, row in flagged.iterrows():
            audit_records.append(
                {
                    "property_name": spec.property_name,
                    "group_regime": group_key[0],
                    "group_num_components": group_key[1],
                    "row_id": int(row["row_id"]) if pd.notna(row["row_id"]) else "",
                    "component1_canonical": row.get("component1_canonical", ""),
                    "component2_canonical": row.get("component2_canonical", ""),
                    "component3_canonical": row.get("component3_canonical", ""),
                    "temperature_k": row.get("temperature_k", ""),
                    "x1": row.get("x1", ""),
                    "x2": row.get("x2", ""),
                    "x3": row.get("x3", ""),
                    "property_value": row.get("property_value", ""),
                    "doi": row.get("doi", ""),
                    "source_dataset": row.get("source_dataset", ""),
                    "source_file": row.get("source_file", ""),
                    scale_name: float(row["_outlier_scale"]),
                    "group_q1": q1,
                    "group_q3": q3,
                    "group_iqr": iqr,
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "outlier_side": "low" if float(row["_outlier_scale"]) < lower else "high",
                }
            )

    filtered = working.loc[~flags].copy()
    audit_columns = [
        "property_name",
        "group_regime",
        "group_num_components",
        "row_id",
        "component1_canonical",
        "component2_canonical",
        "component3_canonical",
        "temperature_k",
        "x1",
        "x2",
        "x3",
        "property_value",
        "doi",
        "source_dataset",
        "source_file",
        scale_name,
        "group_q1",
        "group_q3",
        "group_iqr",
        "lower_bound",
        "upper_bound",
        "outlier_side",
    ]
    audit_df = pd.DataFrame(audit_records, columns=audit_columns)
    summary = {
        "rows_before": int(len(working)),
        "rows_removed": int(flags.sum()),
        "rows_after": int(len(filtered)),
        "method": f"regime_num_components_iqr_on_{scale_name}",
        "iqr_factor": iqr_factor,
        "min_group_size": min_group_size,
    }
    filtered = filtered.drop(columns=["_outlier_scale", "has_water", "water_fraction", "regime"], errors="ignore").reset_index(drop=True)
    if not audit_df.empty:
        audit_df = audit_df.sort_values(["outlier_side", "property_value"], ascending=[True, False]).reset_index(drop=True)
    return filtered, audit_df, summary


def add_regime_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in REGIME_COMPONENT_COLS:
        out[col] = out[col].fillna("").astype(str).str.strip()
    out["has_water"] = out[REGIME_COMPONENT_COLS].eq("water").any(axis=1)
    out["water_fraction"] = (
        np.where(out["component1_canonical"].eq("water"), pd.to_numeric(out.get("x1", 0.0), errors="coerce").fillna(0.0), 0.0)
        + np.where(out["component2_canonical"].eq("water"), pd.to_numeric(out.get("x2", 0.0), errors="coerce").fillna(0.0), 0.0)
        + np.where(out["component3_canonical"].eq("water"), pd.to_numeric(out.get("x3", 0.0), errors="coerce").fillna(0.0), 0.0)
    )
    out["regime"] = "other"
    out.loc[(pd.to_numeric(out["num_components"], errors="coerce") == 2) & (~out["has_water"]), "regime"] = "binary_no_water"
    out.loc[(pd.to_numeric(out["num_components"], errors="coerce") == 3) & (out["has_water"]), "regime"] = "ternary_with_water"
    out.loc[(pd.to_numeric(out["num_components"], errors="coerce") == 3) & (~out["has_water"]), "regime"] = "ternary_no_water"
    chem_labels = []
    for row in out.itertuples(index=False):
        smiles_values = ["" if pd.isna(v) else str(v).strip() for v in [row.smiles1, row.smiles2, row.smiles3]]
        feature_meta = [_select_feature_mol(smiles)[1] if smiles else {
            "fragment_count": 0.0,
            "has_metal": 0.0,
            "is_multifragment": 0.0,
            "is_zwitterion": 0.0,
            "is_quaternary_ammonium": 0.0,
            "is_salt_like": 0.0,
            "formal_charge_abs": 0.0,
        } for smiles in smiles_values]
        has_metal = any(meta["has_metal"] > 0 for meta in feature_meta)
        has_ionic_organic = any(
            (meta["is_multifragment"] > 0 or meta["is_zwitterion"] > 0 or meta["is_quaternary_ammonium"] > 0)
            and meta["has_metal"] == 0
            for meta in feature_meta
        )
        if has_metal:
            chem_labels.append("metal_or_inorganic_complex")
        elif has_ionic_organic:
            chem_labels.append("ionic_organic_salt")
        else:
            chem_labels.append("organic_des_core")
    out["chemistry_domain"] = chem_labels
    return out


def split_modeling_domain(
    df: pd.DataFrame,
    *,
    allowed_domains: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    working = add_regime_columns(df).copy()
    allowed = set(allowed_domains)
    keep_mask = working["chemistry_domain"].astype(str).isin(allowed)
    kept = working.loc[keep_mask].copy().reset_index(drop=True)
    excluded = working.loc[~keep_mask].copy().reset_index(drop=True)
    return kept, excluded


def classify_component_role(component_name: str, smiles: str, meta: Dict[str, float]) -> str:
    name = str(component_name or "").strip().lower()
    if name == "water":
        return "water"
    if float(meta.get("has_metal", 0.0)) > 0:
        return "metal_complex"
    if float(meta.get("is_zwitterion", 0.0)) > 0:
        return "zwitterion"
    if float(meta.get("is_multifragment", 0.0)) > 0 or float(meta.get("is_quaternary_ammonium", 0.0)) > 0 or float(meta.get("is_salt_like", 0.0)) > 0 or is_ionic_smiles(smiles):
        return "organic_salt"
    return "neutral"


def transform_target(y: pd.Series, transform: str) -> np.ndarray:
    values = y.to_numpy(dtype=float)
    if transform == "log10":
        if np.any(values <= 0):
            raise ValueError("log10 transform requires strictly positive target values.")
        return np.log10(values)
    if transform == "log1p":
        if np.any(values < 0):
            raise ValueError("log1p transform requires non-negative target values.")
        return np.log1p(values)
    if transform == "none":
        return values
    raise ValueError(f"Unsupported target transform: {transform}")


def inverse_transform_target(values: np.ndarray, transform: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if transform == "log10":
        return np.power(10.0, arr)
    if transform == "log1p":
        return np.expm1(arr)
    if transform == "none":
        return arr
    raise ValueError(f"Unsupported target transform: {transform}")


def _fingerprint_to_array(fp, n_bits: int) -> np.ndarray:
    arr = np.zeros((n_bits,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def build_fingerprint(
    mol: Chem.Mol,
    *,
    fingerprint_type: str,
    n_bits: int,
    radius: int,
):
    if fingerprint_type == "morgan":
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        return generator.GetFingerprint(mol)
    if fingerprint_type == "rdkit":
        return Chem.RDKFingerprint(mol, fpSize=n_bits)
    raise ValueError(f"Unsupported fingerprint_type: {fingerprint_type}")


def smiles_to_fingerprint(
    smiles: str,
    *,
    fingerprint_type: str = "morgan",
    n_bits: int = 2048,
    radius: int = 2,
) -> np.ndarray:
    if not smiles:
        return np.zeros(n_bits, dtype=np.float32)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")
    fp = build_fingerprint(mol, fingerprint_type=fingerprint_type, n_bits=n_bits, radius=radius)
    return _fingerprint_to_array(fp, n_bits)


def _has_metal(mol: Chem.Mol) -> bool:
    return any(atom.GetAtomicNum() in METAL_ATOMIC_NUMBERS for atom in mol.GetAtoms())


def _is_quaternary_ammonium(mol: Chem.Mol) -> bool:
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 7 and atom.GetFormalCharge() > 0 and atom.GetDegree() >= 4:
            return True
    return False


def _select_feature_mol(smiles: str) -> Tuple[Chem.Mol | None, Dict[str, float]]:
    meta = {
        "fragment_count": 0.0,
        "has_metal": 0.0,
        "is_multifragment": 0.0,
        "is_zwitterion": 0.0,
        "is_quaternary_ammonium": 0.0,
        "is_salt_like": 0.0,
        "formal_charge_abs": 0.0,
    }
    if not smiles:
        return None, meta
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, meta
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    meta["fragment_count"] = float(len(frags))
    meta["has_metal"] = 1.0 if _has_metal(mol) else 0.0
    meta["is_multifragment"] = 1.0 if len(frags) > 1 else 0.0
    meta["is_zwitterion"] = 1.0 if ("+" in smiles and "-" in smiles and len(frags) == 1) else 0.0
    meta["is_quaternary_ammonium"] = 1.0 if _is_quaternary_ammonium(mol) else 0.0
    meta["is_salt_like"] = 1.0 if len(frags) > 1 and sum(atom.GetFormalCharge() for atom in mol.GetAtoms()) == 0 else 0.0
    meta["formal_charge_abs"] = float(abs(sum(atom.GetFormalCharge() for atom in mol.GetAtoms())))
    if meta["has_metal"] == 1.0:
        return None, meta
    if len(frags) == 1:
        return mol, meta

    def _frag_score(fragment: Chem.Mol) -> Tuple[int, int, int]:
        heavy = fragment.GetNumHeavyAtoms()
        formal_charge = abs(sum(atom.GetFormalCharge() for atom in fragment.GetAtoms()))
        carbon_count = sum(1 for atom in fragment.GetAtoms() if atom.GetAtomicNum() == 6)
        return (carbon_count, heavy, -formal_charge)

    best = max(frags, key=_frag_score)
    return best, meta

def compute_rdkit_descriptor_vector(smiles: str) -> np.ndarray:
    if not smiles:
        return np.zeros(len(DESCRIPTOR_NAMES), dtype=np.float32)
    mol, _ = _select_feature_mol(smiles)
    if mol is None:
        return np.zeros(len(DESCRIPTOR_NAMES), dtype=np.float32)
    atom_counts = {"C": 0.0, "N": 0.0, "O": 0.0, "Cl": 0.0, "Br": 0.0}
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol in atom_counts:
            atom_counts[symbol] += 1.0
    return np.array(
        [
            Descriptors.MolWt(mol),
            Crippen.MolLogP(mol),
            Descriptors.TPSA(mol),
            Lipinski.NumHDonors(mol),
            Lipinski.NumHAcceptors(mol),
            Lipinski.RingCount(mol),
            Lipinski.NumRotatableBonds(mol),
            Descriptors.HeavyAtomCount(mol),
            Lipinski.NumHeteroatoms(mol),
            atom_counts["C"],
            atom_counts["N"],
            atom_counts["O"],
            atom_counts["Cl"],
            atom_counts["Br"],
            float(sum(atom.GetFormalCharge() for atom in mol.GetAtoms())),
            float(Descriptors.FractionCSP3(mol)),
        ],
        dtype=np.float32,
    )


def is_ionic_smiles(smiles: str) -> bool:
    if not isinstance(smiles, str):
        return False
    text = smiles.strip()
    return ("+" in text) or ("-" in text)


def _text_or_empty(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip().lower()


def _family_is_carboxylic_acid(smiles: str, name: str) -> float:
    if "acid" in name:
        return 1.0
    return 1.0 if "c(=o)o" in smiles or "c(o)=o" in smiles else 0.0


def _family_is_polyol(smiles: str, name: str) -> float:
    polyol_names = ("glycerol", "ethylene glycol", "1,2-ethanediol", "propylene glycol", "xylitol", "sorbitol")
    return 1.0 if any(token in name for token in polyol_names) or smiles.count("O") >= 3 else 0.0


def _family_is_amide_like(smiles: str, name: str) -> float:
    return 1.0 if ("urea" in name or "amide" in name or "thiourea" in name or ("n" in smiles and "c(=o)" in smiles)) else 0.0


def _family_is_alcohol_like(smiles: str, name: str) -> float:
    alcohol_names = ("methanol", "ethanol", "propanol", "butanol", "alcohol")
    return 1.0 if any(token in name for token in alcohol_names) or ("o" in smiles and "c(=o)" not in smiles and smiles.count("O") >= 1) else 0.0


def _family_is_sulfoxide_like(smiles: str, name: str) -> float:
    return 1.0 if "sulfoxide" in name or "s(=o)" in smiles else 0.0


def _family_is_fatty_chain_like(smiles: str, name: str) -> float:
    fatty_tokens = ("caprylic", "capric", "lauric", "myristic", "palmitic", "pelargonic", "octanoic", "decanoic")
    return 1.0 if smiles.count("C") >= 8 or any(token in name for token in fatty_tokens) else 0.0


def _family_is_amine_like(smiles: str, name: str) -> float:
    return 1.0 if "amine" in name or "lidocaine" in name or "n" in smiles else 0.0


def _family_is_quat_ammonium_like(smiles: str, name: str) -> float:
    return 1.0 if "choline" in name or "ammonium" in name or "[n+]" in smiles else 0.0


def _family_is_imidazolium(smiles: str, name: str) -> float:
    return 1.0 if "imidazolium" in name or ("n+]" in smiles and "c1cn" in smiles.lower()) else 0.0


def _family_is_pyrrolidinium(smiles: str, name: str) -> float:
    return 1.0 if "pyrrolidinium" in name or "pyrrolidin" in name else 0.0


def _family_is_piperidinium(smiles: str, name: str) -> float:
    return 1.0 if "piperidinium" in name or "piperidin" in name else 0.0


def _family_is_pyridinium(smiles: str, name: str) -> float:
    return 1.0 if "pyridinium" in name else 0.0


def _family_is_tfsi(smiles: str, name: str) -> float:
    tfsi_names = (
        "bis(trifluoromethylsulfonyl)",
        "bis(trifluoromethanesulfonyl)",
        "bistriflimide",
        "ntf2",
        "tf2n",
        "tfsi",
        "tfsa",
    )
    return 1.0 if any(token in name for token in tfsi_names) or ("s(=o)(=o)" in smiles and "f" in smiles.lower()) else 0.0


def _family_is_bf4_pf6(smiles: str, name: str) -> float:
    return 1.0 if "tetrafluoroborate" in name or "hexafluorophosphate" in name or "[b-](f)(f)(f)f" in smiles.lower() or "f[p-](f)(f)(f)(f)f" in smiles.lower() else 0.0


def _family_is_halide_anion(smiles: str, name: str) -> float:
    return 1.0 if name in ("bromide", "chloride", "iodide", "fluoride") or smiles.strip() in ("[Br-]", "[Cl-]", "[I-]", "[F-]") else 0.0


def _family_is_dicyanamide(smiles: str, name: str) -> float:
    return 1.0 if "dicyanamide" in name or "[n-](c#n)c#n" in smiles.lower() else 0.0


def _family_is_il_cation(smiles: str, name: str) -> float:
    return 1.0 if "[n+]" in smiles or "[p+]" in smiles or "[s+]" in smiles else 0.0


def _family_is_il_anion(smiles: str, name: str) -> float:
    return 1.0 if any(tag in smiles for tag in ("[n-]", "[o-]", "[b-]", "[p-]", "[f-]", "[Br-]", "[Cl-]", "[I-]")) else 0.0


def build_conductivity_family_feature_row(row: pd.Series) -> np.ndarray:
    names = [_text_or_empty(row.get(f"component{i}_canonical", "")) for i in [1, 2, 3]]
    smiles = [_text_or_empty(row.get(f"smiles{i}", "")) for i in [1, 2, 3]]
    fractions = np.array(
        [float(row.get("x1", 0.0)), float(row.get("x2", 0.0)), float(row.get("x3", 0.0))],
        dtype=np.float32,
    )

    quat = np.array([_family_is_quat_ammonium_like(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    choline = np.array([1.0 if ("choline" in n or n == "chcl") else 0.0 for n in names], dtype=np.float32)
    acids = np.array([_family_is_carboxylic_acid(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    polyols = np.array([_family_is_polyol(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    amides = np.array([_family_is_amide_like(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    alcohols = np.array([_family_is_alcohol_like(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    sulfoxides = np.array([_family_is_sulfoxide_like(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    fatty = np.array([_family_is_fatty_chain_like(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    amines = np.array([_family_is_amine_like(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    waters = np.array([1.0 if n == "water" else 0.0 for n in names], dtype=np.float32)

    des_feats = [
        float(np.dot(quat, fractions)),
        float(np.dot(choline, fractions)),
        float(np.dot(acids, fractions)),
        float(np.dot(polyols, fractions)),
        float(np.dot(amides, fractions)),
        float(np.dot(alcohols, fractions)),
        float(np.dot(sulfoxides, fractions)),
        float(np.dot(fatty, fractions)),
        float(np.dot(amines, fractions)),
        float(np.dot(waters, fractions)),
        float(quat[0] > 0 and quat[1] > 0),
        float((acids[0] > 0 and amides[1] > 0) or (acids[1] > 0 and amides[0] > 0)),
        float((acids[0] > 0 and alcohols[1] > 0) or (acids[1] > 0 and alcohols[0] > 0)),
        float((choline[0] > 0 and acids[1] > 0) or (choline[1] > 0 and acids[0] > 0)),
    ]

    imid = np.array([_family_is_imidazolium(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    pyrr = np.array([_family_is_pyrrolidinium(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    piper = np.array([_family_is_piperidinium(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    pyrid = np.array([_family_is_pyridinium(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    tfsi = np.array([_family_is_tfsi(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    bf4pf6 = np.array([_family_is_bf4_pf6(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    halide = np.array([_family_is_halide_anion(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    dca = np.array([_family_is_dicyanamide(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    il_cat = np.array([_family_is_il_cation(s, n) for s, n in zip(smiles, names)], dtype=np.float32)
    il_an = np.array([_family_is_il_anion(s, n) for s, n in zip(smiles, names)], dtype=np.float32)

    il_feats = [
        float(np.dot(imid, fractions)),
        float(np.dot(pyrr, fractions)),
        float(np.dot(piper, fractions)),
        float(np.dot(pyrid, fractions)),
        float(np.dot(tfsi, fractions)),
        float(np.dot(bf4pf6, fractions)),
        float(np.dot(halide, fractions)),
        float(np.dot(dca, fractions)),
        float(np.dot(il_cat, fractions)),
        float(np.dot(il_an, fractions)),
        float((il_cat > 0).any() and (il_an > 0).any()),
    ]
    return np.array(des_feats + il_feats, dtype=np.float32)


def build_conductivity_family_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    if df.empty:
        return np.zeros((0, len(CONDUCTIVITY_FAMILY_FEATURE_NAMES)), dtype=np.float32)
    return np.vstack([build_conductivity_family_feature_row(row) for _, row in df.iterrows()]).astype(np.float32)


def build_feature_groups(
    n_bits: int = 2048,
    include_rdkit_descriptors: bool = False,
    include_advanced_mixture_features: bool = False,
    include_role_aware: bool = True,
    include_family_features: bool = False,
    family_feature_names: List[str] | None = None,
) -> List[Dict[str, int | str]]:
    groups: List[Dict[str, int | str]] = [
        {"name": "component1_fp", "start": 0, "end": n_bits},
        {"name": "component2_fp", "start": n_bits, "end": n_bits * 2},
        {"name": "component3_fp", "start": n_bits * 2, "end": n_bits * 3},
        {"name": "mixture_fp", "start": n_bits * 3, "end": n_bits * 4},
        {"name": "mixture_fp_or", "start": n_bits * 4, "end": n_bits * 5},
        {"name": "mixture_fp_count", "start": n_bits * 5, "end": n_bits * 6},
    ]
    cursor = n_bits * 6
    if include_rdkit_descriptors:
        descriptor_groups = [
            "component1_desc",
            "component2_desc",
            "component3_desc",
            "mixture_desc",
        ]
        for name in descriptor_groups:
            groups.append({"name": name, "start": cursor, "end": cursor + len(DESCRIPTOR_NAMES)})
            cursor += len(DESCRIPTOR_NAMES)
    scalar_groups = ["temperature_k", "x1", "x2", "x3", "is_binary", "is_ternary"]
    if include_role_aware:
        for idx in [1, 2, 3]:
            for role_name in ROLE_NAMES:
                scalar_groups.append(f"component{idx}_role_{role_name}")
        for role_name in ROLE_NAMES:
            scalar_groups.append(f"role_{role_name}_fraction")
        for pair_name in ROLE_PAIR_NAMES:
            scalar_groups.append(f"pair_role_{pair_name}")
    for name in scalar_groups:
        groups.append({"name": name, "start": cursor, "end": cursor + 1})
        cursor += 1
    if include_advanced_mixture_features:
        advanced_scalar_groups = [
            "has_water",
            "water_fraction",
            "ionic_component_count",
            "ionic_fraction",
            "component1_is_ionic",
            "component2_is_ionic",
            "component3_is_ionic",
            "component1_is_salt_like",
            "component2_is_salt_like",
            "component3_is_salt_like",
            "component1_has_metal",
            "component2_has_metal",
            "component3_has_metal",
            "component1_is_multifragment",
            "component2_is_multifragment",
            "component3_is_multifragment",
            "component1_is_zwitterion",
            "component2_is_zwitterion",
            "component3_is_zwitterion",
            "component1_is_quat_ammonium",
            "component2_is_quat_ammonium",
            "component3_is_quat_ammonium",
            "multifragment_component_count",
            "multifragment_fraction",
            "metal_component_count",
            "metal_fraction",
            "mix_any_metal",
            "mix_any_salt_like",
            "mix_any_multifragment",
            "mix_total_formal_charge_abs",
            "sim_12",
            "sim_13",
            "sim_23",
            "mix_hbond_balance_12",
            "mix_hbond_balance_13",
            "mix_hbond_balance_23",
            "mix_mw_weighted_sum",
            "mix_mw_max",
            "mix_mw_min",
            "mix_mw_range",
            "mix_logp_weighted_sum",
            "mix_logp_max",
            "mix_logp_min",
            "mix_logp_range",
            "mix_tpsa_weighted_sum",
            "mix_tpsa_max",
            "mix_tpsa_min",
            "mix_tpsa_range",
            "mix_hbd_weighted_sum",
            "mix_hbd_max",
            "mix_hbd_min",
            "mix_hbd_range",
            "mix_hba_weighted_sum",
            "mix_hba_max",
            "mix_hba_min",
            "mix_hba_range",
            "mw_absdiff_12",
            "logp_absdiff_12",
            "tpsa_absdiff_12",
            "hbd_absdiff_12",
            "hba_absdiff_12",
            "mix_logp_gap_12",
            "mix_logp_gap_13",
            "mix_logp_gap_23",
            "mw_mix",
            "logp_mix",
            "tpsa_mix",
            "hbd_mix",
            "hba_mix",
            "fraction_product_12",
            "fraction_product_13",
            "fraction_product_23",
            "temp_water_interaction",
            "temp_ionic_interaction",
            "binary_no_water_flag",
            "ternary_with_water_flag",
            "ternary_no_water_flag",
        ]
        for name in advanced_scalar_groups:
            groups.append({"name": name, "start": cursor, "end": cursor + 1})
            cursor += 1
    if include_family_features:
        feature_names = family_feature_names or CONDUCTIVITY_FAMILY_FEATURE_NAMES
        for name in feature_names:
            groups.append({"name": name, "start": cursor, "end": cursor + 1})
            cursor += 1
    return groups


def build_feature_matrix(
    df: pd.DataFrame,
    n_bits: int = 2048,
    radius: int = 2,
    fingerprint_type: str = "morgan",
    include_rdkit_descriptors: bool = False,
    include_advanced_mixture_features: bool = False,
    include_role_aware: bool = True,
    include_family_features: bool = False,
) -> np.ndarray:
    rows: List[np.ndarray] = []
    zero_fp = np.zeros(n_bits, dtype=np.float32)
    smiles_cache: Dict[str, np.ndarray] = {}
    fp_vect_cache: Dict[str, object | None] = {}
    descriptor_cache: Dict[str, np.ndarray] = {}
    meta_cache: Dict[str, Dict[str, float]] = {}

    unique_smiles = sorted(
        {
            str(value).strip()
            for col in COMPONENT_SMILES_COLS
            for value in df[col].fillna("").astype(str)
            if str(value).strip()
        }
    )
    for smiles in unique_smiles:
        feature_mol, meta = _select_feature_mol(smiles)
        meta_cache[smiles] = meta
        if feature_mol is None:
            smiles_cache[smiles] = zero_fp.copy()
            fp_vect_cache[smiles] = None
            descriptor_cache[smiles] = np.zeros(len(DESCRIPTOR_NAMES), dtype=np.float32)
            continue
        fp = build_fingerprint(feature_mol, fingerprint_type=fingerprint_type, n_bits=n_bits, radius=radius)
        arr = _fingerprint_to_array(fp, n_bits)
        smiles_cache[smiles] = arr
        fp_vect_cache[smiles] = fp
        descriptor_cache[smiles] = compute_rdkit_descriptor_vector(smiles)

    for row in df.itertuples(index=False):
        fps: List[np.ndarray] = []
        descriptors: List[np.ndarray] = []
        metas: List[Dict[str, float]] = []
        smiles_values: List[str] = []
        for smiles in [row.smiles1, row.smiles2, row.smiles3]:
            if pd.isna(smiles) or not str(smiles).strip():
                fps.append(zero_fp)
                metas.append(
                    {
                        "fragment_count": 0.0,
                        "has_metal": 0.0,
                        "is_multifragment": 0.0,
                        "is_zwitterion": 0.0,
                        "is_quaternary_ammonium": 0.0,
                        "is_salt_like": 0.0,
                        "formal_charge_abs": 0.0,
                    }
                )
                smiles_values.append("")
                descriptors.append(np.zeros(len(DESCRIPTOR_NAMES), dtype=np.float32))
            else:
                key = str(smiles).strip()
                fps.append(smiles_cache[key])
                metas.append(meta_cache[key])
                smiles_values.append(key)
                descriptors.append(descriptor_cache[key])
        fractions = np.array([float(row.x1), float(row.x2), float(row.x3)], dtype=np.float32)
        fp_mix = fps[0] * fractions[0] + fps[1] * fractions[1] + fps[2] * fractions[2]
        fp_or = np.maximum(np.maximum(fps[0], fps[1]), fps[2]).astype(np.float32)
        fp_count = (fps[0] > 0).astype(np.float32) + (fps[1] > 0).astype(np.float32) + (fps[2] > 0).astype(np.float32)
        parts = [fps[0], fps[1], fps[2], fp_mix, fp_or, fp_count]
        if include_rdkit_descriptors:
            desc_mix = (
                descriptors[0] * fractions[0]
                + descriptors[1] * fractions[1]
                + descriptors[2] * fractions[2]
            )
            parts.extend([descriptors[0], descriptors[1], descriptors[2], desc_mix])
        scalar_features = np.array(
            [
                float(row.temperature_k),
                fractions[0],
                fractions[1],
                fractions[2],
                1.0 if int(row.num_components) == 2 else 0.0,
                1.0 if int(row.num_components) == 3 else 0.0,
            ],
            dtype=np.float32,
        )
        component_names = [
            "" if pd.isna(row.component1_canonical) else str(row.component1_canonical).strip(),
            "" if pd.isna(row.component2_canonical) else str(row.component2_canonical).strip(),
            "" if pd.isna(row.component3_canonical) else str(row.component3_canonical).strip(),
        ]
        component_roles = [
            classify_component_role(component_names[idx], smiles_values[idx], metas[idx])
            if component_names[idx] or smiles_values[idx]
            else ""
            for idx in range(3)
        ]
        if include_role_aware:
            component_role_onehot: List[float] = []
            for role in component_roles:
                for role_name in ROLE_NAMES:
                    component_role_onehot.append(1.0 if role == role_name else 0.0)
            role_fractions = [float(sum(fractions[idx] for idx, role in enumerate(component_roles) if role == role_name)) for role_name in ROLE_NAMES]
            pair_role_features: List[float] = []
            pair_values: Dict[str, float] = {}
            for pair_name in ROLE_PAIR_NAMES:
                pair_values[pair_name] = 0.0
            for i, j in [(0, 1), (0, 2), (1, 2)]:
                role_i = component_roles[i]
                role_j = component_roles[j]
                if not role_i or not role_j:
                    continue
                key = "__".join(sorted([role_i, role_j], key=ROLE_NAMES.index))
                pair_values[key] += float(fractions[i] * fractions[j])
            for pair_name in ROLE_PAIR_NAMES:
                pair_role_features.append(pair_values[pair_name])
            scalar_features = np.concatenate(
                [
                    scalar_features,
                    np.array(component_role_onehot, dtype=np.float32),
                    np.array(role_fractions, dtype=np.float32),
                    np.array(pair_role_features, dtype=np.float32),
                ]
            )
        parts.append(scalar_features)
        if include_advanced_mixture_features:
            descriptors_for_adv = descriptors
            ionic_flags = np.array([1.0 if is_ionic_smiles(s) else 0.0 for s in smiles_values], dtype=np.float32)
            salt_like_flags = np.array([meta["is_salt_like"] for meta in metas], dtype=np.float32)
            water_mask = np.array([1.0 if name.lower() == "water" else 0.0 for name in component_names], dtype=np.float32)
            has_water = float(water_mask.max())
            water_fraction = float(np.dot(water_mask, fractions))
            ionic_component_count = float(ionic_flags.sum())
            ionic_fraction = float(np.dot(ionic_flags, fractions))
            metal_flags = np.array([meta["has_metal"] for meta in metas], dtype=np.float32)
            multifragment_flags = np.array([meta["is_multifragment"] for meta in metas], dtype=np.float32)
            zwitterion_flags = np.array([meta["is_zwitterion"] for meta in metas], dtype=np.float32)
            quat_flags = np.array([meta["is_quaternary_ammonium"] for meta in metas], dtype=np.float32)
            multifragment_component_count = float(multifragment_flags.sum())
            multifragment_fraction = float(np.dot(multifragment_flags, fractions))
            metal_component_count = float(metal_flags.sum())
            metal_fraction = float(np.dot(metal_flags, fractions))
            mix_any_metal = float(metal_component_count > 0)
            mix_any_salt_like = float(salt_like_flags.sum() > 0)
            mix_any_multifragment = float(multifragment_component_count > 0)
            mix_total_formal_charge_abs = float(sum(meta["formal_charge_abs"] for meta in metas))
            sim_pairs = []
            for a, b in [(0, 1), (0, 2), (1, 2)]:
                fp_a = fp_vect_cache.get(smiles_values[a]) if smiles_values[a] else None
                fp_b = fp_vect_cache.get(smiles_values[b]) if smiles_values[b] else None
                sim_pairs.append(float(DataStructs.TanimotoSimilarity(fp_a, fp_b)) if fp_a is not None and fp_b is not None else 0.0)
            sim_12, sim_13, sim_23 = sim_pairs
            mix_hbond_balance_12 = float(descriptors_for_adv[0][4] * descriptors_for_adv[1][3] + descriptors_for_adv[1][4] * descriptors_for_adv[0][3])
            mix_hbond_balance_13 = float(descriptors_for_adv[0][4] * descriptors_for_adv[2][3] + descriptors_for_adv[2][4] * descriptors_for_adv[0][3])
            mix_hbond_balance_23 = float(descriptors_for_adv[1][4] * descriptors_for_adv[2][3] + descriptors_for_adv[2][4] * descriptors_for_adv[1][3])
            mw_absdiff_12 = float(abs(descriptors_for_adv[0][0] - descriptors_for_adv[1][0]))
            logp_absdiff_12 = float(abs(descriptors_for_adv[0][1] - descriptors_for_adv[1][1]))
            tpsa_absdiff_12 = float(abs(descriptors_for_adv[0][2] - descriptors_for_adv[1][2]))
            hbd_absdiff_12 = float(abs(descriptors_for_adv[0][3] - descriptors_for_adv[1][3]))
            hba_absdiff_12 = float(abs(descriptors_for_adv[0][4] - descriptors_for_adv[1][4]))
            desc_mix = (
                descriptors_for_adv[0] * fractions[0]
                + descriptors_for_adv[1] * fractions[1]
                + descriptors_for_adv[2] * fractions[2]
            )
            mw_mix = float(desc_mix[0])
            logp_mix = float(desc_mix[1])
            tpsa_mix = float(desc_mix[2])
            hbd_mix = float(desc_mix[3])
            hba_mix = float(desc_mix[4])
            fraction_product_12 = float(fractions[0] * fractions[1])
            fraction_product_13 = float(fractions[0] * fractions[2])
            fraction_product_23 = float(fractions[1] * fractions[2])
            temp_water_interaction = float(row.temperature_k) * water_fraction
            temp_ionic_interaction = float(row.temperature_k) * ionic_fraction
            mix_mw_weighted_sum = float(desc_mix[0])
            mix_mw_max = float(max(descriptors_for_adv[0][0], descriptors_for_adv[1][0], descriptors_for_adv[2][0]))
            mix_mw_min = float(min(descriptors_for_adv[0][0], descriptors_for_adv[1][0], descriptors_for_adv[2][0]))
            mix_mw_range = float(mix_mw_max - mix_mw_min)
            mix_logp_weighted_sum = float(desc_mix[1])
            mix_logp_max = float(max(descriptors_for_adv[0][1], descriptors_for_adv[1][1], descriptors_for_adv[2][1]))
            mix_logp_min = float(min(descriptors_for_adv[0][1], descriptors_for_adv[1][1], descriptors_for_adv[2][1]))
            mix_logp_range = float(mix_logp_max - mix_logp_min)
            mix_tpsa_weighted_sum = float(desc_mix[2])
            mix_tpsa_max = float(max(descriptors_for_adv[0][2], descriptors_for_adv[1][2], descriptors_for_adv[2][2]))
            mix_tpsa_min = float(min(descriptors_for_adv[0][2], descriptors_for_adv[1][2], descriptors_for_adv[2][2]))
            mix_tpsa_range = float(mix_tpsa_max - mix_tpsa_min)
            mix_hbd_weighted_sum = float(desc_mix[3])
            mix_hbd_max = float(max(descriptors_for_adv[0][3], descriptors_for_adv[1][3], descriptors_for_adv[2][3]))
            mix_hbd_min = float(min(descriptors_for_adv[0][3], descriptors_for_adv[1][3], descriptors_for_adv[2][3]))
            mix_hbd_range = float(mix_hbd_max - mix_hbd_min)
            mix_hba_weighted_sum = float(desc_mix[4])
            mix_hba_max = float(max(descriptors_for_adv[0][4], descriptors_for_adv[1][4], descriptors_for_adv[2][4]))
            mix_hba_min = float(min(descriptors_for_adv[0][4], descriptors_for_adv[1][4], descriptors_for_adv[2][4]))
            mix_hba_range = float(mix_hba_max - mix_hba_min)
            mix_logp_gap_12 = float(abs(descriptors_for_adv[0][1] - descriptors_for_adv[1][1]) * (fractions[0] + fractions[1]))
            mix_logp_gap_13 = float(abs(descriptors_for_adv[0][1] - descriptors_for_adv[2][1]) * (fractions[0] + fractions[2]))
            mix_logp_gap_23 = float(abs(descriptors_for_adv[1][1] - descriptors_for_adv[2][1]) * (fractions[1] + fractions[2]))
            binary_no_water_flag = 1.0 if int(row.num_components) == 2 and has_water == 0.0 else 0.0
            ternary_with_water_flag = 1.0 if int(row.num_components) == 3 and has_water == 1.0 else 0.0
            ternary_no_water_flag = 1.0 if int(row.num_components) == 3 and has_water == 0.0 else 0.0
            advanced_scalar_features = np.array(
                [
                    has_water,
                    water_fraction,
                    ionic_component_count,
                    ionic_fraction,
                    ionic_flags[0],
                    ionic_flags[1],
                    ionic_flags[2],
                    salt_like_flags[0],
                    salt_like_flags[1],
                    salt_like_flags[2],
                    metal_flags[0],
                    metal_flags[1],
                    metal_flags[2],
                    multifragment_flags[0],
                    multifragment_flags[1],
                    multifragment_flags[2],
                    zwitterion_flags[0],
                    zwitterion_flags[1],
                    zwitterion_flags[2],
                    quat_flags[0],
                    quat_flags[1],
                    quat_flags[2],
                    multifragment_component_count,
                    multifragment_fraction,
                    metal_component_count,
                    metal_fraction,
                    mix_any_metal,
                    mix_any_salt_like,
                    mix_any_multifragment,
                    mix_total_formal_charge_abs,
                    sim_12,
                    sim_13,
                    sim_23,
                    mix_hbond_balance_12,
                    mix_hbond_balance_13,
                    mix_hbond_balance_23,
                    mix_mw_weighted_sum,
                    mix_mw_max,
                    mix_mw_min,
                    mix_mw_range,
                    mix_logp_weighted_sum,
                    mix_logp_max,
                    mix_logp_min,
                    mix_logp_range,
                    mix_tpsa_weighted_sum,
                    mix_tpsa_max,
                    mix_tpsa_min,
                    mix_tpsa_range,
                    mix_hbd_weighted_sum,
                    mix_hbd_max,
                    mix_hbd_min,
                    mix_hbd_range,
                    mix_hba_weighted_sum,
                    mix_hba_max,
                    mix_hba_min,
                    mix_hba_range,
                    mw_absdiff_12,
                    logp_absdiff_12,
                    tpsa_absdiff_12,
                    hbd_absdiff_12,
                    hba_absdiff_12,
                    mix_logp_gap_12,
                    mix_logp_gap_13,
                    mix_logp_gap_23,
                    mw_mix,
                    logp_mix,
                    tpsa_mix,
                    hbd_mix,
                    hba_mix,
                    fraction_product_12,
                    fraction_product_13,
                    fraction_product_23,
                    temp_water_interaction,
                    temp_ionic_interaction,
                    binary_no_water_flag,
                    ternary_with_water_flag,
                    ternary_no_water_flag,
                ],
                dtype=np.float32,
            )
            parts.append(advanced_scalar_features)
        rows.append(np.concatenate(parts))
    matrix = np.vstack(rows).astype(np.float32)
    if include_family_features:
        family_matrix = build_conductivity_family_feature_matrix(df)
        matrix = np.concatenate([matrix, family_matrix], axis=1)
    return matrix


def collect_components(row: pd.Series) -> List[str]:
    return [str(row[c]).strip() for c in COMPONENT_CANONICAL_COLS if str(row[c]).strip()]


def _normalized_component_frame(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df[cols].fillna("").copy()
    for col in cols:
        out[col] = out[col].astype(str).str.strip().str.lower()
    return out


def _component_counts(df: pd.DataFrame, cols: List[str]) -> Dict[str, int]:
    component_counts: Dict[str, int] = {}
    for col in cols:
        counts = df[col].fillna("").astype(str).str.strip().str.lower()
        counts = counts[counts != ""].value_counts()
        for key, value in counts.items():
            component_counts[key] = component_counts.get(key, 0) + int(value)
    return component_counts


def find_unseen_component_split(
    df: pd.DataFrame,
    target_fraction: float = 0.30,
    max_component_fraction: float = 0.30,
    min_component_frequency: int = 1,
    random_seed_limit: int = 5000,
) -> Tuple[pd.Index, pd.Index, Dict[str, object]]:
    component_counts: Dict[str, int] = {}
    for col in COMPONENT_CANONICAL_COLS:
        counts = df[col].fillna("").astype(str).str.strip()
        counts = counts[counts != ""].value_counts()
        for key, value in counts.items():
            component_counts[key] = component_counts.get(key, 0) + int(value)

    eligible_components = sorted(
        comp
        for comp, count in component_counts.items()
        if count >= min_component_frequency
    )
    if not eligible_components:
        raise ValueError("No eligible components found for unseen-component split.")

    target_count = max(1, int(round(len(eligible_components) * max_component_fraction)))
    best: Dict[str, object] | None = None
    best_gap = float("inf")

    component_array = np.array(eligible_components, dtype=object)
    for seed in range(random_seed_limit):
        rng = np.random.default_rng(seed)
        unseen_components = set(rng.choice(component_array, size=target_count, replace=False).tolist())
        test_mask = df[COMPONENT_CANONICAL_COLS].fillna("").apply(
            lambda row: any(str(value).strip() in unseen_components for value in row if str(value).strip()),
            axis=1,
        )
        test_fraction = float(test_mask.mean())
        if test_fraction == 0.0 or test_fraction >= 0.95:
            continue
        gap = abs(test_fraction - target_fraction)
        if gap < best_gap:
            best_gap = gap
            best = {
                "seed": seed,
                "test_mask": test_mask,
                "unseen_components": sorted(unseen_components),
                "test_fraction": test_fraction,
            }
            if gap <= 0.01:
                break

    if best is None:
        raise ValueError("Unable to construct unseen-component split.")

    test_mask = best["test_mask"]
    train_idx = df.index[~test_mask]
    test_idx = df.index[test_mask]
    meta = {
        "method": "unseen_component_30",
        "seed": int(best["seed"]),
        "target_test_fraction": target_fraction,
        "actual_test_fraction": float(best["test_fraction"]),
        "eligible_component_count": len(eligible_components),
        "unseen_component_count": len(best["unseen_components"]),
        "unseen_components": best["unseen_components"],
    }
    return train_idx, test_idx, meta


def find_unseen_one_core_split(
    df: pd.DataFrame,
    target_fraction: float = 0.30,
    max_component_fraction: float = 0.30,
    min_component_frequency: int = 1,
    random_seed_limit: int = 5000,
) -> Tuple[pd.Index, pd.Index, Dict[str, object]]:
    component_counts = _component_counts(df, CORE_COMPONENT_CANONICAL_COLS)
    eligible_components = sorted(
        comp
        for comp, count in component_counts.items()
        if count >= min_component_frequency
    )
    if not eligible_components:
        raise ValueError("No eligible core components found for unseen-one-core split.")

    target_count = max(1, int(round(len(eligible_components) * max_component_fraction)))
    best: Dict[str, object] | None = None
    best_gap = float("inf")
    core_df = _normalized_component_frame(df, CORE_COMPONENT_CANONICAL_COLS)
    component_array = np.array(eligible_components, dtype=object)

    for seed in range(random_seed_limit):
        rng = np.random.default_rng(seed)
        unseen_components = set(rng.choice(component_array, size=target_count, replace=False).tolist())
        test_mask = core_df.apply(
            lambda row: any(str(value).strip() in unseen_components for value in row if str(value).strip()),
            axis=1,
        )
        test_fraction = float(test_mask.mean())
        if test_fraction == 0.0 or test_fraction >= 0.95:
            continue
        gap = abs(test_fraction - target_fraction)
        if gap < best_gap:
            best_gap = gap
            best = {
                "seed": seed,
                "test_mask": test_mask,
                "unseen_components": sorted(unseen_components),
                "test_fraction": test_fraction,
            }
            if gap <= 0.01:
                break

    if best is None:
        raise ValueError("Unable to construct unseen-one-core split.")

    test_mask = best["test_mask"]
    train_idx = df.index[~test_mask]
    test_idx = df.index[test_mask]
    meta = {
        "method": "unseen_one_core_30",
        "seed": int(best["seed"]),
        "target_test_fraction": target_fraction,
        "actual_test_fraction": float(best["test_fraction"]),
        "eligible_core_component_count": len(eligible_components),
        "unseen_core_component_count": len(best["unseen_components"]),
        "unseen_core_components": best["unseen_components"],
        "core_component_cols": CORE_COMPONENT_CANONICAL_COLS,
    }
    return train_idx, test_idx, meta


def find_unseen_both_core_split(
    df: pd.DataFrame,
    target_fraction: float = 0.30,
    max_component_fraction: float = 0.30,
    min_component_frequency: int = 1,
    random_seed_limit: int = 5000,
) -> Tuple[pd.Index, pd.Index, Dict[str, object]]:
    component_counts = _component_counts(df, CORE_COMPONENT_CANONICAL_COLS)
    eligible_components = sorted(
        comp
        for comp, count in component_counts.items()
        if count >= min_component_frequency
    )
    if not eligible_components:
        raise ValueError("No eligible core components found for unseen-both-core split.")

    target_count = max(1, int(round(len(eligible_components) * max_component_fraction)))
    best: Dict[str, object] | None = None
    best_gap = float("inf")
    core_df = _normalized_component_frame(df, CORE_COMPONENT_CANONICAL_COLS)
    component_array = np.array(eligible_components, dtype=object)

    for seed in range(random_seed_limit):
        rng = np.random.default_rng(seed)
        unseen_components = set(rng.choice(component_array, size=target_count, replace=False).tolist())
        any_mask = core_df.apply(
            lambda row: any(str(value).strip() in unseen_components for value in row if str(value).strip()),
            axis=1,
        )
        both_mask = core_df.apply(
            lambda row: all(str(value).strip() in unseen_components for value in row if str(value).strip()),
            axis=1,
        )
        dropped_mask = any_mask & (~both_mask)
        train_mask = ~any_mask
        test_fraction = float(both_mask.mean())
        if test_fraction == 0.0 or train_mask.sum() == 0:
            continue
        if test_fraction >= 0.95:
            continue
        gap = abs(test_fraction - target_fraction)
        if best is None or gap < best_gap or (
            abs(gap - best_gap) <= 1e-12 and dropped_mask.sum() < best["dropped_mask"].sum()
        ):
            best_gap = gap
            best = {
                "seed": seed,
                "test_mask": both_mask,
                "dropped_mask": dropped_mask,
                "unseen_components": sorted(unseen_components),
                "test_fraction": test_fraction,
            }
            if gap <= 0.01 and dropped_mask.mean() <= 0.10:
                break

    if best is None:
        raise ValueError("Unable to construct unseen-both-core split.")

    test_mask = best["test_mask"]
    dropped_mask = best["dropped_mask"]
    any_mask = test_mask | dropped_mask
    train_idx = df.index[~any_mask]
    test_idx = df.index[test_mask]
    meta = {
        "method": f"unseen_both_core_{int(round(target_fraction * 100))}",
        "seed": int(best["seed"]),
        "target_test_fraction": target_fraction,
        "actual_test_fraction": float(best["test_fraction"]),
        "eligible_core_component_count": len(eligible_components),
        "unseen_core_component_count": len(best["unseen_components"]),
        "unseen_core_components": best["unseen_components"],
        "core_component_cols": CORE_COMPONENT_CANONICAL_COLS,
        "dropped_bridge_rows": int(dropped_mask.sum()),
        "dropped_bridge_fraction": float(dropped_mask.mean()),
    }
    return train_idx, test_idx, meta


def find_unseen_additive_split(
    df: pd.DataFrame,
    target_fraction: float = 0.30,
    additive_groups: Dict[str, set[str]] | None = None,
) -> Tuple[pd.Index, pd.Index, Dict[str, object]]:
    additive_groups = additive_groups or DEFAULT_ADDITIVE_GROUPS
    component3 = df["component3_canonical"].fillna("").astype(str).str.strip().str.lower()
    eligible_labels = [
        label
        for label, aliases in additive_groups.items()
        if component3.isin({alias.strip().lower() for alias in aliases}).any()
    ]
    if not eligible_labels:
        raise ValueError("No eligible additives found for unseen-additive split.")

    best: Dict[str, object] | None = None
    best_gap = float("inf")
    for subset_size in range(1, len(eligible_labels) + 1):
        for subset in itertools.combinations(eligible_labels, subset_size):
            selected_aliases = {
                alias.strip().lower()
                for label in subset
                for alias in additive_groups[label]
            }
            test_mask = component3.isin(selected_aliases)
            test_fraction = float(test_mask.mean())
            if test_fraction == 0.0 or test_fraction >= 0.95:
                continue
            gap = abs(test_fraction - target_fraction)
            if gap < best_gap:
                best_gap = gap
                best = {
                    "selected_labels": list(subset),
                    "selected_aliases": sorted(selected_aliases),
                    "test_mask": test_mask,
                    "test_fraction": test_fraction,
                }

    if best is None:
        raise ValueError("Unable to construct unseen-additive split.")

    test_mask = best["test_mask"]
    train_idx = df.index[~test_mask]
    test_idx = df.index[test_mask]
    additive_counts = {}
    for label, aliases in additive_groups.items():
        additive_counts[label] = int(component3.isin({alias.strip().lower() for alias in aliases}).sum())
    meta = {
        "method": "unseen_additive",
        "target_test_fraction": target_fraction,
        "actual_test_fraction": float(best["test_fraction"]),
        "eligible_additive_labels": eligible_labels,
        "selected_additive_labels": best["selected_labels"],
        "selected_additive_aliases": best["selected_aliases"],
        "additive_group_row_counts": additive_counts,
        "component_col": "component3_canonical",
    }
    return train_idx, test_idx, meta


def build_random_split(
    df: pd.DataFrame,
    test_size: float = 0.30,
    random_state: int = 42,
) -> Tuple[pd.Index, pd.Index, Dict[str, object]]:
    stratify = df["num_components"].astype(int)
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    meta = {
        "method": "random",
        "random_state": random_state,
        "test_fraction": test_size,
    }
    return pd.Index(train_idx), pd.Index(test_idx), meta


def train_catboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_params: Dict[str, object] | None = None,
) -> CatBoostRegressor:
    params = dict(
        loss_function="RMSE",
        eval_metric="RMSE",
        iterations=1500,
        learning_rate=0.03,
        depth=8,
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=200,
    )
    if model_params:
        params.update(model_params)
    model = CatBoostRegressor(**params)
    model.fit(X_train, y_train, eval_set=(X_test, y_test), use_best_model=True)
    return model


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred, squared=False)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def save_json(path: Path, payload: Dict[str, object]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# Thu tu cot PEOE_VSA tra ve boi compute_peoe_features (dung cho run_config / report)
PEOE_FEATURE_NAMES = [
    "PEOE_VSA1_HBA", "PEOE_VSA2_HBA",
    "PEOE_VSA1_HBD", "PEOE_VSA2_HBD",
    "PEOE_VSA1_mix", "PEOE_VSA2_mix",
]


def compute_peoe_features(df: pd.DataFrame) -> np.ndarray:
    """Tinh 6 dac trung PEOE_VSA tu RDKit cho moi dong (HBA=smiles1, HBD=smiles2).

    Cot tra ve (theo PEOE_FEATURE_NAMES):
      PEOE_VSA1_HBA, PEOE_VSA2_HBA, PEOE_VSA1_HBD, PEOE_VSA2_HBD,
      PEOE_VSA1_mix (=x1*HBA + x2*HBD), PEOE_VSA2_mix

    PEOE_VSA1/2 = charge-weighted surface area (Escobedo 2026 IECR: top SHAP cho
    melting point). Tinh hoan toan tu RDKit -> ap dung 100% cho moi compound,
    cascade-friendly. Dung chung cho ca train lan inference de khop feature dim.
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    n = len(df)
    out = np.zeros((n, 6), dtype=np.float32)

    peoe_cache: Dict[str, Tuple[float, float]] = {}

    def get_peoe(smi: str) -> Tuple[float, float]:
        if not smi:
            return (0.0, 0.0)
        if smi in peoe_cache:
            return peoe_cache[smi]
        try:
            mol = Chem.MolFromSmiles(str(smi).strip())
            if mol is None:
                v = (0.0, 0.0)
            else:
                v1 = float(Descriptors.PEOE_VSA1(mol))
                v2 = float(Descriptors.PEOE_VSA2(mol))
                if not np.isfinite(v1):
                    v1 = 0.0
                if not np.isfinite(v2):
                    v2 = 0.0
                v = (v1, v2)
        except Exception:
            v = (0.0, 0.0)
        peoe_cache[smi] = v
        return v

    smi_hba = df["smiles1"].fillna("").astype(str).tolist()
    smi_hbd = df["smiles2"].fillna("").astype(str).tolist()
    x1 = df["x1"].fillna(0.5).to_numpy(dtype=np.float32)
    x2 = df["x2"].fillna(0.5).to_numpy(dtype=np.float32)
    # 29/09/2026 (Leon duyet): cot TRUNG BINH theo phan mol tinh tren CA 3 cau tu (x1*HBA + x2*HBD + x3*C3, Σx = 1).
    #   Ban truoc chi x1*HBA + x2*HBD, nen o he ba cau tu (nuoc o eta/sigma) x1 + x2 < 1 va trung binh nho di theo luong nuoc.
    #   He hai cau tu (CO2, Te, x3 = 0) cho gia tri Y HET ban truoc. Van 6 cot, khong doi so chieu.
    if "smiles3" in df.columns and "x3" in df.columns:
        smi_c3 = df["smiles3"].fillna("").astype(str).tolist()
        x3 = pd.to_numeric(df["x3"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    else:
        smi_c3 = [""] * n
        x3 = np.zeros(n, dtype=np.float32)

    for i, (sh, sd, s3) in enumerate(zip(smi_hba, smi_hbd, smi_c3)):
        p1_hba, p2_hba = get_peoe(sh)
        p1_hbd, p2_hbd = get_peoe(sd)
        p1_c3, p2_c3 = get_peoe(s3) if x3[i] > 0 else (0.0, 0.0)
        out[i, 0] = p1_hba
        out[i, 1] = p2_hba
        out[i, 2] = p1_hbd
        out[i, 3] = p2_hbd
        out[i, 4] = x1[i] * p1_hba + x2[i] * p1_hbd + x3[i] * p1_c3
        out[i, 5] = x1[i] * p2_hba + x2[i] * p2_hbd + x3[i] * p2_c3

    return out


def save_predictions(
    df: pd.DataFrame,
    y_true_model: np.ndarray,
    y_pred_model: np.ndarray,
    transform: str,
    path: Path,
) -> None:
    output = df.copy()
    output["y_true_model_space"] = y_true_model
    output["y_pred_model_space"] = y_pred_model
    output["y_true_original_space"] = inverse_transform_target(y_true_model, transform)
    output["y_pred_original_space"] = inverse_transform_target(y_pred_model, transform)
    ensure_dir(path.parent)
    output.to_csv(path, index=False)


def _safe_unit_norm(matrix: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    norm[norm == 0.0] = 1.0
    return matrix / norm


def attach_domain_confidence(
    candidate_df: pd.DataFrame,
    train_df: pd.DataFrame,
    *,
    n_bits: int = 2048,
    radius: int = 2,
    include_rdkit_descriptors: bool = False,
    include_advanced_mixture_features: bool = False,
    include_role_aware: bool = True,
    include_family_features: bool = False,
) -> pd.DataFrame:
    if candidate_df.empty:
        out = candidate_df.copy()
        out["domain_confidence"] = []
        out["chemistry_similarity"] = []
        out["composition_similarity"] = []
        out["temperature_similarity"] = []
        out["nearest_train_system"] = []
        return out

    candidate_work = add_regime_columns(candidate_df)
    train_work = add_regime_columns(train_df)
    cand_X = build_feature_matrix(
        candidate_work,
        n_bits=n_bits,
        radius=radius,
        include_rdkit_descriptors=include_rdkit_descriptors,
        include_advanced_mixture_features=include_advanced_mixture_features,
        include_role_aware=include_role_aware,
        include_family_features=include_family_features,
    )
    train_X = build_feature_matrix(
        train_work,
        n_bits=n_bits,
        radius=radius,
        include_rdkit_descriptors=include_rdkit_descriptors,
        include_advanced_mixture_features=include_advanced_mixture_features,
        include_role_aware=include_role_aware,
        include_family_features=include_family_features,
    )
    fp_slice = slice(n_bits * 3, n_bits * 4)
    cand_fp = _safe_unit_norm(cand_X[:, fp_slice])
    train_fp = _safe_unit_norm(train_X[:, fp_slice])
    train_frac = train_work[["x1", "x2", "x3"]].fillna(0.0).to_numpy(dtype=float)
    cand_frac = candidate_work[["x1", "x2", "x3"]].fillna(0.0).to_numpy(dtype=float)
    train_temp = pd.to_numeric(train_work["temperature_k"], errors="coerce").fillna(298.15).to_numpy(dtype=float)
    cand_temp = pd.to_numeric(candidate_work["temperature_k"], errors="coerce").fillna(298.15).to_numpy(dtype=float)
    train_regime = train_work["regime"].astype(str).to_numpy()
    train_systems = []
    for row in train_work[REGIME_COMPONENT_COLS].itertuples(index=False):
        comps = [str(v).strip() for v in row if str(v).strip()]
        train_systems.append(" | ".join(comps))

    records = []
    for i in range(len(candidate_work)):
        same_regime_idx = np.where(train_regime == str(candidate_work.iloc[i]["regime"]))[0]
        idx_pool = same_regime_idx if len(same_regime_idx) else np.arange(len(train_work))
        chem_sims = np.clip(train_fp[idx_pool] @ cand_fp[i], 0.0, 1.0)
        frac_dist = np.linalg.norm(train_frac[idx_pool] - cand_frac[i], axis=1)
        comp_sims = 1.0 - np.clip(frac_dist / np.sqrt(3.0), 0.0, 1.0)
        temp_sims = 1.0 - np.clip(np.abs(train_temp[idx_pool] - cand_temp[i]) / 100.0, 0.0, 1.0)
        total = 0.65 * chem_sims + 0.25 * comp_sims + 0.10 * temp_sims
        best_local = int(np.argmax(total))
        best_idx = int(idx_pool[best_local])
        records.append(
            {
                "domain_confidence": float(total[best_local]),
                "chemistry_similarity": float(chem_sims[best_local]),
                "composition_similarity": float(comp_sims[best_local]),
                "temperature_similarity": float(temp_sims[best_local]),
                "nearest_train_system": train_systems[best_idx],
            }
        )
    confidence_df = pd.DataFrame(records, index=candidate_df.index)
    return pd.concat([candidate_df.reset_index(drop=True), confidence_df.reset_index(drop=True)], axis=1)
