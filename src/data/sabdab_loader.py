"""
SAbDab data loader.
Downloads PDB files from RCSB and parses real Cα coordinates + residue sequences
for 4D flow matching training. No more random placeholder data.
"""

import os
import csv
import json
import time
import requests
import numpy as np
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

import biotite.structure.io.pdb as pdb_io
import biotite.structure as struc

SABDAB_SUMMARY_URL = "https://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/summary/all/"
RCSB_PDB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"

# 3-letter to 1-letter amino acid codes
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# 1-letter code to integer index (0 = unknown / padding)
AA_TO_IDX = {aa: i + 1 for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}


# ── Download helpers ────────────────────────────────────────────────────────────

def download_sabdab_summary(save_dir: str = "data/sabdab") -> str:
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    out_path = os.path.join(save_dir, "sabdab_summary_all.tsv")
    if os.path.exists(out_path):
        print(f"SAbDab summary already exists at {out_path}")
        return out_path
    print("Downloading SAbDab summary (~8MB)...")
    r = requests.get(SABDAB_SUMMARY_URL, timeout=60)
    r.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(r.content)
    print(f"Saved to {out_path}")
    return out_path


def _download_one_pdb(pdb_id: str, pdb_dir: str, retries: int = 2) -> Optional[str]:
    """Download a single PDB file. Returns filepath on success, None on failure."""
    pdb_id = pdb_id.lower()
    filepath = os.path.join(pdb_dir, f"{pdb_id}.pdb")
    if os.path.exists(filepath):
        return filepath
    url = RCSB_PDB_URL.format(pdb_id=pdb_id.upper())
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                with open(filepath, "wb") as f:
                    f.write(r.content)
                return filepath
        except requests.RequestException:
            if attempt < retries - 1:
                time.sleep(1)
    return None


def download_pdb_batch(
    entries: list[dict],
    pdb_dir: str,
    max_workers: int = 8,
    limit: Optional[int] = None,
) -> list[dict]:
    """
    Download PDB files for a list of SAbDab entries in parallel.
    Returns the subset of entries for which download succeeded.
    """
    Path(pdb_dir).mkdir(parents=True, exist_ok=True)
    targets = entries[:limit] if limit else entries

    # Skip already-downloaded
    to_download = [e for e in targets
                   if not os.path.exists(os.path.join(pdb_dir, f"{e['pdb'].lower()}.pdb"))]

    if to_download:
        print(f"Downloading {len(to_download)} PDB files "
              f"({len(targets) - len(to_download)} already cached)...")
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_download_one_pdb, e["pdb"], pdb_dir): e
                       for e in to_download}
            for fut in tqdm(as_completed(futures), total=len(futures), unit="pdb"):
                pass  # progress tracked by tqdm

    # Return entries whose PDB file now exists
    good = [e for e in targets
            if os.path.exists(os.path.join(pdb_dir, f"{e['pdb'].lower()}.pdb"))]
    print(f"Available for training: {len(good)}/{len(targets)} structures")
    return good


# ── PDB parsing ─────────────────────────────────────────────────────────────────

def parse_antibody_ca(
    filepath: str,
    hchain: str,
    lchain: str,
    max_residues: int = 150,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Parse a PDB file and extract Cα coordinates, residue indices, and B-factors
    for H+L chains, padded to max_residues.

    B-factors are per-structure normalized to [0, 1] so the model learns
    *relative* flexibility (which residues move more than average within this
    antibody), not absolute crystallographic temperature factors.

    Returns (coords [N,3], res_idx [N], b_factors [N]) or None on failure.
    """
    try:
        pdb_file = pdb_io.PDBFile.read(filepath)
        structure = pdb_io.get_structure(pdb_file, model=1, extra_fields=["b_factor"])
        if hasattr(structure, 'stack_depth'):
            structure = structure[0]

        aa_mask = struc.filter_amino_acids(structure)
        ca_mask = structure.atom_name == "CA"
        ca_atoms = structure[aa_mask & ca_mask]

        coords_list = []
        res_idx_list = []
        bfactor_list = []

        for chain_id in [hchain, lchain]:
            for chain_try in [chain_id, chain_id.upper(), chain_id.lower()]:
                chain_atoms = ca_atoms[ca_atoms.chain_id == chain_try]
                if len(chain_atoms) > 0:
                    coords_list.append(chain_atoms.coord.astype(np.float32))
                    bfactor_list.append(chain_atoms.b_factor.astype(np.float32))
                    for res_name in chain_atoms.res_name:
                        one_letter = THREE_TO_ONE.get(res_name, "X")
                        res_idx_list.append(AA_TO_IDX.get(one_letter, 0))
                    break

        if not coords_list:
            return None

        coords = np.concatenate(coords_list, axis=0)
        residue_idx = np.array(res_idx_list, dtype=np.int64)
        b_factors = np.concatenate(bfactor_list, axis=0)

        n = len(coords)
        if n == 0:
            return None

        # Per-structure normalize B-factors to [0,1] — relative flexibility signal
        b_min, b_max = b_factors.min(), b_factors.max()
        b_factors = (b_factors - b_min) / (b_max - b_min + 1e-6)

        if n > max_residues:
            coords = coords[:max_residues]
            residue_idx = residue_idx[:max_residues]
            b_factors = b_factors[:max_residues]
            n = max_residues

        if n < max_residues:
            pad = max_residues - n
            coords = np.vstack([coords, np.zeros((pad, 3), dtype=np.float32)])
            residue_idx = np.concatenate([residue_idx, np.zeros(pad, dtype=np.int64)])
            b_factors = np.concatenate([b_factors, np.zeros(pad, dtype=np.float32)])

        return coords, residue_idx, b_factors

    except Exception:
        return None


# ── SAbDab filtering ────────────────────────────────────────────────────────────

def filter_sabdab_entries(
    summary_path: str,
    resolution_cutoff: float = 3.0,
    require_paired: bool = True,
    max_entries: Optional[int] = None,
) -> list[dict]:
    entries = []
    with open(summary_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                res = float(row.get("resolution", "99"))
            except ValueError:
                continue
            if res > resolution_cutoff:
                continue
            if require_paired and (not row.get("Hchain") or not row.get("Lchain")):
                continue
            entries.append({
                "pdb": row["pdb"],
                "Hchain": row.get("Hchain", ""),
                "Lchain": row.get("Lchain", ""),
                "antigen_chain": row.get("antigen_chain", ""),
                "resolution": res,
            })
            if max_entries and len(entries) >= max_entries:
                break
    print(f"Filtered to {len(entries)} SAbDab entries "
          f"(resolution < {resolution_cutoff}Å, paired={require_paired})")
    return entries


# ── PyTorch Dataset ─────────────────────────────────────────────────────────────

class SAbDabDataset:
    """
    Dataset that returns real Cα coordinates and residue indices from PDB files.
    Each item is one antibody structure's H+L chain concatenated.

    Usage:
        dataset = SAbDabDataset("data/sabdab", max_entries=500)
        coords, residue_idx = dataset[0]
        # coords: [150, 3] float32 — real atom positions in Ångströms
        # residue_idx: [150] int64 — amino acid type (1-20, 0=padding)
    """

    def __init__(
        self,
        data_dir: str = "data/sabdab",
        resolution_cutoff: float = 3.0,
        max_residues: int = 150,
        max_entries: Optional[int] = None,
        max_workers: int = 8,
        download_missing: bool = True,
        anarci_labels_path: Optional[str] = None,
    ):
        self.pdb_dir = os.path.join(data_dir, "pdb_files")
        self.max_residues = max_residues

        summary_path = os.path.join(data_dir, "sabdab_summary_all.tsv")
        if not os.path.exists(summary_path):
            raise FileNotFoundError(
                "SAbDab summary not found. Run: python3 scripts/download_sabdab.py"
            )

        all_entries = filter_sabdab_entries(
            summary_path,
            resolution_cutoff=resolution_cutoff,
            max_entries=max_entries,
        )

        # Acquire PDB files. With download_missing=False (recommended on a paid GPU
        # session) we NEVER hit the network — we train on whatever is already cached,
        # so the expensive GPU never sits idle downloading from RCSB.
        if download_missing:
            self.entries = download_pdb_batch(
                all_entries, self.pdb_dir, max_workers=max_workers
            )
        else:
            self.entries = [
                e for e in all_entries
                if os.path.exists(os.path.join(self.pdb_dir, f"{e['pdb'].lower()}.pdb"))
            ]
            print(f"download_missing=False → using {len(self.entries)}/{len(all_entries)} "
                  f"already-cached structures (no network).")

        # Pre-cache parsed structures for fast training iteration
        print("Parsing PDB files...")
        self._cache: list[Optional[tuple]] = []
        failed = 0
        for entry in tqdm(self.entries, unit="struct"):
            filepath = os.path.join(self.pdb_dir, f"{entry['pdb'].lower()}.pdb")
            result = parse_antibody_ca(
                filepath, entry["Hchain"], entry["Lchain"], max_residues
            )
            self._cache.append(result)
            if result is None:
                failed += 1

        # Remove failed entries
        valid = [(c, e) for c, e in zip(self._cache, self.entries) if c is not None]
        self._cache = [c for c, _ in valid]
        self.entries = [e for _, e in valid]
        print(f"Successfully parsed: {len(self._cache)} structures "
              f"({failed} failed — corrupt/incomplete PDBs skipped)")

        # Compute normalization stats from non-padding residues across all structures
        all_coords = np.stack([c[0] for c in self._cache], axis=0)   # [S, N, 3]
        all_mask   = np.stack([c[1] for c in self._cache], axis=0) != 0  # [S, N]
        flat = all_coords[all_mask]                                   # [M, 3]
        self.coord_mean = flat.mean(axis=0).astype(np.float32)        # [3]
        self.coord_std  = flat.std(axis=0).clip(min=1e-6).astype(np.float32)
        print(f"Coord normalization — mean: {self.coord_mean.round(1)}, "
              f"std: {self.coord_std.round(1)}")

        # IMGT region labels from ANARCI (optional — enables CDR-aware Flow4D training)
        # Labels: 0=pad, 1=FW1, 2=CDR1, 3=FW2, 4=CDR2, 5=FW3, 6=CDR3, 7=FW4
        self._region_cache: list[Optional[np.ndarray]] = [None] * len(self._cache)
        if anarci_labels_path is None:
            default = os.path.join(data_dir, "anarci_imgt_labels.json")
            if os.path.exists(default):
                anarci_labels_path = default
        if anarci_labels_path and os.path.exists(anarci_labels_path):
            with open(anarci_labels_path) as f:
                anarci_raw = json.load(f)
            n_with_labels = 0
            for i, entry in enumerate(self.entries):
                pdb = entry["pdb"].lower()
                if pdb not in anarci_raw:
                    continue
                # Merge H and L chain region maps into a single flat [max_residues] array
                region_arr = np.zeros(max_residues, dtype=np.int64)
                offset = 0
                for chain_id in (entry.get("Hchain"), entry.get("Lchain")):
                    if chain_id and chain_id in anarci_raw[pdb]:
                        rmap = anarci_raw[pdb][chain_id]
                        for seq_idx_str, label in rmap.items():
                            flat_idx = offset + int(seq_idx_str)
                            if flat_idx < max_residues:
                                region_arr[flat_idx] = label
                        # Advance offset by chain length
                        chain_len = max(int(k) for k in rmap.keys()) + 1 if rmap else 0
                        offset += chain_len
                self._region_cache[i] = region_arr
                n_with_labels += 1
            print(f"IMGT region labels loaded for {n_with_labels}/{len(self.entries)} structures")

    def __len__(self) -> int:
        return len(self._cache)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (coords [N,3] float32 normalized, residue_idx [N] int64,
                 region [N] int64, b_factors [N] float32).
        region: IMGT labels (0=pad, 1=FW1…7=FW4); zeros if ANARCI labels unavailable.
        b_factors: per-structure normalized to [0,1]; zeros for padding residues.
        """
        coords, res_idx, b_factors = self._cache[idx]
        coords_norm = (coords - self.coord_mean) / self.coord_std
        region = self._region_cache[idx]
        if region is None:
            region = np.zeros(self.max_residues, dtype=np.int64)
        return coords_norm.astype(np.float32), res_idx, region, b_factors

    def denormalize(self, coords: np.ndarray) -> np.ndarray:
        """Convert normalized coordinates back to real Ångström space."""
        return coords * self.coord_std + self.coord_mean
