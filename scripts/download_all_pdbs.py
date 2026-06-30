"""
Background script: Download ALL 12,763 SAbDab PDB files.
Run this whenever your computer is idle — it resumes automatically
from where it left off (already-downloaded files are skipped).

Usage:
    python3 scripts/download_all_pdbs.py

This is required before running the full 10,000-candidate experiment.
Progress is saved automatically — safe to stop and restart anytime.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.sabdab_loader import filter_sabdab_entries, download_pdb_batch

if __name__ == "__main__":
    summary_path = "data/sabdab/sabdab_summary_all.tsv"
    pdb_dir = "data/sabdab/pdb_files"

    print("Loading SAbDab entry list...")
    entries = filter_sabdab_entries(summary_path, resolution_cutoff=3.0, require_paired=True)

    already = sum(
        1 for e in entries
        if os.path.exists(os.path.join(pdb_dir, f"{e['pdb'].lower()}.pdb"))
    )
    print(f"Already downloaded: {already}/{len(entries)}")
    print(f"Remaining: {len(entries) - already}")
    print("Starting download (safe to stop and restart)...\n")

    good = download_pdb_batch(entries, pdb_dir, max_workers=8, limit=None)
    print(f"\nDone. {len(good)}/{len(entries)} structures available for full training.")
