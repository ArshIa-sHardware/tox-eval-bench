"""
Script: Download SAbDab summary and filter for training entries.
Run: python scripts/download_sabdab.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.sabdab_loader import download_sabdab_summary, filter_sabdab_entries

if __name__ == "__main__":
    summary_path = download_sabdab_summary("data/sabdab")
    entries = filter_sabdab_entries(
        summary_path,
        resolution_cutoff=3.0,
        require_paired=True,
    )
    print(f"\nReady: {len(entries)} training structures available.")
    print("Sample entry:", entries[0] if entries else "None")
