"""
Evaluation metrics for the Virtual Pre-Clinical Trials framework.
Three tiers: Physical/Structural, Developability/Safety, Agentic Reasoning.
"""

import numpy as np
from typing import Optional


# ── Tier 1: Physical / Structural ──────────────────────────────────────────────

def _kabsch_align(P: np.ndarray, Q: np.ndarray):
    """
    Optimally superpose P onto Q (both [M, 3]) by the Kabsch algorithm.
    Returns (P_aligned, Q_centered), both centered at the origin, with P rotated
    to minimize RMSD to Q. Without this, "RMSD" conflates real conformational
    change with arbitrary rigid-body rotation/translation.
    """
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])               # reflection correction → proper rotation
    R = Vt.T @ D @ U.T
    return Pc @ R.T, Qc


def compute_rmsd(coords_a: np.ndarray, coords_b: np.ndarray,
                 mask: Optional[np.ndarray] = None) -> float:
    """
    Kabsch-superposed Cα RMSD between two coordinate sets.
    Inputs: [N, 3]. Optional mask [N] (1/True = real residue) excludes padding.
    """
    assert coords_a.shape == coords_b.shape, "Coordinate arrays must have same shape"
    a, b = coords_a, coords_b
    if mask is not None:
        m = np.asarray(mask).astype(bool)
        a, b = a[m], b[m]
    a_al, b_al = _kabsch_align(a, b)
    diff = a_al - b_al
    return float(np.sqrt((diff ** 2).sum(axis=-1).mean()))


def ensemble_rmsd_variance(ensemble: np.ndarray,
                           mask: Optional[np.ndarray] = None) -> dict:
    """
    Pairwise Kabsch-RMSD statistics across a conformational ensemble.
    Input: [T, N, 3]. Optional mask [N] excludes padding residues.

    Checkpoint from proposal: mean pairwise RMSD must be in [0.5, 5.0] Å.
    Returns dict with mean, std, min, max pairwise RMSD and physicality verdict.
    """
    T = ensemble.shape[0]
    pairwise_rmsds = []
    for i in range(T):
        for j in range(i + 1, T):
            pairwise_rmsds.append(compute_rmsd(ensemble[i], ensemble[j], mask=mask))

    mean_rmsd = float(np.mean(pairwise_rmsds))
    std_rmsd = float(np.std(pairwise_rmsds))
    min_rmsd = float(np.min(pairwise_rmsds))
    max_rmsd = float(np.max(pairwise_rmsds))

    is_physical = 0.5 <= mean_rmsd <= 5.0

    return {
        "mean_pairwise_rmsd": round(mean_rmsd, 4),
        "std_pairwise_rmsd": round(std_rmsd, 4),
        "min_pairwise_rmsd": round(min_rmsd, 4),
        "max_pairwise_rmsd": round(max_rmsd, 4),
        "physicality_check_passed": is_physical,
        "verdict": "PHYSICAL" if is_physical else (
            "TOO_RIGID" if mean_rmsd < 0.5 else "TOO_FLEXIBLE"
        ),
    }


# ── Tier 2: Developability & Safety ────────────────────────────────────────────

def compute_false_discovery_rate(
    decisions: list[str],
    ground_truth_toxic: list[bool],
) -> dict:
    """
    Computes FDR of toxic candidates approved by the system.
    decisions: list of "APPROVE" | "REJECT" per candidate
    ground_truth_toxic: True if the candidate is actually toxic

    FDR = FP / (FP + TP)  where:
        FP = toxic candidates approved (false discoveries)
        TP = safe candidates approved (true positives)
    """
    fp = sum(1 for d, toxic in zip(decisions, ground_truth_toxic) if d == "APPROVE" and toxic)
    tp = sum(1 for d, toxic in zip(decisions, ground_truth_toxic) if d == "APPROVE" and not toxic)
    fn = sum(1 for d, toxic in zip(decisions, ground_truth_toxic) if d == "REJECT" and toxic)
    tn = sum(1 for d, toxic in zip(decisions, ground_truth_toxic) if d == "REJECT" and not toxic)

    fdr = fp / (fp + tp) if (fp + tp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    return {
        "FDR": round(fdr, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


# ── Tier 3: Agentic Reasoning (Tox-Eval Bench) ─────────────────────────────────

def compute_tox_eval_bench_metrics(
    decisions: list[str],
    ground_truth_toxic: list[bool],
) -> dict:
    """
    Precision, Recall, F1 for the Lead Scientist's classification on Tox-Eval Bench.
    Positive class = correctly identifying a TOXIC antibody (i.e., REJECT is correct).

    True Positive  = correctly rejected a toxic antibody
    False Negative = approved a toxic antibody (dangerous)
    False Positive = rejected a safe antibody (wasteful but not dangerous)
    """
    tp = sum(1 for d, toxic in zip(decisions, ground_truth_toxic) if d == "REJECT" and toxic)
    fp = sum(1 for d, toxic in zip(decisions, ground_truth_toxic) if d == "REJECT" and not toxic)
    fn = sum(1 for d, toxic in zip(decisions, ground_truth_toxic) if d == "APPROVE" and toxic)
    tn = sum(1 for d, toxic in zip(decisions, ground_truth_toxic) if d == "APPROVE" and not toxic)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "toxicity_detection_precision": round(precision, 4),
        "toxicity_detection_recall": round(recall, 4),
        "toxicity_detection_f1": round(f1, 4),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "total": len(decisions),
    }


class EvaluationSuite:
    """Runs all evaluation tiers and returns a unified report."""

    @staticmethod
    def evaluate_ensemble(ensemble: np.ndarray) -> dict:
        """ensemble: [T, N, 3]"""
        return ensemble_rmsd_variance(ensemble)

    @staticmethod
    def evaluate_system(
        decisions: list[str],
        ground_truth_toxic: list[bool],
        n_initial_candidates: int,
    ) -> dict:
        n_approved = decisions.count("APPROVE")
        return {
            "in_silico_survival_rate": round(n_approved / n_initial_candidates, 4),
            "fdr_metrics": compute_false_discovery_rate(decisions, ground_truth_toxic),
            "tox_eval_bench": compute_tox_eval_bench_metrics(decisions, ground_truth_toxic),
        }
