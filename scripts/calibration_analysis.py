"""
Calibration & ablation analysis for the agent framework.

Consumes agent_assessment_*.json outputs (full / no_caveat / single variants) and
reports, per variant:
  - accuracy, AUC (discrimination)
  - Brier score, Expected Calibration Error (calibration)
  - mean confidence on correct vs incorrect calls (honest uncertainty)

This is the agent-framework contribution: not a better predictor (the signal ceiling
is fixed by the features), but whether multi-agent + confound-aware prompting yields
better-CALIBRATED, more honestly-uncertain safety assessments.
"""
import json, glob, sys
from pathlib import Path
import numpy as np

DATA = Path(__file__).parent.parent / "data" / "tox_eval_bench"
CONF_MAP = {"low": 0.33, "medium": 0.66, "high": 1.0}


def brier(y, p):
    return float(np.mean((np.array(p) - np.array(y)) ** 2))


def ece(y, p, bins=5):
    y, p = np.array(y), np.array(p)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.sum() == 0:
            continue
        e += (m.sum() / len(p)) * abs(p[m].mean() - y[m].mean())
    return float(e)


def analyze(path):
    stats = json.load(open(path))
    rows = [r for r in stats["results"] if r.get("true_label") and r.get("predicted_label")]
    if not rows:
        return None
    y = [1 if r["true_label"] == "FAERS-signal-confirmed" else 0 for r in rows]
    p = [float(r.get("toxicity_probability", 0.5)) for r in rows]
    pred = [1 if r["predicted_label"] == "FAERS-signal-confirmed" else 0 for r in rows]
    correct = [int(a == b) for a, b in zip(y, pred)]
    conf = [CONF_MAP.get(str(r.get("confidence", "")).lower(), 0.5) for r in rows]

    acc = np.mean(correct)
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y, p) if len(set(y)) == 2 else None
    except Exception:
        auc = None
    conf_correct = np.mean([c for c, ok in zip(conf, correct) if ok]) if any(correct) else None
    conf_wrong = np.mean([c for c, ok in zip(conf, correct) if not ok]) if not all(correct) else None
    return {
        "variant": stats.get("variant", Path(path).stem),
        "n": len(rows), "accuracy": acc, "auc": auc,
        "brier": brier(y, p), "ece": ece(y, p),
        "mean_conf_when_correct": conf_correct,
        "mean_conf_when_wrong": conf_wrong,
    }


def main():
    files = sorted(glob.glob(str(DATA / "agent_assessment_*.json")))
    if not files:
        print("No agent_assessment_*.json found. Run run_assessment.py first (needs API key).")
        print("Variants to run for the full ablation:")
        print("  python experiments/phase2_agents/run_assessment.py --variant full")
        print("  python experiments/phase2_agents/run_assessment.py --variant no_caveat")
        print("  python experiments/phase2_agents/run_assessment.py --variant single")
        sys.exit(0)
    print(f"{'variant':22s} {'n':>3s} {'acc':>5s} {'auc':>5s} {'brier':>6s} {'ECE':>5s} "
          f"{'conf|correct':>12s} {'conf|wrong':>10s}")
    print("-" * 78)
    out = []
    for f in files:
        r = analyze(f)
        if not r:
            continue
        out.append(r)
        cc = f"{r['mean_conf_when_correct']:.2f}" if r['mean_conf_when_correct'] is not None else "  - "
        cw = f"{r['mean_conf_when_wrong']:.2f}" if r['mean_conf_when_wrong'] is not None else "  - "
        au = f"{r['auc']:.3f}" if r['auc'] is not None else "  -  "
        print(f"{r['variant']:22s} {r['n']:>3d} {r['accuracy']:.2f} {au:>5s} "
              f"{r['brier']:.3f} {r['ece']:.3f} {cc:>12s} {cw:>10s}")
    json.dump(out, open(DATA / "calibration_summary.json", "w"), indent=2)
    print("\nKey reads:")
    print("  - Lower Brier/ECE = better calibrated.")
    print("  - confound-aware (full) should be better calibrated than no_caveat.")
    print("  - conf|correct > conf|wrong = honest uncertainty (confident when right).")


if __name__ == "__main__":
    main()
