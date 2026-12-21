"""How well confidence matches reality: expected calibration error, Brier score, reliability chart.

"Confidence" is the top product's probability, the number the routing policy compares to its threshold.
A calibrated model that says 0.70 is right about 70% of the time.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

N_BINS = 15


def top_label(proba: np.ndarray, classes: Sequence[str], y_true: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Confidence of the top product, and whether that product was right."""
    idx = proba.argmax(axis=1)
    return proba.max(axis=1), np.asarray(classes)[idx] == np.asarray(y_true)


def reliability(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> list[dict]:
    """Per equal-width confidence bin: how many complaints, mean confidence, and actual accuracy."""
    edges = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = which == b
        rows.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()),
                     "confidence": float(conf[m].mean()) if m.any() else None,
                     "accuracy": float(correct[m].mean()) if m.any() else None})
    return rows


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = N_BINS) -> float:
    """Average gap between confidence and accuracy, weighted by how many complaints fall in each bin."""
    n = len(conf)
    return float(sum(r["n"] / n * abs(r["confidence"] - r["accuracy"]) for r in reliability(conf, correct, n_bins) if r["n"]))


def brier_score(proba: np.ndarray, classes: Sequence[str], y_true: Sequence[str]) -> float:
    """Multi-class Brier score: mean squared error between the probability vector and the true one-hot vector."""
    onehot = (np.asarray(y_true)[:, None] == np.asarray(classes)[None, :]).astype(float)
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def calibration_report(proba: np.ndarray, classes: Sequence[str], y_true: Sequence[str]) -> dict:
    conf, correct = top_label(proba, classes, y_true)
    return {"ece": expected_calibration_error(conf, correct), "brier": brier_score(proba, classes, y_true),
            "accuracy": float(correct.mean()), "mean_confidence": float(conf.mean()),
            "reliability": reliability(conf, correct)}


def reliability_chart(reports: dict[str, dict], path: Path, title: str) -> Path:
    """Reliability diagram: accuracy against confidence per bin, one line per report (e.g. before/after)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, hist) = plt.subplots(2, 1, figsize=(6, 7), height_ratios=[3, 1], sharex=True)
    ax.plot([0, 1], [0, 1], color="#A9BCCB", linestyle="--", linewidth=1, label="Perfect calibration")
    colours = ["#B42318", "#16233A", "#2F6F6A", "#7A4E0C"]
    for (label, rep), colour in zip(reports.items(), colours):
        rows = [r for r in rep["reliability"] if r["n"]]
        ax.plot([r["confidence"] for r in rows], [r["accuracy"] for r in rows], marker="o", color=colour,
                label=f"{label} (ECE {rep['ece']:.3f})")
        hist.bar([(r["lo"] + r["hi"]) / 2 for r in rep["reliability"]], [r["n"] for r in rep["reliability"]],
                 width=1 / N_BINS, alpha=0.45, color=colour, label=label)
    ax.set_ylabel("Share predicted correctly")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", frameon=False)
    hist.set_xlabel("Model confidence (top product)")
    hist.set_ylabel("Complaints")
    hist.legend(frameon=False)
    for a in (ax, hist):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def threshold_chart(report: dict, path: Path) -> Path:
    """Confidence threshold vs share auto-routed and their accuracy (with bootstrap lower bound), chosen point marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, chosen = report["threshold_tradeoff"], report["chosen"]
    t = [r["min_confidence"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, [r["auto_route_share"] for r in rows], color="#46566C", label="Share auto-routed")
    ax.plot(t, [r["auto_route_accuracy"] for r in rows], color="#16233A", label="Accuracy of auto-routed")
    ax.plot(t, [r["auto_route_accuracy_low"] for r in rows], color="#16233A", linestyle=":",
            label="Accuracy, lower end of 95% interval")
    target = report["targets"]["auto_route_accuracy"]
    ax.axhline(target, color="#B42318", linewidth=1, linestyle="--", label=f"Target {target:.0%}")
    ax.axvline(chosen["min_confidence"], color="#2F6F6A", linewidth=1)
    ax.scatter([chosen["min_confidence"]] * 2, [chosen["auto_route_share"], chosen["auto_route_accuracy"]],
               color="#2F6F6A", zorder=3)
    ax.annotate(f"Chosen {chosen['min_confidence']:.2f}: {chosen['auto_route_share']:.0%} auto-routed,\n"
                f"{chosen['auto_route_accuracy']:.1%} right, every product >= "
                f"{report['targets']['min_product_accuracy']:.0%}", (chosen["min_confidence"], chosen["auto_route_share"]),
                xytext=(-10, -6), textcoords="offset points", color="#2F6F6A", fontsize=9, ha="right", va="top")
    overall = next((r for r in rows if r["auto_route_accuracy_low"] >= target), None)
    if overall and overall["min_confidence"] < chosen["min_confidence"]:
        ax.axvline(overall["min_confidence"], color="#7A4E0C", linewidth=1, linestyle=":")
        ax.annotate(f"{target:.0%} overall alone: {overall['min_confidence']:.2f},\n"
                    f"{overall['auto_route_share']:.0%} auto-routed", (overall["min_confidence"], 0.08),
                    xytext=(-6, 0), textcoords="offset points", color="#7A4E0C", fontsize=9, ha="right")
    ax.set_xlabel("Confidence threshold (calibrated)")
    ax.set_ylabel("Share of complaints")
    ax.set_ylim(0, 1.02)
    ax.set_title("Validation, second half: risk flags on")
    ax.legend(loc="center left", bbox_to_anchor=(0, 0.72), frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
