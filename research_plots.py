# research_plots.py
import os
import json
import numpy as np
import matplotlib.pyplot as plt


METRICS_JSON = "results/metrics_report.json"


def _load_metrics():
    if not os.path.exists(METRICS_JSON):
        return None

    with open(METRICS_JSON, "r") as f:
        data = json.load(f)

    # Keep a stable attack order if possible
    ordered = []
    for key in ["NNG", "White Noise", "FGSM"]:
        if key in data:
            ordered.append((key, data[key]))
    # Add any others that might exist
    for k, v in data.items():
        if all(k != name for name, _ in ordered):
            ordered.append((k, v))

    if not ordered:
        return None

    return ordered


def plot_metrics():
    """Generate WER, PESQ, and SNR plots across attacks."""
    loaded = _load_metrics()
    if loaded is None:
        raise FileNotFoundError("No metrics found in results/metrics_report.json.")

    attacks = [name for name, _ in loaded]
    WER = [float(m["WER"]) for _, m in loaded]
    PESQ = [float(m["PESQ"]) for _, m in loaded]
    SNR = [float(m["SNR"]) for _, m in loaded]

    os.makedirs("results", exist_ok=True)

    # WER bar chart
    plt.figure(figsize=(6, 4))
    plt.bar(attacks, WER)
    plt.title("Word Error Rate (WER) across attacks")
    plt.ylabel("WER (higher → more mismatch)")
    plt.tight_layout()
    plt.savefig("results/plot_wer.png", bbox_inches="tight")
    plt.close()

    # PESQ bar chart
    plt.figure(figsize=(6, 4))
    plt.bar(attacks, PESQ)
    plt.title("Speech Quality (PESQ) across attacks")
    plt.ylabel("PESQ (higher → better quality)")
    plt.tight_layout()
    plt.savefig("results/plot_pesq.png", bbox_inches="tight")
    plt.close()

    # Trade-off: SNR vs WER (scatter + line)
    plt.figure(figsize=(6, 4))
    plt.plot(SNR, WER, marker="o")
    for i, a in enumerate(attacks):
        plt.text(SNR[i], WER[i], a)
    plt.title("Privacy–Utility Tradeoff: SNR vs WER")
    plt.xlabel("SNR (dB) — higher means cleaner audio")
    plt.ylabel("WER — higher means more ASR confusion")
    plt.tight_layout()
    plt.savefig("results/plot_tradeoff.png", bbox_inches="tight")
    plt.close()

    print("Saved research plots to results/plot_*.png")


def compare_attacks_table_and_graph():
    """
    Build a simple text table + a grouped bar chart comparing
    WER, PESQ, and SNR across attacks.

    Returns:
        (table_path, graph_path) or None if no metrics.
    """
    loaded = _load_metrics()
    if loaded is None:
        return None

    os.makedirs("results", exist_ok=True)

    attacks = [name for name, _ in loaded]
    WER = [float(m["WER"]) for _, m in loaded]
    PESQ = [float(m["PESQ"]) for _, m in loaded]
    SNR = [float(m["SNR"]) for _, m in loaded]

    # ---------- 1) Write a plain-text table ----------
    table_path = "results/attacks_comparison.txt"
    lines = []
    header = f"{'Attack':<15} {'WER':>8} {'PESQ':>8} {'SNR(dB)':>10}"
    lines.append(header)
    lines.append("-" * len(header))
    for name, w, p, s in zip(attacks, WER, PESQ, SNR):
        lines.append(f"{name:<15} {w:8.3f} {p:8.3f} {s:10.2f}")

    with open(table_path, "w") as f:
        f.write("\n".join(lines))

    # ---------- 2) Grouped bar chart ----------
    x = np.arange(len(attacks))
    width = 0.25

    plt.figure(figsize=(7, 4))
    plt.bar(x - width, WER, width, label="WER")
    plt.bar(x, PESQ, width, label="PESQ")
    plt.bar(x + width, SNR, width, label="SNR (dB)")

    plt.xticks(x, attacks)
    plt.title("Attack Comparison: WER, PESQ, SNR")
    plt.ylabel("Metric value")
    plt.legend()
    plt.tight_layout()

    graph_path = "results/attacks_comparison.png"
    plt.savefig(graph_path, bbox_inches="tight")
    plt.close()

    print(f"Saved comparison table → {table_path}")
    print(f"Saved comparison graph → {graph_path}")

    return table_path, graph_path
