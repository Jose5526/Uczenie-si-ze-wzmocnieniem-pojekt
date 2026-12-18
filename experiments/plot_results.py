import argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import RESULTS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("map")
    args = p.parse_args()
    d = RESULTS / args.map
    rows = []
    base_path = d / "baselines.csv"
    if base_path.exists():
        b = pd.read_csv(base_path)
        for name, g in b.groupby("agent", sort=False):
            rows.append(summary(name, g))
    q_path = d / "qlearning_log.csv"
    if q_path.exists():
        q = pd.read_csv(q_path)
        ev = q[q["mode"] == "ewaluacja"]
        if len(ev):
            rows.append(summary("Q-learning (ewaluacja)", ev))
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        tr = q[q["mode"] == "trening"]
        for frame, label, style in (
            (tr, "trening (eps-greedy)", "-"),
            (ev, "ewaluacja (zachłannie)", "o-"),
        ):
            if len(frame):
                ax[0].plot(
                    frame["episode"],
                    frame["return"],
                    style,
                    alpha=0.4 if style == "-" else 1,
                    label=label,
                )
                ax[1].plot(
                    frame["episode"],
                    frame["progress_frac"] * 100,
                    style,
                    alpha=0.4 if style == "-" else 1,
                    label=label,
                )
        if len(tr) >= 5:
            ax[0].plot(
                tr["episode"], tr["return"].rolling(5).mean(), "k-", label="trening, średnia z 5"
            )
            ax[1].plot(
                tr["episode"],
                (tr["progress_frac"] * 100).rolling(5).mean(),
                "k-",
                label="trening, średnia z 5",
            )
        ax[0].set(
            xlabel="Epizod", ylabel="Zwrot (suma nagród)", title="Zwrot w kolejnych epizodach"
        )
        ax[1].set(
            xlabel="Epizod", ylabel="Postęp na trasie [%]", title="Postęp w kolejnych epizodach"
        )
        for a in ax:
            a.grid(alpha=0.3)
            a.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(d / "learning_curve.png", dpi=150)
        plt.close(fig)
    if rows:
        s = pd.DataFrame(rows)
        s.to_csv(d / "summary.csv", index=False)
        print(s.to_string(index=False))
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.bar(s["agent"], s["postęp_śr_%"], yerr=s["postęp_std_%"], capsize=4, color="#2a7f8f")
        ax.set(ylabel="Średni postęp na trasie [%]", title="Porównanie agentów", ylim=(0, 105))
        ax.grid(axis="y", alpha=0.3)
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
        fig.tight_layout()
        fig.savefig(d / "baselines.png", dpi=150)
        plt.close(fig)
    print(f"Wykresy i podsumowanie w {d}")


def summary(name, g):
    fin = g[g["finished"]]
    return {
        "agent": name,
        "epizody": len(g),
        "ukończone_%": round(100 * g["finished"].mean(), 1),
        "postęp_śr_%": round(100 * g["progress_frac"].mean(), 1),
        "postęp_std_%": round(100 * g["progress_frac"].std(ddof=0), 1),
        "zwrot_śr": round(g["return"].mean(), 1),
        "czas_mety_śr_s": round(fin["race_time_s"].mean(), 2) if len(fin) else None,
        "kolizje_śr": round(g["collisions"].mean(), 2),
    }


if __name__ == "__main__":
    main()
