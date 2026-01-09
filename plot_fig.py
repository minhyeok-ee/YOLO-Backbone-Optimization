# plot_paper_figs.py
# - No legend on the two scatter figures
# - Direct labels near mean points: model name ONLY
# - Heatmap uses pastel colormap with capped darkness (max ~ 2/3 intensity)

import os
import csv
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# =========================
# Global style (paper-ready)
# =========================
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

DEFAULT_CSV = os.path.join("eval_logs", "metrics_runs.csv")
DEFAULT_OUT = os.path.join("eval_logs", "figs_paper")

MODEL_MAP = {
    "resnet50": "YOLOv11M",
    "mobilenetv3_small": "YOLOv11M-MN",
    "shufflenetv2_x1_0": "YOLOv11M-Shuffle",
}
BACKBONES = list(MODEL_MAP.keys())


def read_csv(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            bb = r["backbone"].strip()
            if bb not in BACKBONES:
                continue
            fl = (r.get("flops_optional", "") or "").strip()

            rows.append({
                "epoch": int(r["epoch"]),
                "model": MODEL_MAP[bb],
                "repeat": int(r["repeat_id"]),
                "AP": float(r["AP@0.5"]),
                "time": float(r["speed_ms/img"]),
                "params_m": int(r["params"]) / 1e6,                 # Millions
                "gmacs": (float(fl) / 1e9) if fl != "" else np.nan,  # GMacs
            })

    df = pd.DataFrame(rows)
    df["model"] = pd.Categorical(
        df["model"],
        categories=[MODEL_MAP[b] for b in BACKBONES],
        ordered=True
    )
    return df


def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)


def save_fig(out_dir: str, fname: str):
    path = os.path.join(out_dir, fname)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")


def _spread_text_offsets(n: int):
    # simple offsets to reduce overlap
    base = [8, -10, 10, -12, 6, -8, 12, -14]
    return [base[i % len(base)] for i in range(n)]


from matplotlib.colors import LinearSegmentedColormap

def make_pastel_cmap():
    """
    Pastel colormap with:
      - non-white minimum (still tinted)
      - deeper maximum for clearer separation
    """
    # 최소 색(아주 연한 파스텔 블루, 완전 흰색 아님)
    start_color = "#e6f3fb"
    # 최대 색(파스텔 유지하면서 더 진하게)
    end_color   = "#4e92c3"
    return LinearSegmentedColormap.from_list("pastel_blue_stronger", [start_color, end_color])

# =========================
# Fig.1 Normalized Heatmap
# - Pastel colormap with capped darkness
# =========================
def fig_heatmap(df: pd.DataFrame, out_dir: str, epoch: int):
    # === aggregate (epoch 기준 평균) ===
    d = df[df["epoch"] == epoch].groupby("model").mean(numeric_only=True)

    raw = pd.DataFrame({
        "AP@0.5": d["AP"],
        "Inference Time": d["time"],
        "FLOPs (GMacs)": d["gmacs"],
        "Params (M)": d["params_m"],
    })

    # === min-max normalization helper ===
    def minmax(s: pd.Series) -> pd.Series:
        s = s.astype(float)
        mask = s.notna()
        if mask.sum() <= 1:
            return pd.Series(np.nan, index=s.index)
        mn, mx = s[mask].min(), s[mask].max()
        if mx == mn:
            out = pd.Series(np.nan, index=s.index)
            out[mask] = 0.0
            return out
        out = pd.Series(np.nan, index=s.index)
        out[mask] = (s[mask] - mn) / (mx - mn)
        return out

    # === normalized values (higher = better) ===
    norm = raw.copy()
    norm["AP@0.5"] = minmax(raw["AP@0.5"])
    for c in ["Inference Time", "FLOPs (GMacs)", "Params (M)"]:
        norm[c] = 1 - minmax(raw[c])

    # === gamma correction for better contrast ===
    gamma = 0.85
    norm_show = norm ** gamma

    # === annotation text: raw value + (normalized) ===
    ann = raw.copy()
    for col in ann.columns:
        if col == "AP@0.5":
            ann[col] = [
                f"{rv:.3f}\n({nv:.2f})"
                for rv, nv in zip(raw[col].values, norm[col].values)
            ]
        elif col == "Inference Time":
            ann[col] = [
                f"{rv:.1f}\n({nv:.2f})"
                for rv, nv in zip(raw[col].values, norm[col].values)
            ]
        else:
            ann[col] = [
                f"{rv:.3f}\n({nv:.2f})"
                for rv, nv in zip(raw[col].values, norm[col].values)
            ]

    # === heatmap ===
    cmap = make_pastel_cmap()

    plt.figure(figsize=(9.2, 3.8))
    ax = sns.heatmap(
        norm_show,
        annot=ann,
        fmt="",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Normalized (higher is better)"},
        linewidths=0.6,
        linecolor="white",
        annot_kws={"fontsize": 11}
    )

    ax.set_title(f"Normalized Metric Heatmap (Epoch {epoch})")
    ax.set_ylabel("")
    ax.set_xlabel("")

    # remove spines for cleaner paper look
    for spine in ax.spines.values():
        spine.set_visible(False)

    save_fig(out_dir, f"fig_heatmap_epoch{epoch}.png")


# =========================
# Fig.2 Trade-off Scatter (mAP vs time)
# - NO legend
# - Runs: small translucent dots
# - Mean: quiet black dot
# - Label: model name ONLY
# =========================
def fig_tradeoff(df: pd.DataFrame, out_dir: str, epoch: int):
    d = df[df["epoch"] == epoch].copy()

    plt.figure(figsize=(7.8, 5.2))
    ax = plt.gca()

    sns.scatterplot(
        data=d,
        x="time",
        y="AP",
        hue="model",
        s=32,
        alpha=0.35,
        edgecolor=None,
        legend=False,
        ax=ax
    )

    cent = d.groupby("model").mean(numeric_only=True).reset_index()
    sns.scatterplot(
        data=cent,
        x="time",
        y="AP",
        color="black",
        s=38,
        edgecolor="black",
        linewidth=0.5,
        legend=False,
        zorder=5,
        ax=ax
    )

    offsets = _spread_text_offsets(len(cent))
    for i, r in cent.iterrows():
        ax.annotate(
            f"{r['model']}",
            (r["time"], r["AP"]),
            textcoords="offset points",
            xytext=(6, offsets[i]),
            ha="left",
            va="center",
            fontsize=9,
            color="black",
        )

    ax.set_title(f"Trade-off: AP@0.5 vs Inference Time (Epoch {epoch})")
    ax.set_xlabel("Inference Time (ms/img)")
    ax.set_ylabel("AP@0.5")

    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax.grid(True, which="major", linestyle="--", alpha=0.35)
    ax.grid(True, which="minor", linestyle="--", alpha=0.18)

    save_fig(out_dir, f"fig_tradeoff_epoch{epoch}.png")


# =========================
# Fig.3 mAP vs Params
# - NO legend
# - Runs: small translucent dots with manual x-jitter
# - Mean: quiet black dot
# - Label: model name ONLY
# - Full grid (minor ticks)
# =========================
def fig_map_vs_params(df: pd.DataFrame, out_dir: str, epoch: int):
    d = df[df["epoch"] == epoch].copy()

    plt.figure(figsize=(7.8, 5.2))
    ax = plt.gca()

    # manual x-jitter since params are constant per model
    rng = np.random.default_rng(7)
    params_by_model = d.groupby("model")["params_m"].mean().to_dict()

    d["params_j"] = d.apply(
        lambda r: float(r["params_m"]) + rng.normal(0, 0.12),
        axis=1
    )

    sns.scatterplot(
        data=d,
        x="params_j",
        y="AP",
        hue="model",
        s=34,
        alpha=0.35,
        edgecolor=None,
        legend=False,
        ax=ax
    )

    cent = d.groupby("model").mean(numeric_only=True).reset_index()
    cent["params_true"] = cent["model"].map(params_by_model)

    sns.scatterplot(
        data=cent,
        x="params_true",
        y="AP",
        color="black",
        s=38,
        edgecolor="black",
        linewidth=0.5,
        legend=False,
        zorder=5,
        ax=ax
    )

    offsets = _spread_text_offsets(len(cent))
    for i, r in cent.iterrows():
        ax.annotate(
            f"{r['model']}",
            (r["params_true"], r["AP"]),
            textcoords="offset points",
            xytext=(6, offsets[i]),
            ha="left",
            va="center",
            fontsize=9,
            color="black",
        )

    # x-ticks: show only the three true param positions (short)
    xticks = sorted(list(set(round(v, 6) for v in params_by_model.values())))
    ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))

    # margin
    xmin = min(xticks) - 1.0
    xmax = max(xticks) + 2.0
    ax.set_xlim(xmin, xmax)

    # full grid via minor ticks
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(2.0))
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax.grid(True, which="major", linestyle="--", alpha=0.35)
    ax.grid(True, which="minor", linestyle="--", alpha=0.18)

    ax.set_title(f"AP@0.5 vs Parameters (Epoch {epoch})")
    ax.set_xlabel("Parameters (Millions)")
    ax.set_ylabel("AP@0.5")

    save_fig(out_dir, f"fig_map_vs_params_epoch{epoch}.png")


# =========================
# Fig.4 Efficiency Bar
# =========================
def fig_efficiency(df: pd.DataFrame, out_dir: str, epoch: int):
    d = df[df["epoch"] == epoch].groupby("model").mean(numeric_only=True).reset_index()
    d["Efficiency"] = d["AP"] / d["gmacs"]

    plt.figure(figsize=(7.0, 4.6))
    ax = sns.barplot(
        data=d,
        x="model",
        y="Efficiency",
        width=0.45
    )

    for i, r in d.iterrows():
        ax.text(i, r["Efficiency"], f"{r['Efficiency']:.3f}", ha="center", va="bottom", fontsize=10)

    ax.set_title(f"Efficiency Score (AP@0.5 / GMacs, Epoch {epoch})")
    ax.set_ylabel("AP@0.5 per GMac")
    ax.set_xlabel("")

    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    ax.grid(True, which="major", axis="y", linestyle="--", alpha=0.35)
    ax.grid(True, which="minor", axis="y", linestyle="--", alpha=0.18)

    save_fig(out_dir, f"fig_efficiency_epoch{epoch}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--epoch", type=int, default=30)
    args = parser.parse_args()

    ensure_dir(args.out)
    df = read_csv(args.csv)

    fig_heatmap(df, args.out, args.epoch)
    fig_tradeoff(df, args.out, args.epoch)
    fig_map_vs_params(df, args.out, args.epoch)
    fig_efficiency(df, args.out, args.epoch)

    print("[DONE] paper figures generated.")


if __name__ == "__main__":
    main()
