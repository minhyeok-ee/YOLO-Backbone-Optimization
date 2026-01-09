import os
import csv
import numpy as np
import matplotlib.pyplot as plt

CSV_PATH = os.path.join("eval_logs", "metrics_runs.csv")
OUT_DIR = os.path.join("eval_logs", "figs")
os.makedirs(OUT_DIR, exist_ok=True)

EPOCHS = [10, 20, 30]

# backbone key (log) -> paper name
MODEL_MAP = {
    "resnet50": "YOLOv11M",
    "mobilenetv3_small": "YOLOv11M-MN",
    "shufflenetv2_x1_0": "YOLOv11M-Shuffle",
}

BACKBONES = list(MODEL_MAP.keys())


def _safe_float(x):
    x = (x or "").strip()
    if x == "":
        return None
    return float(x)


def read_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({
                "epoch": int(r["epoch"]),
                "backbone": r["backbone"].strip(),
                "repeat_id": int(r["repeat_id"]),
                "ap50": float(r["AP@0.5"]),
                "speed_ms": float(r["speed_ms/img"]),
                "params": int(r["params"]),
                "flops": _safe_float(r.get("flops_optional", "")),
            })
    return rows


def group(rows):
    """
    (epoch, backbone) -> list[rows]
    """
    g = {}
    for r in rows:
        if r["backbone"] not in BACKBONES:
            continue
        if r["epoch"] not in EPOCHS:
            continue
        key = (r["epoch"], r["backbone"])
        g.setdefault(key, []).append(r)
    return g


def backbone_constants(rows):
    """
    backbone -> {"params": int, "flops": float|None}
    """
    const = {}
    for r in rows:
        bb = r["backbone"]
        if bb not in BACKBONES:
            continue
        if bb not in const:
            const[bb] = {"params": r["params"], "flops": r["flops"]}
    return const


def _save(fname):
    out = os.path.join(OUT_DIR, fname)
    plt.tight_layout()
    plt.savefig(out, dpi=220)
    plt.close()
    print(f"[SAVED] {out}")


# =========================
# (1) Model – FLOPs (bar)
# =========================
def plot_model_flops(rows):
    const = backbone_constants(rows)

    labels = []
    vals = []

    for bb in BACKBONES:
        labels.append(MODEL_MAP[bb])
        fl = const.get(bb, {}).get("flops", None)
        vals.append(fl / 1e9 if fl is not None else np.nan)

    plt.figure(figsize=(7, 4.5))
    plt.bar(labels, vals, width=0.45)
    plt.ylabel("FLOPs (GMacs)")
    plt.title("FLOPs Comparison of YOLO Backbones")
    plt.grid(True, axis="y", linestyle="--", alpha=0.35)

    for i, v in enumerate(vals):
        if not np.isnan(v):
            plt.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=10)

    _save("model_flops_bar.png")


# =========================
# (2) Model – Parameters (bar)
# =========================
def plot_model_params(rows):
    const = backbone_constants(rows)

    labels = []
    vals = []

    for bb in BACKBONES:
        labels.append(MODEL_MAP[bb])
        p = const.get(bb, {}).get("params", None)
        vals.append(p / 1e6 if p is not None else np.nan)

    plt.figure(figsize=(7, 4.5))
    plt.bar(labels, vals, width=0.45)
    plt.ylabel("Parameters (Millions)")
    plt.title("YOLO Backbone Parameter Count (Trained Models)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.35)

    for i, v in enumerate(vals):
        plt.text(i, v, f"{v:.2f}M", ha="center", va="bottom", fontsize=10)

    _save("model_params_bar.png")


# ==========================================
# (3) Inference Time Trend (epoch subplots)
# ==========================================
def plot_inference_time_trend(rows):
    g = group(rows)

    for ep in EPOCHS:
        plt.figure(figsize=(8, 5))
        ax = plt.gca()

        ax.set_title(f"YOLO Backbone Inference Speed (CPU) - Epoch {ep}")
        ax.set_xlabel("Measurement Repeat")
        ax.set_ylabel("Inference Time (ms/image)")
        ax.grid(True, linestyle="--", alpha=0.35)

        for bb in BACKBONES:
            key = (ep, bb)
            if key not in g:
                continue

            runs = sorted(g[key], key=lambda r: r["repeat_id"])
            x = np.array([r["repeat_id"] for r in runs], dtype=int)
            y = np.array([r["speed_ms"] for r in runs], dtype=float)

            # line + markers
            ax.plot(x, y, marker="o", linewidth=1.7, label=MODEL_MAP[bb])

            # annotate each point with exact value
            for xi, yi in zip(x, y):
                ax.text(
                    xi, yi,
                    f"{yi:.2f}",
                    fontsize=8,
                    ha="center",
                    va="bottom"
                )

            # mean helper line (+ mean label)
            y_mean = float(np.mean(y))
            ax.axhline(y_mean, linewidth=1.2, linestyle=":")
            ax.text(
                5.05, y_mean,
                f"mean={y_mean:.2f}",
                fontsize=8,
                va="center"
            )

        ax.set_xticks([1, 2, 3, 4, 5])

        # legend
        ax.legend()

        # save per-epoch figure
        _save(f"inference_time_trend_epoch_{ep}.png")

# =========================
# (4) mAP vs Epoch
# =========================
def plot_map_by_epoch(rows):
    g = group(rows)

    for ep in EPOCHS:
        plt.figure(figsize=(8, 5))
        ax = plt.gca()

        ax.set_title(f"YOLO Backbone mAP@0.5 - Epoch {ep}")
        ax.set_xlabel("Measurement Repeat")
        ax.set_ylabel("mAP@0.5")
        ax.grid(True, linestyle="--", alpha=0.35)

        for bb in BACKBONES:
            key = (ep, bb)
            if key not in g:
                continue

            runs = sorted(g[key], key=lambda r: r["repeat_id"])
            x = np.array([r["repeat_id"] for r in runs], dtype=int)
            y = np.array([r["ap50"] for r in runs], dtype=float)

            # line + markers
            ax.plot(x, y, marker="o", linewidth=1.7, label=MODEL_MAP[bb])

            # annotate each point
            for xi, yi in zip(x, y):
                ax.text(
                    xi, yi,
                    f"{yi:.3f}",
                    fontsize=8,
                    ha="center",
                    va="bottom"
                )

            # mean helper line + mean label
            y_mean = float(np.mean(y))
            ax.axhline(y_mean, linewidth=1.2, linestyle=":")
            ax.text(
                5.05, y_mean,
                f"mean={y_mean:.3f}",
                fontsize=8,
                va="center"
            )

        ax.set_xticks([1, 2, 3, 4, 5])
        ax.legend()

        _save(f"map_trend_epoch_{ep}.png")



def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing CSV: {CSV_PATH}")

    rows = read_csv(CSV_PATH)
    print(f"[INFO] loaded rows={len(rows)}")
    print(f"[INFO] saving figs -> {OUT_DIR}")

    plot_model_flops(rows)
    plot_model_params(rows)
    plot_inference_time_trend(rows)
    plot_map_by_epoch(rows)

    print("[DONE] plot_metrics finished.")


if __name__ == "__main__":
    main()
