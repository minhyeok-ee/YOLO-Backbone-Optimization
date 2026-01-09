import os
import csv
import time
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import YOLODataset
from models import BackboneDetector

# =======================
# Config
# =======================
S = 7
C = 80
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CPU-only이면 스레드 고정으로 속도 변동 줄이기
torch.set_num_threads(1)

CHECKPOINT_DIR = "checkpoints"
BACKBONES = ["resnet50", "mobilenetv3_small", "shufflenetv2_x1_0"]
EPOCH_LIST = [10, 20, 30]

# 반복 평가 횟수
N_REPEATS = 5

# 평가 샘플링/속도 측정 설정
AP_NUM_IMAGES = 64          # ✅ 요청 반영: 64장만 랜덤 샘플링해서 AP 계산
SPEED_WARMUP = 30           # ✅ 요청 반영: warmup 강화
SPEED_ITERS = 100           # 속도 측정 반복 횟수

BATCH_SIZE_AP = 1
BATCH_SIZE_SPEED = 1
NUM_WORKERS = 0

# detection 옵션
CONF_THRESH = 0.25
NMS_IOU_THRESH = 0.50
IOU_TP_THRESH = 0.50
REQUIRE_CLASS_MATCH = True

# output
LOG_DIR = "eval_logs"
os.makedirs(LOG_DIR, exist_ok=True)
CSV_PATH = os.path.join(LOG_DIR, "metrics_runs.csv")


# =======================
# Optional FLOPs (try)
# =======================
def try_compute_flops(model: torch.nn.Module, img_size: int = 224):
    """
    가능한 경우에만 FLOPs 계산.
    - thop 설치돼있으면 MACs/FLOPs 계산.
    - 없으면 None 반환.
    """
    try:
        from thop import profile  # pip install thop
        dummy = torch.zeros(1, 3, img_size, img_size, device=next(model.parameters()).device)
        macs, _params = profile(model, inputs=(dummy,), verbose=False)
        flops = 2.0 * float(macs)  # 관례적으로 FLOPs ≈ 2*MACs
        return flops
    except Exception:
        return None


def count_params(model: torch.nn.Module):
    return int(sum(p.numel() for p in model.parameters()))


# =======================
# Box utils
# =======================
def xywh_to_xyxy(x, y, w, h):
    x1 = x - w / 2
    y1 = y - h / 2
    x2 = x + w / 2
    y2 = y + h / 2
    return x1, y1, x2, y2


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    return inter / (area_a + area_b - inter + 1e-9)


def nms(boxes, scores, iou_th=0.5):
    if len(boxes) == 0:
        return []

    idxs = np.argsort(scores)[::-1]
    keep = []

    while len(idxs) > 0:
        i = int(idxs[0])
        keep.append(i)
        if len(idxs) == 1:
            break

        rest = idxs[1:]
        new_rest = []
        for j in rest:
            j = int(j)
            if iou_xyxy(boxes[i], boxes[j]) < iou_th:
                new_rest.append(j)
        idxs = np.array(new_rest, dtype=np.int64)

    return keep


# =======================
# Decode
# =======================
@torch.no_grad()
def decode_predictions(pred, conf_th=0.25):
    """
    pred: (S,S,5+C) raw outputs
    returns list of dict: {box, score, cls}
    """
    pred_xy = torch.sigmoid(pred[..., 0:2])
    pred_wh = torch.sigmoid(pred[..., 2:4])
    pred_conf = torch.sigmoid(pred[..., 4])
    pred_cls_logits = pred[..., 5:]

    out = []
    for cy in range(S):
        for cx in range(S):
            conf = float(pred_conf[cy, cx].item())
            if conf < conf_th:
                continue

            cls = int(torch.argmax(pred_cls_logits[cy, cx]).item())
            score = conf

            x_cell = float(pred_xy[cy, cx, 0].item())
            y_cell = float(pred_xy[cy, cx, 1].item())
            w = float(pred_wh[cy, cx, 0].item())
            h = float(pred_wh[cy, cx, 1].item())

            x = (cx + x_cell) / S
            y = (cy + y_cell) / S
            x1, y1, x2, y2 = xywh_to_xyxy(x, y, w, h)

            # clip to [0,1]
            x1 = max(0.0, min(1.0, x1))
            y1 = max(0.0, min(1.0, y1))
            x2 = max(0.0, min(1.0, x2))
            y2 = max(0.0, min(1.0, y2))

            out.append({"box": [x1, y1, x2, y2], "score": score, "cls": cls})
    return out


@torch.no_grad()
def decode_targets(tgt):
    """
    tgt: (S,S,5+C)
    returns list of dict: {box, cls}
    """
    out = []
    for cy in range(S):
        for cx in range(S):
            if float(tgt[cy, cx, 4].item()) <= 0:
                continue

            x_cell = float(tgt[cy, cx, 0].item())
            y_cell = float(tgt[cy, cx, 1].item())
            w = float(tgt[cy, cx, 2].item())
            h = float(tgt[cy, cx, 3].item())

            cls = int(torch.argmax(tgt[cy, cx, 5:]).item())

            x = (cx + x_cell) / S
            y = (cy + y_cell) / S
            x1, y1, x2, y2 = xywh_to_xyxy(x, y, w, h)

            x1 = max(0.0, min(1.0, x1))
            y1 = max(0.0, min(1.0, y1))
            x2 = max(0.0, min(1.0, x2))
            y2 = max(0.0, min(1.0, y2))

            out.append({"box": [x1, y1, x2, y2], "cls": cls})
    return out


# =======================
# AP
# =======================
def compute_ap(all_preds, all_gts, iou_th=0.5, require_class=True):
    flat = []
    total_gts = 0
    for img_i, (preds, gts) in enumerate(zip(all_preds, all_gts)):
        total_gts += len(gts)
        for p in preds:
            flat.append((img_i, p["score"], p["box"], p["cls"]))

    if total_gts == 0:
        return 0.0

    flat.sort(key=lambda x: x[1], reverse=True)
    matched = [np.zeros(len(gts), dtype=bool) for gts in all_gts]

    tp = np.zeros(len(flat), dtype=float)
    fp = np.zeros(len(flat), dtype=float)

    for k, (img_i, score, pbox, pcl) in enumerate(flat):
        gts = all_gts[img_i]
        best_iou = 0.0
        best_j = -1

        for j, gt in enumerate(gts):
            if matched[img_i][j]:
                continue
            if require_class and pcl != gt["cls"]:
                continue
            iou = iou_xyxy(pbox, gt["box"])
            if iou > best_iou:
                best_iou = iou
                best_j = j

        if best_iou >= iou_th and best_j >= 0:
            tp[k] = 1.0
            matched[img_i][best_j] = True
        else:
            fp[k] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    prec = tp_cum / (tp_cum + fp_cum + 1e-9)
    rec = tp_cum / (total_gts + 1e-9)

    # PR curve integration (VOC-style)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return float(ap)


# =======================
# Speed
# =======================
@torch.no_grad()
def measure_speed_ms(model, loader, warmup=30, iters=100):
    model.eval()

    # warmup
    w = 0
    for imgs, _ in loader:
        imgs = imgs.to(DEVICE)
        _ = model(imgs)
        w += 1
        if w >= warmup:
            break

    times = []
    n = 0
    for imgs, _ in loader:
        imgs = imgs.to(DEVICE)
        t0 = time.perf_counter()
        _ = model(imgs)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
        n += 1
        if n >= iters:
            break

    return float(np.mean(times)) if len(times) else 0.0


# =======================
# CSV helper
# =======================
def append_row_csv(path, header, row):
    file_exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header)
        w.writerow(row)


# =======================
# Main
# =======================
def main():
    print(f"[INFO] DEVICE={DEVICE} | IMG={IMG_SIZE} | CSV={CSV_PATH}")

    ds_full = YOLODataset(S=S, C=C, img_size=IMG_SIZE)
    n_total = len(ds_full)
    if AP_NUM_IMAGES > n_total:
        raise ValueError(
            f"AP_NUM_IMAGES={AP_NUM_IMAGES} is larger than dataset size={n_total}. "
            f"Set AP_NUM_IMAGES <= {n_total}."
        )

    header = [
        "epoch", "backbone", "repeat_id", "seed",
        "ap_num_images", "AP@0.5",
        "speed_warmup", "speed_iters", "speed_ms/img",
        "params",
        "flops_optional"
    ]

    for epoch in EPOCH_LIST:
        for backbone in BACKBONES:
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"{backbone}_E{epoch}.pth")
            if not os.path.exists(ckpt_path):
                raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

            # 모델 로드
            model0 = BackboneDetector(backbone_name=backbone, S=S, C=C, pretrained=False).to(DEVICE)
            state = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
            model0.load_state_dict(state)
            model0.eval()

            params = count_params(model0)
            flops = try_compute_flops(model0, img_size=IMG_SIZE)

            for rep in range(1, N_REPEATS + 1):
                seed = epoch * 1000 + rep * 13 + (0 if backbone == "resnet50" else 7)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)

                # ✅ rep마다 다른 64장 subset
                ap_indices = np.random.choice(n_total, size=AP_NUM_IMAGES, replace=False).tolist()

                ap_loader = DataLoader(
                    Subset(ds_full, ap_indices),
                    batch_size=BATCH_SIZE_AP,
                    shuffle=False,
                    num_workers=NUM_WORKERS,
                )

                speed_loader = DataLoader(
                    ds_full,
                    batch_size=BATCH_SIZE_SPEED,
                    shuffle=True,
                    num_workers=NUM_WORKERS,
                )

                # 평가용 모델(동일 state)
                model = BackboneDetector(backbone_name=backbone, S=S, C=C, pretrained=False).to(DEVICE)
                model.load_state_dict(state)
                model.eval()

                # speed
                speed_ms = measure_speed_ms(model, speed_loader, warmup=SPEED_WARMUP, iters=SPEED_ITERS)

                # AP
                all_preds, all_gts = [], []
                for imgs, tgts in ap_loader:
                    imgs = imgs.to(DEVICE)
                    with torch.no_grad():
                        pred = model(imgs)[0].cpu()  # (S,S,5+C)
                    tgt = tgts[0].cpu()

                    preds = decode_predictions(pred, conf_th=CONF_THRESH)

                    # class-aware NMS
                    if len(preds) > 0:
                        final = []
                        by_cls = {}
                        for p in preds:
                            by_cls.setdefault(p["cls"], []).append(p)
                        for cls, plist in by_cls.items():
                            b = [p["box"] for p in plist]
                            s = [p["score"] for p in plist]
                            keep = nms(b, s, iou_th=NMS_IOU_THRESH)
                            for k in keep:
                                final.append(plist[k])
                        preds = final

                    gts = decode_targets(tgt)
                    all_preds.append(preds)
                    all_gts.append(gts)

                ap50 = compute_ap(all_preds, all_gts, iou_th=IOU_TP_THRESH, require_class=REQUIRE_CLASS_MATCH)

                print(f"[E{epoch}][{backbone}][rep {rep}] AP@0.5={ap50:.4f} | speed={speed_ms:.2f} ms/img")

                row = [
                    epoch, backbone, rep, seed,
                    AP_NUM_IMAGES, f"{ap50:.6f}",
                    SPEED_WARMUP, SPEED_ITERS, f"{speed_ms:.4f}",
                    params,
                    "" if flops is None else f"{flops:.3f}",
                ]
                append_row_csv(CSV_PATH, header, row)

    print(f"\n[DONE] appended results -> {CSV_PATH}")


if __name__ == "__main__":
    main()
