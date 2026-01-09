import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import YOLODataset

# =======================
# Config
# =======================
S = 7
C = 80
IMG_SIZE = 224
BATCH_SIZE = 4
STEPS = 300          # 1배치 오버핏 스텝
LR = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =======================
# Tiny detector (sanity model)
# =======================
class TinyDetector(nn.Module):
    def __init__(self, S=7, C=80):
        super().__init__()
        self.S = S
        self.C = C
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((S, S)),
            nn.Conv2d(128, 5 + C, kernel_size=1),
        )

    def forward(self, x):
        x = self.net(x)               # (N, 5+C, S, S)
        x = x.permute(0, 2, 3, 1)     # (N, S, S, 5+C)
        return x

# =======================
# YOLOv1-style loss (B=1)
# =======================
class YoloLossB1(nn.Module):
    def __init__(self, lambda_coord=5.0, lambda_noobj=0.5):
        super().__init__()
        self.l_coord = lambda_coord
        self.l_noobj = lambda_noobj
        self.mse = nn.MSELoss(reduction="sum")

    def forward(self, pred, tgt):
        """
        pred, tgt: (N, S, S, 5+C)
        pred: raw logits -> apply sigmoid for stability
        """
        N = pred.shape[0]
        obj = tgt[..., 4:5]  # (N,S,S,1)

        pred_xy   = torch.sigmoid(pred[..., 0:2])
        pred_wh   = torch.sigmoid(pred[..., 2:4])
        pred_conf = torch.sigmoid(pred[..., 4:5])
        pred_cls  = pred[..., 5:]     # logits 그대로 (MSE로 쓸 거라 그대로 둠)

        tgt_xy   = tgt[..., 0:2]
        tgt_wh   = tgt[..., 2:4]
        tgt_conf = tgt[..., 4:5]
        tgt_cls  = tgt[..., 5:]

        # coord loss (x,y + sqrt(w,h))
        coord_loss = self.mse(obj * pred_xy, obj * tgt_xy) + \
                     self.mse(obj * torch.sqrt(pred_wh + 1e-6), obj * torch.sqrt(tgt_wh + 1e-6))

        # objectness loss
        obj_loss = self.mse(obj * pred_conf, obj * tgt_conf)

        # no-object loss
        noobj = 1.0 - obj
        noobj_loss = self.mse(noobj * pred_conf, noobj * tgt_conf)

        # class loss (only where obj)
        class_loss = self.mse(obj * pred_cls, obj * tgt_cls)

        total = (self.l_coord * coord_loss + obj_loss + self.l_noobj * noobj_loss + class_loss) / N
        return total

def main():
    # dataset & loader
    ds = YOLODataset(S=S, C=C, img_size=IMG_SIZE)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # take ONE batch
    imgs, tgts = next(iter(loader))
    imgs, tgts = imgs.to(DEVICE), tgts.to(DEVICE)

    # model, loss, opt
    model = TinyDetector(S=S, C=C).to(DEVICE)
    crit = YoloLossB1(lambda_coord=5.0, lambda_noobj=0.5)
    opt = optim.Adam(model.parameters(), lr=LR)

    model.train()
    print(f"[INFO] DEVICE={DEVICE}, batch={imgs.shape}, target={tgts.shape}")
    print("[INFO] Start 1-batch overfit test...")

    for step in range(1, STEPS + 1):
        pred = model(imgs)
        loss = crit(pred, tgts)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step == 1 or step % 50 == 0:
            with torch.no_grad():
                # 대충 objectness 평균도 같이 보기
                conf_mean = torch.sigmoid(pred[..., 4]).mean().item()
            print(f"step {step:4d} | loss {loss.item():.4f} | mean_conf {conf_mean:.4f}")

    print("[DONE] If loss dropped a lot, pipeline is OK.")

if __name__ == "__main__":
    main()
