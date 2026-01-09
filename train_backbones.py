import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import YOLODataset
from models import BackboneDetector

# -----------------------
# Config
# -----------------------
S = 7
C = 80
IMG_SIZE = 224
BATCH_SIZE = 4
LR = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ✅ 여기만 추가
EPOCH_LIST = [10, 20, 30]
BACKBONES = ["resnet50", "mobilenetv3_small", "shufflenetv2_x1_0"]

# -----------------------
# Loss (B=1)
# -----------------------
class YoloLossB1(nn.Module):
    def __init__(self, lambda_coord=5.0, lambda_noobj=0.5):
        super().__init__()
        self.l_coord = lambda_coord
        self.l_noobj = lambda_noobj
        self.mse = nn.MSELoss(reduction="sum")

    def forward(self, pred, tgt):
        N = pred.shape[0]
        obj = tgt[..., 4:5]

        pred_xy   = torch.sigmoid(pred[..., 0:2])
        pred_wh   = torch.sigmoid(pred[..., 2:4])
        pred_conf = torch.sigmoid(pred[..., 4:5])
        pred_cls  = pred[..., 5:]

        tgt_xy   = tgt[..., 0:2]
        tgt_wh   = tgt[..., 2:4]
        tgt_conf = tgt[..., 4:5]
        tgt_cls  = tgt[..., 5:]

        coord_loss = self.mse(obj * pred_xy, obj * tgt_xy) + \
                     self.mse(obj * torch.sqrt(pred_wh + 1e-6), obj * torch.sqrt(tgt_wh + 1e-6))
        obj_loss = self.mse(obj * pred_conf, obj * tgt_conf)

        noobj = 1.0 - obj
        noobj_loss = self.mse(noobj * pred_conf, noobj * tgt_conf)

        class_loss = self.mse(obj * pred_cls, obj * tgt_cls)

        return (self.l_coord * coord_loss + obj_loss + self.l_noobj * noobj_loss + class_loss) / N

def train_one(backbone_name: str, epochs: int):
    ds = YOLODataset(S=S, C=C, img_size=IMG_SIZE)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = BackboneDetector(backbone_name=backbone_name, S=S, C=C, pretrained=True).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)
    crit = YoloLossB1()

    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        for imgs, tgts in loader:
            imgs, tgts = imgs.to(DEVICE), tgts.to(DEVICE)
            pred = model(imgs)
            loss = crit(pred, tgts)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += loss.item()

        print(f"  [{backbone_name} | E{epochs}] epoch {epoch:02d}/{epochs} | avg_loss={total/len(loader):.4f}")

    # ✅ epoch 정보 포함해서 저장
    save_path = os.path.join(CHECKPOINT_DIR, f"{backbone_name}_E{epochs}.pth")
    torch.save(model.state_dict(), save_path)
    print(f"[SAVE] {save_path}")

def main():
    print(f"[INFO] DEVICE={DEVICE}, IMG={IMG_SIZE}, BATCH={BATCH_SIZE}")
    for epochs in EPOCH_LIST:
        print(f"\n========== TRAIN EPOCHS = {epochs} ==========")
        for b in BACKBONES:
            print(f"\n[TRAIN] backbone={b}")
            train_one(b, epochs)

if __name__ == "__main__":
    main()
