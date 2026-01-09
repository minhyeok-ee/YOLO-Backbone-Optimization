import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

class YOLODataset(Dataset):
    """
    YOLO label format:
    class x_center y_center width height   (all normalized 0~1)

    Target tensor:
    shape = (S, S, 5 + C)
    [x_cell, y_cell, w, h, obj, one-hot classes...]

    - x_cell, y_cell: cell-relative (0~1)
    - w, h: image-relative (0~1)  **NOT multiplied by S**
    - one object per cell (YOLOv1 assumption)
    """

    def __init__(
        self,
        image_dir=r"C:\Users\jmhye\ICONS\Yolo_backbone_opt\backbone_optimization_for_real_time_object_detection\data\coco128\images\train2017",
        label_dir=r"C:\Users\jmhye\ICONS\Yolo_backbone_opt\backbone_optimization_for_real_time_object_detection\data\coco128\labels\train2017",
        S=7,
        C=80,
        img_size=224,
    ):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.S = S
        self.C = C
        self.img_size = img_size

        # image file list
        self.image_files = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]

        img_path = os.path.join(self.image_dir, img_name)
        label_path = os.path.join(
            self.label_dir,
            os.path.splitext(img_name)[0] + ".txt"
        )

        # image
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        # target tensor
        target = torch.zeros((self.S, self.S, 5 + self.C), dtype=torch.float32)

        # label
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue

                    cls, x, y, w, h = map(float, parts)
                    cls = int(cls)

                    # clamp to avoid boundary issues (x == 1.0 etc.)
                    x = min(max(x, 0.0), 1.0 - 1e-6)
                    y = min(max(y, 0.0), 1.0 - 1e-6)
                    w = min(max(w, 0.0), 1.0)
                    h = min(max(h, 0.0), 1.0)

                    cx = int(x * self.S)   # cell x-index
                    cy = int(y * self.S)   # cell y-index

                    x_cell = x * self.S - cx
                    y_cell = y * self.S - cy

                    # one object per cell
                    if target[cy, cx, 4] == 0:
                        target[cy, cx, 0:5] = torch.tensor(
                            [x_cell, y_cell, w, h, 1.0]
                        )
                        if 0 <= cls < self.C:
                            target[cy, cx, 5 + cls] = 1.0

        return image, target
