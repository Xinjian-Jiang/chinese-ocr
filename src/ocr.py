"""整图 OCR 管线：检测文字框 → 裁剪并缩放到 48 高 → 识别 → 按阅读顺序输出。

Python 用法:
    from ocr import OCR
    ocr = OCR()
    for item in ocr.read("screenshot.png"):
        print(item["box"], item["text"], item["conf"])
    print(ocr.read_text("screenshot.png"))

命令行:
    python -I ocr.py 图片路径 [--vis 输出图.png] [--json] [--scale 2] [--cpu] [--roi x0,y0,x1,y1]
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from charset import ROOT
from det_infer import load_det
from ocr_lite import OCRLite, group_lines, parse_roi, to_rgb
from rec_infer import load_model

DET_DEFAULT = os.path.join(ROOT, "models", "det.pt")
REC_DEFAULT = os.path.join(ROOT, "models", "rec.pt")
MAX_CROP_W = 2048


class OCR(OCRLite):
    """PyTorch + 显卡版。管线逻辑（解码、裁剪、竖排、分行）全部继承自 ocr_lite.OCRLite，
    这里只负责加载 PyTorch 权重并执行两个模型，保证两条推理路径的行为一致。"""

    def __init__(self, det_path=DET_DEFAULT, rec_path=REC_DEFAULT, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.det, _ = load_det(det_path, self.device)
        self.rec, ck = load_model(rec_path, self.device)
        self.chars = ck["charset"]

    @torch.no_grad()
    def _forward(self, model, x):
        t = torch.from_numpy(x).to(self.device).contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            y = model(t)
        return y.float().cpu().numpy()

    def _det_logits(self, x):
        return self._forward(self.det, x)

    def _rec_logits(self, x):
        return self._forward(self.rec, x)


def sort_reading_order(items):
    return [it for line in group_lines(items) for it in line]


def visualize(image, items, out_path):
    """左边是原图加检测框，右边在相同位置画出识别结果。"""
    from fonts import load_fonts
    img = Image.fromarray(to_rgb(image))
    W, Hh = img.size
    f = next(x for x in load_fonts() if x["family"] == "Noto Sans CJK SC" and x["style"] == "Regular")
    sheet = Image.new("RGB", (W * 2 + 10, Hh), (24, 24, 24))
    sheet.paste(img, (0, 0))
    d = ImageDraw.Draw(sheet)
    for it in items:
        x0, y0, x1, y1 = it["box"]
        col = (60, 220, 60) if it["conf"] >= 0.9 else (255, 190, 40) if it["conf"] >= 0.7 else (255, 80, 80)
        d.rectangle([x0, y0, x1, y1], outline=col, width=1)
        size = int(max(10, min(40, (y1 - y0) * 0.85)))
        ft = ImageFont.truetype(f["path"], size, index=f["index"])
        d.text((W + 10 + x0, (y0 + y1) / 2), it["text"], font=ft, fill=col, anchor="lm")
    sheet.save(out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="中英文 OCR")
    ap.add_argument("image")
    ap.add_argument("--vis", help="保存可视化对照图")
    ap.add_argument("--json", action="store_true", help="输出带坐标和置信度的 JSON")
    ap.add_argument("--scale", type=float, default=1.0, help="检测前先放大图像的倍数（字很小时用 2）")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--det", default=DET_DEFAULT)
    ap.add_argument("--rec", default=REC_DEFAULT)
    ap.add_argument("--roi", type=parse_roi, help="只识别 x0,y0,x1,y1 这块区域（原图像素坐标），输出的框仍是原图坐标")
    a = ap.parse_args()
    ocr = OCR(a.det, a.rec, "cpu" if a.cpu else None)
    items = ocr.read(a.image, scale=a.scale, roi=a.roi)
    if a.json:
        print(json.dumps(items, ensure_ascii=False, indent=1))
    else:
        print("\n".join("  ".join(it["text"] for it in line) for line in group_lines(items)))
    if a.vis:
        visualize(a.image, items, a.vis)
