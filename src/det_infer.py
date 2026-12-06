"""检测模型的加载、推理和评测。后处理（核图 → 文字框）在 ocr_lite.py 里，训练评测和正式推理用的是同一份代码。"""
import numpy as np
import torch

from det_model import STRIDE, DetNet
from ocr_lite import decode_boxes


def load_det(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = DetNet(**ck["config"])
    model.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    return model.to(device).eval(), ck


@torch.no_grad()
def predict_logits(model, img, device="cuda"):
    """img: uint8 [H, W, 3]。返回 1/2 分辨率的输出 (float32 numpy, [C, ⌈H/2⌉, ⌈W/2⌉])。"""
    H, W = img.shape[:2]
    ph, pw = (STRIDE - H % STRIDE) % STRIDE, (STRIDE - W % STRIDE) % STRIDE
    x = torch.from_numpy(np.array(img)).to(device).permute(2, 0, 1)[None].float().div_(127.5).sub_(1)
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate")
    x = x.contiguous(memory_format=torch.channels_last)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        y = model(x)
    return y[0, :, :(H + 1) // 2, :(W + 1) // 2].float().cpu().numpy()


def detect(model, img, device="cuda", **kw):
    """返回原图坐标下的文字框 [(x0, y0, x1, y1, 置信度, 是否竖排)]。"""
    return decode_boxes(predict_logits(model, img, device), img.shape[1], img.shape[0], **kw)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def match(pred, gt, thr):
    """贪心匹配，返回命中的数量。"""
    used, hit = set(), 0
    for p in sorted(pred, key=lambda b: -b[4]):
        best, bj = thr, -1
        for j, g in enumerate(gt):
            if j not in used:
                v = iou(p, g)
                if v >= best:
                    best, bj = v, j
        if bj >= 0:
            used.add(bj)
            hit += 1
    return hit


def evaluate(model, items, device="cuda"):
    """items: [(图像, 文字框[, 忽略框])]。返回 IoU≥0.5 和 ≥0.7 两档的 (精确率, 召回率, F1)。
    中心落在忽略框里的预测既不算对也不算错。"""
    res, preds = {}, []
    for it in items:
        p = detect(model, it[0], device)
        if len(it) > 2 and it[2]:
            p = [b for b in p if not any(g[0] <= (b[0] + b[2]) / 2 <= g[2] and g[1] <= (b[1] + b[3]) / 2 <= g[3] for g in it[2])]
        preds.append(p)
    for thr in (0.5, 0.7):
        hit = sum(match(p, it[1], thr) for p, it in zip(preds, items))
        npred, ngt = sum(len(p) for p in preds), sum(len(it[1]) for it in items)
        pr, rc = hit / max(npred, 1), hit / max(ngt, 1)
        res[thr] = (pr, rc, 2 * pr * rc / max(pr + rc, 1e-9))
    return res, preds
