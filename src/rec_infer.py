"""识别模型的加载、批量推理、CTC 贪心解码和评测。"""
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein

from charset import Charset
from rec_model import RecModel
from render import H


def load_model(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = RecModel(**cfg)
    model.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    return model.to(device).eval(), ck


def ctc_decode(ids, cs):
    """ids: [T] 每个竖条的最大概率类别。合并相邻重复、去掉 blank(0)。"""
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(cs.chars[i - 1])
        prev = i
    return "".join(out)


@torch.no_grad()
def recognize(model, images, cs=None, budget=96000, device="cuda"):
    """images: 一组 [48, W, 3] 的 uint8 数组。返回 (文本列表, 每行平均置信度列表)。"""
    cs = cs or Charset()
    order = sorted(range(len(images)), key=lambda i: images[i].shape[1])
    texts, confs = [None] * len(images), [0.0] * len(images)
    i = 0
    while i < len(order):
        j, wmax = i, 0
        while j < len(order):
            w = (images[order[j]].shape[1] + 31) // 32 * 32
            if j > i and (j - i + 1) * w > budget:
                break
            wmax = w
            j += 1
        x = np.zeros((j - i, H, wmax, 3), np.uint8)
        for k in range(i, j):
            im = images[order[k]]
            x[k - i, :, :im.shape[1]] = im
        x = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float().div_(127.5).sub_(1).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x)
        p, ids = logits.float().softmax(-1).max(-1)
        p, ids = p.cpu().numpy(), ids.cpu().numpy()
        for k in range(i, j):
            row = ids[k - i]
            texts[order[k]] = ctc_decode(row, cs)
            nz = row != 0
            confs[order[k]] = float(p[k - i][nz].mean()) if nz.any() else 0.0
        i = j
    return texts, confs


def evaluate(model, items, cs=None):
    """items: [(图像, 标准答案)]。返回字符准确率 (1 - 编辑距离/总字数) 和整行完全正确率。"""
    preds, _ = recognize(model, [im for im, _ in items], cs)
    dist = sum(Levenshtein.distance(p, t) for p, (_, t) in zip(preds, items))
    total = sum(len(t) for _, t in items)
    exact = sum(p == t for p, (_, t) in zip(preds, items))
    return 1 - dist / total, exact / len(items), preds
