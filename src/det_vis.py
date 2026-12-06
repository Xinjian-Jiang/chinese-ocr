"""把检测结果和标注画在验证集图片上，挑出错得最多的若干张拼成一张图，用来找数据或模型的问题。
用法: python -I det_vis.py <检测存档> <输出.png> [张数]      绿 = 标注，红 = 预测，蓝 = 忽略区，洋红 = 预测为竖排
"""
import sys

import cv2
import numpy as np

from det_data import load_val
from det_infer import detect, iou, load_det

model, _ = load_det(sys.argv[1])
val = load_val()
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
rows = []
for k, (img, gt, ign) in enumerate(val):
    pred = detect(model, img)
    pred = [p for p in pred if not any(g[0] <= (p[0] + p[2]) / 2 <= g[2] and g[1] <= (p[1] + p[3]) / 2 <= g[3] for g in ign)]
    miss = sum(1 for g in gt if not any(iou(p, g) >= 0.5 for p in pred))
    extra = sum(1 for p in pred if not any(iou(p, g) >= 0.5 for g in gt))
    rows.append((miss + extra, k, pred))
rows.sort(key=lambda t: -t[0])
tiles = []
for err, k, pred in rows[:n]:
    img, gt, ign = val[k]
    vis = cv2.cvtColor(img, cv2.COLOR_RGB2BGR).copy()
    if max(vis.shape[:2]) < 400:
        f = 2
        vis = cv2.resize(vis, None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST)
    else:
        f = 1
    for g in ign:
        cv2.rectangle(vis, (int(g[0] * f), int(g[1] * f)), (int(g[2] * f), int(g[3] * f)), (255, 100, 0), 1)
    for g in gt:
        cv2.rectangle(vis, (int(g[0] * f), int(g[1] * f)), (int(g[2] * f), int(g[3] * f)), (0, 220, 0), 2)
    for p in pred:
        cv2.rectangle(vis, (int(p[0] * f), int(p[1] * f)), (int(p[2] * f), int(p[3] * f)), (255, 0, 255) if p[5] else (0, 0, 255), 1)
    tiles.append(vis)
W = 2000
sheet, x, y, rh = np.full((6000, W, 3), 40, np.uint8), 0, 0, 0
for t in tiles:
    h, w = t.shape[:2]
    if x + w > W:
        x, y, rh = 0, y + rh + 6, 0
    if y + h > sheet.shape[0] or w > W:
        continue
    sheet[y:y + h, x:x + w] = t
    x += w + 6
    rh = max(rh, h)
cv2.imwrite(sys.argv[2], sheet[:y + rh])
print("总错误数最多的几张:", [(e, k) for e, k, _ in rows[:n]])
