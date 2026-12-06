"""独立的 CPU 推理：只依赖 onnxruntime + numpy + opencv + pillow，不需要 PyTorch。

需要的文件（由 export_onnx.py 生成，默认在 ../models/）: det.onnx, rec.onnx, charset.txt

Python 用法:
    from ocr_lite import OCRLite
    ocr = OCRLite()
    print(ocr.read_text("screenshot.png"))
    for item in ocr.read("screenshot.png"):
        print(item["box"], item["text"], item["conf"])

命令行:
    python ocr_lite.py 图片路径 [--json] [--scale 2] [--threads 32] [--roi x0,y0,x1,y1]

管线：检测模型过一遍原图 → 核的连通域 + 回归出的四边距离给出文字框 → 每个框裁出来缩放到 48 高 → 识别模型 → 按行排序。
竖排的框先切成一格一字、横着拼成一行再识别。除此之外没有别的规则。
"""
import argparse
import json
import os

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

H = 48                       # 识别模型输入高度
SHRINK = 0.3                 # 检测“核”相对文字框的收缩比例，与 det_model.SHRINK 一致
DIST_UNIT = 8.0              # 检测模型距离回归的单位（像素），与 det_model.DIST_UNIT 一致
STRIDE = 64                  # 检测模型的总步长，输入的高宽要补齐到它的整数倍
MIN_SCORE = 0.75             # 核的平均概率低于它的连通域不要。在界面截图上实测，真文字都在 0.8 以上，装饰边框、两段文字之间的碎片都在 0.7 以下
EDGE_MIN_CONF = 0.35         # 行首/行尾字符的最低置信度
VARIANT = {"（": "(", "）": ")", "：": ":", "，": ",", "；": ";", "！": "!", "？": "?"}   # 全角 → 半角
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def to_rgb(image):
    if isinstance(image, str):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, (255, 255, 255, 255)), image)
        image = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(image)


class OCRLite:
    def __init__(self, model_dir=MODEL_DIR, threads=32):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.det = ort.InferenceSession(os.path.join(model_dir, "det.onnx"), so, providers=["CPUExecutionProvider"])
        self.rec = ort.InferenceSession(os.path.join(model_dir, "rec.onnx"), so, providers=["CPUExecutionProvider"])
        with open(os.path.join(model_dir, "charset.txt"), encoding="utf-8") as f:
            self.chars = f.read().split("\n")
        if self.det.get_outputs()[0].shape[1] != 7:
            raise ValueError("det.onnx 不是 DetNet（应为七通道输出）")

    # 子类（ocr.py 里的 PyTorch 版）只需要覆盖这两个方法，其余管线逻辑共用
    def _det_logits(self, x):
        return self.det.run(None, {"image": x})[0]

    def _rec_logits(self, x):
        return self.rec.run(None, {"image": x})[0]

    # ---- 检测 ----
    def detect(self, img, scale=1.0, **kw):
        """返回原图坐标下的 [(x0, y0, x1, y1, 置信度, 是否竖排)]。scale > 1 会先放大图像，适合字很小的图。"""
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        Hh, W = img.shape[:2]
        ph, pw = (STRIDE - Hh % STRIDE) % STRIDE, (STRIDE - W % STRIDE) % STRIDE
        x = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="edge").astype(np.float32) / 127.5 - 1
        out = self._det_logits(np.ascontiguousarray(x.transpose(2, 0, 1)[None]))[0, :, :(Hh + 1) // 2, :(W + 1) // 2]
        return [(x0 / scale, y0 / scale, x1 / scale, y1 / scale, sc, v) for x0, y0, x1, y1, sc, v in decode_boxes(out, W, Hh, **kw)]

    # ---- 识别 ----
    def crop(self, img, box):
        x0, y0, x1, y1 = box[:4]
        h = y1 - y0
        px, py = 0.15 * h, 0.08 * h
        X0, Y0 = max(0, int(round(x0 - px))), max(0, int(round(y0 - py)))
        X1, Y1 = min(img.shape[1], int(round(x1 + px))), min(img.shape[0], int(round(y1 + py)))
        c = img[Y0:Y1, X0:X1]
        if c.shape[0] < 2 or c.shape[1] < 2:
            return None
        w = int(min(2048, max(16, round(c.shape[1] * H / c.shape[0]))))
        return cv2.resize(c, (w, H), interpolation=cv2.INTER_CUBIC if c.shape[0] < H else cv2.INTER_AREA)

    def recognize(self, crops, budget=48000, edge_min=EDGE_MIN_CONF):
        """crops: 高 48 的 RGB 图列表。返回 (文本列表, 每行平均置信度列表)。
        行首、行尾置信度低于 edge_min 的字符会被丢掉：框的两端偶尔会带进旁边图标或花纹的一角，
        它们被读成的“字”置信度通常只有 0.2–0.3，而真正的字接近 1.0。"""
        # 分批方式必须和训练时一致：宽度量化到同一档的才放进同一批，这样右侧补的黑边不超过 31/63 像素。
        # 如果把宽窄不一的行混在一批里，窄的行会被补上几百像素的黑边，模型没见过，会在行尾读出多余的标点。
        def quant(w):
            return (w + 31) // 32 * 32 if w <= 512 else (w + 63) // 64 * 64

        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1])
        texts, confs = [None] * len(crops), [0.0] * len(crops)
        i = 0
        while i < len(order):
            wmax = quant(crops[order[i]].shape[1])
            j = i
            while j < len(order) and quant(crops[order[j]].shape[1]) == wmax and (j == i or (j - i + 1) * wmax <= budget):
                j += 1
            x = np.zeros((j - i, H, wmax, 3), np.uint8)
            for k in range(i, j):
                c = crops[order[k]]
                x[k - i, :, :c.shape[1]] = c
            x = x.astype(np.float32).transpose(0, 3, 1, 2) / 127.5 - 1
            logits = self._rec_logits(np.ascontiguousarray(x))
            ids = logits.argmax(-1)
            z = logits - logits.max(-1, keepdims=True)
            p = 1 / np.exp(z).sum(-1)                     # 最大类别的 softmax 概率
            for k in range(i, j):
                row, pr, chars, cc, prev = ids[k - i], p[k - i], [], [], 0
                last_t = -99
                for t, cid in enumerate(row):               # CTC 解码：合并相邻重复，去掉空白
                    if cid != 0:
                        ch = self.chars[cid - 1]
                        if cid == prev:
                            cc[-1] = max(cc[-1], float(pr[t]))
                        elif chars and t - last_t <= 3 and chars[-1] != ch and VARIANT.get(chars[-1], chars[-1]) == VARIANT.get(ch, ch):
                            # 同一个符号的全角/半角两种写法紧挨着出现：模型拿不准，两个都输出了，只留把握大的
                            if float(pr[t]) > cc[-1]:
                                chars[-1], cc[-1] = ch, float(pr[t])
                        else:
                            chars.append(ch)
                            cc.append(float(pr[t]))
                        last_t = t
                    prev = cid
                lo, hi = 0, len(chars)
                while lo < hi and (chars[lo] == " " or cc[lo] < edge_min):
                    lo += 1
                while hi > lo and (chars[hi - 1] == " " or cc[hi - 1] < edge_min):
                    hi -= 1
                texts[order[k]] = "".join(chars[lo:hi])
                confs[order[k]] = float(np.mean(cc[lo:hi])) if hi > lo else 0.0
            i = j
        return texts, confs

    # ---- 整图 ----
    def read(self, image, scale=1.0, min_conf=0.0, roi=None):
        """整图识别。返回 [{"box": (x0,y0,x1,y1), "text", "conf", "det"[, "vertical": True]}]，按阅读顺序。
        scale: 检测前整体放大的倍数，字很小（<10px）时用 2。
        roi: (x0, y0, x1, y1)，只识别原图里这块区域（右、下边界不含）；返回的框仍是原图坐标。
             等同于先把这块裁出来再整张识别，跨过区域边界的文字只读得到里面的部分。"""
        img = to_rgb(image)
        if roi is not None:
            img, (ox, oy) = crop_roi(img, roi)
            items = self.read(img, scale, min_conf)
            for it in items:
                it["box"] = tuple(round(v + o, 1) for v, o in zip(it["box"], (ox, oy, ox, oy)))
            return items
        boxes = self.detect(img, scale)
        horiz = [(b, self.crop(img, b)) for b in boxes if not b[5]]
        horiz = [(b, c) for b, c in horiz if c is not None]
        texts, confs = self.recognize([c for _, c in horiz]) if horiz else ([], [])
        items = [{"box": tuple(round(v, 1) for v in b[:4]), "text": t, "conf": round(c, 4), "det": round(b[4], 4)}
                 for (b, _), t, c in zip(horiz, texts, confs) if t.strip() and c >= min_conf]
        for b in boxes:
            if b[5]:
                t, c = self.read_vertical(img, b)
                if t.strip() and c >= min_conf:
                    items.append({"box": tuple(round(v, 1) for v in b[:4]), "text": t, "conf": round(c, 4), "det": round(b[4], 4), "vertical": True})
        return [it for line in group_lines(items) for it in line]

    def read_vertical(self, img, box):
        """竖排的一列字：按“字数 ≈ 高 ÷ 宽”把这一列等分成若干格，每格缩放到 48 高后从左到右拼成一行，交给识别模型。
        字数拿不准，所以 n-1、n、n+1 都试一遍，取“读出的字数正好等于格数、且置信度最高”的那个。"""
        x0, y0, x1, y1 = box[:4]
        w, h = x1 - x0, y1 - y0
        X0, X1 = max(0, int(round(x0 - 0.06 * w))), min(img.shape[1], int(round(x1 + 0.06 * w)))
        cands = []
        for n in sorted({max(2, int(round(h / w)) + d) for d in (-1, 0, 1)}):
            ch = h / n
            cells = [img[max(0, int(round(y0 + i * ch))):int(round(y0 + (i + 1) * ch)), X0:X1] for i in range(n)]
            if any(c.shape[0] < 2 or c.shape[1] < 2 for c in cells):
                continue
            cells = [cv2.resize(c, (max(8, int(round(H * c.shape[1] / c.shape[0]))), H), interpolation=cv2.INTER_CUBIC if c.shape[0] < H else cv2.INTER_AREA) for c in cells]
            cands.append((n, np.concatenate(cells, 1)))
        if not cands:
            return "", 0.0
        texts, confs = self.recognize([c for _, c in cands])
        k = max(range(len(cands)), key=lambda i: confs[i] * (1.0 if len(texts[i].replace(" ", "")) == cands[i][0] else 0.5))
        return texts[k].replace(" ", ""), confs[k]

    def read_text(self, image, **kw):
        return "\n".join("  ".join(it["text"] for it in line) for line in group_lines(self.read(image, **kw)))


def crop_roi(img, roi):
    """按 (x0, y0, x1, y1) 裁出局部（裁到图像范围内），返回 (局部图, (x0, y0) 偏移)。"""
    x0, y0, x1, y1 = (int(np.floor(float(v) + 0.5)) for v in roi)   # 四舍五入，与 C++ 版一致
    x0, x1 = max(0, x0), min(img.shape[1], x1)
    y0, y1 = max(0, y0), min(img.shape[0], y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError(f"roi {tuple(roi)} 与 {img.shape[1]}x{img.shape[0]} 的图像没有足够的交集")
    return np.ascontiguousarray(img[y0:y1, x0:x1]), (x0, y0)


def parse_roi(s):
    """命令行的 "x0,y0,x1,y1" → 四元组。"""
    v = [float(t) for t in s.replace("，", ",").split(",")]
    if len(v) != 4 or v[2] <= v[0] or v[3] <= v[1]:
        raise argparse.ArgumentTypeError("--roi 应为 x0,y0,x1,y1，且 x1>x0、y1>y0")
    return tuple(v)


def decode_boxes(out, W, Hh, thr=0.5, min_area=2, min_score=MIN_SCORE):
    """检测模型输出 → 文字框。out: [7, h, w]（1/2 分辨率的 logits）。返回 [(x0, y0, x1, y1, 置信度, 是否竖排)]。

    核图二值化取连通域；每个连通域里的像素各自回归了到文字框四条边的距离，框的每条边取“靠近这条边的那些像素”
    给出的位置的中位数。沿文字方向的远端距离超出了感受野，所以左边界只听核左端附近的像素，右边界同理。"""
    prob = 1 / (1 + np.exp(-out[0]))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((prob > thr).astype(np.uint8), connectivity=4)
    boxes = []
    for i in range(1, n):
        bx, by, bw, bh, area = stats[i]
        if area < min_area:
            continue
        ys, xs = np.nonzero(lab[by:by + bh, bx:bx + bw] == i)
        score = float(prob[by + ys, bx + xs].mean())
        if score < min_score:
            continue
        d = DIST_UNIT * np.exp(np.clip(out[3:7, by + ys, bx + xs], -6, 6))       # [4, n]: 左 上 右 下
        cx, cy = 2.0 * (bx + xs) + 1, 2.0 * (by + ys) + 1
        near = 0.5 * min(float(np.median(d[0] + d[2])), float(np.median(d[1] + d[3])))
        x0 = float(np.median((cx - d[0])[2 * xs <= near]))
        x1 = float(np.median((cx + d[2])[2 * (bw - 1 - xs) <= near]))
        y0 = float(np.median((cy - d[1])[2 * ys <= near]))
        y1 = float(np.median((cy + d[3])[2 * (bh - 1 - ys) <= near]))
        x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(Hh), y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        vert = bool(out[2, by + ys, bx + xs].mean() > 0) and (y1 - y0) > 1.3 * (x1 - x0)
        boxes.append([x0, y0, x1, y1, score, vert, 2.0 * bx, 2.0 * (bx + bw)])
    # 同一行里左右相邻的两个框不应该重叠。两段文字挨得不远不近、模型拿不准该并还是该分的时候，回归出的边界会落在
    # “并”和“分”两种答案之间，于是两个框各自伸进对方一截，重叠处的字会被读两次。核是分开的，说明模型最终判了“分”，
    # 这时改用核的端点推算这条边（核 = 文字框每边内缩 SHRINK × 行高），仍然重叠就取两个核之间的中点。
    boxes.sort(key=lambda b: b[6])
    for i, a in enumerate(boxes):
        if a[5]:
            continue
        ha = a[3] - a[1]
        for b in boxes[i + 1:]:
            hb = b[3] - b[1]
            if b[5] or b[6] < a[7] or b[0] >= a[2] or min(a[3], b[3]) - max(a[1], b[1]) < 0.5 * min(ha, hb):
                continue
            a[2] = min(a[2], a[7] + SHRINK * ha)
            b[0] = max(b[0], b[6] - SHRINK * hb)
            if b[0] < a[2]:
                a[2] = b[0] = (a[7] + b[6]) / 2
    # 一段文字的核偶尔会断成两截，或者旁边的装饰长出一个低分的小核，它们各自回归出的框和正主大面积重叠：只留分数高的。
    kept = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        if b[2] - b[0] < 2:
            continue
        ab = (b[2] - b[0]) * (b[3] - b[1])
        for k in kept:
            inter = max(0.0, min(b[2], k[2]) - max(b[0], k[0])) * max(0.0, min(b[3], k[3]) - max(b[1], k[1]))
            if inter > 0.5 * min(ab, (k[2] - k[0]) * (k[3] - k[1])):
                break
        else:
            kept.append(b)
    return [tuple(b[:6]) for b in kept]


def group_lines(items):
    """把框分成行（纵向中心相差不到半个框高的算同一行），行内从左到右。"""
    lines = []
    for it in sorted(items, key=lambda it: (it["box"][1] + it["box"][3]) / 2):
        x0, y0, x1, y1 = it["box"]
        yc, h = (y0 + y1) / 2, y1 - y0
        for line in lines:
            if abs(line["yc"] - yc) < 0.5 * min(line["h"], h):
                line["items"].append(it)
                break
        else:
            lines.append({"yc": yc, "h": h, "items": [it]})
    return [sorted(line["items"], key=lambda it: it["box"][0]) for line in lines]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="中英文 OCR（CPU / ONNX）")
    ap.add_argument("image")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--models", default=MODEL_DIR)
    ap.add_argument("--roi", type=parse_roi, help="只识别 x0,y0,x1,y1 这块区域（原图像素坐标），输出的框仍是原图坐标")
    a = ap.parse_args()
    ocr = OCRLite(a.models, a.threads)
    if a.json:
        print(json.dumps(ocr.read(a.image, scale=a.scale, roi=a.roi), ensure_ascii=False, indent=1))
    else:
        print(ocr.read_text(a.image, scale=a.scale, roi=a.roi))
