"""裁得很紧的小图：一行文字，四周只留 0–3 像素的边（文字贴着图片边缘），检测 + 识别一起算，按字号统计完全读对的比例。
字体用留出字体，文字用采样器的各种类型（真实语料、随机汉字、数字、标签……）。

题目固定存在 data/tight_crop.pkl（8 种字号各 150 张，fetch_data.py eval 下载），文件不存在时才现场生成一次。
不固定的话，采样器每加一种文本类型题目就全变了，前后的成绩没法比。

用法: python -I tight_crop_test.py [含 ocr_lite.py 的目录 [模型目录]]      默认用 src/ 和 models/
"""
import importlib.util
import os
import pickle
import random
import sys

import numpy as np

from charset import ROOT, to_label

SET_PATH = os.path.join(ROOT, "data", "tight_crop.pkl")
SIZES, N = (10, 12, 14, 16, 20, 28, 40, 64), 150


def make_set():
    """生成题目：[(字号, 图像 uint8, 答案)]。"""
    from det_data import PageGen
    from rec_data import get_sampler
    from render import _far_color, _rand_color
    get_sampler()
    gen, r = PageGen("val"), random.Random(2026)
    out = []
    for size in SIZES:
        n = 0
        while n < N:
            text = gen.ts.sample(r, r.randint(1, 12))
            ln = gen._line(text, r, size, soft_ok=False)
            if ln is None or not ln["text"].strip() or ln["text"] != ln["text"].strip() or "  " in ln["text"]:
                continue
            m = ln["mask"]
            l, t, rr, b = (r.randint(0, 3) for _ in range(4))
            bg = _rand_color(r)
            fg = _far_color(r, bg, 200)
            img = np.broadcast_to(bg, (m.shape[0] + t + b, m.shape[1] + l + rr, 3)).copy()
            a = m[..., None]
            img[t:t + m.shape[0], l:l + m.shape[1]] = img[t:t + m.shape[0], l:l + m.shape[1]] * (1 - a) + fg * a
            out.append((size, np.clip(img, 0, 255).astype(np.uint8), ln["text"]))
            n += 1
    return out


if __name__ == "__main__":
    if not os.path.exists(SET_PATH):
        items = make_set()
        with open(SET_PATH + ".tmp", "wb") as f:
            pickle.dump(items, f)
        os.replace(SET_PATH + ".tmp", SET_PATH)
        print(f"已生成题目 {SET_PATH}（{len(items)} 张）")
    with open(SET_PATH, "rb") as f:
        items = pickle.load(f)
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "src")
    models = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "models")
    spec = importlib.util.spec_from_file_location("ocr_lite_under_test", os.path.join(src, "ocr_lite.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ocr = mod.OCRLite(models, threads=16)
    for size in SIZES:
        sub = [(im, t) for s, im, t in items if s == size]
        ok = 0
        for im, t in sub:
            got = "".join("".join(it["text"].split()) for it in sorted(ocr.read(im), key=lambda it: it["box"][0]))
            ok += to_label(got) == to_label("".join(t.split()))       # 两边都合并写法后再比
        print(f"  字号 {size:2d}px: 完全读对 {ok}/{len(sub)} = {ok / len(sub):.0%}")
