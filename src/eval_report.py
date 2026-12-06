"""对一个识别模型存档做评测，并生成可视化对照图。

用法: python -I eval_report.py <存档.pt> <输出目录>
所有测试图都用训练中没见过的留出字体渲染。
"""
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidfuzz.distance import Levenshtein

from charset import Charset
from fonts import load_fonts
from rec_data import ctc_ok, get_sampler, load_val
from rec_infer import evaluate, load_model, recognize
from render import H, Renderer

PROBES = ["麒灵袋", "麒麟袋", "9999999", "99999999999999999999", "1111111111", "llllIIII1111", "天未亮", "天末亮",
          "己已巳", "你好，世界！", "Hello World", "The quick brown fox jumps", "￥1,299.00", "2024年3月15日 12:30",
          "烈焰之剑 +15", "Lv.35 x999", "α+β≥γ", "登录 / 注册", "剩余时间：00:59:59", "O0o1lI|"]
SIZES = [10, 12, 14, 18, 24, 32, 48, 72]


def gen(rd, ts, r, n, kind=None, size=None):
    out = []
    while len(out) < n:
        t = ts.cs.normalize(kind(r)).strip()[:80] if kind else ts.sample(r)
        if not t:
            continue
        res = rd.render(t, r, size=size)
        if res is not None and ctc_ok(res[1], res[0].shape[1]):
            out.append(res)
    return out


def main(ckpt, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cs = Charset()
    model, ck = load_model(ckpt)
    ts, rd = get_sampler(), Renderer("val")
    print(f"存档: {ckpt}\n已训练 {ck['samples']/1e6:.2f}M 张图, {ck['train_sec']/60:.1f} 分钟, {ck['step']} 步\n")

    val = load_val()
    cacc, lacc, preds = evaluate(model, val, cs)
    print(f"[总体] 验证集 {len(val)} 行: 字符准确率 {cacc*100:.2f}%  整行全对率 {lacc*100:.2f}%\n")

    print("[按文本类型]  字符准确率 / 整行全对率")
    names = {"zh_snip": "中文句子片段", "zh_corrupt": "被篡改的中文句子", "en_snip": "英文片段", "mixed": "中英混排",
             "rand_hanzi": "随机汉字串", "rand_any": "随机字符+符号", "numeric": "数字/日期/金额", "repeat": "重复字符串",
             "confuse": "形近字串", "label": "道具名式短标签"}
    for i, fn in enumerate(ts.kind_fns):
        items = gen(rd, ts, random.Random(5000 + i), 400, kind=fn)
        c, l, _ = evaluate(model, items, cs)
        print(f"  {names[fn.__name__]:<12s} {c*100:6.2f}% / {l*100:6.2f}%")

    print("\n[按原始字号]  字符准确率 / 整行全对率（字号 = 渲染时的像素高度，之后统一缩放到 48）")
    for s in SIZES:
        items = gen(rd, ts, random.Random(7000 + s), 400, size=s)
        c, l, _ = evaluate(model, items, cs)
        print(f"  {s:3d}px  {c*100:6.2f}% / {l*100:6.2f}%")

    print("\n[重复字符计数]  n 个相同字符，个数完全正确的比例")
    for size in (12, 20, 40):
        row = []
        for n in (3, 7, 12, 20):
            r = random.Random(size * 100 + n)
            items = []
            while len(items) < 150:
                res = rd.render(r.choice("0123456789") * n, r, size=size)
                if res is not None and len(res[1]) == n:
                    items.append(res)
            p, _ = recognize(model, [im for im, _ in items], cs)
            row.append(f"{n}个:{sum(a == b for a, (_, b) in zip(p, items))/len(items)*100:5.1f}%")
        print(f"  {size}px  " + "  ".join(row))

    print("\n[指定样例]  每个字符串在 4 种字号下各渲染一次（随机配色、留出字体）")
    r = random.Random(42)
    probe_items = []
    for t in PROBES:
        for size in (12, 18, 28, 44):
            res = None
            while res is None:
                res = rd.render(t, r, size=size)
            probe_items.append((res[0], res[1], size))
    p, _ = recognize(model, [x[0] for x in probe_items], cs)
    for i, t in enumerate(PROBES):
        outs = p[i * 4:(i + 1) * 4]
        ok = sum(o == probe_items[i * 4 + k][1] for k, o in enumerate(outs))
        print(f"  {t!r:28s} {ok}/4  " + " | ".join(outs))

    # 对照图：左边是输入图像，右边是模型输出（错的标红并附上正确答案）
    font_path = next(f for f in load_fonts() if f["family"] == "Noto Sans CJK SC" and f["style"] == "Regular")
    ft = ImageFont.truetype(font_path["path"], 22, index=font_path["index"])
    r = random.Random(3)
    idx = r.sample(range(len(val)), 36)
    probe_idx = r.sample(range(len(probe_items)), 14)
    rows = [(val[i][0], preds[i], val[i][1]) for i in idx] + [(probe_items[i][0], p[i], probe_items[i][1]) for i in probe_idx]
    rows = [x for x in rows if x[0].shape[1] <= 900]
    RH = H + 10
    sheet = Image.new("RGB", (1900, RH * len(rows) + 10), (30, 30, 30))
    d = ImageDraw.Draw(sheet)
    for k, (im, pr, gt) in enumerate(rows):
        y = 5 + k * RH
        sheet.paste(Image.fromarray(im), (5, y))
        good = pr == gt
        d.text((920, y + 8), pr, font=ft, fill=(120, 230, 120) if good else (255, 110, 110))
        if not good:
            d.text((920 + min(ft.getlength(pr) + 30, 520), y + 8), "正确: " + gt, font=ft, fill=(170, 170, 170))
    path = os.path.join(out_dir, "samples.png")
    sheet.save(path)
    print(f"\n对照图: {path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
