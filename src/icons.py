"""图标负样本的字形筛选。

检测和识别的训练数据都拿符号 / 象形字体里“不在字符集里的字形”当图标：检测要学会不框它，识别要学会无视行首行尾的它。
但这些字体里有不少字形和字符集里的符号长得一模一样（⭐⭑🟊 之于 ★，⬤ 之于 ●，各种三角、方块、菱形……），
拿它们当图标等于告诉模型“★ 不是字”：名称后面的 ★ 会被识别吞掉、单独一行的 ★ 会检测不出来。

lookalikes() 找出这些字形：把字形和字符集里每个非汉字字符（外加几个笔画极简单的汉字）都缩放到同样大小，
容许 1 像素左右的偏差后几乎完全重合的，就算形近，不能当图标。

    python -I src/icons.py 输出.png     # 画出被剔除的字形和它撞上的字符，人工检查用
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from charset import COIL, Charset, is_hanzi
from fonts import load_coil_fonts, load_fonts

N = 32                 # 比较时把字形缩放到 N×N 以内（保持长宽比，居中）
MATCH = 0.90           # 双向重合比例都超过它才算形近
STAR, STAR_MATCH = "★☆", 0.70      # 对星形放宽：六角、八角的实心星缩到十几个像素就和 ★ 分不开了
COIL_NAME, COIL_MATCH = "螺旋", 0.90  # 螺旋形装饰符（charset.COIL，答案写成 @）的模板统一叫这个名字。放宽到 0.80 会把钟表、带圈字母等上百个圆形图标也剔掉，所以和别的字符用同一个阈值
SIMPLE_HANZI = "一二三十口日田工干土王人大小山川丁上下中"
_cache = {}


def _norm(M):
    """字形掩码 → N×N 的布尔图（裁到墨迹外接框，等比缩放，居中）。墨迹太少返回 None。"""
    bb = M.getbbox()
    if bb is None or (bb[2] - bb[0]) * (bb[3] - bb[1]) < 16:
        return None
    M = M.crop(bb)
    k = N / max(M.size)
    w, h = max(1, int(round(M.width * k))), max(1, int(round(M.height * k)))
    a = np.zeros((N, N), bool)
    x, y = (N - w) // 2, (N - h) // 2
    a[y:y + h, x:x + w] = np.asarray(M.resize((w, h), Image.BILINEAR)) > 96
    return a if a.sum() >= 4 else None


def _glyph(ft, ch, q=64):
    M = Image.new("L", (q * 3, q * 3), 0)
    ImageDraw.Draw(M).text((q // 2, q * 2), ch, font=ft, fill=255, anchor="ls")
    return _norm(M)


def _dilate(a):
    """[n, N, N] 布尔图各自膨胀 1 像素（3×3）。"""
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    out = np.zeros_like(a)
    for dy in range(3):
        for dx in range(3):
            out |= p[:, dy:dy + N, dx:dx + N]
    return out


def _templates(charset):
    """字符集里所有非汉字字符（加几个极简单的汉字）的标准字形，用黑体和宋体各画一遍。"""
    key = ("tpl", len(charset))
    if key not in _cache:
        fonts = [f for f in load_fonts() if f["cjk"] and f["style"] == "Regular"]
        pick = [next((f for f in fonts if name in f["family"]), None) for name in ("Noto Sans CJK", "Noto Serif CJK")]
        chars = [c for c in charset if c != " " and not is_hanzi(c)] + list(SIMPLE_HANZI)
        masks, names = [], []
        for f in pick:
            if f is None:
                continue
            ft = ImageFont.truetype(f["path"], 64, index=f["index"])
            for c in chars:
                if c in f["cov"]:
                    m = _glyph(ft, c)
                    if m is not None:
                        masks.append(m)
                        names.append(c)
        seen = set()
        for f in load_coil_fonts():                      # 螺旋形装饰符：每个字族取一款常规字重
            if f["family"] in seen or f["style"] not in ("Regular", "Book", "Medium"):
                continue
            seen.add(f["family"])
            ft = ImageFont.truetype(f["path"], 64, index=f["index"])
            for c in COIL:
                if c in f["cov"]:
                    m = _glyph(ft, c)
                    if m is not None:
                        masks.append(m)
                        names.append(COIL_NAME)
        T = np.stack(masks)
        _cache[key] = (T.reshape(len(T), -1).astype(np.float32), _dilate(T).reshape(len(T), -1).astype(np.float32), names)
    return _cache[key]


def lookalikes(path, cps, charset=None, detail=False):
    """字体 path 里的码位 cps 中，与字符集里某个字符形近的那些。返回码位集合；detail=True 时返回 {码位: 撞上的字符}。"""
    charset = charset if charset is not None else Charset().chars
    key = (path, len(charset))
    if key not in _cache:
        T, Td, names = _templates(charset)
        tsum = T.sum(1)
        ft = ImageFont.truetype(path, 64)
        hit = {}
        G, ok = [], []
        for cp in cps:
            g = _glyph(ft, chr(cp))
            if g is not None:
                G.append(g)
                ok.append(cp)
        if G:
            G = np.stack(G)
            Gf, Gd = G.reshape(len(G), -1).astype(np.float32), _dilate(G).reshape(len(G), -1).astype(np.float32)
            a = (Gf @ Td.T) / Gf.sum(1, keepdims=True)          # 字形的墨迹有多少落在模板附近
            b = (Gd @ T.T) / tsum[None]                          # 模板的墨迹有多少落在字形附近
            s = np.minimum(a, b)
            star = np.array([n in STAR for n in names])
            s = np.where(star[None] & (s >= STAR_MATCH), np.maximum(s, MATCH), s)
            coil = np.array([n == COIL_NAME for n in names])
            s = np.where(coil[None] & (s >= COIL_MATCH), np.maximum(s, MATCH), s)
            j = s.argmax(1)
            for i, cp in enumerate(ok):
                if s[i, j[i]] >= MATCH:
                    hit[cp] = names[j[i]]
        _cache[key] = hit
    hit = _cache[key]
    return {cp: c for cp, c in hit.items() if cp in set(cps)} if detail else {cp for cp in cps if cp in hit}


if __name__ == "__main__":
    import sys
    from fontTools.ttLib import TTFont
    from det_parts import ICON_FONT_DIR, ICON_FONTS
    chars = Charset().chars
    cset = set(chars)
    rows = []
    for fn in ICON_FONTS:
        path = os.path.join(ICON_FONT_DIR, fn)
        if not os.path.exists(path):
            continue
        cps = [cp for cp in TTFont(path, lazy=True).getBestCmap() if cp >= 0x2190 and chr(cp) not in cset]
        hit = lookalikes(path, cps, chars, detail=True)
        print(f"{fn}: 候选 {len(cps)}，形近剔除 {len(hit)}")
        by = {}
        for cp, c in hit.items():
            by.setdefault(c, []).append(cp)
        for c, lst in sorted(by.items(), key=lambda kv: -len(kv[1])):
            print(f"   {c}  ← " + " ".join(f"U+{cp:04X}" for cp in sorted(lst)[:14]) + (" …" if len(lst) > 14 else ""))
            rows.append((path, c, sorted(lst)))
    if len(sys.argv) > 1:
        ref = next(f for f in load_fonts() if f["cjk"] and f["style"] == "Regular" and "Noto Sans CJK" in f["family"])
        rft = ImageFont.truetype(ref["path"], 40, index=ref["index"])
        sheet = Image.new("RGB", (48 * 26, 52 * len(rows)), (30, 30, 30))
        d = ImageDraw.Draw(sheet)
        for i, (path, c, lst) in enumerate(rows):
            d.text((4, i * 52 + 44), c, font=rft, fill=(120, 255, 120), anchor="ls")
            ft = ImageFont.truetype(path, 40)
            for k, cp in enumerate(lst[:24]):
                d.text((100 + k * 48, i * 52 + 44), chr(cp), font=ft, fill=(255, 255, 255), anchor="ls")
        sheet.save(sys.argv[1])
