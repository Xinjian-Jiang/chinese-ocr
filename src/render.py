"""文字行图像合成：随机字体、字号、前景/背景配色、描边、阴影、退化，输出高 48 的 RGB 图。"""
import glob
import io
import math
import os
import random
from collections import OrderedDict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from charset import COIL, ROOT, Charset, to_label
from fonts import load_coil_fonts, load_fonts
from icons import lookalikes

H = 48           # 识别模型输入高度
MAXW = 1280      # 输入最大宽度
_RESAMPLE = [Image.BILINEAR, Image.BICUBIC, Image.LANCZOS, Image.BOX]


def _rand_color(r):
    return np.array([r.randint(0, 255), r.randint(0, 255), r.randint(0, 255)], np.float32)


def _far_color(r, ref, lo, hi=1e9):
    """取一个与 ref 的距离（三通道绝对差之和）落在 [lo, hi] 内的随机颜色。"""
    for _ in range(60):
        c = _rand_color(r)
        d = float(np.abs(c - ref).sum())
        if lo <= d <= hi:
            return c
    c = np.where(ref > 127, ref - lo / 2.5, ref + lo / 2.5)
    return np.clip(c, 0, 255).astype(np.float32)


AMBIG_GROUPS = ["Il1|", "O0"]            # 在一部分字体里字形完全相同的字符，见 Renderer._ambiguous
AMBIG_CHARS = frozenset("".join(AMBIG_GROUPS))
ICON_FONT_DIR = os.path.join(ROOT, "data", "fonts", "usr", "share", "fonts", "truetype", "noto")   # fonts-noto-core / fonts-noto-extra 解包后的位置
ICON_FONTS = ["NotoSansEgyptianHieroglyphs-Regular.ttf", "NotoSansAnatolianHieroglyphs-Regular.ttf", "NotoSansSymbols2-Regular.ttf",
              "NotoSansSymbols-Regular.ttf", "NotoSansLinearB-Regular.ttf"]
_ICONS = None


def icon_mask(r, size, charset):
    """一个高约 size 像素的小图标掩码（象形或符号字形；取不到时退化成带孔的圆角块）。"""
    global _ICONS
    if _ICONS is None:
        from fontTools.ttLib import TTFont
        _ICONS = []
        for fn in ICON_FONTS:
            path = os.path.join(ICON_FONT_DIR, fn)
            if os.path.exists(path):
                try:
                    cps = [cp for cp in TTFont(path, lazy=True).getBestCmap() if cp >= 0x2190 and chr(cp) not in charset]
                    bad = lookalikes(path, cps)                # 和 ★●▲ 这些字符集里的符号长得一样的字形不能当“要无视的图标”
                    cps = [cp for cp in cps if cp not in bad]
                    if len(cps) >= 20:
                        _ICONS.append((path, cps))
                except Exception:
                    pass
    size = max(8, int(size))
    if _ICONS and r.random() < 0.7:
        path, cps = r.choice(_ICONS)
        q = max(16, int(round(size / 8)) * 8)
        ft = ImageFont.truetype(path, q)
        M = Image.new("L", (int(q * 2.6) + 8, int(q * 3)), 0)
        ImageDraw.Draw(M).text((4, q * 2), chr(r.choice(cps)), font=ft, fill=255, anchor="ls")
        bb = M.getbbox()
        if bb and bb[2] - bb[0] >= q * 0.3 and bb[3] - bb[1] >= q * 0.3:
            M = M.crop(bb)
            return np.asarray(M.resize((int(min(size * 1.8, max(4, M.width * size / M.height))), size), Image.BILINEAR), np.float32) / 255.0
    w = int(size * r.uniform(0.7, 1.3))
    M = Image.new("L", (w, size), 0)
    d = ImageDraw.Draw(M)
    d.rounded_rectangle([0, 0, w - 1, size - 1], radius=r.randint(0, size // 2), fill=255)
    for _ in range(r.randint(1, 3)):
        x0, y0 = r.randint(0, w // 2), r.randint(0, size // 2)
        (d.ellipse if r.random() < 0.5 else d.rectangle)([x0, y0, x0 + r.randint(2, max(3, w // 2)), y0 + r.randint(2, max(3, size // 2))], fill=0)
    return np.asarray(M, np.float32) / 255.0


class Renderer:
    def __init__(self, split="train"):
        self.cs = Charset()
        self._charset = set(self.cs.chars)
        fonts = load_fonts()
        for f in fonts:
            f["covset"] = frozenset(f["cov"])
        sel = [f for f in fonts if f["holdout"] == (split == "val")]
        self.cjk = [f for f in sel if f["cjk"]]
        fams = {}
        for f in sel:
            if not f["cjk"]:
                fams.setdefault(f["family"], []).append(f)
        self.lat_fams = list(fams.values())
        # 屏幕上最常见的是黑体，其次宋体，给它们更高的采样权重（按字族均分到各字重）
        fam_w = {}
        for f in self.cjk:
            fam_w.setdefault(f["family"], 0)
            fam_w[f["family"]] += 1
        def w(f):
            n = f["family"]
            base = 5.0 if "Noto Sans" in n else 2.5 if ("Micro Hei" in n or "Noto Serif" in n) else 1.5 if ("Zen Hei" in n or "Droid" in n) else 1.0
            return base / fam_w[n]
        self.cjk_w = [w(f) for f in self.cjk]
        # 主字体缺字时的后备字体（覆盖最全的几个，训练/验证共用）
        fb = [f for f in fonts if f["cjk"]]
        fb.sort(key=lambda f: (-("Noto Sans" in f["family"] and f["style"] == "Regular"), -f["n_cov"]))
        self.fallbacks = fb[:6]
        # 螺旋形装饰符（charset.COIL）不在任何训练字体的覆盖表里，要从泰文 / 老挝文 / 高棉文字体里取字形：
        # 字符 → 按字族分组的字体表（先选字族再选字重，免得字重多的字族占满）
        self.coil = {}
        for f in load_coil_fonts():
            f["covset"] = frozenset(f["cov"])
            for c in f["covset"]:
                self.coil.setdefault(c, {}).setdefault(f["family"], []).append(f)
        self.coil = {c: list(fams.values()) for c, fams in self.coil.items()}
        self._cache = OrderedDict()
        self._ambig = {}
        # 真实照片背景（压在图片上的文字）。最后 60 张留给验证/测试。
        photos = sorted(glob.glob(os.path.join(ROOT, "data", "bg_photos", "*.jpg")))
        self.photos = photos[-60:] if split == "val" else photos[:-60]
        self._photo_cache = OrderedDict()

    def _photo_patch(self, r, h, w):
        p = r.choice(self.photos)
        im = self._photo_cache.get(p)
        if im is None:
            try:
                im = Image.open(p).convert("RGB")
            except Exception:
                return None
            self._photo_cache[p] = im
            if len(self._photo_cache) > 16:
                self._photo_cache.popitem(last=False)
        W, Hh = im.size
        k = math.exp(r.uniform(math.log(0.4), math.log(4.0)))     # 纹理相对文字的粗细随机
        cw, ch = min(W, max(8, int(w * k))), min(Hh, max(4, int(h * k)))
        x, y = r.randint(0, W - cw), r.randint(0, Hh - ch)
        return np.asarray(im.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BILINEAR), np.float32).copy()

    # ---- 字体 ----
    def _font(self, f, size):
        key = (f["path"], f["index"], size)
        ft = self._cache.get(key)
        if ft is None:
            ft = ImageFont.truetype(f["path"], size, index=f["index"], layout_engine=ImageFont.Layout.BASIC)
            self._cache[key] = ft
            if len(self._cache) > 400:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return ft

    def _pick(self, text, r):
        if text.isascii() and r.random() < 0.75:
            return r.choice(r.choice(self.lat_fams)), None
        main = r.choices(self.cjk, self.cjk_w)[0]
        lat = r.choice(r.choice(self.lat_fams)) if (not text.isascii() and r.random() < 0.3) else None
        return main, lat

    def _pick_coil(self, text, r):
        """文本里有螺旋形装饰符时，给它挑一款带这个字形的字体（一行里的几个装饰符用同一款）；没有就返回 None。"""
        c = next((c for c in text if c in COIL), None)
        fams = self.coil.get(c) if c is not None else None
        return r.choice(r.choice(fams)) if fams else None

    def _runs(self, text, main, lat, per_char, coil=None):
        """把文本切成 (字体, 字符串) 片段；任何字体都不支持的字符被丢弃。coil: 螺旋形装饰符用的字体（_pick_coil 选出的）。"""
        runs, cur_f, cur = [], None, []
        for c in text:
            if c in COIL:
                if coil is None or c not in coil["covset"]:
                    continue
                f = coil
            elif c == " " and cur_f is not None:
                f = cur_f
            elif lat is not None and c.isascii() and c in lat["covset"]:
                f = lat
            elif c in main["covset"]:
                f = main
            else:
                f = next((x for x in self.fallbacks if c in x["covset"]), None)
                if f is None:
                    continue
            if f is cur_f and not per_char:
                cur.append(c)
            else:
                if cur:
                    runs.append((cur_f, "".join(cur)))
                cur_f, cur = f, [c]
        if cur:
            runs.append((cur_f, "".join(cur)))
        return runs

    # ---- 背景 ----
    def _bg(self, r, h, w):
        """返回 (背景数组, 是否复杂背景)。"""
        if self.photos and r.random() < 0.17:          # 照片
            ph = self._photo_patch(r, h, w)
            if ph is not None:
                return ph, True
        k = r.random()
        c1 = _rand_color(r)
        if k < 0.14:                                   # 浅色底
            c1 = np.array([r.randint(222, 255)] * 3, np.float32) + np.array([r.randint(-12, 0) for _ in range(3)], np.float32)
            return np.broadcast_to(np.clip(c1, 0, 255), (h, w, 3)).copy(), False
        if k < 0.22:                                   # 深色底
            c1 = np.array([r.randint(0, 45) for _ in range(3)], np.float32)
            return np.broadcast_to(c1, (h, w, 3)).copy(), False
        if k < 0.55:                                   # 任意纯色
            return np.broadcast_to(c1, (h, w, 3)).copy(), False
        if k < 0.68:                                   # 渐变
            c2 = _rand_color(r) if r.random() < 0.3 else np.clip(c1 + np.array([r.uniform(-90, 90) for _ in range(3)], np.float32), 0, 255)
            ang = r.uniform(0, math.pi)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            t = xx / max(w - 1, 1) * math.cos(ang) + yy / max(h - 1, 1) * math.sin(ang)
            t = (t - t.min()) / max(float(t.max() - t.min()), 1e-6)
            return c1 + (c2 - c1) * t[..., None], False
        if k < 0.83:                                   # 色块云（模拟压在图片上的文字）
            gh = r.randint(2, 4)
            gw = r.randint(2, max(3, min(24, int(w / h * r.uniform(1, 3)))))
            if r.random() < 0.5:
                g = np.array([[_rand_color(r) for _ in range(gw)] for _ in range(gh)])
            else:
                amp = r.uniform(20, 110)
                g = np.clip(c1 + np.random.default_rng(r.getrandbits(32)).uniform(-amp, amp, (gh, gw, 3)), 0, 255)
            im = Image.fromarray(g.astype(np.uint8)).resize((w, h), r.choice([Image.BICUBIC, Image.BILINEAR]))
            return np.asarray(im, np.float32).copy(), True
        if k < 0.93:                                   # 杂物：矩形、线条、椭圆
            im = Image.new("RGB", (w, h), tuple(int(x) for x in c1))
            d = ImageDraw.Draw(im)
            for _ in range(r.randint(1, 8)):
                col = tuple(int(x) for x in (_rand_color(r) if r.random() < 0.6 else np.clip(c1 + r.uniform(-60, 60), 0, 255)))
                x0, y0 = r.randint(-w // 4, w), r.randint(-h // 2, h)
                x1, y1 = x0 + r.randint(2, max(3, w // 2)), y0 + r.randint(2, max(3, h * 2))
                s = r.random()
                if s < 0.45:
                    d.rectangle([x0, y0, x1, y1], fill=col)
                elif s < 0.7:
                    d.ellipse([x0, y0, x1, y1], fill=col)
                else:
                    d.line([x0, y0, r.randint(0, w), r.randint(0, h)], fill=col, width=r.randint(1, max(1, h // 8)))
            return np.asarray(im, np.float32).copy(), True
        c2 = _rand_color(r)                             # 双色拼接（文字跨过按钮/面板边界）
        bg = np.broadcast_to(c1, (h, w, 3)).copy()
        if r.random() < 0.6:
            bg[:, r.randint(w // 10, max(w // 10 + 1, w * 9 // 10)):] = c2
        else:
            bg[r.randint(h // 6, max(h // 6 + 1, h * 5 // 6)):] = c2
        return bg, True

    # ---- 主流程 ----
    def _ambiguous(self, f):
        """这款字体里字形几乎相同、单看图像分不开的字符（很多无衬线体的 I 和 l，少数字体的 1 和 l、O 和 0）。"""
        key = (f["path"], f["index"])
        amb = self._ambig.get(key)
        if amb is None:
            ft = self._font(f, 48)
            masks = {}
            for c in AMBIG_CHARS:
                if c in f["covset"]:
                    M = Image.new("L", (96, 96), 0)
                    ImageDraw.Draw(M).text((24, 64), c, font=ft, fill=255, anchor="ls")
                    bb = M.getbbox()
                    if bb:
                        masks[c] = np.asarray(M.crop((bb[0], 0, bb[0] + 64, 96))) > 128     # 左端对齐，纵向位置保留
            amb = set()
            for g in AMBIG_GROUPS:
                for i, a in enumerate(g):
                    for b in g[i + 1:]:
                        if a in masks and b in masks and (masks[a] & masks[b]).sum() > 0.9 * (masks[a] | masks[b]).sum():
                            amb.update((a, b))
            amb = self._ambig[key] = frozenset(amb)
        return amb

    def render(self, text, r, size=None, strict=False):
        """返回 (uint8 数组 [48, W, 3], 答案)；失败返回 None。答案是实际画出的文本经 charset.to_label 合并写法之后的结果。
        strict: 文本是没有上下文的随机串。这时不能用“把其中某两个字符画成一样”的字体，否则答案无从判断，
                只会教模型在所有字体上都拿不准；有上下文的文本（单词、数字）不受限制，模型应当学会靠上下文分辨。"""
        main, lat = self._pick(text, r)
        coil = self._pick_coil(text, r)
        if strict and not AMBIG_CHARS.isdisjoint(text):
            for _ in range(8):
                if not any(c in AMBIG_CHARS and c in self._ambiguous(lat if (lat is not None and c in lat["covset"]) else main) for c in text):
                    break
                main, lat = self._pick(text, r)
            else:
                return None
        if size is None:
            # 屏幕文字多在 10–20px，这一段额外加权
            lo, hi = (10, 18) if r.random() < 0.3 else (10, 80)
            size = int(round(math.exp(r.uniform(math.log(lo), math.log(hi)))))
        spacing = 0.0 if r.random() < 0.78 else r.uniform(-0.05, 0.3) * size
        # 两段式：“抗性 + 61      （+61）”这种一行两段、中间隔着宽间隙、右段换颜色的排版。答案里间隙只算一个空格。
        two_seg = len(text) >= 3 and r.random() < 0.10
        seg_gap = size * r.uniform(0.8, 3.5) if two_seg else 0.0
        if two_seg:
            spacing = 0.0
        per_char = spacing != 0.0 or two_seg
        lat_size = max(8, int(round(size * r.uniform(0.9, 1.05)))) if lat else size
        coil_size = max(8, int(round(size * r.uniform(0.85, 1.15)))) if coil else size      # 后备字体画出来的装饰符，大小和正文略有出入
        adv_limit = MAXW * 0.92 / (H / (1.15 * size))

        for _ in range(4):
            runs = self._runs(text, main, lat, per_char, coil)
            if not runs:
                return None
            fts = [self._font(f, lat_size if f is lat else coil_size if f is coil else size) for f, _ in runs]
            advs = [ft.getlength(s) + (spacing if per_char else 0.0) for ft, (_, s) in zip(fts, runs)]
            seg_k = -1
            if two_seg and len(runs) >= 3:
                sp = [i for i in range(1, len(runs) - 1) if runs[i][1] == " "]
                if sp and r.random() < 0.7:
                    seg_k = r.choice(sp) + 1                    # 在已有的空格处断开
                else:
                    cand = [i for i in range(1, len(runs)) if runs[i][1] != " " and runs[i - 1][1] != " "]
                    seg_k = r.choice(cand) if cand else -1
                if seg_k > 0:
                    advs[seg_k - 1] += seg_gap
            total = sum(advs)
            if total <= adv_limit:
                break
            text = text[:max(1, int(len(text) * adv_limit / total * 0.95))].rstrip() or text[:1]
        else:
            return None
        drawn = "".join(s for _, s in runs)
        if not drawn.strip():
            return None
        if seg_k > 0 and runs[seg_k - 1][1] != " ":
            drawn = "".join(s for _, s in runs[:seg_k]) + " " + "".join(s for _, s in runs[seg_k:])

        pad = int(size * 1.2) + 4
        CW, CH = int(total) + 2 * pad, int(size * 4.4) + 8
        base = int(size * 2.5)
        bold = size >= 16 and r.random() < 0.06
        outline = 0
        M = Image.new("L", (CW, CH), 0)
        d = ImageDraw.Draw(M)
        d.fontmode = "1" if r.random() < 0.04 else "L"      # 少量无抗锯齿（像素风）
        x = float(pad)
        x_split = None
        for i, (ft, (_, s), a) in enumerate(zip(fts, runs, advs)):
            if i == seg_k:
                x_split = x - seg_gap / 2
            d.text((x, base), s, fill=255, font=ft, anchor="ls", stroke_width=1 if bold else 0)
            x += a
        if x_split is None and r.random() < 0.035:           # 下划线 / 删除线
            y = base + int(size * 0.12) if r.random() < 0.75 else base - int(size * 0.32)
            d.line([pad, y, pad + total, y], fill=255, width=max(1, size // 14))
        bbox = M.getbbox()
        if bbox is None:
            return None

        # 相邻行的残边：上下各画一行，裁剪时会带进一点
        neighbors = r.random() < 0.12
        if neighbors:
            gap = int(size * r.uniform(1.05, 1.5))
            ft0 = self._font(main, size)
            nb = "".join(c for c in drawn if c in main["covset"]) or "0"
            k = r.randrange(len(nb))
            for yy in (base - gap, base + gap):
                if r.random() < 0.8:
                    d.text((pad + r.uniform(-size, size), yy), nb[k:] + nb[:k], fill=255, font=ft0, anchor="ls")

        # 倾斜（假斜体）与小角度旋转
        if r.random() < 0.07:
            kx = r.uniform(0.08, 0.3) * (1 if r.random() < 0.85 else -1)
            M = M.transform(M.size, Image.AFFINE, (1, kx, -kx * base, 0, 1, 0), Image.BILINEAR)
            l, t, rr, b = bbox
            bbox = (int(l - abs(kx) * size), t, int(rr + abs(kx) * size), b)
        if r.random() < 0.08:
            amax = min(3.0, math.degrees(math.atan(0.5 * size / max(total / 2, 1))))
            ang = r.uniform(-amax, amax)
            M = M.rotate(ang, Image.BILINEAR, center=(CW / 2, base - size * 0.35))
            dy = int(abs(math.sin(math.radians(ang))) * total / 2) + 1
            l, t, rr, b = bbox
            bbox = (l, t - dy, rr, b + dy)

        # 裁剪框：墨迹外接框与字框的混合，再加随机边距（模拟检测框误差）
        l, t, rr, b = bbox
        if (b - t) < 0.55 * size or r.random() < 0.5:
            k = r.uniform(0.8, 1.02)
            c, hh = base - 0.36 * size, 0.52 * size * k
            t, b = min(t, c - hh), max(b, c + hh)
        if neighbors:
            mt, mb = r.uniform(0.05, 0.4) * size, r.uniform(0.05, 0.4) * size
        else:
            mt, mb = r.uniform(-0.04, 0.2) * size, r.uniform(-0.04, 0.2) * size
        mx = 1.0 if r.random() < 0.06 else 0.45
        ml, mr = r.uniform(0, mx) * size, r.uniform(0, mx) * size
        # 行首或行尾紧挨着一个小图标（游戏界面里的属性图标、货币图标）。图标不属于答案，模型要学会无视它。
        clutter = None
        if r.random() < 0.10:
            ic = icon_mask(r, size * r.uniform(0.7, 1.3), self._charset)
            gap = size * r.uniform(0.05, 0.5)
            side = "l" if r.random() < 0.7 else "r"
            room = gap + ic.shape[1] * r.uniform(0.35, 1.0)      # 图标可能只露出一部分
            if side == "l":
                ml = room
            else:
                mr = room
            clutter = (ic, gap, side)
        box = (max(0, int(l - ml)), max(0, int(t - mt)), min(CW, int(math.ceil(rr + mr))), min(CH, int(math.ceil(b + mb))))
        w, h = box[2] - box[0], box[3] - box[1]
        if w < 4 or h < 4:
            return None
        M = M.crop(box)

        # 配色
        bg, complex_bg = self._bg(r, h, w)
        bg_mean = bg.reshape(-1, 3).mean(0)
        low = (not complex_bg) and r.random() < 0.12
        force_outline = False
        if complex_bg:
            # 花背景：在若干候选色里选“与背景各处都拉得开”的那个；实在拉不开就压平背景或强制描边
            px = bg[::max(1, h // 8), ::max(1, w // 48)].reshape(-1, 3)
            best, best_d = None, -1.0
            for _ in range(8):
                c = _rand_color(r)
                dd = float(np.percentile(np.abs(px - c).sum(1), 8))
                if dd > best_d:
                    best, best_d = c, dd
            fg = best
            if best_d < 110:
                if r.random() < 0.5:
                    force_outline = True
                else:
                    bg = bg_mean + (bg - bg_mean) * 0.3
                    fg = _far_color(r, bg_mean, 200)
        else:
            fg = _far_color(r, bg_mean, 60, 150) if low else _far_color(r, bg_mean, 170)
        a = np.asarray(M, np.float32) / 255.0
        if r.random() < 0.05:
            a = a * r.uniform(0.6, 0.95)                      # 半透明文字
        out = bg
        if clutter is not None:
            ic, gap, side = clutter
            ix = int(l - box[0] - gap - ic.shape[1]) if side == "l" else int(rr - box[0] + gap)
            iy = int((h - ic.shape[0]) / 2 + r.uniform(-0.1, 0.1) * size)
            icol = fg if r.random() < 0.4 else _far_color(r, bg_mean, 120)
            x0, y0, x1, y1 = max(0, ix), max(0, iy), min(w, ix + ic.shape[1]), min(h, iy + ic.shape[0])
            if x1 > x0 and y1 > y0:
                ia = ic[y0 - iy:y1 - iy, x0 - ix:x1 - ix, None]
                if r.random() < 0.4:                          # 图标带描边
                    oa = np.asarray(Image.fromarray((ic * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)), np.float32)[y0 - iy:y1 - iy, x0 - ix:x1 - ix, None] / 255.0
                    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - oa) + _far_color(r, icol, 200) * oa
                out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - ia) + icol * ia

        # 文字装饰：硬描边 / 发光（模糊的光晕，游戏界面和压图文字常用）/ 偏移投影，三选一或都没有
        e = r.random()
        if low:
            effect = None
        elif force_outline:
            effect = "outline" if e < 0.6 else "glow"
        elif e < (0.22 if complex_bg else 0.07):
            effect = "outline"
        elif e < (0.40 if complex_bg else 0.13):
            effect = "glow"
        elif e < (0.48 if complex_bg else 0.21):
            effect = "shadow"
        else:
            effect = None
        if effect == "outline":
            outline = max(1, int(size * r.uniform(0.04, 0.11)))
            oc = _far_color(r, fg, 200)
            ao = np.asarray(M.filter(ImageFilter.MaxFilter(2 * outline + 1)), np.float32) / 255.0
            out = out * (1 - ao[..., None]) + oc * ao[..., None]
        elif effect == "glow":
            outline = 1
            gw = max(0.8, size * r.uniform(0.04, 0.13))
            g = M.filter(ImageFilter.MaxFilter(3)) if r.random() < 0.5 else M
            ag = np.clip(np.asarray(g.filter(ImageFilter.GaussianBlur(gw)), np.float32) / 255.0 * r.uniform(1.5, 4.0), 0, 1)
            gc = _far_color(r, fg, 220)
            out = out * (1 - ag[..., None]) + gc * ag[..., None]
        elif effect == "shadow":
            dx, dy = r.randint(-2, 3), r.randint(1, 3)
            k = max(1, size // 14)
            sh = np.roll(a, (dy * k, dx * k), (0, 1)) * r.uniform(0.4, 1.0)
            if r.random() < 0.4:                              # 柔和阴影
                sh = np.asarray(Image.fromarray((np.clip(sh, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(0.6, size * 0.05))), np.float32) / 255.0
            sc = _far_color(r, fg, 150)
            out = out * (1 - sh[..., None]) + sc * sh[..., None]

        if outline == 0 and r.random() < 0.08:                # 亚像素渲染的彩边
            al, ar = np.roll(a, -1, 1), np.roll(a, 1, 1)
            a3 = np.stack([0.67 * a + 0.33 * al, a, 0.67 * a + 0.33 * ar], -1)
            if r.random() < 0.5:
                a3 = a3[..., ::-1]
        else:
            a3 = a[..., None]
        if x_split is not None and r.random() < 0.7:          # 两段式：右段用另一种颜色
            fgm = np.broadcast_to(fg, (h, w, 3)).copy()
            fgm[:, max(0, int(x_split - box[0])):] = _far_color(r, bg_mean, 170)
        elif r.random() < 0.04:                               # 文字本身带纵向渐变
            fg2 = np.clip(fg + np.array([r.uniform(-70, 70) for _ in range(3)], np.float32), 0, 255)
            fgm = fg + (fg2 - fg) * np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        else:
            fgm = fg
        out = out * (1 - a3) + fgm * a3

        strong = not low
        if strong and r.random() < 0.08:
            out = out + np.random.default_rng(r.getrandbits(32)).normal(0, r.uniform(2, 12), out.shape).astype(np.float32)
        img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

        # 退化：低分辨率重采样、模糊、JPEG
        if r.random() < 0.12:
            f = r.uniform(0.5, 0.9)
            if size * f >= 9:
                img = img.resize((max(2, int(w * f)), max(2, int(h * f))), r.choice(_RESAMPLE)).resize((w, h), r.choice(_RESAMPLE[:3]))
        if r.random() < 0.10 and size >= 12:
            img = img.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 0.6 + size / 45)))
        if r.random() < 0.22:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=r.randint(45 if low else 25, 92))
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

        # 缩放到固定高度
        jit = r.uniform(0.9, 1.1) if r.random() < 0.3 else 1.0
        nw = int(min(MAXW, max(16, round(w * H / h * jit))))
        res = Image.NEAREST if r.random() < 0.02 else r.choice(_RESAMPLE[:3] if h < H else _RESAMPLE)
        img = img.resize((nw, H), res)
        return np.asarray(img), to_label(drawn)


if __name__ == "__main__":
    import sys
    import time
    from textgen import TextSampler
    ts = TextSampler()
    rd = Renderer("train")
    r = random.Random(1)
    t0 = time.time()
    n, fails, ws = 0, 0, []
    samples = []
    while n < 2000:
        res = rd.render(ts.sample(r), r)
        if res is None:
            fails += 1
            continue
        n += 1
        ws.append(res[0].shape[1])
        if n <= 60:
            samples.append(res)
    dt = time.time() - t0
    print(f"{n/dt:.0f} 张/秒/进程, 失败 {fails}, 宽度 均值 {np.mean(ws):.0f} 中位 {np.median(ws):.0f} 最大 {max(ws)}")
    # 拼一张预览图
    W = 1300
    sheet = Image.new("RGB", (W * 2, 30 * (H + 6)), (40, 40, 40))
    for i, (im, _) in enumerate(samples):
        sheet.paste(Image.fromarray(im), ((i % 2) * W + 4, (i // 2) * (H + 6) + 3))
    out = sys.argv[1] if len(sys.argv) > 1 else "preview.png"
    sheet.save(out)
    for im, t in samples[:60]:
        print(im.shape[1], repr(t))
