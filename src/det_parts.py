"""检测训练数据的基础部件：背景（照片、色块面板拼贴、程序纹理）、非文字干扰图形、图标、把一行文字画到画布上。
整页的版式、场景和标签在 det_data.PageGen 里（它继承这里的 PageBase），验证集 data/val_det.pkl 的读取也在那里。
"""
import glob
import math
import os
import unicodedata
from collections import OrderedDict

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from charset import ROOT
from icons import lookalikes
from rec_data import get_sampler
from render import Renderer, _far_color, _rand_color

S = 640                     # 默认画布边长
PHOTO_DIR = os.path.join(ROOT, "data", "bg_photos")
N_VAL_PHOTOS = 60
# 用来合成“图标”的象形/符号字体：里面的字形是图画而不是要识别的文字
ICON_FONT_DIR = os.path.join(ROOT, "data", "fonts", "usr", "share", "fonts", "truetype", "noto")   # fonts-noto-core / fonts-noto-extra 解包后的位置
ICON_FONTS = ["NotoSansEgyptianHieroglyphs-Regular.ttf", "NotoSansAnatolianHieroglyphs-Regular.ttf", "NotoSansSymbols2-Regular.ttf",
              "NotoSansSymbols-Regular.ttf", "NotoSansSymbols-Bold.ttf", "NotoSansLinearB-Regular.ttf", "NotoMusic-Regular.ttf"]


class PageBase:
    def __init__(self, split="train"):
        self.rd = Renderer(split)
        self.ts = get_sampler()
        photos = sorted(glob.glob(os.path.join(PHOTO_DIR, "*.jpg")))
        self.photos = photos[-N_VAL_PHOTOS:] if split == "val" else photos[:-N_VAL_PHOTOS]
        self._pc = OrderedDict()
        self.icons, self._icon_ft = [], {}
        from fontTools.ttLib import TTFont
        charset = set(self.ts.cs.chars)
        for fn in ICON_FONTS:
            path = os.path.join(ICON_FONT_DIR, fn)
            if not os.path.exists(path):
                continue
            try:
                cmap = TTFont(path, lazy=True).getBestCmap()
            except Exception:
                continue
            cps = [cp for cp in cmap if cp >= 0x2190 and chr(cp) not in charset and unicodedata.category(chr(cp))[0] in "SLN"]
            bad = lookalikes(path, cps)                        # 和字符集里的符号（★●▲…）形近的字形不能当非文字的图标
            cps = [cp for cp in cps if cp not in bad]
            if len(cps) >= 20:
                self.icons.append((path, cps))

    # ---- 图标 ----
    def _icon_mask(self, r, size):
        """返回一个高约 size 像素的图标掩码：象形/符号字形，或程序拼出的带孔形状。"""
        size = max(12, int(size))
        if self.icons and r.random() < 0.6:
            path, cps = r.choices(self.icons, [len(c) ** 0.5 for _, c in self.icons])[0]
            q = min(160, max(16, int(round(size / 8)) * 8))          # 字号量化，便于缓存
            ft = self._icon_ft.get((path, q))
            if ft is None:
                ft = self._icon_ft[(path, q)] = ImageFont.truetype(path, q)
                if len(self._icon_ft) > 60:
                    self._icon_ft.pop(next(iter(self._icon_ft)))
            txt = "".join(chr(r.choice(cps)) for _ in range(1 if r.random() < 0.8 else 2))
            M = Image.new("L", (int(q * 2.6 * len(txt)) + 8, int(q * 3)), 0)
            ImageDraw.Draw(M).text((4, q * 2), txt, font=ft, fill=255, anchor="ls")
            bb = M.getbbox()
            if bb and bb[2] - bb[0] >= q * 0.3 and bb[3] - bb[1] >= q * 0.3:
                M = M.crop(bb)
                k = size / M.height
                w = int(min(size * 2.5, max(4, M.width * k)))
                return np.asarray(M.resize((w, size), Image.BILINEAR), np.float32) / 255.0
        w = int(size * r.uniform(0.8, 1.5))
        M = Image.new("L", (w, size), 0)
        d = ImageDraw.Draw(M)
        def shape(fill, lo, hi):
            sw, sh = int(w * r.uniform(lo, hi)), int(size * r.uniform(lo, hi))
            x0, y0 = r.randint(0, max(0, w - sw)), r.randint(0, max(0, size - sh))
            k = r.random()
            if k < 0.3:
                d.rounded_rectangle([x0, y0, x0 + sw, y0 + sh], radius=r.randint(0, max(1, min(sw, sh) // 2)), fill=fill)
            elif k < 0.55:
                d.ellipse([x0, y0, x0 + sw, y0 + sh], fill=fill)
            elif k < 0.8:
                pts = [(x0 + r.randint(0, sw), y0 + r.randint(0, sh)) for _ in range(r.randint(3, 6))]
                d.polygon(pts, fill=fill)
            else:
                d.line([x0, y0 + r.randint(0, sh), x0 + sw, y0 + r.randint(0, sh)], fill=fill, width=max(2, size // r.randint(6, 16)))
        for _ in range(r.randint(2, 6)):
            shape(255, 0.3, 0.95)
        for _ in range(r.randint(1, 5)):                 # 挖孔，形成线稿感
            shape(0, 0.1, 0.45)
        for _ in range(r.randint(0, 3)):
            shape(255, 0.08, 0.3)
        return np.asarray(M, np.float32) / 255.0

    def _draw_icon(self, r, img, mask, x, y, fg, oc, ow):
        if ow > 0:
            mp = np.pad(mask, ow)
            dil = np.asarray(Image.fromarray((mp * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * ow + 1)), np.float32) / 255.0
            self._blend(img, dil, x - ow, y - ow, oc)
        self._blend(img, mask, x, y, fg)

    def _icon_caption(self, r, img, put, cx, top, isize, tsize, W, H):
        """画一个图标，再把说明文字压在它的下沿。多数情况下文字和图标用同一套填充色与描边色。"""
        y0, y1, x0, x1 = max(0, top), min(H, top + isize), max(0, cx - isize // 2), min(W, cx + isize // 2)
        if y1 - y0 < 4 or x1 - x0 < 4:
            return
        ref = img[y0:y1, x0:x1].reshape(-1, 3).mean(0)
        fg = _far_color(r, ref, 120)
        oc = _far_color(r, fg, 220)
        ow = max(1, int(tsize * r.uniform(0.06, 0.15)))
        same = r.random() < 0.75
        icon = self._icon_mask(r, isize)
        ifg, ioc = (fg, oc) if same else (_far_color(r, ref, 120), _rand_color(r))
        self._draw_icon(r, img, icon, cx - icon.shape[1] // 2, top, ifg, ioc, ow if r.random() < 0.8 else 0)
        k = r.random()
        style = {"plate": None, "fg": fg, "force_fg": True, "alpha": 1.0}
        if k < 0.65:
            style.update(outline=True, oc=oc, ow=ow)
        elif k < 0.85:
            style.update(glow=True, oc=oc)
        else:                                            # 没有描边/发光时不能和图标同色，否则压在图标上就看不见了
            style = {"plate": None, "fg": None, "alpha": 1.0}
        ty = top + isize - int(tsize * r.uniform(0.1, 1.0)) if r.random() < 0.8 else top + isize + int(tsize * r.uniform(0.0, 0.4))
        cap = max(1, int(min(W, isize * 2.2) / tsize * 0.9))
        put(self.ts.sample(r, min(cap, r.randint(1, 6))), tsize, cx, ty, style, None, "c")

    # ---- 背景 ----
    def _photo(self, r):
        p = r.choice(self.photos)
        im = self._pc.get(p)
        if im is None:
            try:
                im = Image.open(p).convert("RGB")
            except Exception:
                im = Image.new("RGB", (1024, 768), tuple(r.randint(0, 255) for _ in range(3)))
            self._pc[p] = im
            if len(self._pc) > 24:
                self._pc.popitem(last=False)
        return im

    def _photo_crop(self, r, w, h):
        im = self._photo(r)
        W, H = im.size
        k = r.uniform(0.25, 1.0)
        cw = max(8, int(min(W, H * w / h) * k))
        ch = max(8, int(cw * h / w))
        x, y = r.randint(0, max(0, W - cw)), r.randint(0, max(0, H - ch))
        c = im.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BILINEAR)
        if r.random() < 0.5:
            c = c.transpose(Image.FLIP_LEFT_RIGHT)
        return np.asarray(c, np.float32)

    def _fill(self, r, w, h):
        if r.random() < 0.55:
            return self._photo_crop(r, w, h)
        return self.rd._bg(r, h, w)[0].astype(np.float32)

    def _background(self, r, W=S, H=S):
        k = r.random()
        if k < 0.30:
            return self._photo_crop(r, W, H).copy()
        if k < 0.45:
            return self.rd._bg(r, H, W)[0].astype(np.float32)
        # 面板拼贴：把画布递归切成若干矩形，各自填充（模拟界面里的图片格子、卡片、侧栏）
        img = np.zeros((H, W, 3), np.float32)
        rects = [(0, 0, W, H)]
        for _ in range(r.randint(1, 9) if min(W, H) >= 300 else r.randint(0, 2)):
            i = max(range(len(rects)), key=lambda j: (rects[j][2] - rects[j][0]) * (rects[j][3] - rects[j][1]) * r.uniform(0.5, 1))
            x0, y0, x1, y1 = rects.pop(i)
            if (x1 - x0) > (y1 - y0) and x1 - x0 > 80:
                m = r.randint(x0 + 30, x1 - 30)
                rects += [(x0, y0, m, y1), (m, y0, x1, y1)]
            elif y1 - y0 > 80:
                m = r.randint(y0 + 30, y1 - 30)
                rects += [(x0, y0, x1, m), (x0, m, x1, y1)]
            else:
                rects.append((x0, y0, x1, y1))
        gap = r.choice([0, 0, 1, 2, 4, 8])
        img[:] = _rand_color(r)
        for x0, y0, x1, y1 in rects:
            x0, y0, x1, y1 = x0 + gap, y0 + gap, x1 - gap, y1 - gap
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                img[y0:y1, x0:x1] = self._fill(r, x1 - x0, y1 - y0)
        return img

    def _distractors(self, r, img):
        """非文字的图形：线、框、圆、图标似的小块。模型必须学会不把它们当成文字。"""
        H, W = img.shape[:2]
        n = r.choice([0, 0, 1, 2, 3, 5, 8]) if min(W, H) >= 300 else r.choice([0, 0, 0, 1, 2])
        if n == 0:
            return img
        for _ in range(sum(r.random() < 0.3 for _ in range(n))):          # 独立的图标（没有说明文字）
            isz = int(math.exp(r.uniform(math.log(14), math.log(max(15, min(W, H) * 0.6)))))
            self._draw_icon(r, img, self._icon_mask(r, isz), r.randint(-isz // 3, W - 4), r.randint(-isz // 3, H - 4),
                            _rand_color(r), _rand_color(r), r.choice([0, 1, 1, 2, max(1, isz // 16)]))
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        for _ in range(n):
            col = tuple(int(x) for x in _rand_color(r))
            x0, y0 = r.randint(0, W), r.randint(0, H)
            k = r.random()
            if k < 0.3:
                d.line([x0, y0, x0 + r.randint(-300, 300), y0 + r.choice([0, 0, r.randint(-300, 300)])], fill=col, width=r.randint(1, 4))
            elif k < 0.55:
                w, h = r.randint(6, 200), r.randint(6, 120)
                d.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=r.randint(0, min(w, h) // 2), outline=col, width=r.randint(1, 3),
                                    fill=tuple(int(x) for x in _rand_color(r)) if r.random() < 0.5 else None)
            elif k < 0.8:
                w = r.randint(4, 60)
                d.ellipse([x0, y0, x0 + w, y0 + w], fill=col if r.random() < 0.6 else None, outline=col, width=r.randint(1, 3))
            else:                                   # 一排小图标/圆点
                w, g = r.randint(4, 24), r.randint(2, 16)
                for i in range(r.randint(2, 8)):
                    xx = x0 + i * (w + g)
                    (d.ellipse if r.random() < 0.5 else d.rectangle)([xx, y0, xx + w, y0 + w], fill=col)
        return np.asarray(im, np.float32).copy()

    # ---- 文字 ----
    @staticmethod
    def _blend(img, a, x, y, color):
        h, w = a.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
        if x1 <= x0 or y1 <= y0:
            return
        aa = a[y0 - y:y1 - y, x0 - x:x1 - x]
        if aa.ndim == 2:
            aa = aa[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - aa) + color * aa

    def _draw_text(self, r, img, mask, x, y, size, style):
        h, w = mask.shape
        roi = img[max(0, y):max(0, y + h), max(0, x):max(0, x + w)]
        if roi.size == 0:
            return
        if style.get("plate") is not None:              # 文字底板（按钮、标签条）
            px, py = int(size * r.uniform(0.15, 0.8)), int(size * r.uniform(0.1, 0.45))
            im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
            ImageDraw.Draw(im).rounded_rectangle([x - px, y - py, x + w + px, y + h + py], radius=r.randint(0, max(1, (h + 2 * py) // 2)),
                                                 fill=tuple(int(c) for c in style["plate"]))
            img[:] = np.asarray(im, np.float32)
            ref = style["plate"]
            fg = style.get("fg") if style.get("fg") is not None and np.abs(style["fg"] - ref).sum() > 150 else _far_color(r, ref, 150)
            force_outline = False
        else:
            px_ = roi[::max(1, roi.shape[0] // 6), ::max(1, roi.shape[1] // 32)].reshape(-1, 3)
            cands = ([style["fg"]] if style.get("fg") is not None else []) + [_rand_color(r) for _ in range(8)]
            ds = [float(np.percentile(np.abs(px_ - c).sum(1), 8)) for c in cands]
            if style.get("fg") is not None and (ds[0] >= 110 or style.get("force_fg")):
                fg, best = cands[0], 999.0 if style.get("force_fg") else ds[0]
            else:
                i = int(np.argmax(ds))
                fg, best = cands[i], ds[i]
            force_outline = best < 110
        if force_outline or style.get("outline"):
            ow = style.get("ow") or max(1, int(size * r.uniform(0.04, 0.1)))
            mp = np.pad(mask, ow)
            dil = np.asarray(Image.fromarray((mp * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * ow + 1)), np.float32) / 255.0
            self._blend(img, dil, x - ow, y - ow, style["oc"] if style.get("oc") is not None else _far_color(r, fg, 200))
        elif style.get("glow"):
            gw = max(0.8, size * r.uniform(0.04, 0.13))
            pad = int(gw * 3) + 2
            mp = Image.fromarray((np.pad(mask, pad) * 255).astype(np.uint8))
            ag = np.clip(np.asarray(mp.filter(ImageFilter.GaussianBlur(gw)), np.float32) / 255.0 * r.uniform(1.5, 4.0), 0, 1)
            self._blend(img, ag, x - pad, y - pad, style["oc"] if style.get("oc") is not None else _far_color(r, fg, 220))
        elif style.get("shadow"):
            k = max(1, size // 14)
            self._blend(img, mask * r.uniform(0.4, 0.9), x + k * r.randint(-1, 2), y + k * r.randint(1, 2), _far_color(r, fg, 150))
        if w > 2.5 * h and r.random() < 0.22 and not style.get("force_fg"):
            # 行内变色：句子中间的数值、关键词常用另一种颜色（灰色句子里的绿色“2.8”）。整行仍然是一个文字框。
            span = int(w * r.uniform(0.08, 0.5))
            xa = r.choice([0, w - span, r.randint(0, w - span)])
            sel = np.zeros_like(mask)
            sel[:, xa:xa + span] = 1.0
            self._blend(img, mask * (1 - sel) * style.get("alpha", 1.0), x, y, fg)
            self._blend(img, mask * sel * style.get("alpha", 1.0), x, y, _far_color(r, img[max(0, y):y + h, max(0, x):x + w].reshape(-1, 3).mean(0), 150))
        else:
            self._blend(img, mask * style.get("alpha", 1.0), x, y, fg)
        style["fg"] = fg                                  # 同组后续几行沿用同一颜色

    def _text(self, r, size, W=S):
        cap = max(1, int((W - 24) / size * (0.9 if r.random() < 0.5 else 1.6)))
        x = r.random()
        cap = min(cap, r.randint(1, 6) if x < 0.4 else r.randint(4, 16) if x < 0.8 else 80)
        t = self.ts.sample(r, cap)
        if r.random() < 0.06:                              # 以笔画很少的字开头或结尾，检测框容易把它切掉
            t = r.choice("一二三-—") + t if r.random() < 0.6 else t + r.choice("一-—·")
        return t


