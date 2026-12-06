"""检测模型 DetNet 的训练数据：整页的版式、场景和标签。基础部件（背景、干扰图形、图标、画一行字）继承自 det_parts.PageBase。

标签
- 文字框是“行框”而不是墨迹外接框：纵向至少覆盖整行的高度（基线上 0.80 字号到基线下 0.08 字号）。单独的「一」「。」
  「ace」因此也得到正常行高的框，裁给识别模型时不会被拉伸变形。
- 除了核 / 文字区域 / 有效区域，还输出竖排标志和“每个像素属于哪个框”的索引图，训练时在显卡上换算成到四条边的距离。
- 同一行里字号相同的两段文字：样式相同时间距小于 0.6 个字号算一个框、大于 0.85 算两个框；后一段换了颜色或加了描边时
  界限是 0.35 / 0.55。不产生介于两个界限之间的样本。字号明显不同的两段永远各自成框。
- 后画的文字压住先画的文字时，以后画的为准：先画的框被裁短或标为“忽略”。

场景（照着游戏界面截图里容易漏检、错检的版式设计，素材全部程序生成）
- 物品格：带边框的格子里放一张图，角上压着数量角标（单个数字居多），格子下面是名称。名称后面可以带 ★ 之类的标记，
  放不下时折到下一行单独成框；另一种版式是等级角标（Lv.8）横跨图标底部居中，名称紧贴在它下面。
- 彩色图标：照片小块、渐变填充的字形、多色色块，贴在文字左右，或者比文字高一倍。
- 压暗 + 弹窗：整页压暗后在上面盖一块面板再写字，被压暗的字仍然是字，被面板盖掉的不算。
- 半透明横幅：一条半透明色带压在已有内容上，上面再写一行字（滚动公告）。
- 竖排：若干汉字从上到下排成一列，常见于牌匾。
- 叠字：描边的一段文字压住前一段的尾巴。
- 居中的多行属性（“名称 + 数值  （+差值）”），两列对齐的表格行，进度条上的小字，下划线，标题两侧对称的装饰。
- 低对比度文字；整页先小后放大（界面被整体放大过，所有文字边缘都软）。
- 竖排牌匾里，字列的上方 / 下方有和字同宽的装饰图形（四瓣菱形、翅膀纹）：装饰不是字，框只包住字。
  否则竖排按格切分时多出的一截会让每一格都错位。
- 物品格里，图标的画伸出来盖住数量角标的一部分；角标是 n/m 的写法、颜色只比格子底色深一些。
  盖住一小半的仍然要检出，盖住大半的不计损失。
- 宽按钮正中间孤零零的「…」；书签形 / 圆形小徽章里的单个数字（队伍编号）。
- 装饰用的分隔线（线 + 菱形 + 线，可以断成几截）和图标边框底边的花边：不是文字。
"""
import io
import math
import os
import pickle
import random

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from charset import COIL, ROOT, is_hanzi
from det_parts import PageBase
from det_model import SHRINK
from rec_data import get_sampler
from render import _far_color, _rand_color

S = 640
MAX_BOXES = 384
SYMBOLS = "★☆●○◆◇■□▲△▼※→←↑↓√×♪♥♀♂℃‰°"
LINE_UP, LINE_DOWN = 0.80, 0.08      # 行框：基线以上 / 以下各占多少字号
# 同一行里字号相同的两段文字算一个框还是两个框，看间距（以字号为单位）和样式：
#   样式相同：间距 < 0.6 并成一个框，> 0.85 分成两个框；后一段换了颜色或加了描边：< 0.35 并，> 0.55 分。
# 两个界限之间不产生样本。依据是真实界面：并排的按钮间距约 1.0 个字号，必须分开；
# “数值  （+差值）”间距约 0.85 且后一段换色描边，分开后两个框各自都读得干净。
COIL_SET = frozenset(COIL)
MERGE_SAME, SPLIT_SAME = 0.6, 0.85
MERGE_DIFF, SPLIT_DIFF = 0.35, 0.55


def _c3(c):
    return tuple(int(v) for v in c)


class Inst:
    """画到画布上的一段文字。box 是行框（可以超出画布），state: pos = 正样本，ign = 不计损失。"""
    __slots__ = ("box", "text", "vert", "state", "contrast", "size")

    def __init__(self, box, text, vert, contrast, size):
        self.box, self.text, self.vert, self.state, self.contrast, self.size = list(box), text, vert, "pos", contrast, size


def _arrow(cp):
    """箭头类字符。字符集里只有 ←↑→↓ 等少数几个，但它们的近亲常常紧贴着数字出现（↑194%），不能拿来当“图标”负样本。"""
    return 0x2190 <= cp <= 0x21FF or 0x27F0 <= cp <= 0x27FF or 0x2900 <= cp <= 0x297F or 0x2B00 <= cp <= 0x2B11 or 0x2B30 <= cp <= 0x2BFF or 0x1F800 <= cp <= 0x1F8FF


class PageGen(PageBase):
    def __init__(self, split="train"):
        super().__init__(split)
        self.force_mode = None
        self.icons = [(path, [cp for cp in cps if not _arrow(cp)]) for path, cps in self.icons]
        self.icons = [(path, cps) for path, cps in self.icons if len(cps) >= 20]

    # ---------------- 素材 ----------------
    def _line(self, text, r, size, main=None, soft_ok=True):
        """渲染一行横排文字。返回 dict(mask, text, main, up, down)：up/down 是行框在墨迹框上下各多出的像素数。"""
        rd = self.rd
        if not COIL_SET.isdisjoint(text) and sum(1 for c in text if c not in COIL_SET and c != " ") < 2:
            # 螺旋形装饰符只有挨着名字才算字（文本被截短后可能只剩它自己）；孤零零的一个圈、一个螺旋是图形
            text = "".join(c for c in text if c not in COIL_SET).strip()
            if not text:
                return None
        m2, lat = rd._pick(text, r)
        main = main or m2
        runs = rd._runs(text, main, lat if main is m2 else None, False, rd._pick_coil(text, r))
        if not runs:
            return None
        soft = 1.0
        if soft_ok and size >= 14 and r.random() < 0.2:      # 软边文字：小字号渲染后放大
            soft = r.uniform(1.3, 3.0)
            size = max(8, int(round(size / soft)))
        fts = [rd._font(f, size) for f, _ in runs]
        advs = [ft.getlength(s) for ft, (_, s) in zip(fts, runs)]
        pad = size // 2 + 3
        M = Image.new("L", (int(sum(advs)) + 2 * pad, int(size * 2.2) + 8), 0)
        d = ImageDraw.Draw(M)
        base = int(size * 1.5)
        bold = size >= 16 and r.random() < 0.06
        x = float(pad)
        for ft, (_, s), a in zip(fts, runs, advs):
            d.text((x, base), s, fill=255, font=ft, anchor="ls", stroke_width=1 if bold else 0)
            x += a
        bb = M.getbbox()
        if bb is None:
            return None
        m = np.asarray(M.crop(bb), np.float32) / 255.0
        up = max(0.0, bb[1] - (base - LINE_UP * size)) * soft
        down = max(0.0, (base + LINE_DOWN * size) - bb[3]) * soft
        if soft > 1.0:
            m = np.clip(cv2.resize(m, (max(2, int(m.shape[1] * soft)), max(2, int(m.shape[0] * soft))),
                                   interpolation=r.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC])), 0, 1)
        return {"mask": m, "text": "".join(s for _, s in runs), "main": main, "up": up, "down": down, "size": size * soft}

    def _column(self, text, r, size, main=None):
        """渲染一列竖排文字（每个字正立，从上到下）。返回 dict(mask, text, main, side)：side 是行框左右各多出的像素数。"""
        rd = self.rd
        main = main or r.choices(rd.cjk, rd.cjk_w)[0]
        chars = [c for c in text if c in main["covset"]]
        if len(chars) < 2:
            return None
        ft = rd._font(main, size)
        pitch = size * r.uniform(1.0, 1.35)
        Wc = int(size * 2)
        M = Image.new("L", (Wc, int(pitch * len(chars) + size) + 8), 0)
        d = ImageDraw.Draw(M)
        for i, c in enumerate(chars):
            d.text((Wc / 2, size + i * pitch), c, fill=255, font=ft, anchor="ms")
        bb = M.getbbox()
        if bb is None:
            return None
        m = np.asarray(M.crop(bb), np.float32) / 255.0
        half = 0.44 * size
        return {"mask": m, "text": "".join(chars), "main": main, "size": size,
                "left": max(0.0, bb[0] - (Wc / 2 - half)), "right": max(0.0, (Wc / 2 + half) - bb[2])}

    def _pic(self, r, w, h):
        """一张彩色小图（物品图、头像、图标）。返回 (rgb [h,w,3], alpha [h,w])，尺寸可能与请求的略有出入。"""
        w, h = max(6, int(w)), max(6, int(h))
        k = r.random()
        if k < 0.4:                                   # 照片小块，套一个形状
            rgb = self._photo_crop(r, w, h).copy()
            if r.random() < 0.3:
                rgb = rgb * r.uniform(0.5, 1.0) + _rand_color(r) * r.uniform(0, 0.4)
            M = Image.new("L", (w, h), 0)
            d = ImageDraw.Draw(M)
            s = r.random()
            if s < 0.35:
                d.ellipse([0, 0, w - 1, h - 1], fill=255)
            elif s < 0.7:
                d.rounded_rectangle([0, 0, w - 1, h - 1], radius=r.randint(0, max(1, min(w, h) // 3)), fill=255)
            elif s < 0.85:
                d.polygon([(w / 2, 0), (w - 1, h / 2), (w / 2, h - 1), (0, h / 2)], fill=255)
            else:
                d.rectangle([0, 0, w, h], fill=255)
            a = np.asarray(M, np.float32) / 255.0
            if r.random() < 0.6:
                bw = max(1, int(min(w, h) * r.uniform(0.03, 0.1)))
                inner = np.asarray(M.filter(ImageFilter.MinFilter(2 * bw + 1)), np.float32) / 255.0
                ring = (a - inner)[..., None]
                rgb = rgb * (1 - ring) + _rand_color(r) * ring
            return np.clip(rgb, 0, 255), a
        if k < 0.75:                                  # 字形图标：渐变填充 + 描边
            m = self._icon_mask(r, h)
            ow = r.choice([0, 1, 1, 2, max(1, h // 14)])
            mp = np.pad(m, ow)
            dil = np.asarray(Image.fromarray((mp * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * ow + 1)), np.float32) / 255.0 if ow else mp
            c1 = _rand_color(r)
            c2 = _rand_color(r) if r.random() < 0.5 else np.clip(c1 + r.uniform(-90, 90), 0, 255)
            grad = c1 + (c2 - c1) * np.linspace(0, 1, mp.shape[0], dtype=np.float32)[:, None, None]
            oc = _far_color(r, c1, 200)
            return oc * (1 - mp[..., None]) + grad * mp[..., None], dil
        im = Image.new("RGB", (w, h))                 # 多色色块
        M = Image.new("L", (w, h), 0)
        d, dm = ImageDraw.Draw(im), ImageDraw.Draw(M)
        for _ in range(r.randint(2, 6)):
            sw, sh = int(w * r.uniform(0.25, 0.95)), int(h * r.uniform(0.25, 0.95))
            x0, y0 = r.randint(0, max(0, w - sw)), r.randint(0, max(0, h - sh))
            col = _c3(_rand_color(r))
            s = r.random()
            for dd, fill in ((d, col), (dm, 255)):
                if s < 0.35:
                    dd.rounded_rectangle([x0, y0, x0 + sw, y0 + sh], radius=r.randint(0, max(1, min(sw, sh) // 2)), fill=fill)
                elif s < 0.7:
                    dd.ellipse([x0, y0, x0 + sw, y0 + sh], fill=fill)
                else:
                    dd.polygon([(x0 + sw // 2, y0), (x0 + sw, y0 + sh), (x0, y0 + sh)], fill=fill)
        a = np.asarray(M, np.float32) / 255.0
        rgb = np.asarray(im, np.float32)
        if r.random() < 0.5:
            dil = np.asarray(M.filter(ImageFilter.MaxFilter(3)), np.float32) / 255.0
            rgb = rgb * a[..., None] + _rand_color(r) * 0.3 * (1 - a[..., None])
            a = dil
        return rgb, a

    def _ornament(self, r, size):
        """牌匾、边框上的小装饰图形：四个小菱形摆成的花、空心菱形、四瓣花、左右对称的翅膀 / 火焰形，或一个图标字形。
        返回掩码 [h, w]，高宽都不超过 size 太多。"""
        size = max(6, int(size))
        if r.random() < 0.3:
            return np.ascontiguousarray(self._icon_mask(r, size)[:, :int(size * 1.3)])
        q = size * 3
        M = Image.new("L", (q, q), 0)
        d = ImageDraw.Draw(M)
        c = q / 2

        def diamond(cx, cy, rx, ry, fill=255):
            d.polygon([(cx, cy - ry), (cx + rx, cy), (cx, cy + ry), (cx - rx, cy)], fill=fill)
        k = r.random()
        if k < 0.32:                                  # 四个小菱形摆成一个大菱形
            a, o = q * r.uniform(0.14, 0.21), q * r.uniform(0.24, 0.3)
            for dx, dy in ((0, -o), (0, o), (-o, 0), (o, 0)):
                diamond(c + dx, c + dy, a, a)
        elif k < 0.47:                                # 菱形：空心或带芯
            diamond(c, c, q * 0.42, q * 0.48)
            if r.random() < 0.75:
                diamond(c, c, q * 0.27, q * 0.31, 0)
                if r.random() < 0.5:
                    diamond(c, c, q * 0.12, q * 0.14)
        elif k < 0.6:                                 # 四瓣花
            a, b = q * r.uniform(0.1, 0.16), q * r.uniform(0.2, 0.26)
            for dx, dy, rx, ry in ((0, -b, a, b), (0, b, a, b), (-b, 0, b, a), (b, 0, b, a)):
                d.ellipse([c + dx - rx, c + dy - ry, c + dx + rx, c + dy + ry], fill=255)
            if r.random() < 0.5:
                d.ellipse([c - a * 0.6, c - a * 0.6, c + a * 0.6, c + a * 0.6], fill=0)
        else:                                         # 左右对称的翅膀 / 火焰形：先画左半边再镜像
            for _ in range(r.randint(1, 3)):
                n = r.randint(3, 6)
                ys = sorted(r.uniform(0.02, 0.98) * q for _ in range(n))
                pts = [(c, ys[0])] + [(c - q * r.uniform(0.08, 0.48), y) for y in ys[1:-1]] + [(c, ys[-1])]
                d.polygon(pts, fill=255)
            if r.random() < 0.5:
                y = r.uniform(0.3, 0.7) * q
                d.polygon([(c, y - q * 0.12), (c - q * r.uniform(0.1, 0.25), y), (c, y + q * 0.12)], fill=0)
            M = Image.fromarray(np.maximum(np.asarray(M), np.asarray(M)[:, ::-1]))
        bb = M.getbbox()
        if bb is None:
            return np.ones((size, size), np.float32)
        M = M.crop(bb)
        k = size / max(M.size)
        return np.asarray(M.resize((max(2, int(M.width * k)), max(2, int(M.height * k))), Image.BILINEAR), np.float32) / 255.0

    def _gem(self, r, size):
        """一颗带高光的圆珠 / 宝石（物品图标上的装饰、货币图标）。返回 (rgb [s,s,3], alpha [s,s])。
        亮点套在圆里，缩小了看像 @、◎ 或一个螺旋：模型要学会它是图形，不是字。"""
        s = max(6, int(size))
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        c = (s - 1) / 2
        d = np.hypot(xx - c, yy - c) / (s / 2)
        a = np.clip((1.0 - d) * s / 2, 0, 1)                           # 抗锯齿的圆
        base = _rand_color(r)
        dark = base * r.uniform(0.15, 0.55)
        hx, hy = c + s * r.uniform(-0.25, 0.1), c + s * r.uniform(-0.28, 0.05)
        hd = np.hypot(xx - hx, yy - hy) / (s * r.uniform(0.12, 0.3))
        shade = np.clip(1.15 - d * r.uniform(0.3, 0.9), 0, 1)[..., None]   # 中间亮、边缘暗
        rgb = dark + (base - dark) * shade
        hl = np.clip(1.0 - hd, 0, 1)[..., None] ** r.uniform(0.6, 2.0)
        rgb = rgb + (np.array([255.0] * 3, np.float32) - rgb) * hl * r.uniform(0.6, 1.0)
        if r.random() < 0.4:                                           # 外圈一道深色或金属色的边
            ring = ((d > r.uniform(0.75, 0.88)) & (d <= 1.0))[..., None]
            rgb = np.where(ring, _rand_color(r) * r.uniform(0.2, 1.0), rgb)
        return np.clip(rgb, 0, 255).astype(np.float32), a

    def _divider(self, r, img, cx, cy, length, th, col, vertical=False):
        """装饰用的分隔线，画在 img 上：一条线，中间嵌一颗菱形 / 圆 / 方块，可以断成几截，两端可以再各缀一颗小的。
        界面里图标边框的底边、面板的分隔条都长这样，识别模型会把它读成「———◆———」，所以检测必须学会它不是文字。"""
        length, th = int(length), max(1, int(th))
        g = max(5, int(th * r.uniform(2.2, 6.0)))                    # 中间那颗的半高
        h = 2 * g + 5
        M = Image.new("L", (length, h), 0)
        d = ImageDraw.Draw(M)
        yc, xc = h // 2, length // 2
        k = r.random()
        gap = g + int(th * r.uniform(0, 3)) if k < 0.85 else 0
        segs = [(0, xc - gap), (xc + gap, length)]
        if r.random() < 0.4:                                         # 断成几截
            out = []
            for a, b in segs:
                x = a
                while x < b:
                    w = int(max(th * 2, (b - a) * r.uniform(0.15, 0.6)))
                    out.append((x, min(b, x + w)))
                    x += w + int(th * r.uniform(1, 4))
            segs = out
        taper = r.random() < 0.2
        for a, b in segs:
            if b - a < 2:
                continue
            if taper:                                                # 向外渐细
                far, near = (a, b) if b <= xc else (b, a)
                d.polygon([(far, yc), (near, yc - th / 2 - 0.5), (near, yc + th / 2 + 0.5)], fill=255)
            else:
                d.rectangle([a, yc - th // 2, b, yc - th // 2 + th - 1], fill=255)
            if r.random() < 0.15 and th >= 2:                        # 双线
                d.rectangle([a, yc + th, b, yc + th + max(1, th // 2) - 1], fill=255)
        if k < 0.6:
            d.polygon([(xc, yc - g), (xc + g, yc), (xc, yc + g), (xc - g, yc)], fill=255)
            if r.random() < 0.3 and g >= 6:
                d.polygon([(xc, yc - g // 2), (xc + g // 2, yc), (xc, yc + g // 2), (xc - g // 2, yc)], fill=0)
        elif k < 0.75:
            d.ellipse([xc - g, yc - g, xc + g, yc + g], fill=255)
        elif k < 0.85:
            d.rectangle([xc - g, yc - g * 2 // 3, xc + g, yc + g * 2 // 3], fill=255)
        if r.random() < 0.3:                                         # 两端各缀一颗小的
            e = max(2, g // 2)
            for x in (e, length - e - 1):
                d.polygon([(x, yc - e), (x + e, yc), (x, yc + e), (x - e, yc)], fill=255)
        m = np.asarray(M, np.float32) / 255.0
        if vertical:
            m = np.ascontiguousarray(m.T)
        x0, y0 = int(cx - m.shape[1] / 2), int(cy - m.shape[0] / 2)
        if r.random() < 0.3:                                         # 立体感：右下方一道暗边
            self._blend(img, m, x0 + 1, y0 + 1, np.clip(col * r.uniform(0.2, 0.6), 0, 255))
        self._blend(img, m, x0, y0, col)

    def _strokes(self, r, img, p0, p1, width):
        """从 p0 伸到 p1 的一到三根带弯的粗线（图标上探出来的尾巴、火焰、花茎），直接画在 img 上。
        返回 (这次画上去的不透明度图 [h, w], 它左上角的 x, y)，调用方用它算底下的字被盖住了多少。"""
        H, W = img.shape[:2]
        pad = int(width * 2 + 4)
        x0, y0 = max(0, int(min(p0[0], p1[0]) - pad)), max(0, int(min(p0[1], p1[1]) - pad))
        x1, y1 = min(W, int(max(p0[0], p1[0]) + pad)), min(H, int(max(p0[1], p1[1]) + pad))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        A = Image.new("L", (x1 - x0, y1 - y0), 0)
        d = ImageDraw.Draw(A)
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        for _ in range(r.randint(1, 3)):
            a = (p0[0] + r.uniform(-1, 1) * width * 2, p0[1] + r.uniform(-1, 1) * width * 2)
            b = (p1[0] + r.uniform(-1, 1) * width, p1[1] + r.uniform(-1, 1) * width)
            c = ((a[0] + b[0]) / 2 + r.uniform(-0.35, 0.35) * dist, (a[1] + b[1]) / 2 + r.uniform(-0.35, 0.35) * dist)
            pts = []
            for i in range(13):
                t = i / 12
                pts.append(((1 - t) ** 2 * a[0] + 2 * t * (1 - t) * c[0] + t * t * b[0] - x0, (1 - t) ** 2 * a[1] + 2 * t * (1 - t) * c[1] + t * t * b[1] - y0))
            d.line(pts, fill=255, width=max(2, int(width * r.uniform(0.6, 1.4))), joint="curve")
        al = np.asarray(A.filter(ImageFilter.GaussianBlur(0.6)), np.float32) / 255.0 * r.uniform(0.8, 1.0)
        c1 = _rand_color(r)
        c2 = np.clip(c1 + r.uniform(-80, 80), 0, 255)
        grad = c1 + (c2 - c1) * np.linspace(0, 1, al.shape[0], dtype=np.float32)[:, None, None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - al[..., None]) + grad * al[..., None]
        return al, x0, y0

    @staticmethod
    def _paste(img, rgb, a, x, y):
        h, w = a.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
        if x1 <= x0 or y1 <= y0:
            return
        aa = a[y0 - y:y1 - y, x0 - x:x1 - x, None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - aa) + rgb[y0 - y:y1 - y, x0 - x:x1 - x] * aa

    def _distractors(self, r, img):
        img = super()._distractors(r, img)
        H, W = img.shape[:2]
        if min(W, H) >= 200:
            for _ in range(r.choice([0, 0, 0, 1, 1, 2, 4])):      # 独立的彩色小图
                s = int(math.exp(r.uniform(math.log(16), math.log(max(17, min(W, H) * 0.4)))))
                rgb, a = self._pic(r, s * r.uniform(0.8, 1.4), s)
                self._paste(img, rgb, a, r.randint(-s // 3, W - 4), r.randint(-s // 3, H - 4))
            for _ in range(r.choice([0, 0, 0, 1, 1, 2])):         # 圆珠
                g = int(math.exp(r.uniform(math.log(8), math.log(44))))
                rgb, a = self._gem(r, g)
                self._paste(img, rgb, a, r.randint(0, max(1, W - g)), r.randint(0, max(1, H - g)))
            for _ in range(r.choice([0, 0, 0, 1, 1, 2])):         # 装饰用的分隔线
                self._divider(r, img, r.randint(0, W), r.randint(0, H), math.exp(r.uniform(math.log(50), math.log(max(60, W * 0.8)))),
                              r.choice([1, 2, 2, 3, 3, 4, 6, 8]), _rand_color(r), vertical=r.random() < 0.1)
        return img

    # ---------------- 一页 ----------------
    def page(self, r, W=S, H=S):
        """返回 (图像 uint8 [H,W,3], 标签 uint8 [4,H/2,W/2], 索引图 int16 [H/2,W/2], 框 float32 [N,4], 文字框列表, 忽略框列表)。
        文字框列表的每一项是 (x0, y0, x1, y1, 文本, 是否竖排)。"""
        up = r.uniform(1.25, 3.0) if (min(W, H) >= 256 and r.random() < 0.10) else 1.0     # 整页先小后放大：调用方常对 512 宽的截图用 --scale 2 / 3
        w0, h0 = (int(round(W / up)), int(round(H / up))) if up > 1 else (W, H)
        img, insts = self._scene(r, w0, h0, min_size=7 if up > 1 else 9)
        out = np.clip(img, 0, 255).astype(np.uint8)
        if up > 1:
            out = cv2.resize(out, (W, H), interpolation=r.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
            sx, sy = W / w0, H / h0
            for it in insts:
                b = it.box
                it.box = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
        out = Image.fromarray(out)
        if r.random() < 0.10:
            out = out.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 1.4)))
        if r.random() < 0.25:
            buf = io.BytesIO()
            out.save(buf, "JPEG", quality=r.randint(30, 92))
            out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        if r.random() < 0.06:
            out = out.convert("L").convert("RGB")
        # 裁到画布内；露出太少的标为忽略
        final = []
        for it in insts:
            x0, y0, x1, y1 = it.box
            cx0, cy0, cx1, cy1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
            if cx1 - cx0 < 2 or cy1 - cy0 < 2:
                continue
            w, h = x1 - x0, y1 - y0
            if it.vert:
                ok = (cx1 - cx0) >= 0.65 * w and (cy1 - cy0) >= min(h, 0.8 * w)
            else:
                ok = (cy1 - cy0) >= 0.65 * h and (cx1 - cx0) >= min(w, 0.8 * h)
            ok = ok and min(cx1 - cx0, cy1 - cy0) >= 5
            final.append(((cx0, cy0, cx1, cy1), it, it.state == "pos" and ok))
        lab, idmap, boxes = make_label([(b, it.vert, ok) for b, it, ok in final], W, H)
        gt = [(b[0], b[1], b[2], b[3], it.text, it.vert) for b, it, ok in final if ok]
        ign = [b for b, it, ok in final if not ok]
        return np.asarray(out), lab, idmap, boxes, gt, ign

    def _scene(self, r, W, H, min_size=9):
        img = self._distractors(r, self._background(r, W, H))
        insts, occupied = [], []
        small = min(W, H) < 300
        ts = self.ts

        def free(x0, y0, x1, y1):
            return all(x1 < a or x0 > c or y1 < b or y0 > d for a, b, c, d in occupied)

        def new_style(size=20):
            st = {"plate": _rand_color(r) if r.random() < 0.13 else None, "outline": r.random() < 0.12, "glow": r.random() < 0.12,
                  "shadow": r.random() < 0.08, "alpha": r.uniform(0.6, 0.95) if r.random() < 0.05 else 1.0, "fg": None}
            if r.random() < 0.06:
                st["low"] = True                               # 低对比度：颜色只比背景差一点
            return st

        def place(ln, x, y, style, force=False, vert=False):
            """把渲染好的一行（或一列）画到 (x, y)（墨迹框左上角）。返回 Inst 或 None。"""
            mask = ln["mask"]
            h, w = mask.shape
            size = ln["size"]
            x, y = int(x), int(y)
            if w < 2 or h < 2 or x + w <= 2 or y + h <= 2 or x >= W - 2 or y >= H - 2:
                return None
            if vert:
                box = [x - ln["left"], y, x + w + ln["right"], y + h]
                mx, my = max(1, int(size * 0.15)), int(size * 0.7)
            else:
                box = [x, y - ln["up"], x + w, y + h + ln["down"]]
                mx, my = int(size * SPLIT_SAME / 2) + 1, max(1, int(size * 0.12))
            occ = (box[0] - mx, box[1] - my, box[2] + mx, box[3] + my)
            if not force and not free(*occ):
                return None
            roi = img[max(0, y):max(0, y + h), max(0, x):max(0, x + w)]
            if roi.size == 0:
                return None
            ref = roi[::max(1, roi.shape[0] // 6), ::max(1, roi.shape[1] // 32)].reshape(-1, 3)
            st = style
            if style.get("low") and style.get("plate") is None and style.get("fg") is None:
                if float(ref.std(0).sum()) < 40:               # 只在平坦背景上才用低对比度
                    style["fg"] = _far_color(r, ref.mean(0), 75, 130)
                    style["force_fg"] = True
                    style["outline"] = style["glow"] = style["shadow"] = False
            self._draw_text(r, img, mask, x, y, max(8, int(size)), st)
            fancy = st.get("outline") or st.get("glow") or st.get("plate") is not None
            contrast = 300.0 if fancy else float(np.percentile(np.abs(ref - st["fg"]).sum(1), 20)) * st.get("alpha", 1.0)
            if not vert and r.random() < 0.035 and w > 2 * h:  # 下划线
                yy = int(y + h + max(1, size * r.uniform(0.04, 0.15)))
                img[yy:yy + max(1, int(size / 14)), max(0, x):max(0, x + w)] = st["fg"]
            it = Inst(box, ln["text"], vert, contrast, size)
            insts.append(it)
            occupied.append(occ)
            return it

        def side_icon(it, style):
            """文字左边或右边紧挨着一个图标（属性图标、货币图标）；有时图标比文字高得多。图标不是文字。"""
            x0, y0, x1, y1 = it.box
            h = y1 - y0
            ih = h * (r.uniform(0.8, 1.4) if r.random() < 0.7 else r.uniform(1.4, 2.4))
            gap = int(it.size * r.uniform(0.05, 0.5))
            if r.random() < 0.55:
                rgb, a = self._gem(r, ih) if r.random() < 0.25 else self._pic(r, ih * r.uniform(0.8, 1.2), ih)
                ix = int(x0 - gap - a.shape[1]) if r.random() < 0.75 else int(x1 + gap)
                self._paste(img, rgb, a, ix, int((y0 + y1) / 2 - a.shape[0] / 2 + r.uniform(-0.1, 0.1) * h))
            else:
                ic = self._icon_mask(r, ih)
                ix = int(x0 - gap - ic.shape[1]) if r.random() < 0.75 else int(x1 + gap)
                icol = style["fg"] if style.get("fg") is not None and r.random() < 0.5 else _rand_color(r)
                self._draw_icon(r, img, ic, ix, int((y0 + y1) / 2 - ic.shape[0] / 2), icol, _rand_color(r), r.choice([0, 0, 1, 2]))

        def ornaments(it, style):
            """标题两侧左右对称的装饰图形。"""
            x0, y0, x1, y1 = it.box
            ic = self._icon_mask(r, (y1 - y0) * r.uniform(0.5, 1.2))
            gap = int(it.size * r.uniform(0.1, 0.7))
            col = style["fg"] if style.get("fg") is not None and r.random() < 0.6 else _rand_color(r)
            oc, ow = _rand_color(r), r.choice([0, 0, 1])
            yy = int((y0 + y1) / 2 - ic.shape[0] / 2)
            self._draw_icon(r, img, ic, int(x0 - gap - ic.shape[1]), yy, col, oc, ow)
            self._draw_icon(r, img, np.ascontiguousarray(ic[:, ::-1]), int(x1 + gap), yy, col, oc, ow)

        def put(text, size, x, y, style, main=None, anchor="l", force=False, deco=True):
            ln = self._line(text, r, size, main)
            if ln is None:
                return None
            w = ln["mask"].shape[1]
            if anchor == "c":
                x -= w // 2
            elif anchor == "r":
                x -= w
            it = place(ln, x, y, style, force)
            if it is None:
                return None
            if deco and not style.get("force_fg"):
                k = r.random()
                if k < 0.16:
                    side_icon(it, style)
                elif k < 0.20 and w > 1.5 * ln["mask"].shape[0]:
                    ornaments(it, style)
            return it, ln["main"]

        def text_for(size, width=None):
            return self._text(r, size, width or W)

        def short_num():
            k = r.random()
            if k < 0.5:
                return r.choice("1111122334567890") if r.random() < 0.6 else str(r.randint(10, 9999))
            if k < 0.8:
                return r.choice(["x", "×", "+", "Lv", "Lv.", "*"]) + str(r.randint(1, 999))
            return ts.numeric(r)[:6].strip() or "1"

        def pos(size, reg):
            x0, y0, x1, y1 = reg
            if r.random() < 0.75:
                return r.randint(x0, max(x0 + 1, x1 - 20)), r.randint(y0, max(y0 + 1, y1 - 14))
            return r.randint(x0 - int(size * 2), max(x0, x1 - 4)), r.randint(y0 - int(size * 0.6), max(y0, y1 - 4))

        def merge(a, b):
            """同一行里挨得很近的两段并成一个框。"""
            a.box = [min(a.box[0], b.box[0]), min(a.box[1], b.box[1]), max(a.box[2], b.box[2]), max(a.box[3], b.box[3])]
            a.text = a.text + " " + b.text
            a.contrast = min(a.contrast, b.contrast)
            insts.remove(b)

        def seg_row(size, x, y, style, main, n, anchor="l"):
            """一行里的若干段文字：间距小的并成一个框，间距大的各自成框；偶尔后一段压住前一段的尾巴。"""
            lines, kinds = [], []
            for i in range(n):
                t = ts.sample(r, r.randint(1, 8))
                kind, sz = "text", size
                k = r.random()
                if i > 0 and k < 0.35:
                    t = r.choice(["（+{}）", "(+{})", "（{}）", "+{}", "（+{}%）", "({}/{})", "：{}"]).format(r.randint(1, 10 ** r.randint(1, 4)), r.randint(1, 999))
                elif i > 0 and k < 0.47:                         # 紧跟在后面的符号（名称后的★、单位符号），通常换了颜色
                    t = r.choice(SYMBOLS) * r.choice([1, 1, 1, 2, 3])
                    kind = "sym"
                elif i > 0 and k < 0.62 and size >= 14:          # 字号明显不同的一段（大标题旁边的小字）
                    sz = max(min_size, int(size * (r.uniform(0.45, 0.75) if r.random() < 0.7 else r.uniform(1.35, 2.0))))
                    kind = "size"
                ln = self._line(t, r, sz, main)
                if ln is None:
                    break
                main = ln["main"]
                lines.append(ln)
                kinds.append(kind)
            if not lines:
                return main
            gaps, chg = [], [False]
            for kind in kinds[1:]:
                k = r.random()
                c = r.random() < 0.5                             # 这一段是否换颜色 / 加描边
                if kind == "sym":
                    gaps.append(size * r.uniform(0.0, 0.3))
                elif kind == "size":
                    gaps.append(size * r.uniform(0.3, 3.0))
                elif k < 0.18:
                    gaps.append(-size * r.uniform(0.25, 1.6))     # 压住前一段的尾巴
                    c = True
                else:
                    m_, s_ = (MERGE_DIFF, SPLIT_DIFF) if c else (MERGE_SAME, SPLIT_SAME)
                    gaps.append(size * (r.uniform(0.1, m_ - 0.03) if k < 0.42 else r.uniform(s_ + 0.03, s_ + 0.8) if k < 0.75 else r.uniform(s_ + 0.03, 4.0)))
                chg.append(c)
            total = sum(l["mask"].shape[1] for l in lines) + sum(gaps)
            if anchor == "c":
                x -= int(total / 2)
            prev, base_style = None, style
            for i, ln in enumerate(lines):
                st = base_style if i == 0 else dict(base_style)
                gap = gaps[i - 1] if i else 0
                over = gap < 0
                if i > 0:
                    st["plate"] = None
                    if chg[i]:                                  # 后一段换颜色 / 加描边
                        st["force_fg"], st["low"] = True, False
                        st["outline"], st["glow"] = (True, False) if (over or r.random() < 0.6) else (False, r.random() < 0.2)
                        if base_style.get("fg") is not None:    # 颜色要和前一段明显不同
                            st["fg"] = _far_color(r, base_style["fg"], 160)
                            if not (st["outline"] or st["glow"]):
                                st["force_fg"] = False          # 没有描边时由 _draw_text 检查与背景的对比度，不够就换色
                        else:
                            st["fg"], st["force_fg"] = None, False
                yy = y + int(r.uniform(-0.04, 0.04) * size) if i else y
                merged = i > 0 and kinds[i] != "size" and 0 <= gap < (MERGE_DIFF if chg[i] else MERGE_SAME) * size
                dy = lines[0]["mask"].shape[0] - ln["mask"].shape[0]
                dy = dy // 2 if (kinds[i] != "size" or r.random() < 0.4) else dy       # 字号不同的一段：多数底部对齐
                it = place(ln, x + gap, yy + dy if i else yy, st, force=i > 0 and prev is not None)
                if it is None:
                    if i == 0:
                        return main
                    break
                if prev is not None:
                    if over:                                    # 压住了前一段的尾巴：前一段的框裁到被压住的位置
                        prev.box[2] = min(prev.box[2], it.box[0] + 0.2 * size)
                        if prev.box[2] - prev.box[0] < 0.6 * size:
                            prev.state = "ign"
                    elif merged:
                        merge(prev, it)
                        it = prev
                prev = it
                x = x + gap + ln["mask"].shape[1]
            return main

        def vertical(size, x, y, style):
            n_col = r.choice([1, 1, 1, 2, 3])
            pitch = int(size * r.uniform(1.35, 4.0))
            main = None
            banner = r.random() < 0.55
            # 牌匾里字列的上方 / 下方有装饰图形，宽度和字差不多、离字很近（四瓣菱形、翅膀纹）。它们不是字，框只包住字。
            deco = r.choice(["", "", "t", "t", "t", "tb", "tb", "b"]) if banner else ""
            deco_col = r.random()
            for i in range(n_col):
                t = "".join(r.choices(ts.hanzi, ts.hanzi_w, k=r.randint(2, 7)))
                if r.random() < 0.5:
                    z = "".join(c for c in ts.zh_snip(r, r.randint(2, 7)) if is_hanzi(c))
                    t = z if len(z) >= 2 else t
                col = self._column(t, r, size, main)
                if col is None:
                    continue
                main = col["main"]
                h, w = col["mask"].shape
                xx = x + i * pitch
                st = dict(style)
                st["plate"] = None
                orn = []
                if deco:
                    osz = int(size * r.uniform(0.55, 1.1))
                    for side in deco:
                        orn.append((side, self._ornament(r, osz), int(size * r.uniform(0.12, 0.7))))
                top = max([m.shape[0] + g for sd, m, g in orn if sd == "t"], default=0)
                bot = max([m.shape[0] + g for sd, m, g in orn if sd == "b"], default=0)
                drawn = False
                if banner and free(xx - size, y - size - top, xx + w + size, y + h + size + bot):
                    px, py = int(size * r.uniform(0.15, 0.5)), int(size * r.uniform(0.2, 1.2))
                    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
                    pc = _rand_color(r)
                    rect = [xx - px, y - py - top, xx + w + px, y + h + py + bot]
                    ImageDraw.Draw(im).rounded_rectangle(rect, radius=r.randint(0, max(1, px)), fill=_c3(pc),
                                                         outline=_c3(_rand_color(r)) if r.random() < 0.5 else None, width=r.randint(1, 3))
                    img[:] = np.asarray(im, np.float32)
                    st["fg"], st["force_fg"] = _far_color(r, pc, 150), True
                    # 装饰的颜色：和字同色（最难分的情况）、介于底色和字色之间的浅色、或者另一种颜色
                    oc = st["fg"] if deco_col < 0.35 else pc + (st["fg"] - pc) * r.uniform(0.25, 0.7) if deco_col < 0.8 else _far_color(r, pc, 120)
                    glow = r.random() < 0.3
                    for sd, m, g in orn:
                        oy = y - g - m.shape[0] if sd == "t" else y + h + g
                        ox = int(xx + w / 2 - m.shape[1] / 2)
                        if glow:                                 # 发光的装饰（浅色花纹外面一圈光晕）
                            pad = max(2, int(size * 0.15))
                            mp = Image.fromarray((np.pad(m, pad) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(0.8, size * 0.06)))
                            self._blend(img, np.clip(np.asarray(mp, np.float32) / 255.0 * 2.0, 0, 1), ox - pad, int(oy) - pad, pc + (oc - pc) * 0.5)
                        self._blend(img, m, ox, int(oy), oc)
                    if r.random() < 0.25:                        # 牌匾顶上的冠饰
                        cap = self._ornament(r, size * r.uniform(0.8, 1.6))
                        self._blend(img, cap, int(xx + w / 2 - cap.shape[1] / 2), int(rect[1] - cap.shape[0] * r.uniform(0.6, 1.0)), _rand_color(r))
                    occupied.append((rect[0], rect[1] - size, rect[2], rect[3]))
                    drawn = True
                place(col, xx, y, st, force=drawn, vert=True)

        def grid(reg):
            """物品格：边框 + 图 + 角标 + 名称。"""
            x0, y0, x1, y1 = reg
            s = int(math.exp(r.uniform(math.log(36), math.log(max(40, min(170, (y1 - y0) * 0.5, (x1 - x0) * 0.5))))))
            gap = int(s * r.uniform(0.08, 0.6))
            cap_size = max(min_size, int(s * r.uniform(0.13, 0.26)))
            has_cap = r.random() < 0.7
            # 名称后面的标记（★、等级）：放得下就紧跟在同一行、算同一个框；名称已经占满一行时折到下一行单独居中。
            # 单独成行的那个符号也是文字，要框出来。
            tag_p = r.choice([0.0, 0.0, 0.5, 0.9]) if has_cap else 0.0
            tag_pool = r.choice(["★", "★", "★", "★☆", SYMBOLS, "ⅠⅡⅢⅣⅤ"])
            two_line = has_cap and (tag_p > 0 or r.random() < 0.2)       # 名称下面留出第二行的位置
            line_h = int(cap_size * r.uniform(1.15, 1.45))
            bsize = max(min_size, int(s * r.uniform(0.14, 0.3)))
            bstyle_kind = r.random()
            p_badge = r.choice([0.5, 0.8, 1.0])
            # 角标的位置。"bc"：横跨图标底部居中的等级（Lv.8），名称紧贴在它下面，两行的行框之间只隔 0.08–0.35 个字号。
            # 角标和名称两行挤得很近（行框只隔 0.08–0.35 个字号），只练四个角上的角标时，这种版式容易漏检。
            corner = r.choice(["br", "br", "br", "bl", "tr", "tl"] + (["bc"] * 3 if has_cap else []))
            tight = corner == "bc"
            tight_gap = r.uniform(0.08, 0.35)
            # 图标的画伸出来盖住角标的一部分：这种界面的角标画在图标下面一层，写法多是 n/m，颜色只比格子底色深一些
            occl = (not tight) and corner[0] == "b" and r.random() < 0.3
            # 边框底边（有时还有顶边）嵌着花边：线 + 菱形 + 线
            edge_deco = r.random() < 0.25
            if tight:
                bsize = max(min_size, int(s * r.uniform(0.18, 0.3)))
                cap_size = max(min_size, int(bsize * r.uniform(0.85, 1.25)))
                line_h = int(cap_size * r.uniform(1.15, 1.45))
                bstyle_kind = r.choice([0.1, 0.1, 0.1, 0.4, 0.9])       # 多数带描边
                p_badge = r.choice([0.8, 1.0, 1.0])
            pitch_x = s + gap
            pitch_y = s + gap + (int(cap_size * (3.0 if two_line else 1.6)) if has_cap else 0) + (int(bsize * 0.7) if tight else 0)
            cols, rows = r.randint(1, max(1, min(8, (x1 - x0) // pitch_x))), r.randint(1, max(1, min(5, (y1 - y0) // pitch_y)))
            gx = r.randint(x0, max(x0, x1 - cols * pitch_x))
            gy = r.randint(y0, max(y0, y1 - rows * pitch_y))
            frame = r.random() < 0.8
            fc, bc = _rand_color(r), _rand_color(r)
            rad = r.randint(0, max(1, s // 5))
            cap_style, cap_main, b_main = new_style(), None, None
            cap_style["plate"] = None
            for j in range(rows):
                for i in range(cols):
                    if r.random() < 0.08:
                        continue
                    sx, sy = gx + i * pitch_x, gy + j * pitch_y
                    if not free(sx, sy, sx + s, sy + s):
                        continue
                    if frame:
                        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
                        ImageDraw.Draw(im).rounded_rectangle([sx, sy, sx + s, sy + s], radius=rad, fill=_c3(fc), outline=_c3(bc), width=max(1, s // 30))
                        img[:] = np.asarray(im, np.float32)
                    k = int(s * (r.uniform(0.5, 0.75) if occl else r.uniform(0.6, 0.95)))
                    rgb, a = self._pic(r, k, k)
                    self._paste(img, rgb, a, sx + (s - a.shape[1]) // 2, sy + (s - a.shape[0]) // 2)
                    if r.random() < 0.2:                         # 图上嵌着一两颗圆珠
                        for _ in range(r.randint(1, 2)):
                            g = int(s * r.uniform(0.08, 0.22))
                            rgb, a = self._gem(r, g)
                            self._paste(img, rgb, a, sx + r.randint(0, max(1, s - g)), sy + r.randint(0, max(1, s - g - bsize)))
                    if edge_deco:
                        eth = max(1, int(s * r.uniform(0.02, 0.07)))
                        self._divider(r, img, sx + s / 2, sy + s - eth // 2, s * r.uniform(0.6, 1.1), eth, bc if r.random() < 0.7 else _rand_color(r))
                        if r.random() < 0.3:
                            self._divider(r, img, sx + s / 2, sy + eth // 2, s * r.uniform(0.6, 1.1), eth, bc)
                    occupied.append((sx, sy, sx + s, sy + s - bsize * 1.4))      # 图上部不再放别的字
                    badge = None
                    if r.random() < p_badge:
                        st = {"plate": None, "fg": None, "alpha": 1.0}
                        if bstyle_kind < 0.3:
                            st.update(outline=True)
                        elif bstyle_kind < 0.5:
                            st.update(plate=_far_color(r, np.array([128.0] * 3, np.float32), 200) if r.random() < 0.7 else _rand_color(r))
                        elif r.random() < 0.25:
                            st["low"] = True                             # 压在格子底色上、颜色只比底色深一点的数量角标（只在平坦背景上生效）
                        if tight:
                            bt = r.choice(["Lv.", "Lv.", "Lv.", "Lv.", "Lv", "LV.", "lv.", "+", "x", ""]) + str(r.randint(1, 99) if r.random() < 0.8 else r.randint(100, 999))
                        elif occl and r.random() < 0.6:
                            bt = f"{r.randint(0, 10 ** r.randint(1, 4))}/{r.choice([1, 1, 5, 10, 15, 100, 400, r.randint(1, 999)])}" if r.random() < 0.6 else str(r.randint(1, 999))
                        else:
                            bt = short_num()
                        if occl and frame and r.random() < 0.6:          # 颜色只比格子底色深（浅）一些，没有描边
                            st = {"plate": None, "fg": _far_color(r, fc, 110, 280), "force_fg": True, "alpha": 1.0}
                        ln = self._line(bt, r, bsize, b_main, soft_ok=False)
                        if ln is not None:
                            b_main = ln["main"]
                            mh, mw = ln["mask"].shape
                            m = int(s * r.uniform(0.02, 0.1))
                            if tight:                                    # 底部居中，下沿压在边框上，可以探出去一截
                                bx, by = sx + (s - mw) // 2, sy + s - mh - int(bsize * r.uniform(-0.35, 0.3))
                            else:
                                bx = sx + s - m - mw if corner[1] == "r" else sx + m
                                by = sy + s - m - mh if corner[0] == "b" else sy + m
                            badge = place(ln, bx, by, st, force=True)
                            if occl and badge is not None and r.random() < 0.75:
                                # 从图标中间伸过来，盖住角标靠里的那一头（右下角的角标被盖住的是开头几个字）
                                reach = mw * r.uniform(0.1, 0.6)
                                p1 = (bx + reach if corner[1] == "r" else bx + mw - reach, by + mh * r.uniform(0.2, 0.9))
                                res_ = self._strokes(r, img, (sx + s * r.uniform(0.35, 0.65), sy + s * r.uniform(0.35, 0.65)), p1, bsize * r.uniform(0.12, 0.32))
                                if res_ is not None:
                                    al, ax, ay = res_
                                    ix0, iy0, ix1, iy1 = max(bx, ax), max(by, ay), min(bx + mw, ax + al.shape[1]), min(by + mh, ay + al.shape[0])
                                    if ix1 > ix0 and iy1 > iy0:
                                        ink = ln["mask"][iy0 - by:iy1 - by, ix0 - bx:ix1 - bx]
                                        cov = float((ink * al[iy0 - ay:iy1 - ay, ix0 - ax:ix1 - ax]).sum()) / max(1e-6, float(ln["mask"].sum()))
                                        if cov > 0.5:                    # 盖住大半的认不出来，不计损失
                                            badge.state = "ign"
                    if has_cap:
                        t = ts.label(r) if r.random() < 0.6 else ts.sample(r, r.randint(1, 8))
                        fit = max(1, int(pitch_x / cap_size))
                        tag = r.choice(tag_pool) * r.choice([1, 1, 1, 1, 2, 3]) if r.random() < tag_p else ""
                        below = ""
                        if tag and tag[0] not in "→←↑↓" and (len(t) + len(tag) > fit or r.random() < 0.2):
                            below = tag                                  # 标记折到下一行（箭头不单独成行：界面里孤零零的箭头多半是图标）
                        elif tag:
                            t += tag
                        elif two_line and len(t) > fit and r.random() < 0.5:
                            below = t[fit:fit + r.randint(1, fit)].strip()  # 普通的长名称折行
                        if tight and badge is not None:                  # 名称紧贴在角标下面
                            res = None
                            ln1 = self._line(t[:fit], r, cap_size, cap_main)
                            if ln1 is not None:
                                it1 = place(ln1, sx + s // 2 - ln1["mask"].shape[1] // 2, badge.box[3] + bsize * tight_gap + ln1["up"], cap_style, force=True)
                                res = (it1, ln1["main"]) if it1 is not None else None
                        else:
                            res = put(t[:fit], cap_size, sx + s // 2, sy + s + int(cap_size * r.uniform(0.15, 0.5)), cap_style, cap_main, "c", deco=False)
                        if res:
                            cap_main = res[1]
                            ln = self._line(below, r, cap_size, cap_main, soft_ok=False) if below else None
                            if ln is not None:                           # 第二行与第一行的行框相距 line_h，水平居中
                                place(ln, sx + s // 2 - ln["mask"].shape[1] // 2, res[0].box[1] + line_h + ln["up"], cap_style, force=True)

        def button(size, x, y):
            """宽按钮正中间一小段文字，多数是孤零零的「…」。墨迹只有几个点，但它是按钮上的字，要框出来（行框仍是正常行高）。"""
            size = max(min_size, min(size, 64))
            dots = r.random() < 0.7
            if dots:
                t = r.choice(["…", "…", "…", "...", "...", "...", "……", "···", "· · ·", "..", "。。。", "....", "--", "—", "?", "？"])
            else:
                t = short_num() if r.random() < 0.3 else ts.sample(r, r.randint(1, 4))
            ln = self._line(t, r, size, soft_ok=False)
            if ln is None:
                return
            mh, mw = ln["mask"].shape
            bw, bh = int(min(W - 6, max(mw + size, size * r.uniform(3, 24)))), int(size * r.uniform(1.6, 3.4))
            x0, y0 = max(2, min(x, W - bw - 2)), max(2, min(y, H - bh - 2))
            if not free(x0, y0, x0 + bw, y0 + bh):
                return
            pc = np.array([r.uniform(4, 60)] * 3, np.float32) + np.array([r.uniform(-4, 12) for _ in range(3)], np.float32) if r.random() < 0.5 else _rand_color(r)
            im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
            ImageDraw.Draw(im).rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=r.randint(0, max(1, bh // 3)), fill=_c3(pc),
                                                 outline=_c3(_far_color(r, pc, 60)) if r.random() < 0.7 else None, width=r.randint(1, 3))
            img[:] = np.asarray(im, np.float32)
            st = {"plate": None, "fg": _far_color(r, pc, 220), "force_fg": True, "alpha": 1.0, "shadow": r.random() < 0.3}
            if dots and mh < 0.5 * ln["size"] and r.random() < 0.5:
                ln["up"] = ln["down"] = max(0.0, (0.88 * ln["size"] - mh) / 2)   # 几个点在按钮正中间：行框以墨迹为中心
            hb = ln["up"] + mh + ln["down"]
            place(ln, x0 + (bw - mw) // 2, y0 + (bh - hb) / 2 + ln["up"], st, force=True)
            occupied.append((x0, y0, x0 + bw, y0 + bh))

        def tag_badge(size, x, y):
            """小徽章（书签形、圆形、方形、盾形）里的一两个字符，多数是单个数字（队伍编号、序号）。徽章是图形，里面的数字是字。"""
            size = max(min_size + 2, min(size, 44))
            pc = _rand_color(r) * r.uniform(0.2, 0.7) if r.random() < 0.6 else _rand_color(r)
            oc = _far_color(r, pc, 150)
            fg = oc if r.random() < 0.5 else _far_color(r, pc, 200)
            shape = r.choice(["bookmark", "bookmark", "bookmark", "rect", "circle", "shield"])
            ow = r.choice([0, 1, 1, 2, 2])
            main = None
            for _ in range(r.choice([1, 1, 2, 3])):
                t = r.choice("1111222333445566778899") if r.random() < 0.8 else r.choice([str(r.randint(10, 99)), r.choice(ts.upper), r.choice("ⅠⅡⅢⅣⅤ")])
                ln = self._line(t, r, size, main, soft_ok=False)
                if ln is None:
                    return
                main = ln["main"]
                mh, mw = ln["mask"].shape
                bw = int(max(mw + size * r.uniform(0.5, 1.1), size * r.uniform(1.0, 1.6)))
                top = int(size * r.uniform(1.25, 1.8))                      # 放数字的那一段的高度
                tail = int(size * r.uniform(0.4, 1.0)) if shape in ("bookmark", "shield") else 0
                if shape == "circle":
                    bw = top = int(max(bw, top))
                x0, y0 = max(2, min(x, W - bw - 2)), max(2, min(y, H - top - tail - 2))
                if free(x0, y0, x0 + bw, y0 + top + tail):
                    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
                    d = ImageDraw.Draw(im)
                    x1, y1, cx = x0 + bw, y0 + top + tail, x0 + bw / 2
                    kw = dict(fill=_c3(pc), outline=_c3(oc) if ow else None)
                    if shape == "bookmark":                                 # 下沿中间向上凹进去一个尖
                        d.polygon([(x0, y0), (x1, y0), (x1, y1), (cx, y1 - tail), (x0, y1)], **kw)
                        if r.random() < 0.6:                                # 两侧的竖边线和数字下面的折线
                            m = max(2, int(size * 0.12))
                            d.line([(x0 + m, y0), (x0 + m, y1 - m)], fill=_c3(oc), width=max(1, ow))
                            d.line([(x1 - m, y0), (x1 - m, y1 - m)], fill=_c3(oc), width=max(1, ow))
                            d.line([(x0 + m, y1 - m), (cx, y1 - tail - m), (x1 - m, y1 - m)], fill=_c3(oc), width=max(1, ow))
                    elif shape == "shield":
                        d.polygon([(x0, y0), (x1, y0), (x1, y0 + top), (cx, y1), (x0, y0 + top)], **kw)
                    elif shape == "circle":
                        d.ellipse([x0, y0, x1, y1], width=max(1, ow), **kw)
                    else:
                        d.rounded_rectangle([x0, y0, x1, y1], radius=r.randint(0, max(1, top // 3)), width=max(1, ow), **kw)
                    img[:] = np.asarray(im, np.float32)
                    st = {"plate": None, "fg": fg, "force_fg": True, "alpha": 1.0}
                    hb = ln["up"] + mh + ln["down"]
                    place(ln, x0 + (bw - mw) // 2, y0 + (top - hb) / 2 + ln["up"], st, force=True)
                    occupied.append((x0, y0, x1, y1))
                x, y = pos(size, (max(0, x - 200), max(0, y - 200), min(W, x + 260), min(H, y + 260)))

        def groups(reg, n_groups):
            rx0, ry0, rx1, ry1 = reg
            rw, rh = rx1 - rx0, ry1 - ry0
            for _ in range(n_groups):
                lo, hi = (min_size, 22) if r.random() < 0.42 else (min_size, max(24, min(260, int(0.5 * min(rw, rh)))))
                size = int(round(math.exp(r.uniform(math.log(lo), math.log(hi)))))
                style = new_style()
                mode = r.random() if self.force_mode is None else self.force_mode    # force_mode 只在预览 / 调试时用
                x, y = pos(size, reg)
                if mode < 0.05:                              # 一排带说明文字的图标（单色图标，文字压在下沿）
                    tsize = min(size, 48)
                    isize = int(tsize * r.uniform(1.8, 4.5))
                    step = int(isize * r.uniform(1.3, 2.2))

                    def put1(text, sz, xx, yy, st, main=None, anchor="l"):
                        return put(text, sz, xx, yy, st, main, anchor, deco=False)
                    for i in range(r.randint(1, 5)):
                        if x + i * step > rx1:
                            break
                        self._icon_caption(r, img, put1, x + i * step, y, isize, tsize, W, H)
                elif mode < 0.17 and min(rw, rh) >= 90:      # 物品格
                    grid(reg)
                elif mode < 0.21:                            # 宽按钮里的一小段字（孤零零的「…」）
                    button(size, x, y)
                elif mode < 0.25:                            # 小徽章里的数字
                    tag_badge(size, x, y)
                elif mode < 0.48:                            # 单个标签
                    for _ in range(4):
                        if put(short_num() if r.random() < 0.08 else text_for(size, rw), size, x, y, style):
                            break
                        x, y = pos(size, reg)
                elif mode < 0.63:                            # 多行段落
                    pitch = int(size * r.uniform(1.12, 1.9))
                    main, center = None, r.random() < 0.25
                    style["plate"] = None
                    for i in range(r.randint(2, 8)):
                        res = put(text_for(size, rw), size, x, y + i * pitch, style, main, "c" if center else "l", deco=i == 0 and not center)
                        if res is None:
                            if i == 0:
                                break
                            continue
                        main = res[1]
                    else:
                        if main is not None and r.random() < 0.12:   # 最后一行只折下来一个标点（真实弹窗里特效说明末尾的「。」）
                            put(r.choice("。。。。！？）」”"), size, x, y + (i + 1) * pitch, style, main, "c" if center else "l", deco=False)
                elif mode < 0.76:                            # 横排的一组（一行）
                    seg_row(size, x, y, style, None, r.randint(2, 5))
                elif mode < 0.86:                            # 居中的多行属性：每行一到三段
                    size = min(size, 64)
                    pitch = int(size * r.uniform(1.1, 1.7))
                    main = None
                    style["plate"] = None
                    cx = r.randint(rx0 + rw // 5, rx0 + rw * 4 // 5)
                    for i in range(r.randint(2, 12)):
                        if y + i * pitch > ry1:
                            break
                        main = seg_row(size, cx, y + i * pitch, dict(style), main, r.choice([1, 2, 2, 3]), "c")
                elif mode < 0.92:                            # 两列对齐的表格行
                    size = min(size, 56)
                    pitch = int(size * r.uniform(1.15, 1.8))
                    colgap = int(size * r.uniform(4, 12))
                    main = None
                    style["plate"] = None
                    st2 = dict(style) if r.random() < 0.5 else new_style()
                    st2["plate"] = None
                    for i in range(r.randint(2, 10)):
                        res = put(ts.sample(r, r.randint(1, 6)) + r.choice(["", "：", ":", ""]), size, x, y + i * pitch, style, main, deco=False)
                        if res:
                            main = res[1]
                        put(ts.numeric(r) if r.random() < 0.6 else ts.sample(r, r.randint(1, 10)), size, x + colgap, y + i * pitch, st2, main, deco=False)
                else:                                        # 竖排
                    vertical(min(size, 90), x, y, style)

        def cover(rect, opaque=True, thr_ign=0.12, thr_del=0.92):
            """rect 这块区域被别的东西盖住了：盖住的比例超过 thr_del 的文字删掉（不再算字），超过 thr_ign 的标为忽略。"""
            x0, y0, x1, y1 = rect
            for it in list(insts):
                b = it.box
                iw, ih = min(b[2], x1) - max(b[0], x0), min(b[3], y1) - max(b[1], y0)
                if iw <= 0 or ih <= 0:
                    continue
                frac = iw * ih / max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
                if frac > thr_del:
                    insts.remove(it)
                elif frac > thr_ign:
                    it.state = "ign"

        if small and H >= 90 and r.random() < 0.3:
            # 小画布上的“图标 + 说明文字”
            tsize = max(10, int(H * r.uniform(0.14, 0.3)))
            isize = int(H * r.uniform(0.45, 0.82))
            n = max(1, min(4, int(W / (isize * 1.3)))) if r.random() < 0.7 else 1

            def put1(text, sz, xx, yy, st, main=None, anchor="l"):
                return put(text, sz, xx, yy, st, main, anchor, deco=False)
            for i in range(n):
                cx = int(W * (i + 0.5) / n + r.uniform(-0.08, 0.08) * W / n)
                self._icon_caption(r, img, put1, cx, r.randint(0, max(1, int(H * 0.12))), isize, tsize, W, H)
        elif small and H >= 80 and r.random() < 0.12:
            grid((0, 0, W, H))
        elif small and r.random() < 0.7:
            # 小画布 = 裁得很紧的文字图：字高与画布同量级，四周只留很少的边，也可能被截断
            n_lines = 1 if H < 110 or r.random() < 0.6 else r.randint(2, 3)
            size = max(10, int(H / n_lines * r.uniform(0.5, 1.15)))
            pitch = int(size * r.uniform(1.1, 1.5))
            y = int((H - (n_lines - 1) * pitch - size * 0.9) / 2 + r.uniform(-0.25, 0.25) * size)
            style, main = new_style(), None
            style["plate"] = None
            for i in range(n_lines):
                x = r.choice([0, 1, 2, 3, 5, 8]) if r.random() < 0.6 else int(r.uniform(-0.6, 1.0) * size)
                cap = max(1, int(W / size * r.uniform(0.3, 1.5)))
                res = put(ts.sample(r, cap), size, x, y + i * pitch, style, main)
                if res is not None:
                    main = res[1]
        else:
            n = r.choice([0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 8, 12, 18]) if not small else r.choice([1, 1, 2, 3])
            if not small and max(W, H) > 800:
                n = int(n * 1.6)
            groups((0, 0, W, H), n)
            if not small and r.random() < 0.10:
                # 半透明横幅压在已有内容上，上面再写一行字
                size = int(round(math.exp(r.uniform(math.log(12), math.log(48)))))
                bh = int(size * r.uniform(1.3, 2.0))
                by = r.randint(0, max(1, H - bh))
                bx0, bx1 = (0, W) if r.random() < 0.6 else sorted((r.randint(0, W // 2), r.randint(W // 2, W)))
                col, al = (_rand_color(r) if r.random() < 0.4 else np.array([r.choice([0.0, 20.0, 235.0, 255.0])] * 3, np.float32)), r.uniform(0.45, 0.92)
                img[by:by + bh, bx0:bx1] = img[by:by + bh, bx0:bx1] * (1 - al) + col * al
                cover((bx0, by, bx1, by + bh), opaque=False, thr_ign=0.2, thr_del=0.4 if al >= 0.6 else 2.0)
                occupied[:] = [o for o in occupied if not (o[2] > bx0 and o[0] < bx1 and o[3] > by and o[1] < by + bh)]
                st = {"plate": None, "fg": _far_color(r, col, 220), "force_fg": True, "alpha": 1.0}
                ln = self._line(text_for(size, bx1 - bx0), r, size)
                if ln is not None:
                    mh, mw = ln["mask"].shape
                    x = r.randint(bx0 - mw // 3, max(bx0, bx1 - mw)) if r.random() < 0.5 else bx0 + r.randint(0, max(1, (bx1 - bx0 - mw)))
                    place(ln, x, by + (bh - mh) // 2, st, force=True)
            if not small and r.random() < 0.13:
                # 压暗 + 弹窗
                f = r.uniform(0.3, 0.75)
                tint = _rand_color(r) * r.uniform(0, 0.12)
                img[:] = img * f + tint
                for it in insts:
                    it.contrast *= f
                    if it.contrast < 70 and it.state == "pos":     # 压暗之后几乎看不见的字不要求检出
                        it.state = "ign"
                pw, ph = int(W * r.uniform(0.35, 0.9)), int(H * r.uniform(0.2, 0.8))
                px, py = r.randint(0, W - pw), r.randint(0, H - ph)
                im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
                im.paste(Image.fromarray(np.clip(self._fill(r, pw, ph) if r.random() < 0.5 else np.broadcast_to(_rand_color(r), (ph, pw, 3)), 0, 255).astype(np.uint8)), (px, py))
                if r.random() < 0.6:
                    ImageDraw.Draw(im).rectangle([px, py, px + pw, py + ph], outline=_c3(_rand_color(r)), width=r.randint(1, 5))
                img[:] = np.asarray(im, np.float32)
                cover((px, py, px + pw, py + ph))
                occupied[:] = [o for o in occupied if not (o[0] >= px and o[2] <= px + pw and o[1] >= py and o[3] <= py + ph)]
                groups((px + 4, py + 4, px + pw - 4, py + ph - 4), r.choice([1, 2, 3, 4, 6]))
        return img, insts


def make_label(items, W, H):
    """items: [((x0,y0,x1,y1), 是否竖排, 是否正样本)]，按绘制顺序。
    返回 标签 uint8 [4, H/2, W/2]（核、文字区域、有效区域、竖排）、索引图 int16（0 = 无，i+1 = boxes[i]）、boxes float32 [N,4]。"""
    h2, w2 = H // 2, W // 2
    lab = np.zeros((4, h2, w2), np.uint8)
    lab[2] = 1
    idmap = np.zeros((h2, w2), np.int16)
    boxes = []
    for (x0, y0, x1, y1), vert, ok in items:
        rx0, ry0, rx1, ry1 = int(x0 / 2), int(y0 / 2), min(w2, int(math.ceil(x1 / 2))), min(h2, int(math.ceil(y1 / 2)))
        if rx1 <= rx0 or ry1 <= ry0:
            continue
        # 后画的压在先画的上面：这块区域里先前的核、区域标记都作废
        lab[0, max(0, ry0 - 1):ry1 + 1, max(0, rx0 - 1):rx1 + 1] = 0
        if not ok or len(boxes) >= MAX_BOXES:
            lab[2, ry0:ry1, rx0:rx1] = 0
            lab[1, ry0:ry1, rx0:rx1] = 0
            idmap[ry0:ry1, rx0:rx1] = 0
            continue
        boxes.append((x0, y0, x1, y1))
        lab[1, ry0:ry1, rx0:rx1] = 1
        lab[2, ry0:ry1, rx0:rx1] = 1
        lab[3, ry0:ry1, rx0:rx1] = 1 if vert else 0
        idmap[ry0:ry1, rx0:rx1] = len(boxes)
        d = SHRINK * min(x1 - x0, y1 - y0)
        kx0, kx1 = _kernel_span(x0 + d, x1 - d, (x0 + x1) / 2, rx0, rx1)
        ky0, ky1 = _kernel_span(y0 + d, y1 - d, (y0 + y1) / 2, ry0, ry1)
        lab[0, ky0:ky1, kx0:kx1] = 1
    return lab, idmap, np.asarray(boxes, np.float32).reshape(-1, 4)


def _kernel_span(a, b, c, lo, hi):
    """核在一个方向上的格子范围（1/2 分辨率）：至少 2 格（框本身够 3 格宽时），不超出框。"""
    k0, k1 = int(round(a / 2)), int(round(b / 2))
    if k1 - k0 < 2 and hi - lo >= 3:
        k0 = int(round(c / 2)) - 1
        k1 = k0 + 2
    k0 = max(lo, k0)
    k1 = min(hi, max(k0 + 1, k1))
    return k0, k1


# 每批的画布形状 (高, 宽, 批大小, 采样权重)。各形状每批的总像素数大致相同（约 16 张 640x640）。
SHAPES = [(640, 640, 16, 36), (960, 960, 7, 8), (704, 1216, 8, 6), (480, 480, 28, 8), (320, 640, 32, 8), (256, 256, 96, 7),
          (160, 480, 84, 8), (96, 320, 208, 8), (64, 256, 384, 6), (48, 160, 800, 6),
          (128, 128, 384, 9), (192, 192, 176, 5), (112, 224, 256, 5)]


def collate(pages):
    n = max(1, max(len(p[3]) for p in pages))
    boxes = np.zeros((len(pages), n, 4), np.float32)
    for i, p in enumerate(pages):
        boxes[i, :len(p[3])] = p[3]
    return (torch.from_numpy(np.stack([p[0] for p in pages])), torch.from_numpy(np.stack([p[1] for p in pages])),
            torch.from_numpy(np.stack([p[2] for p in pages])), torch.from_numpy(boxes))


class SynthDet(IterableDataset):
    def __init__(self, seed):
        self.seed = seed

    def __iter__(self):
        info = get_worker_info()
        r = random.Random(self.seed * 100003 + (info.id if info else 0))
        cv2.setNumThreads(1)
        gen = PageGen("train")
        while True:
            H, W, bs, _ = r.choices(SHAPES, [s[3] for s in SHAPES])[0]
            yield collate([gen.page(r, W, H) for _ in range(bs)])


def make_loader(seed, workers):
    get_sampler()
    return DataLoader(SynthDet(seed), batch_size=None, num_workers=workers, prefetch_factor=3, pin_memory=True, persistent_workers=True)


def _val_part(args):
    seed, shapes = args
    cv2.setNumThreads(1)
    gen, r = PageGen("val"), random.Random(seed)
    out = []
    for H, W in shapes:
        img, _, _, _, gt, ign = gen.page(r, W, H)
        out.append((img, gt, ign))
    return out


def load_val(path=os.path.join(ROOT, "data", "val_det.pkl")):
    """检测验证集（860 张，13 种画布尺寸，留出字体 + 留出照片，覆盖 PageGen 的全部场景）。项 = (图像, [(x0,y0,x1,y1,文本,竖排)], 忽略框)。
    文件不存在时用 PageGen 重新生成（和发布的那份不完全相同，成绩不能直接对比；发布的那份用 fetch_data.py eval 下载）。"""
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    get_sampler()
    shapes = []
    for H, W, _, _ in SHAPES:
        shapes += [(H, W)] * (240 if (H, W) == (640, 640) else 60 if H >= 700 else 50)
    from multiprocessing import Pool
    parts = [shapes[i::32] for i in range(32)]
    with Pool(32) as p:
        res = p.map(_val_part, [(880000 + i, s) for i, s in enumerate(parts)])
    items = [x for part in res for x in part]
    with open(path, "wb") as f:
        pickle.dump(items, f)
    return items


def drop_ignored(items, ign):
    """OCR 输出里中心落在忽略框中的不算对也不算错（与 det_infer.evaluate 的规则相同）。"""
    return [it for it in items if not any(g[0] <= (it["box"][0] + it["box"][2]) / 2 <= g[2] and g[1] <= (it["box"][1] + it["box"][3]) / 2 <= g[3] for g in ign)]


def score_e2e(val, results):
    """在检测验证集（load_val）上给整条管线（检测 + 识别）打分。results[i] 是第 i 张图的 OCR 输出（ocr_lite.OCRLite.read 的格式）。
    检测到 / 误检按全部文字框算（IoU≥0.5）；读对和字符准确率只算不贴画布边的框，比较前两边都去掉空格。
    贴边的框图上的字被画布截断了，答案却是整段文字，不能用来评识别；答案里的空格是排版间距，管线输出不一定保留。"""
    from rapidfuzz.distance import Levenshtein

    from charset import to_label
    from det_infer import iou
    norm = lambda t: "".join(to_label(t).split())
    n = dict(gt=0, found=0, pred=0, spur=0, inner=0, exact=0, c_tot=0, c_err=0)
    for (img, gt, ign), items in zip(val, results):
        items = drop_ignored(items, ign)
        H, W = img.shape[:2]
        n["gt"] += len(gt)
        n["pred"] += len(items)
        used = set()
        for g in gt:
            best, bi = 0.5, -1
            for i, it in enumerate(items):
                if i not in used:
                    v = iou(g, it["box"])
                    if v >= best:
                        best, bi = v, i
            if bi >= 0:
                used.add(bi)
                n["found"] += 1
            if g[0] <= 1 or g[1] <= 1 or g[2] >= W - 1 or g[3] >= H - 1:
                continue
            t = norm(g[4])
            n["inner"] += 1
            n["c_tot"] += len(t)
            if bi < 0:
                n["c_err"] += len(t)                      # 没检测到：整段文字都算错
                continue
            d = Levenshtein.distance(norm(items[bi]["text"]), t)
            n["c_err"] += min(d, len(t))
            n["exact"] += d == 0
        n["spur"] += len(items) - len(used)
    return n


def format_e2e(n, pages):
    return (f"合成整页 {pages} 张：检测到 {n['found']}/{n['gt']} = {n['found'] / n['gt']:.1%}  误检 {n['spur']} 个；"
            f"不贴边的 {n['inner']} 个框 完全读对 {n['exact'] / n['inner']:.1%}  字符准确率 {1 - n['c_err'] / n['c_tot']:.1%}")


if __name__ == "__main__":
    import sys
    import time
    get_sampler()
    gen, r = PageGen("train"), random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    t0 = time.time()
    pages = [gen.page(r) for _ in range(40)]
    print(f"{40/(time.time()-t0):.1f} 页/秒/进程, 平均每页 {np.mean([len(p[4]) for p in pages]):.1f} 个文字框, {np.mean([len(p[5]) for p in pages]):.1f} 个忽略框")
    shapes = [(640, 640)] * 6 + [(960, 960)] + [(320, 640), (160, 480), (160, 480), (96, 320), (96, 320), (64, 256), (64, 256), (48, 160), (128, 128), (128, 128)]
    sheet = Image.new("RGB", (640 * 4 + 40, 5200), (60, 0, 60))
    x = y = rowh = 0
    for H, W in shapes:
        img, lab, idmap, boxes, gt, ign = gen.page(r, W, H)
        vis = img.copy() // 3
        k = cv2.resize(lab[0], (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        g = cv2.resize(lab[1], (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        v = cv2.resize(lab[2], (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        vt = cv2.resize(lab[3], (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        vis[g] = vis[g] + np.array([0, 70, 0], np.uint8)
        vis[vt] = vis[vt] + np.array([0, 0, 90], np.uint8)
        vis[k] = [255, 255, 0]
        vis[~v] = [200, 0, 0]
        if x + 2 * W + 10 > sheet.width:
            x, y, rowh = 0, y + rowh + 6, 0
        sheet.paste(Image.fromarray(img), (x, y))
        sheet.paste(Image.fromarray(vis), (x + W + 4, y))
        x += 2 * W + 14
        rowh = max(rowh, H)
    sheet.crop((0, 0, sheet.width, y + rowh)).save(sys.argv[1] if len(sys.argv) > 1 else "det2_preview.png")
