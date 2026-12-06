"""训练文本采样器。

设计目标是让模型“忠实于图像”而不是靠上下文猜字：真实语料只占一部分，
其余是随机字符串、被篡改的句子、数字/重复串、形近字串、类似道具名的短标签。
"""
import json
import os
import random

from charset import COIL, ROOT, Charset, is_hanzi

CORPUS = os.path.join(ROOT, "data", "corpus")

# 形近字符组：专门用来训练“看清楚再答”
CONFUSABLE = [
    "Il1|!i", "O0oQD", "S5s$", "Z2z", "B8", "G6", "g9q", "rnm", "vvw", "cld", "UVuv", "CcGe", "Pp", "Kk",
    "-—_一~", ".,·、。", ":;：；", "'`‘’", "“”\"", "()（）", "[]【】", "×xX", "+十", "口囗回日曰目", "己已巳",
    "未末", "土士", "人入八", "大太犬", "天夫", "干千于", "戊戌戍", "刀力刃", "贝见", "儿几", "乌鸟",
    "折拆", "治冶", "间问闻", "哀衰衷", "日白百", "田由甲申", "王玉主", "木本术", "牛午", "今令",
    "住往", "代伐", "体休", "侯候", "免兔", "拨拔", "辨辩辫", "竞竟", "蓝篮", "账帐", "密蜜",
    "历厉", "尤龙", "汨汩", "祟崇", "毫亳", "洗冼", "徒徙", "眯咪", "睛晴", "麒麟灵", "袋带代",
    "澡燥躁噪", "清情请晴", "跑抱泡炮", "低底抵", "锐悦说脱", "幕墓慕暮", "栽裁载", "赢羸嬴",
]
REPEAT_CHARS = "0123456789" * 6 + "1lIi0O9986" * 2 + ".-=_*~!?#+xXoOaAwWzZmM。…—·！？哈啊呵嗯呜嘿哦一二三十口日"
UNITS = ["%", "‰", "℃", "°", "kg", "g", "km", "m", "cm", "mm", "ms", "s", "MB", "GB", "KB", "TB", "px", "FPS",
         "Hz", "W", "V", "A", "元", "万", "亿", "个", "次", "级", "秒", "分", "分钟", "小时", "天", "年", "月",
         "日", "人", "点", "层", "件", "只", "条", "张", "页", "章", "金币", "经验", "积分", "钻石", "米", "倍"]
TIERS = "ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ"
TIER_W = [10, 10, 10, 8, 6, 2, 2, 2, 2, 3]
TAGS = "★★★★★★★★☆☆●○◆◇■□▲△▼※♪♥♀♂"         # 名称后面的标记，★ 最常见
COIL_W = [6, 2.5, 1.5]                        # ๑ 最常见（安卓上昵称里的装饰符多半是它），其次 ໑、១
COIL_DECOY = "o06e9aQ@◎○●©σδ"                 # 同样的位置上换成这些“也是一个圈”的字符，答案是它们自己：逼模型看形状而不是看位置
NAME_PREFIX = ["当前界主：", "界主：", "会长：", "队长：", "盟主：", "玩家：", "昵称：", "角色：", "道友：", "宗主：", "ID:", "ID：", "来自 ", "@"]
PREFIX = ["Lv.", "LV", "Lv", "No.", "NO.", "#", "x", "×", "+", "-", "￥", "$", "€", "£", "ID:", "ID：", "v", "V",
          "第", "共", "约", "HP ", "MP ", "ATK ", "DEF ", "EXP ", "x ", "+ ", "等级", "数量：", "价格：", "剩余"]


class TextSampler:
    def __init__(self, charset=None):
        self.cs = charset or Charset()
        with open(os.path.join(CORPUS, "zh.txt"), encoding="utf-8") as f:
            self.zh = f.read()
        with open(os.path.join(CORPUS, "en.txt"), encoding="utf-8") as f:
            self.en = f.read()
        with open(os.path.join(CORPUS, "zh_freq.json"), encoding="utf-8") as f:
            freq = json.load(f)
        self.hanzi = self.cs.hanzi
        # 压平后的字频分布（开平方），用来造“像词但不是词”的短标签
        self.hanzi_w = [(freq.get(c, 0) + 5) ** 0.5 for c in self.hanzi]
        chars = self.cs.chars
        self.symbols = [c for c in chars if not is_hanzi(c) and not c.isascii()]
        self.ascii_punct = [c for c in chars if c.isascii() and not c.isalnum() and c != " "]
        self.digits = "0123456789"
        self.upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        self.lower = "abcdefghijklmnopqrstuvwxyz"
        cset = set(chars)
        self.confusable = ["".join(c for c in g if c in cset) for g in CONFUSABLE]
        self.kinds = [
            (self.zh_snip, 21), (self.zh_corrupt, 11), (self.en_snip, 13), (self.mixed, 8),
            (self.rand_hanzi, 11), (self.rand_any, 10), (self.numeric, 9), (self.repeat, 6),
            (self.confuse, 6), (self.label, 5), (self.name_tag, 5), (self.name_deco, 4),
        ]
        # 没有上下文的随机串：渲染时要避开把其中形近字符画成一样的字体（见 Renderer.render 的 strict）
        # name_deco 也算：昵称是随机字母数字、两侧的圆形字符没有上下文。不按随机串渲染时，O/0 同形的字体会教模型把数字 0 读成 O。
        self.loose = {self.rand_any, self.repeat, self.confuse, self.name_deco}
        self.kind_fns = [k for k, _ in self.kinds]
        self.kind_w = [w for _, w in self.kinds]

    # ---- 基础片段 ----
    def _len(self, r, short, mid, long):
        x = r.random()
        lo, hi = short if x < 0.35 else mid if x < 0.75 else long
        return r.randint(lo, hi)

    def zh_snip(self, r, n=None):
        n = n or self._len(r, (1, 6), (7, 18), (19, 36))
        p = r.randrange(len(self.zh) - n - 1)
        parts = self.zh[p:p + n].split("\n")
        return max(parts, key=len)

    def en_snip(self, r, n=None):
        n = n or self._len(r, (1, 12), (13, 40), (41, 72))
        p = r.randrange(len(self.en) - n - 40)
        if r.random() < 0.8:                       # 对齐到单词开头
            q = self.en.find(" ", p, p + 40)
            if q >= 0:
                p = q + 1
        s = max(self.en[p:p + n].split("\n"), key=len)
        x = r.random()
        if x < 0.08:
            s = s.upper()
        elif x < 0.12:
            s = s.title()
        elif x < 0.15:
            s = s.lower()
        return s

    def rand_hanzi(self, r):
        return "".join(r.choices(self.hanzi, k=r.randint(1, 20)))

    def zh_corrupt(self, r):
        s = list(self.zh_snip(r))
        p = r.uniform(0.08, 0.35)
        for i, c in enumerate(s):
            if is_hanzi(c) and r.random() < p:
                s[i] = r.choice(self.hanzi) if r.random() < 0.5 else r.choices(self.hanzi, self.hanzi_w)[0]
        return "".join(s)

    def mixed(self, r):
        s = self.zh_snip(r, r.randint(2, 20))
        ins = self.en_snip(r, r.randint(2, 14)) if r.random() < 0.6 else self.numeric(r)
        p = r.randint(0, len(s))
        sp = " " if r.random() < 0.4 else ""
        return s[:p] + sp + ins.strip() + sp + s[p:]

    def rand_any(self, r):
        pools = [self.digits, self.upper, self.lower, self.ascii_punct, self.symbols, self.hanzi]
        w = [r.random() ** 2 for _ in pools]
        w[4] += 0.3                                 # 符号平时很少见，这里多给一些
        n = r.randint(1, 24)
        out = []
        for _ in range(n):
            out.append(r.choice(r.choices(pools, w)[0]))
            if r.random() < 0.06:
                out.append(" ")
        return "".join(out)

    def _digits(self, r, n):
        return "".join(r.choices(self.digits, k=n))

    def _number(self, r):
        x = r.random()
        if x < 0.30:
            return str(r.randint(0, 10 ** r.randint(1, 9)))
        if x < 0.45:
            return f"{r.randint(0, 10 ** r.randint(4, 10)):,}"
        if x < 0.70:
            return f"{r.uniform(0, 10 ** r.randint(0, 5)):.{r.randint(1, 4)}f}"
        if x < 0.80:
            return self._digits(r, r.randint(1, 16))
        if x < 0.90:
            return f"{r.randint(0, 9999)}/{r.randint(1, 9999)}"
        return f"{r.randint(0, 999)}.{r.randint(0, 99)}.{r.randint(0, 999)}"

    def numeric(self, r):
        x = r.random()
        if x < 0.40:
            s = self._number(r)
            if r.random() < 0.5:
                s = r.choice(PREFIX) + s
            if r.random() < 0.5:
                s = s + r.choice(UNITS)
            return s
        if x < 0.55:
            y, m, d = r.randint(1900, 2099), r.randint(1, 12), r.randint(1, 31)
            return r.choice([f"{y}-{m:02d}-{d:02d}", f"{y}/{m}/{d}", f"{y}年{m}月{d}日", f"{m}月{d}日",
                             f"{y}.{m:02d}.{d:02d}", f"{m:02d}/{d:02d}/{y}", f"{y}年{m}月"])
        if x < 0.68:
            h, m, s = r.randint(0, 23), r.randint(0, 59), r.randint(0, 59)
            return r.choice([f"{h:02d}:{m:02d}", f"{h}:{m:02d}:{s:02d}", f"{h:02d}:{m:02d}:{s:02d}",
                             f"下午{h % 12}:{m:02d}", f"{h}时{m}分", f"{m:02d}:{s:02d}.{r.randint(0, 999):03d}"])
        if x < 0.76:
            return r.choice([f"1{self._digits(r, 10)}", f"1{self._digits(r, 2)}-{self._digits(r, 4)}-{self._digits(r, 4)}",
                             f"({self._digits(r, 3)}) {self._digits(r, 3)}-{self._digits(r, 4)}",
                             f"{self._digits(r, 4)} {self._digits(r, 4)} {self._digits(r, 4)} {self._digits(r, 4)}"])
        if x < 0.84:
            return r.choice([f"{r.randint(320, 7680)}x{r.randint(240, 4320)}", f"{r.randint(1, 99)}:{r.randint(1, 99)}",
                             f"{r.randint(1, 999)}×{r.randint(1, 999)}", f"{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(0, 255)}",
                             f"{self._number(r)} ~ {self._number(r)}", f"{self._number(r)}-{self._number(r)}"])
        if x < 0.92:
            a, b = self._number(r), self._number(r)
            return f"{a} {r.choice('+-×÷*/=<>≤≥≠≈')} {b}"
        return r.choice(["+", "-", "↑", "↓", "▲", "▼", ""]) + f"{r.uniform(0, 300):.{r.randint(0, 2)}f}%"

    def repeat(self, r):
        out = ""
        for _ in range(r.choice([1, 1, 1, 2, 2, 3])):
            out += r.choice(REPEAT_CHARS) * r.randint(2, 24)
        if r.random() < 0.25:
            out = r.choice(PREFIX) + out
        if r.random() < 0.2:
            out += r.choice(UNITS)
        return out

    def confuse(self, r):
        out = []
        for _ in range(r.randint(1, 4)):
            g = r.choice(self.confusable)
            out += r.choices(g, k=r.randint(1, 5))
            if r.random() < 0.15:
                out.append(" ")
        return "".join(out)

    def label(self, r):
        s = "".join(r.choices(self.hanzi, self.hanzi_w, k=r.randint(1, 6)))
        x = r.random()
        if x < 0.25:
            s += r.choice(["×", "x", " x", " ×", "*", "+", " +", " Lv.", "Lv", "："]) + str(r.randint(0, 10 ** r.randint(1, 5)))
        elif x < 0.35:
            s += f"({r.randint(0, 99)}/{r.randint(1, 99)})"
        elif x < 0.45:
            s = r.choice("【[《「（(") + s + r.choice("】]》」）)")
        elif x < 0.50:
            s += r.choice(self.symbols)
        return s

    def name_tag(self, r):
        """名称后面跟着等级或标记：「影刃宗主Ⅲ」「黑星★」「森林精灵 Ⅱ」，以及折到下一行、单独成行的标记「★」。
        罗马数字和 ★ 在语料里极少（1.5 亿字里 Ⅲ 只有 237 个），又几乎只出现在随机串里；没有这一类样本时，
        模型在「几个汉字 + Ⅲ」这种上下文里会倒向更常见的字母 I，行尾的 ★ 则容易被当成图标吞掉。"""
        if r.random() < 0.7:
            name = "".join(r.choices(self.hanzi, self.hanzi_w, k=r.randint(1, 7)))
        else:
            name = "".join(c for c in self.zh_snip(r, r.randint(2, 8)) if is_hanzi(c)) or r.choice(self.hanzi)
        tier = r.choices(TIERS, TIER_W)[0]
        if r.random() < 0.12:                              # 用字母拼出来的等级，和罗马数字是同一个答案
            tier = {"Ⅰ": "I", "Ⅱ": "II", "Ⅲ": "III", "Ⅳ": "IV", "Ⅴ": "V"}.get(tier, tier)
        mark = r.choice(TAGS) * r.choice([1, 1, 1, 1, 1, 2, 3, 5])
        x = r.random()
        tag = tier if x < 0.38 else mark if x < 0.80 else tier + mark if x < 0.86 else f"+{r.randint(1, 20)}" + (mark if r.random() < 0.3 else "")
        if r.random() < 0.10:
            return tag                                     # 单独成行的标记
        return name + (" " if r.random() < 0.12 else "") + tag

    def name_deco(self, r):
        """昵称两侧的螺旋形装饰符：「๑小鹿๑」「当前城主：๑小鹿๑」。装饰符不在字符集里，答案统一写成 @（charset.LABEL_MAP）。
        四分之一的样本把装饰符换成别的圆形字符（o、6、◎…），答案是那个字符本身。"""
        k = r.random()
        if k < 0.6:
            name = "".join(r.choices(self.hanzi, self.hanzi_w, k=r.randint(1, 6)))
        elif k < 0.8:
            name = "".join(c for c in self.zh_snip(r, r.randint(2, 7)) if is_hanzi(c)) or r.choice(self.hanzi)
        else:
            name = "".join(r.choices(self.upper + self.lower * 2 + self.digits, k=r.randint(2, 8)))
            if r.random() < 0.5:
                name = r.choice(self.hanzi) + name if r.random() < 0.5 else name + r.choice(self.hanzi)
        c = r.choice(COIL_DECOY) if r.random() < 0.25 else r.choices(COIL, COIL_W)[0]
        x = r.random()
        # 装饰符永远挨着名字出现，不单独成行：单独的装饰符会让检测学成“一个圈就是字”，把图标上的圆珠框出来读成 @。
        if x < 0.60:
            s = c + name + c
        elif x < 0.75:
            s = c + name
        elif x < 0.90:
            s = name + c
        elif x < 0.95:
            s = c * 2 + name + c * 2
        else:
            p = r.randint(0, len(name))
            s = name[:p] + c + name[p:]
        if r.random() < 0.35:
            s = r.choice(NAME_PREFIX) + s
        if r.random() < 0.10:
            s += r.choice([" Lv.", " LV", "（", " ", " +"]) + str(r.randint(1, 999)) + r.choice(["", "", "级", "）"])
        return s

    # ---- 入口 ----
    def sample_ex(self, r, max_len=80):
        """返回 (文本, 是否为没有上下文的随机串)。"""
        for _ in range(20):
            fn = r.choices(self.kind_fns, self.kind_w)[0]
            s = self.cs.normalize(fn(r)).strip()
            if s:
                return s[:max_len].strip() or s[:1], fn in self.loose
        return "0", False

    def sample(self, r, max_len=80):
        return self.sample_ex(r, max_len)[0]


if __name__ == "__main__":
    ts = TextSampler()
    r = random.Random(0)
    for fn in ts.kind_fns:
        print(f"--- {fn.__name__}")
        for _ in range(5):
            print("   ", repr(ts.cs.normalize(fn(r))))
