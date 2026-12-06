"""字符集定义与文本归一化。

字符集 = GB2312 一二级汉字 (6763) + ASCII 可见字符 + GB2312 符号区的常用部分
        (标点、数学符号、希腊字母、带圈数字、罗马数字、拼音字母) + 少量常用补充字符。
类别 0 保留给 CTC 的 blank。
"""
import os
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHARSET_PATH = os.path.join(ROOT, "data", "charset.txt")

# GB2312 之外但比较常见的汉字（人名、口语用字等）
EXTRA_HANZI = "啰瞭镕喆堃昇祎翀犇赟玥珺婳垚燊骉曌桠凃陞珮璟琤翃頔珅叒叕槑囧怼"
# GB2312 之外的常用符号
EXTRA_SYMBOLS = "•©®™€£²³½¼✓✔✗✕▶◀▼►◄♥♦♠♣♪─│"

# 第 1 区里不要的字符：全角空格、几个孤立的声调/变音符号
_ROW1_DROP = set("\u3000\u02c9\u02c7\u00a8\uff04\uffe0\uffe1\u2236")
# Python 的 gb2312 编解码把间隔号和破折号映射到了不常用的码位，换成中文文本里实际使用的
_ROW1_FIX = {"\u30fb": "\u00b7", "\u2015": "\u2014"}
# 第 3 区（全角 ASCII）里保留的全角标点；其余全角字母数字归一化为半角
FULLWIDTH_KEEP = "！（），：；？￥"


def _gb2312_row(row):
    out = []
    for col in range(1, 95):
        try:
            out.append(bytes([0xA0 + row, 0xA0 + col]).decode("gb2312"))
        except UnicodeDecodeError:
            pass
    return out


def build_charset():
    chars = []
    chars += [chr(c) for c in range(0x20, 0x7F)]            # ASCII，含空格
    chars += [_ROW1_FIX.get(c, c) for c in _gb2312_row(1) if c not in _ROW1_DROP]  # 标点与符号
    chars += _gb2312_row(2)                                   # ⒈ ⑴ ① ㈠ Ⅰ
    chars += list(FULLWIDTH_KEEP)
    chars += _gb2312_row(6)                                   # 希腊字母
    chars += _gb2312_row(8)[:26]                              # 拼音带调字母
    chars += list(EXTRA_SYMBOLS)
    for row in range(16, 88):                                 # 一二级汉字
        chars += _gb2312_row(row)
    chars += list(EXTRA_HANZI)
    seen, out = set(), []
    for c in chars:
        if c not in seen and len(c) == 1:
            seen.add(c)
            out.append(c)
    return out


def save_charset(chars, path=CHARSET_PATH):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(chars))


def load_charset(path=CHARSET_PATH):
    with open(path, encoding="utf-8") as f:
        return f.read().split("\n")


class Charset:
    def __init__(self, chars=None):
        self.chars = chars if chars is not None else load_charset()
        self.idx = {c: i + 1 for i, c in enumerate(self.chars)}   # 0 = blank
        self.num_classes = len(self.chars) + 1
        self.hanzi = [c for c in self.chars if is_hanzi(c)]
        self.table = _build_norm_table(set(self.chars))

    def normalize(self, s):
        """把任意文本映射到字符集内：全角转半角、统一空白、丢弃集外字符。"""
        s = s.translate(self.table)
        return " ".join(s.split())

    def encode(self, s):
        return [self.idx[c] for c in s]

    def decode(self, ids):
        return "".join(self.chars[i - 1] for i in ids if i > 0)


def is_hanzi(c):
    return "一" <= c <= "鿿"


# 训练标签的合并：下面这些字符在图像上和另一种写法分不开（147 款带罗马数字的字体里有 117 款的 Ⅰ 与字母 I 字形相同；
# 丨、│ 与 | 都是一根贯通上下的竖线），又没有必要区分。渲染时照常使用它们自己的字形，答案统一写成右边的写法，
# 模型因此不会再输出左边这些字符。同一个形状对应两种答案时模型只能两边分票，「Ⅲ」就会读成「I」。
LABEL_MAP = {"Ⅰ": "I", "Ⅱ": "II", "Ⅲ": "III", "Ⅳ": "IV", "Ⅴ": "V", "Ⅵ": "VI", "Ⅶ": "VII", "Ⅷ": "VIII", "Ⅸ": "IX",
             "Ⅹ": "X", "Ⅺ": "XI", "Ⅻ": "XII", "丨": "|", "│": "|"}
# 昵称两侧常见的螺旋形（蚊香形）装饰符：泰文 ๑、老挝文 ໑、高棉文 ១（都是各自文字里的数字 1）。它们不在字符集里，
# 也不需要区分是哪一种文字，统一读成形状最接近的 @：渲染时用它们自己的字形（见 fonts.load_coil_fonts），答案写 @。
# 没有这一条时模型只能把它读成 o 或 6。
COIL = "\u0e51\u0ed1\u17e1"
LABEL_MAP.update({c: "@" for c in COIL})
_LABEL_TABLE = str.maketrans(LABEL_MAP)


def to_label(s):
    """画出来的文本 → 训练 / 评测用的答案。"""
    return s.translate(_LABEL_TABLE)


_MANUAL_MAP = {
    "　": " ", "\t": " ", " ": " ", " ": " ", " ": " ", " ": " ",
    "¥": "￥", "–": "-", "−": "-", "‐": "-", "‑": "-", "―": "—", "－": "-",
    "﹐": "，", "﹑": "、", "﹔": "；", "﹕": "：", "﹖": "？", "﹗": "！",
    "﹙": "（", "﹚": "）", "＄": "$", "￡": "£", "∶": ":", "︰": "：", "｡": "。", "､": "、", "･": "·", "・": "·", "‧": "·",
    "＂": '"', "＇": "'", "｀": "`", "＾": "^", "＿": "_", "￣": "~",
    "〝": "“", "〞": "”", "′": "′", "ˋ": "`",
}


def _build_norm_table(charset):
    table = {}
    # 全角 ASCII → 半角（保留的全角标点除外）
    for cp in range(0xFF01, 0xFF5F):
        c = chr(cp)
        if c not in charset:
            table[cp] = chr(cp - 0xFEE0)
    for k, v in _MANUAL_MAP.items():
        if k not in charset:
            table[ord(k)] = v
    table[ord("\n")] = " "
    table[ord("\r")] = " "
    for c in COIL:                 # 集外，但要原样留到渲染那一步（答案在 to_label 里才换成 @）
        table[ord(c)] = c

    class _T(dict):
        def __missing__(self, cp):
            c = chr(cp)
            if c in charset:
                r = cp
            else:
                # 集外字符：尝试兼容分解并去掉组合符号（é→e、ﬁ→fi、㎏→kg），仍在集外则删除
                d = "".join(x for x in unicodedata.normalize("NFKD", c) if not unicodedata.combining(x))
                r = d if d and d != c and all(x in charset for x in d) else None
            self[cp] = r
            return r

    t = _T(table)
    # 映射结果若仍在集外则删除
    for k, v in list(t.items()):
        if isinstance(v, str) and any(ch not in charset and ch not in COIL for ch in v):
            t[k] = None
    return t


if __name__ == "__main__":
    cs = build_charset()
    save_charset(cs)
    c = Charset(cs)
    print("字符数:", len(cs), "汉字:", len(c.hanzi), "类别数(含blank):", c.num_classes)
    print("非汉字部分:", "".join(x for x in cs if not is_hanzi(x)))
    print(c.normalize("ＡＢＣ１２３，你好　世界！\tfoo  bar\n𠀀龘 ¥5"))
