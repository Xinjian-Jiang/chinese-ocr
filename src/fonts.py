"""扫描字体、计算每个字体对字符集的覆盖情况，生成 data/fonts.json。

只扫描 data/fonts/ 下的 SCAN_DIRS：fetch_data.py 下载的 76 个 Ubuntu 24.04 字体包（解包后的 usr/share/...）和 4 款 Google Fonts，都是开放许可。
不扫描系统字体目录，换一台机器扫出来的字体表也一样。json 里存的是相对仓库根目录的路径，load_fonts() 返回绝对路径。
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charset import ROOT, Charset, is_hanzi

FONTS_JSON = os.path.join(ROOT, "data", "fonts.json")

FONT_DIR = os.path.join(ROOT, "data", "fonts")
SCAN_DIRS = [os.path.join(FONT_DIR, "usr", "share", "fonts"),                      # 字体包里装到系统字体目录的部分
             os.path.join(FONT_DIR, "usr", "share", "texmf", "fonts", "opentype"),   # fonts-lmodern / fonts-texgyre
             os.path.join(FONT_DIR, "google")]

# 不属于“正常拉丁印刷体”的字体族（符号、数学、其它文字系统的装饰体等）
LATIN_EXCLUDE = re.compile(
    r"symbol|dingbat|emoji|math|music|icon|awesome|braille|sign ?writing|"
    r"barcode|ornament|fleuron|opensymbol|webdings|wingdings|cursor|"
    r"noto (sans|serif|naskh|nastaliq|kufi|rashi|traditional|fangsong|znamenny) \w|"
    r"lm (roman|sans|mono).*(unslanted|dunhill|demi)|kacst|lohit|tlwg|"
    r"unifont|fallback|last resort|adobe blank|un(batang|dotum|graph|gungseo|pilgi|dinaru|jamo|shinmun|yetgul|taza|vada|pen|pilgia)",
    re.I,
)
LATIN_ALLOW = re.compile(r"^noto (sans|serif)( mono| display)?$", re.I)

# 多地区合集字体里只取简体中文的那一份
CJK_FACE_OK = re.compile(r"\bSC\b|\bCN\b|\bGB\b|WenQuanYi|文泉|LXGW|霞鹜|ZCOOL|Ma Shan|Smiley|得意黑|Droid Sans Fallback", re.I)

# 留作验证、不参与训练的字体族
HOLDOUT = re.compile(r"WenQuanYi Zen Hei$|LXGW WenKai$|Liberation Serif|Lato$|Cousine|Cabin$", re.I)


def font_faces(dirs=SCAN_DIRS):
    """逐个产出这些目录下所有字体文件里的字面 (路径, 字面序号, TTFont)。符号链接按真实路径去重。"""
    from fontTools.ttLib import TTCollection, TTFont
    files = set()
    for d in dirs:
        for dp, _, fns in os.walk(d):
            for fn in fns:
                if fn.lower().endswith((".ttf", ".otf", ".ttc")):
                    files.add(os.path.realpath(os.path.join(dp, fn)))
    for path in sorted(files):
        try:
            if path.lower().endswith(".ttc"):
                faces = list(enumerate(TTCollection(path, lazy=True).fonts))
            else:
                faces = [(0, TTFont(path, lazy=True))]
        except Exception as e:
            print("跳过", path, e)
            continue
        for index, tt in faces:
            yield path, index, tt


def _rel(path):
    return os.path.relpath(path, ROOT)


def _abs(entries):
    for e in entries:
        e["path"] = os.path.join(ROOT, e["path"])
    return entries


def scan(dirs=SCAN_DIRS):
    cs = Charset()
    hanzi = set(cs.hanzi)
    ascii_alnum = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    out, seen = [], set()
    for path, index, tt in font_faces(dirs):
        try:
            family = tt["name"].getBestFamilyName() or ""
            sub = tt["name"].getBestSubFamilyName() or ""
            cmap = tt.getBestCmap() or {}
        except Exception:
            continue
        key = (family, sub)
        if key in seen:
            continue
        cov = "".join(c for c in cs.chars if ord(c) in cmap)
        covset = set(cov)
        n_hanzi = len(covset & hanzi)
        has_ascii = ascii_alnum <= covset
        is_cjk = n_hanzi >= 6000
        if is_cjk:
            if not CJK_FACE_OK.search(family):
                continue
            if "Mono" in family and "Noto" in family:
                continue   # 与 Noto Sans CJK 字形相同，只是西文等宽
        else:
            if not has_ascii:
                continue
            if LATIN_EXCLUDE.search(family) and not LATIN_ALLOW.match(family):
                continue
            if n_hanzi > 0:
                continue   # 汉字残缺的字体（日韩字体等）不用
        seen.add(key)
        out.append({
            "path": _rel(path), "index": index, "family": family, "style": sub,
            "cjk": is_cjk, "n_hanzi": n_hanzi, "n_cov": len(covset),
            "holdout": bool(HOLDOUT.search(family)),
            "cov": cov,
        })
    return out


def load_fonts():
    with open(FONTS_JSON, encoding="utf-8") as f:
        return _abs(json.load(f))


COIL_JSON = os.path.join(ROOT, "data", "coil_fonts.json")


def load_coil_fonts():
    """含有螺旋形装饰符（charset.COIL）的字体。这些字符不在字符集里，fonts.json 的覆盖表里没有它们，所以单独列一张表。
    返回 [{path, index, family, style, cov}]，cov 是这款字体里有的那几个装饰符。第一次调用时扫描 data/fonts/ 并存成 data/coil_fonts.json。"""
    if os.path.exists(COIL_JSON):
        with open(COIL_JSON, encoding="utf-8") as f:
            return _abs(json.load(f))
    out = scan_coil()
    with open(COIL_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    return _abs(out)


def scan_coil(dirs=SCAN_DIRS):
    from charset import COIL
    out = []
    for path, index, tt in font_faces(dirs):
        try:
            cmap = tt.getBestCmap() or {}
            cov = "".join(c for c in COIL if ord(c) in cmap)
            if cov:
                out.append({"path": _rel(path), "index": index, "family": (tt["name"].getBestFamilyName() or "").strip(),
                            "style": (tt["name"].getBestSubFamilyName() or "").strip(), "cov": cov})
        except Exception:
            continue
    return sorted(out, key=lambda e: (e["family"], e["style"], e["path"]))


if __name__ == "__main__":
    fonts = scan()
    with open(FONTS_JSON, "w", encoding="utf-8") as f:
        json.dump(fonts, f, ensure_ascii=False)
    cjk = [x for x in fonts if x["cjk"]]
    lat = [x for x in fonts if not x["cjk"]]
    print(f"中文字体 {len(cjk)} 个字面, 拉丁字体 {len(lat)} 个字面 / {len(set(x['family'] for x in lat))} 个字族")
    for x in cjk:
        print(f"  {'[留出]' if x['holdout'] else '      '} {x['family']} / {x['style']}  汉字 {x['n_hanzi']}  总覆盖 {x['n_cov']}")
    print("留出的拉丁字族:", sorted(set(x["family"] for x in lat if x["holdout"])))
    # 每个字符被多少个字体覆盖
    cs = Charset()
    cnt = {c: 0 for c in cs.chars}
    for x in fonts:
        if x["holdout"]:
            continue
        for c in x["cov"]:
            cnt[c] += 1
    low = [(c, n) for c, n in cnt.items() if n < 5]
    print("训练字体覆盖少于 5 个的字符:", low)
