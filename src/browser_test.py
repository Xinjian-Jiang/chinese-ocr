"""独立测试：用无头浏览器渲染“图多文字少、配色随机”的网页并截图，再用本模型和 tesseract 识别。

文字由浏览器引擎排版和光栅化，完全不经过训练用的合成器，用来检验模型能否泛化到真实渲染。
用法: python -I browser_test.py make <目录> [页数]     生成网页和截图
      python -I browser_test.py eval <目录>            评测
"""
import glob
import html
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

from charset import ROOT

W, Hh = 1600, 900
FONTS = ["'Noto Sans CJK SC'", "'Noto Serif CJK SC'", "'DejaVu Sans', 'Noto Sans CJK SC'", "'Ubuntu', 'Noto Sans CJK SC'",
         "'Liberation Serif', 'Noto Serif CJK SC'", "'DejaVu Sans Mono', 'Noto Sans Mono CJK SC'", "sans-serif", "serif", "monospace"]
FIXED = ["麒灵袋", "麒麟袋", "9999999", "99999999999", "1111111", "金币 ×12,500", "Lv.35", "攻击力 +15%", "剩余时间：00:59:59",
         "￥1,299.00", "开始游戏", "设置", "背包 (37/120)", "烈焰之剑", "Hello World", "Settings", "2024年3月15日", "确定", "取消",
         "天未亮", "已售罄", "x999", "HP 8421/9999", "第12章 风起", "100%", "New Message", "下载中… 73%"]


# 让浏览器把每段文字的实际包围盒写进 DOM，评测时用来区分“检测漏了”和“识别读错”
RECT_JS = ("<script>document.fonts.ready.then(()=>{const o=[...document.querySelectorAll('.t')].map(e=>{const r=e.getBoundingClientRect();"
           "return [r.left,r.top,r.right,r.bottom]});const p=document.createElement('pre');p.id='rects';p.style.display='none';p.textContent=JSON.stringify(o);"
           "document.body.appendChild(p)})</script>")


def rc(r):
    return r.randint(0, 255), r.randint(0, 255), r.randint(0, 255)


def far(r, ref, lo=200):
    for _ in range(100):
        c = rc(r)
        if sum(abs(a - b) for a, b in zip(c, ref)) >= lo:
            return c
    return tuple(255 - v for v in ref)


def make(out, n_pages):
    from rec_data import get_sampler
    ts = get_sampler()
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    photos = sorted(glob.glob(os.path.join(ROOT, "data", "bg_photos", "*.jpg")))[-60:]
    browser = shutil.which("microsoft-edge") or shutil.which("google-chrome") or shutil.which("chromium")
    for k in range(n_pages):
        r = random.Random(1000 + k)
        page_bg = rc(r)
        parts, gt = [], []
        # 背景：一组图片格子
        for _ in range(r.randint(4, 9)):
            w, h = r.randint(200, 700), r.randint(150, 500)
            parts.append(f'<img src="file://{r.choice(photos)}" style="position:absolute;left:{r.randint(-50, W - 150)}px;top:{r.randint(-50, Hh - 100)}px;'
                         f'width:{w}px;height:{h}px;object-fit:cover;border-radius:{r.randint(0, 24)}px">')
        for _ in range(r.randint(1, 4)):
            parts.append(f'<div style="position:absolute;left:{r.randint(0, W - 200)}px;top:{r.randint(0, Hh - 100)}px;width:{r.randint(150, 600)}px;'
                         f'height:{r.randint(60, 400)}px;background:rgb{rc(r)};border-radius:{r.randint(0, 20)}px"></div>')
        # 文字：放在 5 x 14 的网格里避免互相重叠
        cells = [(c, row) for c in range(5) for row in range(14)]
        r.shuffle(cells)
        for c, row in cells[:r.randint(18, 34)]:
            size = r.choice([12, 13, 14, 14, 16, 16, 18, 20, 24, 28, 32, 40])
            x = r.random()
            if x < 0.35:
                t = r.choice(FIXED)
            elif x < 0.55:
                t = ts.label(r)
            elif x < 0.7:
                t = ts.numeric(r)
            elif x < 0.85:
                t = ts.zh_snip(r, r.randint(2, 12))
            else:
                t = ts.en_snip(r, r.randint(3, 18))
            t = ts.cs.normalize(t).strip()[:max(2, int(280 / size))].strip()
            if not t:
                continue
            style = f"position:absolute;left:{c * 320 + r.randint(4, 24)}px;top:{row * 64 + r.randint(2, 16)}px;font-size:{size}px;line-height:1.1;" \
                    f"white-space:nowrap;font-family:{r.choice(FONTS)};font-weight:{r.choice([300, 400, 400, 500, 700, 900])};"
            if r.random() < 0.25:                       # 带底色的标签/按钮
                bgc = rc(r)
                style += f"background:rgb{bgc};color:rgb{far(r, bgc)};padding:{r.randint(1, 8)}px {r.randint(3, 14)}px;border-radius:{r.randint(0, 12)}px;"
            else:
                col = rc(r)
                style += f"color:rgb{col};"
                if r.random() < 0.6:                    # 压在图上的字通常带描边或阴影
                    sc = far(r, col, 300)
                    style += (f"text-shadow:0 0 2px rgb{sc},0 0 2px rgb{sc},0 0 3px rgb{sc};" if r.random() < 0.5
                              else f"-webkit-text-stroke:0.5px rgb{sc};text-shadow:1px 1px 2px rgb{sc};")
            if r.random() < 0.08:
                style += "font-style:italic;"
            parts.append(f'<div class="t" style="{style}">{html.escape(t)}</div>')
            gt.append(t)
        doc = (f'<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:0;width:{W}px;height:{Hh}px;overflow:hidden;'
               f'position:relative;background:rgb{page_bg}">' + "\n".join(parts) + RECT_JS + "</body></html>")
        hp = os.path.join(out, f"page_{k}.html")
        with open(hp, "w", encoding="utf-8") as f:
            f.write(doc)
        with open(os.path.join(out, f"page_{k}.json"), "w", encoding="utf-8") as f:
            json.dump(gt, f, ensure_ascii=False)
        with tempfile.TemporaryDirectory() as prof:
            subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={prof}", "--no-first-run",
                            f"--window-size={W},{Hh + 160}", f"--screenshot={os.path.join(out, f'page_{k}.png')}", f"file://{hp}"],
                           capture_output=True, timeout=120)
            dom = subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={prof}", "--no-first-run", f"--window-size={W},{Hh + 160}",
                                  "--virtual-time-budget=3000", "--dump-dom", f"file://{hp}"], capture_output=True, text=True, timeout=120).stdout
        shot = os.path.join(out, f"page_{k}.png")
        if os.path.exists(shot):                        # 无头窗口的尺寸含边框，所以开高一些再裁回页面大小
            from PIL import Image
            Image.open(shot).convert("RGB").crop((0, 0, W, Hh)).save(shot)
        m = re.search(r'<pre id="rects"[^>]*>(.*?)</pre>', dom, re.S)
        rects = json.loads(html.unescape(m.group(1))) if m else []
        with open(os.path.join(out, f"page_{k}.json"), "w", encoding="utf-8") as f:
            json.dump({"texts": gt, "rects": rects}, f, ensure_ascii=False)
        print(f"page_{k}: {len(gt)} 段文字, {len(rects)} 个坐标, 截图{'成功' if os.path.exists(os.path.join(out, f'page_{k}.png')) else '失败'}")


def evaluate(out):
    from rapidfuzz.distance import Levenshtein

    from charset import to_label
    from ocr import OCR, visualize
    ocr = OCR()
    env = dict(os.environ, TESSDATA_PREFIX=os.path.join(ROOT, "data", "tessdata"))
    stats = {"本模型": [0, 0, 0], "tesseract": [0, 0, 0]}      # 完全读对, 字符编辑距离, 总字符
    attr = {"总数": 0, "读对": 0, "被拆成多框但内容基本对": 0, "读错": 0, "漏检": 0}
    detail = []
    n = 0
    for png in sorted(glob.glob(os.path.join(out, "page_*.png"))):
        if png.endswith("_vis.png"):
            continue
        with open(png[:-4] + ".json", encoding="utf-8") as f:
            meta = json.load(f)
        gt, rects = meta["texts"], meta["rects"]
        items = ocr.read(png)
        for t, rc_ in zip(gt, rects):                    # 按坐标归因
            if rc_[2] > W or rc_[3] > Hh:
                continue                                  # 超出画面的不算
            attr["总数"] += 1
            # 浏览器给的是整行的行框，比墨迹高，所以用“输出框中心落在行框内”来配对
            inside = [it for it in items if rc_[0] - 4 <= (it["box"][0] + it["box"][2]) / 2 <= rc_[2] + 4 and rc_[1] - 4 <= (it["box"][1] + it["box"][3]) / 2 <= rc_[3] + 4]
            if not inside:
                attr["漏检"] += 1
                detail.append(("漏检", t, "", os.path.basename(png)))
                continue
            got = to_label("".join("".join(it["text"].split()) for it in sorted(inside, key=lambda it: it["box"][0])))
            key = to_label("".join(t.split()))           # 两边都按 charset.LABEL_MAP 合并写法后再比
            if got == key:
                attr["读对"] += 1
            elif len(inside) > 1 and Levenshtein.distance(got, key) <= 1:
                attr["被拆成多框但内容基本对"] += 1
            else:
                attr["读错"] += 1
                detail.append(("读错", t, " | ".join(it["text"] for it in inside), os.path.basename(png)))
        visualize(png, items, png[:-4] + "_vis.png")
        ours = [it["text"] for it in items]
        tess = subprocess.run(["tesseract", png, "-", "-l", "chi_sim+eng", "--psm", "11"], capture_output=True, text=True, env=env).stdout
        tess = [l.strip() for l in tess.split("\n") if l.strip()]
        for name, lines in (("本模型", ours), ("tesseract", tess)):
            cands = [to_label("".join(l.split())) for l in lines]
            for t in gt:
                key = to_label("".join(t.split()))
                # 在输出的各行里找与标准答案最接近的一行
                d = min((Levenshtein.distance(key, c) for c in cands), default=len(key))
                stats[name][0] += d == 0
                stats[name][1] += min(d, len(key))
                stats[name][2] += len(key)
        n += len(gt)
    print(f"浏览器渲染的测试页 {len(glob.glob(os.path.join(out, 'page_*.json')))} 张，共 {n} 段文字")
    for name, (ex, dist, tot) in stats.items():
        print(f"  {name:10s} 完全读对 {ex}/{n} = {ex/n*100:.1f}%   字符准确率 {(1-dist/tot)*100:.1f}%")
    print("按坐标归因 (本模型):", "  ".join(f"{k} {v}" for k, v in attr.items()))
    if "-v" in sys.argv:
        for kind, t, got, pg in detail:
            print(f"  [{kind}] {pg} 正确: {t!r:30s} 输出: {got!r}")
    print(f"可视化: {out}/page_*_vis.png")


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
    else:
        evaluate(sys.argv[2])
