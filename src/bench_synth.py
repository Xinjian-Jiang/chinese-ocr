"""给 bench.py 用：在两套合成测试上评一遍（CPU / ONNX）。
  1. 浏览器渲染的独立测试页（data/browser_test）：按坐标归因，统计 读对 / 拆成多框但基本对 / 读错 / 漏检
  2. 合成整页验证集（data/val_det.pkl 全部 860 张，留出字体 + 留出照片，13 种画布尺寸、生成器的全部场景）：
     检测到、误检、完全读对、字符准确率（口径见 det_data.score_e2e）
用法: python -I bench_synth.py <含 src/ocr_lite.py 和 models/ 的目录>
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(sys.argv[1], "src"))
from rapidfuzz.distance import Levenshtein  # noqa: E402

from charset import ROOT, to_label  # noqa: E402
from det_data import format_e2e, load_val, score_e2e  # noqa: E402
from ocr_lite import OCRLite  # noqa: E402

ocr = OCRLite(os.path.join(sys.argv[1], "models"), threads=16)
W, Hh = 1600, 900

attr = {"总数": 0, "读对": 0, "拆成多框但基本对": 0, "读错": 0, "漏检": 0}
bad = []
for png in sorted(glob.glob(os.path.join(ROOT, "data", "browser_test", "page_*.png"))):
    if png.endswith("_vis.png"):
        continue
    with open(png[:-4] + ".json", encoding="utf-8") as f:
        meta = json.load(f)
    items = ocr.read(png)
    for t, rc in zip(meta["texts"], meta["rects"]):
        if rc[2] > W or rc[3] > Hh:
            continue
        attr["总数"] += 1
        inside = [it for it in items if rc[0] - 4 <= (it["box"][0] + it["box"][2]) / 2 <= rc[2] + 4 and rc[1] - 4 <= (it["box"][1] + it["box"][3]) / 2 <= rc[3] + 4]
        if not inside:
            attr["漏检"] += 1
            bad.append(("漏检", t, ""))
            continue
        got = to_label("".join("".join(it["text"].split()) for it in sorted(inside, key=lambda it: it["box"][0])))
        key = to_label("".join(t.split()))                     # 两边都按 charset.LABEL_MAP 合并写法后再比
        if got == key:
            attr["读对"] += 1
        elif len(inside) > 1 and Levenshtein.distance(got, key) <= 1:
            attr["拆成多框但基本对"] += 1
        else:
            attr["读错"] += 1
            bad.append(("读错", t, " | ".join(it["text"] for it in inside)))
print("浏览器测试页：" + "  ".join(f"{k} {v}" for k, v in attr.items()) + f"  读对率 {attr['读对'] / max(attr['总数'], 1):.1%}")


val = load_val()
print(format_e2e(score_e2e(val, [ocr.read(img) for img, _, _ in val]), len(val)))
if "-v" in sys.argv:
    for kind, t, got in bad:
        print(f"  [{kind}] 正确: {t!r:30s} 输出: {got!r}")
