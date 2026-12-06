"""整图端到端评测：在合成的验证页（data/val_det.pkl，860 张，留出字体 + 留出照片）上，检测 + 识别一起算。

用法: python -I eval_e2e.py <输出目录> [--det 存档] [--rec 存档]
同时会把同一批图交给 tesseract（如果装了对应语言包）做对比。
"""
import argparse
import os
import shutil
import subprocess
import tempfile
import time

from PIL import Image

from det_data import format_e2e, load_val, score_e2e
from ocr import DET_DEFAULT, OCR, REC_DEFAULT, visualize

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--det", default=DET_DEFAULT)
ap.add_argument("--rec", default=REC_DEFAULT)
ap.add_argument("--tess", default="", help="tesseract 的语言参数，例如 chi_sim+eng；留空则不对比")
ap.add_argument("--tessdata", default="")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

val = load_val()
ocr = OCR(a.det, a.rec)
ocr.read(val[0][0])                                    # 预热
t0 = time.time()
results = [ocr.read(img) for img, _, _ in val]
dt = (time.time() - t0) / len(val)

print(format_e2e(score_e2e(val, results), len(val)) + f"，平均每张 {dt*1000:.0f} 毫秒")

for i in range(6):
    visualize(val[i][0], results[i], os.path.join(a.out, f"page_{i}.png"))
print(f"可视化: {a.out}/page_0.png … page_5.png  (绿=置信度≥0.9, 黄≥0.7, 红<0.7)")

if a.tess and shutil.which("tesseract"):
    # 同一批图交给 tesseract：把它输出的所有文字拼起来，看每个标准答案是否原样出现在其中
    env = dict(os.environ)
    if a.tessdata:
        env["TESSDATA_PREFIX"] = a.tessdata
    hit = tot = 0
    c_hit = c_tot = 0
    hit_ours = 0
    with tempfile.TemporaryDirectory() as td:
        for k, ((img, gt, _), items) in enumerate(zip(val[:100], results[:100])):
            p = os.path.join(td, "p.png")
            Image.fromarray(img).save(p)
            out = subprocess.run(["tesseract", p, "-", "-l", a.tess, "--psm", "11"], capture_output=True, text=True, env=env).stdout
            flat = "".join(out.split())
            ours = "".join("".join(it["text"].split()) for it in items)
            for g in gt:
                t = "".join(g[4].split())
                if not t:
                    continue
                tot += 1
                hit += t in flat
                hit_ours += t in ours
    print(f"\n与 tesseract ({a.tess}, --psm 11) 对比，前 100 张验证页，共 {tot} 段文字：")
    print(f"  原样出现在输出里的比例   本模型 {hit_ours/tot*100:.1f}%   tesseract {hit/tot*100:.1f}%")
