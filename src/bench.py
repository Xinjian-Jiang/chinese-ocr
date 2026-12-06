"""一次跑完所有合成基准：把一个检测存档导出成 ONNX，连同 ocr_lite.py 和识别模型复制到 runs/bench/<名字>/，然后跑
bench_synth.py（浏览器测试页 + 合成整页）和 tight_crop_test.py（贴边小图），结果写在同一个目录里。

用法: python -I bench.py <检测存档.pt | 含 det.onnx 的目录> <名字> [--src 另一份 ocr_lite.py] [--rec 含 rec.onnx 和 charset.txt 的目录]
不写 --rec 时识别模型用 models/ 里的。
"""
import argparse
import os
import shutil
import subprocess
import sys

import torch

from charset import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("det")
ap.add_argument("name")
ap.add_argument("--src", default=os.path.join(ROOT, "src", "ocr_lite.py"))
ap.add_argument("--rec", default=os.path.join(ROOT, "models"))
a = ap.parse_args()

out = os.path.join(ROOT, "runs", "bench", a.name)
os.makedirs(os.path.join(out, "src"), exist_ok=True)
os.makedirs(os.path.join(out, "models"), exist_ok=True)
code = open(a.src, encoding="utf-8").read()
open(os.path.join(out, "src", "ocr_lite.py"), "w", encoding="utf-8").write(code)
for fn in ("rec.onnx", "charset.txt"):
    shutil.copy(os.path.join(a.rec, fn), os.path.join(out, "models", fn))
det_onnx = os.path.join(out, "models", "det.onnx")
if os.path.isdir(a.det):
    shutil.copy(os.path.join(a.det, "det.onnx"), det_onnx)
else:
    from det_infer import load_det
    det, _ = load_det(a.det, "cpu")
    torch.onnx.export(det, torch.randn(1, 3, 320, 448), det_onnx, input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "h2", 3: "w2"}})

py = sys.executable
r = subprocess.run([py, "-I", os.path.join(ROOT, "src", "bench_synth.py"), out, "-v"], capture_output=True, text=True)
open(os.path.join(out, "synth.txt"), "w", encoding="utf-8").write(r.stdout + "\n" + r.stderr[-3000:])
print("\n".join(l for l in r.stdout.split("\n") if l[:2] in ("浏览", "合成")))
r = subprocess.run([py, "-I", os.path.join(ROOT, "src", "tight_crop_test.py"), os.path.join(out, "src"), os.path.join(out, "models")], capture_output=True, text=True)
open(os.path.join(out, "tight_crop.txt"), "w", encoding="utf-8").write(r.stdout + "\n" + r.stderr[-3000:])
print("贴边小图 10–64px: " + " / ".join(l.split("=")[-1].strip() for l in r.stdout.split("\n") if "字号" in l))
