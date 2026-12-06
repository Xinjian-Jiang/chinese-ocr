"""把检测和识别模型导出为 ONNX，校验与 PyTorch 输出一致，并测 CPU 推理速度。

用法: python -I export_onnx.py [--det 存档] [--rec 存档] [--out 目录] [--threads 8]
导出的文件只依赖 onnxruntime + numpy 即可运行，C++/Rust/Go/JS 的 onnxruntime 也能加载。
"""
import argparse
import os
import time

import numpy as np
import torch

from charset import ROOT
from det_infer import load_det
from rec_infer import load_model

ap = argparse.ArgumentParser()
ap.add_argument("--det", default=os.path.join(ROOT, "models", "det.pt"))
ap.add_argument("--rec", default=os.path.join(ROOT, "models", "rec.pt"))
ap.add_argument("--out", default=os.path.join(ROOT, "models"))
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

det, _ = load_det(a.det, "cpu")
rec, ck = load_model(a.rec, "cpu")
det_path, rec_path = os.path.join(a.out, "det.onnx"), os.path.join(a.out, "rec.onnx")

torch.onnx.export(det, torch.randn(1, 3, 320, 448), det_path, input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False,
                  dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "h2", 3: "w2"}})
torch.onnx.export(rec, torch.randn(2, 3, 48, 256), rec_path, input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False,
                  dynamic_axes={"image": {0: "batch", 3: "width"}, "logits": {0: "batch", 1: "frames"}})
with open(os.path.join(a.out, "charset.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(ck["charset"]))

import onnxruntime as ort

so = ort.SessionOptions()
so.intra_op_num_threads = a.threads
sd = ort.InferenceSession(det_path, so, providers=["CPUExecutionProvider"])
sr = ort.InferenceSession(rec_path, so, providers=["CPUExecutionProvider"])
torch.set_num_threads(a.threads)

print(f"det.onnx {os.path.getsize(det_path)/2**20:.1f} MB, rec.onnx {os.path.getsize(rec_path)/2**20:.1f} MB")
with torch.no_grad():
    for name, sess, model, shapes in (("检测", sd, det, [(1, 3, 640, 640), (1, 3, 1088, 1920), (1, 3, 200, 328)]), ("识别", sr, rec, [(1, 3, 48, 160), (16, 3, 48, 320), (4, 3, 48, 1024)])):
        for shp in shapes:
            x = torch.randn(*shp)
            ref = model(x).numpy()
            out = sess.run(None, {"image": x.numpy()})[0]
            err = float(np.abs(ref - out).max())
            sess.run(None, {"image": x.numpy()})
            t0 = time.time()
            n = 3
            for _ in range(n):
                sess.run(None, {"image": x.numpy()})
            dt = (time.time() - t0) / n
            print(f"  {name} 输入 {shp}: 与 PyTorch 最大误差 {err:.2e}, onnxruntime CPU {a.threads} 线程 {dt*1000:.0f} 毫秒")
