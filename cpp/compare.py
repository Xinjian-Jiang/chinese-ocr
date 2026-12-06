"""C++ 版与 Python 版（src/ocr_lite.py，onnxruntime）的对照：结果是否一致、速度差多少。

    ../venv/bin/python -I compare.py check [--threads 32]     在全部测试图上逐条比较两边的输出
    ../venv/bin/python -I compare.py bench [--threads 1,8] [--cli]   在几张有代表性的图上比较速度

测试图：浏览器测试页（data/browser_test，12 张 1600×900）+ 检测验证集（data/val_det.pkl，860 张，13 种尺寸，
第一次运行时导出成 PNG）。两者都由 ../src/fetch_data.py eval 下载。
导出的图和 Python 版的结果缓存在 ../runs/cpp_compare/ 下（和线程数无关，只和图片列表有关），重复运行 check 时不用再算一遍。
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
EXE = os.path.join(HERE, "ocr")
WORK = os.path.join(ROOT, "runs", "cpp_compare")
CACHE = os.path.join(WORK, "py_ref.json")

BENCH_SIZES = [(1600, 900), (1216, 704), (960, 960), (640, 640)]   # 每种尺寸取第一张


def val_det_pngs():
    """把检测验证集导出成 PNG（C++ 版只读 PNG / PPM），只在第一次运行时导出。"""
    d = os.path.join(WORK, "val_det")
    files = sorted(glob.glob(os.path.join(d, "*.png")))
    if files:
        return files
    from PIL import Image
    from det_data import load_val
    os.makedirs(d, exist_ok=True)
    for k, (img, _, _) in enumerate(load_val()):
        Image.fromarray(img).save(os.path.join(d, f"{k:03d}.png"))
    return sorted(glob.glob(os.path.join(d, "*.png")))


def all_images():
    pages = sorted(f for f in glob.glob(os.path.join(ROOT, "data", "browser_test", "page_*.png")) if not f.endswith("_vis.png"))
    return pages + val_det_pngs()


def py_reference(files, threads):
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            ref = json.load(f)
        if sorted(ref) == sorted(files):
            return ref
    from ocr_lite import OCRLite
    ocr = OCRLite(threads=threads)
    ref = {}
    for i, f in enumerate(files):
        ref[f] = ocr.read(f)
        if (i + 1) % 50 == 0 or i + 1 == len(files):
            print(f"  Python 版 {i + 1}/{len(files)}", file=sys.stderr)
    os.makedirs(WORK, exist_ok=True)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(ref, f, ensure_ascii=False)
    with open(CACHE, encoding="utf-8") as f:      # 经过一遍 JSON，元组变列表，和 C++ 的输出同一种形态
        return json.load(f)


def cpp_results(files, threads):
    os.makedirs(WORK, exist_ok=True)
    lst = os.path.join(WORK, "list.txt")
    with open(lst, "w", encoding="utf-8") as f:
        f.write("\n".join(files) + "\n")
    out = subprocess.run([EXE, "--list", lst, "--jsonl", "--threads", str(threads)], capture_output=True, text=True, check=True).stdout
    return {r["file"]: r["items"] for r in map(json.loads, out.splitlines())}


def check(a):
    files = all_images()
    print(f"{len(files)} 张图", file=sys.stderr)
    ref = py_reference(files, a.threads)
    t0 = time.time()
    got = cpp_results(files, a.threads)
    print(f"  C++ 版用时 {time.time() - t0:.0f} 秒", file=sys.stderr)
    n_items = same_img = same_text_img = 0
    text_diff, count_diff = [], []
    max_box = max_conf = max_det = 0.0
    for f in files:
        r, g = ref[f], got[f]
        n_items += len(r)
        if [it["text"] for it in r] == [it["text"] for it in g]:
            same_text_img += 1
            ok = True
            for x, y in zip(r, g):
                db = max(abs(p - q) for p, q in zip(x["box"], y["box"]))
                max_box = max(max_box, db)
                max_conf = max(max_conf, abs(x["conf"] - y["conf"]))
                max_det = max(max_det, abs(x["det"] - y["det"]))
                ok = ok and db <= 0.1001 and x.get("vertical") == y.get("vertical")
            same_img += ok
        elif len(r) != len(g):
            count_diff.append((f, len(r), len(g)))
        else:
            text_diff.append((f, [(x["text"], y["text"], x["conf"], y["conf"]) for x, y in zip(r, g) if x["text"] != y["text"]]))
    print(f"图片 {len(files)} 张，Python 版共读出 {n_items} 个条目")
    print(f"  全部条目的文字逐字相同: {same_text_img} 张；其中框坐标也都在 0.1 像素以内: {same_img} 张")
    print(f"  文字相同的图里，最大差异: 框 {max_box:.2f} 像素，识别置信度 {max_conf:.4f}，检测置信度 {max_det:.4f}")
    for f, n1, n2 in count_diff:
        print(f"  条目数不同 {os.path.relpath(f, ROOT)}: Python {n1} 个, C++ {n2} 个")
    for f, d in text_diff:
        print(f"  文字不同 {os.path.relpath(f, ROOT)}:")
        for t1, t2, c1, c2 in d:
            print(f"      Python {t1!r} ({c1})  /  C++ {t2!r} ({c2})")
    return 0 if same_text_img == len(files) else 1


def bench_images():
    from PIL import Image
    first = {}
    for f in all_images():
        first.setdefault(Image.open(f).size, f)
    return [first[sz] for sz in BENCH_SIZES if sz in first]


def best_wall(cmd, n=3):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        subprocess.run(cmd, capture_output=True, check=True)
        ts.append(time.perf_counter() - t0)
    return min(ts)


def peak_rss_mb(cmd):
    r = subprocess.run(["/usr/bin/time", "-f", "%M", *cmd], capture_output=True, text=True, check=True)
    return int(r.stderr.strip().splitlines()[-1]) / 1024


def bench(a):
    from ocr_lite import OCRLite, to_rgb
    files = a.images or bench_images()
    rows = []
    for threads in a.threads_list:
        ocr = OCRLite(threads=threads)
        for f in files:
            img = to_rgb(f)
            # Python：先跑一遍预热，再取 repeat 次里最快的一次；检测单独再计一次时
            ocr.read(img)
            tp, td = [], []
            for _ in range(a.repeat):
                t0 = time.perf_counter(); items = ocr.read(img); tp.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); ocr.detect(img); td.append(time.perf_counter() - t0)
            r = subprocess.run([EXE, f, "--time", "--repeat", str(a.repeat + 1), "--threads", str(threads), "--jsonl"], capture_output=True, text=True, check=True)
            m = re.search(r"首次 ([\d.]+) 秒，\d+ 次里最快 ([\d.]+) 秒、中位 ([\d.]+) 秒\s+最快那次的分解：检测网络 ([\d.]+) \+ 框解码 ([\d.]+) \+ 裁剪 ([\d.]+) \+ 识别 ([\d.]+)", r.stderr)
            first, best, med, det, dec, crop, rec = map(float, m.groups())
            n = len(json.loads(r.stdout)["items"])
            rows.append((threads, img.shape[1], img.shape[0], len(items), n, min(tp), min(td), best, det + dec))
    print(f"\n进程内重复调用：每张图预热 1 次后取 {a.repeat} 次里最快的一次，不含读图和加载模型。“检测”= 检测网络 + 框解码，其余基本都是识别。单位：秒\n")
    print("| 线程 | 图 | 条目 | Python 全流程 | 其中检测 | C++ 全流程 | 其中检测 | C++ 耗时 ÷ Python 耗时 |")
    print("|---|---|---|---|---|---|---|---|")
    for th, w, h, n1, n2, tp, td, tc, tcd in rows:
        print(f"| {th} | {w}×{h} | {n1}{'' if n1 == n2 else f' / {n2}'} | {tp:.3f} | {td:.3f} | {tc:.3f} | {tcd:.3f} | {tc / tp:.2f} |")
    if a.cli:
        th = str(a.threads_list[-1])
        py = [sys.executable, "-I", os.path.join(ROOT, "src", "ocr_lite.py")]
        print(f"\n命令行跑一张图（从启动进程到输出结果，含加载模型和读图；{th} 线程，3 次里最快的一次）和内存峰值：\n")
        print("| 图 | Python 耗时 | C++ 耗时 | Python 内存峰值 | C++ 内存峰值 |")
        print("|---|---|---|---|---|")
        for f in files:
            from PIL import Image
            w, h = Image.open(f).size
            cp, cc = py + [f, "--threads", th], [EXE, f, "--threads", th]
            print(f"| {w}×{h} | {best_wall(cp):.2f} 秒 | {best_wall(cc):.2f} 秒 | {peak_rss_mb(cp):.0f} MB | {peak_rss_mb(cc):.0f} MB |")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "bench"])
    ap.add_argument("images", nargs="*")
    ap.add_argument("--threads", default=None)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--cli", action="store_true", help="bench 时再测一遍命令行单次运行的耗时和内存峰值")
    a = ap.parse_args()
    if a.mode == "check":
        a.threads = int(a.threads or 32)
        sys.exit(check(a))
    a.threads_list = [int(t) for t in (a.threads or "8").split(",")]
    sys.exit(bench(a))
