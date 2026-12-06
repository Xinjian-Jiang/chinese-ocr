"""下载模型和训练 / 评测素材。每个文件的地址和 SHA256 都固定在 data/sources.json 里，下载后逐个校验，已有且校验通过的跳过。

用法: python -I fetch_data.py [部分 ...] [--data 目录] [--jobs 16] [--repo 用户名/仓库名]
部分（不写就是全部）:
  models    模型 det.onnx / rec.onnx（推理）、det.pt / rec.pt（PyTorch 推理和微调） → models/        GitHub Release，约 225 MB
  eval      固定的评测集 val_det.pkl / val_rec.pkl / tight_crop.pkl / browser_test/ → data/       GitHub Release，约 1 GB
  fonts     76 个 Ubuntu 24.04 字体包（解包到 data/fonts/）+ 4 款 Google Fonts                         约 480 MB
  photos    Lorem Picsum 背景照片 993 张 → data/bg_photos/                                            约 100 MB
  corpus    维基百科中文、英文各一个分片（parquet） → data/corpus_raw/                                约 1 GB
  tessdata  tesseract 语言包 chi_sim / eng（只有和 tesseract 对比时才用） → data/tessdata/

只想推理：fetch_data.py models。要评测：再加 eval。要重新训练：全部下载，然后运行
  python -I src/prep_corpus.py data/corpus_raw/zh.parquet data/corpus_raw/en.parquet   # 生成 data/corpus/
  python -I src/fonts.py                                                               # 生成 data/fonts.json
解 .deb 需要系统里有 zstd 命令（Ubuntu 24.04 的包用 zstd 压缩）。
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTS = ["models", "eval", "fonts", "photos", "corpus", "tessdata"]
UA = {"User-Agent": "ocr-fetch-data/1.0"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def show(path):
    path = os.path.abspath(path)
    return os.path.relpath(path, ROOT) if path.startswith(ROOT + os.sep) else path


def fetch(url, dest, digest, quiet=False):
    """下载到 dest 并校验；已存在且校验通过就跳过。返回 True 表示真的下载了。"""
    if os.path.exists(dest) and sha256(dest) == digest:
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            break
        except OSError as e:
            if attempt == 2:
                raise RuntimeError(f"下载失败 {url}: {e}") from e
    got = sha256(tmp)
    if got != digest:
        os.remove(tmp)
        raise RuntimeError(f"校验失败 {url}\n  期望 {digest}\n  实际 {got}")
    os.replace(tmp, dest)
    if not quiet:
        print(f"  下载 {show(dest)}")
    return True


def fetch_many(jobs, n_jobs, what):
    with ThreadPoolExecutor(n_jobs) as ex:
        n = sum(ex.map(lambda j: fetch(*j, quiet=True), jobs))
    print(f"  {what}: {len(jobs)} 个文件，新下载 {n} 个")


def deb_data_tar(deb_path):
    """从 .deb（ar 归档）里取出 data.tar.* 的字节。zst 压缩的先用 zstd 解开（tarfile 不认 zst），gz / xz 的交给 tarfile。"""
    with open(deb_path, "rb") as f:
        if f.read(8) != b"!<arch>\n":
            raise RuntimeError(f"不是 .deb: {deb_path}")
        while True:
            hdr = f.read(60)
            if len(hdr) < 60:
                raise RuntimeError(f"{deb_path} 里没有 data.tar")
            name, size = hdr[:16].decode().strip().rstrip("/"), int(hdr[48:58])
            body = f.read(size)
            if size % 2:
                f.read(1)
            if name.startswith("data.tar"):
                break
    if name.endswith(".zst"):
        if not shutil.which("zstd"):
            sys.exit("解 .deb 需要 zstd 命令（apt install zstd / brew install zstd）")
        return subprocess.run(["zstd", "-dc"], input=body, capture_output=True, check=True).stdout
    return body


def extract_deb(deb_path, root):
    """把 .deb 里的文件解到 root 下（相当于 dpkg-deb -x）。指向 /usr/... 的绝对符号链接改成指向 root 里对应位置的相对链接。"""
    root = os.path.abspath(root)
    with tarfile.open(fileobj=io.BytesIO(deb_data_tar(deb_path))) as t:
        for m in t.getmembers():
            rel = os.path.normpath(m.name.lstrip("./"))
            if rel in (".", "") or rel.startswith(".."):
                continue
            dest = os.path.join(root, rel)
            if m.isdir():
                os.makedirs(dest, exist_ok=True)
            elif m.isfile():
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with t.extractfile(m) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
            elif m.issym():
                target = m.linkname
                if os.path.isabs(target):
                    target = os.path.relpath(os.path.join(root, target.lstrip("/")), os.path.dirname(dest))
                if os.path.normpath(os.path.join(os.path.dirname(dest), target)).startswith(root):
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    if os.path.lexists(dest):
                        os.remove(dest)
                    os.symlink(target, dest)


def main():
    ap = argparse.ArgumentParser(description="下载模型和训练 / 评测素材")
    ap.add_argument("parts", nargs="*", help="、".join(PARTS) + "，不写就是全部")
    ap.add_argument("--repo", help="发布模型和评测集的 GitHub 仓库（用户名/仓库名），默认取 data/sources.json 里的（Xinjian-Jiang/chinese-ocr）")
    ap.add_argument("--release-url", help="直接给出 Release 附件的地址前缀（镜像或本地测试用），优先于 --repo")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"), help="素材目录（默认仓库的 data/）")
    ap.add_argument("--models", default=os.path.join(ROOT, "models"), help="模型目录（默认仓库的 models/）")
    ap.add_argument("--jobs", type=int, default=16, help="并行下载数")
    a = ap.parse_args()
    parts = a.parts or PARTS
    if set(parts) - set(PARTS):
        ap.error(f"不认识的部分: {sorted(set(parts) - set(PARTS))}，可选 {PARTS}")
    with open(os.path.join(ROOT, "data", "sources.json"), encoding="utf-8") as f:
        src = json.load(f)
    rel = src["release"]
    repo = a.repo or rel["repo"]
    base = a.release_url.rstrip("/") + "/" if a.release_url else f"https://github.com/{repo}/releases/download/{rel['tag']}/"

    if ("models" in parts or "eval" in parts) and not a.release_url:
        if "/" not in repo or repo.startswith("<"):
            sys.exit("模型和评测集放在 GitHub Release 上：请用 --repo 用户名/仓库名 指定，或填进 data/sources.json 的 release.repo")
    if "models" in parts:
        print(f"模型（{base}）")
        for x in rel["models"]:
            fetch(base + x["file"], os.path.join(a.models, x["file"]), x["sha256"])
    if "eval" in parts:
        print(f"评测集（{base}）")
        for x in rel["eval"]:
            dest = os.path.join(a.data, x["file"])
            fetch(base + x["file"], dest, x["sha256"])
            if x["file"].endswith(".tar.gz"):                  # browser_test.tar.gz → data/browser_test/
                with tarfile.open(dest) as t:
                    t.extractall(a.data, filter="data")
    if "fonts" in parts:
        print("字体")
        debs = os.path.join(a.data, "downloads", "debs")
        fetch_many([(x["url"], os.path.join(debs, os.path.basename(x["url"])), x["sha256"]) for x in src["fonts_deb"]], a.jobs, "Ubuntu 字体包")
        root = os.path.join(a.data, "fonts")
        for x in src["fonts_deb"]:
            extract_deb(os.path.join(debs, os.path.basename(x["url"])), root)
        print(f"  解包到 {show(root)}/")
        fetch_many([(x["url"], os.path.join(root, "google", x["file"]), x["sha256"]) for x in src["fonts_google"]], a.jobs, "Google Fonts")
    if "photos" in parts:
        print("背景照片")
        p = src["photos"]
        fetch_many([(p["url"].format(id=i), os.path.join(a.data, "bg_photos", f"{i}.jpg"), h) for i, h in p["sha256"].items()], a.jobs, "Lorem Picsum")
    if "corpus" in parts:
        print("语料")
        for x in src["corpus"]:
            fetch(x["url"], os.path.join(a.data, "corpus_raw", x["file"]), x["sha256"])
    if "tessdata" in parts:
        print("tesseract 语言包")
        for x in src["tessdata"]:
            fetch(x["url"], os.path.join(a.data, "tessdata", x["file"]), x["sha256"])
    print("完成")


if __name__ == "__main__":
    main()
