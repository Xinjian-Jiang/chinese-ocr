"""把维基百科分片处理成训练用的纯文本语料：繁转简、归一化到字符集内、统计字频。

用法: python -I prep_corpus.py <zh.parquet> <en.parquet>
输出: data/corpus/zh.txt, en.txt, zh_freq.json
"""
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charset import ROOT, Charset, is_hanzi

OUT = os.path.join(ROOT, "data", "corpus")
ZH_CHARS = 150_000_000
EN_CHARS = 150_000_000
_cs = None


def _init():
    global _cs
    _cs = Charset()


def _zh(texts):
    import zhconv
    out = []
    for t in texts:
        t = zhconv.convert(t, "zh-cn")
        for line in t.split("\n"):
            line = _cs.normalize(line)
            if len(line) >= 6 and sum(is_hanzi(c) for c in line) >= len(line) * 0.3:
                out.append(line)
    return "\n".join(out)


def _en(texts):
    out = []
    for t in texts:
        for line in t.split("\n"):
            line = _cs.normalize(line)
            if len(line) >= 20:
                out.append(line)
    return "\n".join(out)


def _chunks(path, per=200):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=per, columns=["text"]):
        yield batch.column(0).to_pylist()


def run(path, fn, limit, out_name, pool):
    total, parts = 0, []
    for res in pool.imap(fn, _chunks(path)):
        parts.append(res)
        total += len(res)
        if total >= limit:
            break
    text = "\n".join(parts)
    with open(os.path.join(OUT, out_name), "w", encoding="utf-8") as f:
        f.write(text)
    print(out_name, f"{len(text)/1e6:.1f}M 字符")
    return text


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    zh_path, en_path = sys.argv[1], sys.argv[2]
    with Pool(32, initializer=_init) as pool:
        zh = run(zh_path, _zh, ZH_CHARS, "zh.txt", pool)
        run(en_path, _en, EN_CHARS, "en.txt", pool)
    freq = Counter(c for c in zh if is_hanzi(c))
    with open(os.path.join(OUT, "zh_freq.json"), "w", encoding="utf-8") as f:
        json.dump(dict(freq.most_common()), f, ensure_ascii=False)
    cs = Charset()
    missing = [c for c in cs.hanzi if freq.get(c, 0) == 0]
    print(f"语料中出现过的汉字 {len(freq)} / {len(cs.hanzi)}，从未出现的 {len(missing)} 个")
