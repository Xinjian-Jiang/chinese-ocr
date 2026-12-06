"""识别模型的数据管线：多进程实时合成，按宽度分桶组批。"""
import os
import pickle
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from charset import ROOT, Charset
from render import H, Renderer
from textgen import TextSampler

_TS = None   # 语料在主进程加载一次，fork 出的子进程共享这块内存


def get_sampler():
    global _TS
    if _TS is None:
        _TS = TextSampler()
    return _TS


def ctc_ok(text, width):
    """CTC 要求竖条数 ≥ 字符数 + 相邻重复数。"""
    rep = sum(1 for a, b in zip(text, text[1:]) if a == b)
    return (width + 3) // 4 >= len(text) + rep + 1


def quant_width(w):
    """把宽度向上取整到有限的几档（≤512 时 32 一档，更宽时 64 一档），让批的形状只有二十几种。
    形状固定后显存分配器和卷积库都能复用缓存，GPU 不会因为反复准备新形状而空转。"""
    return (w + 31) // 32 * 32 if w <= 512 else (w + 63) // 64 * 64


def collate(items, cs, wq=None):
    wq = wq or quant_width(max(im.shape[1] for im, _ in items))
    x = np.zeros((len(items), H, wq, 3), np.uint8)
    tgt, lens = [], []
    for i, (im, t) in enumerate(items):
        x[i, :, :im.shape[1]] = im
        ids = cs.encode(t)
        tgt += ids
        lens.append(len(ids))
    return torch.from_numpy(x), torch.tensor(tgt, dtype=torch.long), torch.tensor(lens, dtype=torch.long)


class SynthRec(IterableDataset):
    def __init__(self, seed, budget=96000, max_bs=512, pool=1024, progress=None, curriculum=600_000):
        # curriculum: 前多少张样本由短到长逐步放开行长；微调已有模型时传 0
        self.seed, self.budget, self.max_bs, self.pool = seed, budget, max_bs, pool
        self.progress, self.curriculum = progress, curriculum

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        r = random.Random(self.seed * 100003 + wid)
        ts, rd, cs = get_sampler(), Renderer("train"), Charset()
        buckets = {}                      # 量化宽度 → 等待凑满一批的样本
        while True:
            seen = self.progress.value if self.progress is not None else 1e18
            cap = int(4 + 76 * seen / self.curriculum) if seen < self.curriculum else 80   # 课程：先短后长
            n = 0
            while n < self.pool:
                text, loose = ts.sample_ex(r, cap)
                res = rd.render(text, r, strict=loose)
                if res is None or not ctc_ok(res[1], res[0].shape[1]):
                    continue
                buckets.setdefault(quant_width(res[0].shape[1]), []).append(res)
                n += 1
            ready = []
            for wq, lst in buckets.items():
                bs = max(1, min(self.max_bs, self.budget // wq))     # 每档宽度的批大小固定
                while len(lst) >= bs:
                    ready.append((wq, lst[:bs]))
                    del lst[:bs]
            r.shuffle(ready)
            for wq, b in ready:
                yield collate(b, cs, wq)


def make_loader(seed, workers, progress, **kw):
    get_sampler()
    ds = SynthRec(seed, progress=progress, **kw)
    return DataLoader(ds, batch_size=None, num_workers=workers, prefetch_factor=3, pin_memory=True, persistent_workers=True)


def _val_worker(args):
    seed, n = args
    r = random.Random(seed)
    ts, rd = get_sampler(), Renderer("val")
    out = []
    while len(out) < n:
        text, loose = ts.sample_ex(r)
        res = rd.render(text, r, strict=loose)
        if res is not None and ctc_ok(res[1], res[0].shape[1]):
            out.append(res)
    return out


def load_val(n=4000, path=os.path.join(ROOT, "data", "val_rec.pkl")):
    """固定的验证集：只用留出字体渲染，训练中从未见过这些字体。"""
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    get_sampler()
    from multiprocessing import Pool
    with Pool(16) as p:
        parts = p.map(_val_worker, [(990000 + i, n // 16) for i in range(16)])
    items = [x for part in parts for x in part]
    with open(path, "wb") as f:
        pickle.dump(items, f)
    return items
