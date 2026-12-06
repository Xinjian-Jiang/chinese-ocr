"""训练检测模型 DetNet。支持限时运行、定时存档、断点续训。

用法: python -I train_det.py --run det --minutes 240 --total-pages 1.6e6
"""
import argparse
import json
import math
import os
import signal
import time

import torch
import torch.nn.functional as F

from charset import ROOT
from det_data import load_val, make_loader
from det_infer import evaluate
from det_model import DIST_CAP, DIST_UNIT, DetNet

p = argparse.ArgumentParser()
p.add_argument("--run", default="det")
p.add_argument("--minutes", type=float, default=60)
p.add_argument("--total-pages", type=float, default=1.6e6, help="学习率日程的总页数（按 640x640 折算）")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=int, default=1000)
p.add_argument("--workers", type=int, default=64)
p.add_argument("--save-minutes", type=float, default=20)
p.add_argument("--eval-minutes", type=float, default=10)
p.add_argument("--dims", default="32,64,128,256,384,256")
p.add_argument("--depths", default="2,3,6,3,1")
p.add_argument("--init", default="", help="从另一个存档的权重开始（微调）")
args = p.parse_args()

run_dir = os.path.join(ROOT, "runs", args.run)
os.makedirs(run_dir, exist_ok=True)
last_path = os.path.join(run_dir, "last.pt")
log_path = os.path.join(run_dir, "log.jsonl")
torch.backends.cudnn.benchmark = True
dev = "cuda"
cfg = dict(dims=tuple(int(v) for v in args.dims.split(",")), depths=tuple(int(v) for v in args.depths.split(",")))
model = DetNet(**cfg).to(dev).to(memory_format=torch.channels_last)
ema = DetNet(**cfg).to(dev).to(memory_format=torch.channels_last)
if args.init and not os.path.exists(last_path):
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["ema"])
    print(f"从 {args.init} 的权重开始", flush=True)
ema.load_state_dict(model.state_dict())
ema.requires_grad_(False)
decay, no_decay = [], []
for n_, q in model.named_parameters():
    (no_decay if q.ndim <= 1 else decay).append(q)
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.02}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

step, pages, train_sec, best = 0, 0, 0.0, 0.0
if os.path.exists(last_path):
    ck = torch.load(last_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"])
    step, pages, train_sec, best = ck["step"], ck["pages"], ck["train_sec"], ck.get("best", 0.0)
    print(f"从存档继续: step {step}, 已训练 {pages/1e3:.0f}k 页, 累计 {train_sec/60:.1f} 分钟", flush=True)


def lr_at():
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = min(1.0, pages / args.total_pages)
    return 1e-5 + (args.lr - 1e-5) * 0.5 * (1 + math.cos(math.pi * t))


def seg_loss(logit, tgt, valid):
    """平衡交叉熵（正样本全算，负样本只取最难的 3 倍数量）+ Dice。valid=0 的“忽略”区域不计损失。"""
    bce = F.binary_cross_entropy_with_logits(logit, tgt, reduction="none")
    pos = (tgt > 0.5) & (valid > 0.5)
    negm = (tgt <= 0.5) & (valid > 0.5)
    npos = int(pos.sum())
    neg = bce[negm]
    nneg = min(neg.numel(), max(npos * 3, 2000))
    l_bce = (bce[pos].sum() + neg.topk(nneg).values.sum()) / max(npos + nneg, 1)
    pr = logit.sigmoid() * valid
    inter = (pr * tgt).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (pr.sum((1, 2)) + (tgt * valid).sum((1, 2)) + 1)
    return l_bce + dice.mean()


def geo_loss(out, lab, idmap, boxes):
    """竖排标志（文字区域内的交叉熵）和四边距离（对数刻度的 smooth-L1）。
    每个像素的权重 = 1/√(所在框的面积)，核内像素权重为 1，核外的文字区域像素为 0.25。"""
    B, _, h, w = out.shape
    idx = idmap.long()
    m = (idx > 0) & (lab[:, 2] > 0)
    if not bool(m.any()):
        return out.sum() * 0, out.sum() * 0
    bp = torch.cat([boxes.new_zeros(B, 1, 4), boxes], 1)
    pb = bp[torch.arange(B, device=out.device)[:, None, None], idx]                  # [B, h, w, 4]
    cx = (torch.arange(w, device=out.device, dtype=torch.float32) * 2 + 1)[None, None, :]
    cy = (torch.arange(h, device=out.device, dtype=torch.float32) * 2 + 1)[None, :, None]
    bw, bh = pb[..., 2] - pb[..., 0], pb[..., 3] - pb[..., 1]
    cap = (DIST_CAP * torch.minimum(bw, bh)).clamp_min(2.0)
    d = torch.stack([cx - pb[..., 0], cy - pb[..., 1], pb[..., 2] - cx, pb[..., 3] - cy], 1)      # [B, 4, h, w]
    tgt = torch.log(torch.minimum(d.clamp_min(1.0), cap[:, None]) / DIST_UNIT)
    wgt = (0.25 + 0.75 * lab[:, 0].float()) / (bw * bh / 4).clamp_min(1.0).sqrt()
    wgt = wgt * m
    l_reg = (F.smooth_l1_loss(out[:, 3:7], tgt, beta=0.1, reduction="none").sum(1) * wgt).sum() / wgt.sum().clamp_min(1e-6)
    l_vert = (F.binary_cross_entropy_with_logits(out[:, 2], lab[:, 3].float(), reduction="none") * wgt).sum() / wgt.sum().clamp_min(1e-6)
    return l_reg, l_vert


def save(path, full=True):
    ck = {"arch": "DetNet", "config": model.config, "ema": ema.state_dict(), "step": step, "pages": pages, "train_sec": train_sec, "best": best}
    if full:
        ck["model"] = model.state_dict()
        ck["opt"] = opt.state_dict()
    torch.save(ck, path + ".tmp")
    os.replace(path + ".tmp", path)


def log(d):
    d = {"step": step, "pages": round(pages), "minutes": round(train_sec / 60, 2), **d}
    with open(log_path, "a") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(" ".join(f"{k}={v}" for k, v in d.items()), flush=True)


stop = False
def _sig(*_):
    global stop
    stop = True
signal.signal(signal.SIGINT, _sig)
signal.signal(signal.SIGTERM, _sig)

val = load_val()
loader = make_loader(seed=9000 + step, workers=args.workers)
print(f"参数量 {sum(q.numel() for q in model.parameters())/1e6:.2f}M, 验证集 {len(val)} 张 / {sum(len(b) for _, b, _ in val)} 个文字框", flush=True)

model.train()
t_start = time.time()
t_last_save = t_last_eval = t_log = t_start
acc, acc_n, acc_pages = [0.0] * 5, 0, 0
for x, lab, idmap, boxes in loader:
    x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(127.5).sub_(1).contiguous(memory_format=torch.channels_last)
    lab, idmap, boxes = lab.to(dev, non_blocking=True), idmap.to(dev, non_blocking=True), boxes.to(dev, non_blocking=True)
    for g in opt.param_groups:
        g["lr"] = lr_at()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(x)
    out = out.float()
    valid = lab[:, 2].float()
    l_k = seg_loss(out[:, 0], lab[:, 0].float(), valid)
    l_r = seg_loss(out[:, 1], lab[:, 1].float(), valid)
    l_reg, l_vert = geo_loss(out, lab, idmap, boxes)
    loss = l_k + 0.5 * l_r + 2.0 * l_reg + 0.5 * l_vert
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    opt.step()
    step += 1
    n_pages = x.shape[0] * x.shape[2] * x.shape[3] / (640 * 640)      # 按像素量折算成 640x640 的等效页数
    pages += n_pages
    d = min(0.9995, (1 + step) / (10 + step))
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - d)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)
    if step % 10 == 0:
        for i, v in enumerate((loss, l_k, l_r, l_reg, l_vert)):
            acc[i] += v.item()
        acc_n += 1
    acc_pages += n_pages

    now = time.time()
    if now - t_log >= 60:
        dt = now - t_log
        train_sec += dt
        k = max(acc_n, 1)
        log({"loss": round(acc[0] / k, 4), "核": round(acc[1] / k, 4), "区域": round(acc[2] / k, 4), "距离": round(acc[3] / k, 4), "竖排": round(acc[4] / k, 4),
             "lr": round(opt.param_groups[0]["lr"], 6), "pages_per_s": round(acc_pages / dt, 1), "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
        acc, acc_n, acc_pages, t_log = [0.0] * 5, 0, 0, now
    done = stop or now - t_start >= args.minutes * 60 or pages >= args.total_pages
    if done:
        train_sec += now - t_log
        t_log = now
    if now - t_last_eval >= args.eval_minutes * 60 or done:
        ema.eval()
        torch.backends.cudnn.benchmark = False       # 评测时每张图单独过网络，不值得为每种形状做算法搜索
        r, _ = evaluate(ema, val)
        log({"验证 P": round(r[0.5][0], 4), "R": round(r[0.5][1], 4), "F1@0.5": round(r[0.5][2], 4), "F1@0.7": round(r[0.7][2], 4)})
        score = r[0.5][2] + r[0.7][2]
        if score > best:
            best = score
            save(os.path.join(run_dir, "best.pt"), full=False)
        torch.backends.cudnn.benchmark = True
        t_last_eval = time.time()
        t_log += time.time() - now
    if now - t_last_save >= args.save_minutes * 60 or done:
        save(last_path)
        save(os.path.join(run_dir, "ema_last.pt"), full=False)
        print(f"已存档 ({pages/1e3:.0f}k 页)", flush=True)
        t_last_save = time.time()
    if done:
        break

print("结束", flush=True)
os._exit(0)
