"""训练识别模型。支持限时运行、定时存档、断点续训。

用法: python -I train_rec.py --run rec --minutes 30
再次用同一个 --run 运行会自动从 last.pt 接着训。
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import signal
import time

import torch
import torch.nn.functional as F

from charset import ROOT, Charset
from rec_data import load_val, make_loader
from rec_infer import evaluate
from rec_model import RecModel

p = argparse.ArgumentParser()
p.add_argument("--run", default="rec")
p.add_argument("--minutes", type=float, default=30, help="本次运行的时长上限")
p.add_argument("--total-samples", type=float, default=20e6, help="学习率日程的总样本数")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=int, default=1500)
p.add_argument("--workers", type=int, default=44)
p.add_argument("--budget", type=int, default=96000)
p.add_argument("--save-minutes", type=float, default=30)
p.add_argument("--eval-minutes", type=float, default=5)
p.add_argument("--init", default="", help="从另一个存档的权重开始（微调）；此时不走“先短后长”的课程")
args = p.parse_args()

run_dir = os.path.join(ROOT, "runs", args.run)
os.makedirs(run_dir, exist_ok=True)
last_path = os.path.join(run_dir, "last.pt")
log_path = os.path.join(run_dir, "log.jsonl")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"
cs = Charset()
model = RecModel(cs.num_classes).to(dev).to(memory_format=torch.channels_last)
ema = RecModel(cs.num_classes).to(dev).to(memory_format=torch.channels_last)
ema.load_state_dict(model.state_dict())
ema.requires_grad_(False)

decay, no_decay = [], []
for n, q in model.named_parameters():
    (no_decay if q.ndim <= 1 else decay).append(q)
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98))

step, samples, train_sec, best = 0, 0, 0.0, 0.0
if args.init and not os.path.exists(last_path):
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["ema"] if "ema" in ck else ck["model"])
    ema.load_state_dict(model.state_dict())
    print(f"从 {args.init} 的权重开始", flush=True)
if os.path.exists(last_path):
    ck = torch.load(last_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"])
    step, samples, train_sec, best = ck["step"], ck["samples"], ck["train_sec"], ck.get("best", 0.0)
    if not os.path.exists(os.path.join(run_dir, "best.pt")):
        best = 0.0
    print(f"从存档继续: step {step}, 已训练 {samples/1e6:.2f}M 张, 累计 {train_sec/60:.1f} 分钟", flush=True)


def lr_at(step, samples):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = min(1.0, samples / args.total_samples)
    return 1e-5 + (args.lr - 1e-5) * 0.5 * (1 + math.cos(math.pi * t))


def save(path, full=True):
    ck = {"config": model.config, "ema": ema.state_dict(), "step": step, "samples": samples, "train_sec": train_sec, "best": best, "charset": cs.chars}
    if full:
        ck["model"] = model.state_dict()
        ck["opt"] = opt.state_dict()
    torch.save(ck, path + ".tmp")
    os.replace(path + ".tmp", path)


def log(d):
    d = {"step": step, "samples": samples, "minutes": round(train_sec / 60, 2), **d}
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
progress = mp.Value("d", float(samples), lock=False)
loader = make_loader(seed=1234 + step, workers=args.workers, progress=progress, budget=args.budget, curriculum=0 if args.init else 600_000)
print(f"参数量 {sum(q.numel() for q in model.parameters())/1e6:.2f}M, 验证集 {len(val)} 行, 类别数 {cs.num_classes}", flush=True)

model.train()
t_start = time.time()
t_last_save = t_last_eval = t_log = t_start
acc_loss, acc_n, acc_samples, wait = 0.0, 0, 0, 0.0
t_fetch = time.time()
for x, tgt, tlen in loader:
    wait += time.time() - t_fetch
    x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(127.5).sub_(1).contiguous(memory_format=torch.channels_last)
    tgt, tlen = tgt.to(dev, non_blocking=True), tlen.to(dev, non_blocking=True)
    for g in opt.param_groups:
        g["lr"] = lr_at(step, samples)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
    logp = F.log_softmax(logits.float(), -1).transpose(0, 1)          # CTC 损失用 32 位精度算
    B, T = x.shape[0], logp.shape[0]
    loss = F.ctc_loss(logp, tgt, torch.full((B,), T, dtype=torch.long, device=dev), tlen, blank=0, reduction="mean", zero_infinity=True)
    if not torch.isfinite(loss):
        print("损失非有限值，跳过该批", flush=True)
        opt.zero_grad(set_to_none=True)
        t_fetch = time.time()
        continue
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    opt.step()
    step += 1
    samples += B
    progress.value = float(samples)
    d = min(0.9995, (1 + step) / (10 + step))
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - d)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)
    acc_loss += loss.item() if step % 10 == 0 else 0.0
    acc_n += 1 if step % 10 == 0 else 0
    acc_samples += B

    now = time.time()
    if now - t_log >= 30:
        dt = now - t_log
        train_sec += dt
        log({"loss": round(acc_loss / max(acc_n, 1), 4), "lr": round(opt.param_groups[0]["lr"], 6), "img_per_s": round(acc_samples / dt),
             "data_wait": round(wait / dt, 2), "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
        acc_loss, acc_n, acc_samples, wait, t_log = 0.0, 0, 0, 0.0, now
    elapsed = now - t_start
    done = stop or elapsed >= args.minutes * 60 or samples >= args.total_samples
    if done:
        train_sec += now - t_log
        t_log = now
    if now - t_last_eval >= args.eval_minutes * 60 or done:
        ema.eval()
        cacc, lacc, _ = evaluate(ema, val, cs)
        log({"val_char_acc": round(cacc, 4), "val_line_acc": round(lacc, 4)})
        if cacc > best:
            best = cacc
            save(os.path.join(run_dir, "best.pt"), full=False)
        t_last_eval = time.time()
        t_log += time.time() - now        # 评测时间不计入训练时间
    if now - t_last_save >= args.save_minutes * 60 or done:
        save(last_path)
        save(os.path.join(run_dir, f"ema_{samples/1e6:.1f}M.pt"), full=False)
        print(f"已存档 ({samples/1e6:.2f}M 张)", flush=True)
        t_last_save = time.time()
    if done:
        break
    t_fetch = time.time()

print("结束", flush=True)
os._exit(0)
