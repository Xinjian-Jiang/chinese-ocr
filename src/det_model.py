"""文字检测模型 DetNet（约 2170 万参数）：残差主干（1/2 … 1/64 六级）+ 双向特征金字塔，在 1/2 分辨率上输出 7 张图：
  通道 0: 文字“核”——每个文字框向内收缩后的中心区域，相邻的行在这张图上互不粘连
  通道 1: 完整文字区域（辅助监督，推理时不用）
  通道 2: 竖排标志——该处文字是否是从上到下排的一列
  通道 3–6: 该像素到所在文字框 左/上/右/下 四条边的距离（对数刻度，单位见 DIST_UNIT；沿长边方向的距离有上限）
后处理（ocr_lite.decode_boxes）：核图二值化 → 连通域 → 用核内像素回归出的四边距离确定文字框。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SHRINK = 0.3      # 核 = 文字框每边向内收缩 0.3 × 短边
DIST_UNIT = 8.0   # 距离回归的单位（像素）：网络输出 v ↔ 距离 = DIST_UNIT × exp(v)
DIST_CAP = 3.0    # 沿长边方向，距离目标的上限 = DIST_CAP × 短边（更远的边界超出了感受野，由核的端点附近的像素负责）
N_OUT = 7
STRIDE = 64       # 网络的总步长：输入的高宽要补齐到它的整数倍


def cba(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Res(nn.Module):
    """两个 3×3 卷积的残差块。"""

    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(cba(c, c, 3), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))
        nn.init.zeros_(self.f[-1].weight)

    def forward(self, x):
        return F.relu(x + self.f(x))


class Bott(nn.Module):
    """1×1 → 3×3 → 1×1 的瓶颈残差块（中间通道 = c/2）。"""

    def __init__(self, c):
        super().__init__()
        m = c // 2
        self.f = nn.Sequential(cba(c, m, 1), cba(m, m, 3), nn.Conv2d(m, c, 1, bias=False), nn.BatchNorm2d(c))
        nn.init.zeros_(self.f[-1].weight)

    def forward(self, x):
        return F.relu(x + self.f(x))


def stage(cin, cout, n, kind):
    blk = Res if kind == "r" else Bott
    return nn.Sequential(cba(cin, cout, 3, 2), *[blk(cout) for _ in range(n)])


class DetNet(nn.Module):
    def __init__(self, dims=(32, 64, 128, 256, 384, 384), depths=(2, 3, 6, 3, 2), kinds="rrrrr", neck=128, head=48):
        super().__init__()
        d0 = dims[0]
        self.stem = nn.Sequential(cba(3, d0, 3, 2), cba(d0, d0, 3))                      # 1/2
        self.stages = nn.ModuleList([stage(dims[i], dims[i + 1], depths[i], kinds[i]) for i in range(5)])   # 1/4 … 1/64
        self.lat = nn.ModuleList([nn.Conv2d(c, neck, 1) for c in dims[1:]])
        self.td = nn.ModuleList([cba(neck, neck, 3) for _ in range(4)])                  # 自顶向下
        self.bu_down = nn.ModuleList([cba(neck, neck, 3, 2) for _ in range(3)])          # 自底向上（1/4 → 1/32）
        self.bu = nn.ModuleList([cba(neck, neck, 3) for _ in range(3)])
        self.merge = cba(neck * 4, neck, 3)                                              # 1/4 上汇合四级特征
        self.up = nn.Conv2d(neck, head, 1)
        self.fuse = nn.Sequential(cba(head + d0, head, 3), cba(head, head, 3))           # 1/2
        self.out = nn.Conv2d(head, N_OUT, 1)
        self.config = dict(dims=dims, depths=depths, kinds=kinds, neck=neck, head=head)
        nn.init.constant_(self.out.bias[:3], -3.0)                                       # 开局时“到处都不是字”

    def forward(self, x):
        c0 = self.stem(x)
        cs, c = [], c0
        for s in self.stages:
            c = s(c)
            cs.append(c)
        ps = [l(c) for l, c in zip(self.lat, cs)]                                        # 1/4, 1/8, 1/16, 1/32, 1/64
        for i in (3, 2, 1, 0):
            ps[i] = self.td[i](ps[i] + F.interpolate(ps[i + 1], size=ps[i].shape[-2:], mode="nearest"))
        for i in (1, 2, 3):
            ps[i] = self.bu[i - 1](ps[i] + self.bu_down[i - 1](ps[i - 1]))
        sz = ps[0].shape[-2:]
        p = self.merge(torch.cat([ps[0]] + [F.interpolate(q, size=sz, mode="bilinear", align_corners=False) for q in ps[1:4]], 1))
        p = F.interpolate(self.up(p), size=c0.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(self.fuse(torch.cat([p, c0], 1)))                                # [B, 7, H/2, W/2]


if __name__ == "__main__":
    m = DetNet()
    print(f"参数量 {sum(p.numel() for p in m.parameters())/1e6:.2f}M", m(torch.randn(1, 3, 640, 640)).shape)
