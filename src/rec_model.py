"""文字行识别模型：CNN 主干 → 压平成序列 → Transformer 编码器 → CTC 分类头。

输入  [B, 3, 48, W]，像素归一化到 [-1, 1]
输出  [B, W/4, 类别数]，每 4 像素宽一个竖条
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """瓶颈残差块：1x1 降维 → 3x3 卷积 → 1x1 升维。实测在 GPU 上比深度可分离卷积更快。"""

    def __init__(self, c):
        super().__init__()
        m = c // 2
        self.c1 = nn.Conv2d(c, m, 1, bias=False)
        self.b1 = nn.BatchNorm2d(m)
        self.c2 = nn.Conv2d(m, m, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(m)
        self.c3 = nn.Conv2d(m, c, 1, bias=False)
        self.b3 = nn.BatchNorm2d(c)
        nn.init.zeros_(self.b3.weight)          # 残差分支初始为 0，训练起步更稳

    def forward(self, x):
        y = F.gelu(self.b1(self.c1(x)))
        y = F.gelu(self.b2(self.c2(y)))
        return x + self.b3(self.c3(y))


def conv_bn_act(cin, cout, k, stride, padding):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, padding, bias=False), nn.BatchNorm2d(cout), nn.GELU())


def downsample(cin, cout):
    """只在高度方向减半（宽度保持 W/4），用深度可分离卷积省计算量。"""
    return nn.Sequential(nn.Conv2d(cin, cin, 3, (2, 1), 1, groups=cin, bias=False), nn.BatchNorm2d(cin),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class EncoderLayer(nn.Module):
    """Pre-norm Transformer 层。位置信息来自一维逐通道卷积，所以对任意长度的行都适用。"""

    def __init__(self, dim, heads, mlp_ratio=4, drop=0.1):
        super().__init__()
        self.pos = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.n1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = x + self.pos(x.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.attn(self.n1(x)))
        x = x + self.drop(self.mlp(self.n2(x)))
        return x


class RecModel(nn.Module):
    def __init__(self, num_classes, dims=(96, 192, 320), depths=(3, 6, 3), layers=3, heads=5, mlp_ratio=3, drop=0.1):
        super().__init__()
        d1, d2, d3 = dims
        self.stem = nn.Sequential(conv_bn_act(3, d1 // 2, 3, 2, 1), conv_bn_act(d1 // 2, d1, 3, 2, 1))   # 48xW → 12 x W/4
        self.stage1 = nn.Sequential(*[ConvBlock(d1) for _ in range(depths[0])])
        self.down1 = downsample(d1, d2)                                                                   # → 6 x W/4
        self.stage2 = nn.Sequential(*[ConvBlock(d2) for _ in range(depths[1])])
        self.down2 = downsample(d2, d3)                                                                   # → 3 x W/4
        self.stage3 = nn.Sequential(*[ConvBlock(d3) for _ in range(depths[2])])
        self.squash = nn.Conv2d(d3, d3, (3, 1))                                                           # → 1 x W/4
        self.encoder = nn.ModuleList([EncoderLayer(d3, heads, mlp_ratio, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d3)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(d3, num_classes)
        self.config = dict(num_classes=num_classes, dims=dims, depths=depths, layers=layers, heads=heads, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, x):
        x = self.stage1(self.stem(x))
        x = self.stage2(self.down1(x))
        x = self.stage3(self.down2(x))
        x = self.squash(x).squeeze(2).transpose(1, 2)        # [B, T, C]
        for layer in self.encoder:
            x = layer(x)
        return self.head(self.drop(self.norm(x)))


if __name__ == "__main__":
    m = RecModel(7154)
    n = sum(p.numel() for p in m.parameters())
    print(f"参数量 {n/1e6:.2f}M")
    for name, mod in [("stem+CNN", [m.stem, m.stage1, m.down1, m.stage2, m.down2, m.stage3, m.squash]), ("Transformer", [m.encoder]), ("分类头", [m.head])]:
        print(f"  {name}: {sum(p.numel() for x in mod for p in x.parameters())/1e6:.2f}M")
    print(m(torch.randn(2, 3, 48, 320)).shape)
