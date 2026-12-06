# 中英文印刷体 OCR（自训）

针对“屏幕截图里图多文字少、文字大小位置随机、前景和背景颜色都很随机”的场景，从零设计并训练的 OCR。
两个模型全部用合成数据训练，不使用任何预训练权重。

- **检测模型 DetNet**（2170 万参数，约 83 MB）：在整张图里找出文字行，给出每行的框和“是否竖排”
- **识别模型**（764 万参数，约 30 MB）：把一行文字图读成字符，字符集 7153 个（GB2312 一二级汉字 + ASCII + 常用符号、希腊字母等）

不支持：手写体、明显旋转或弯曲的文字、繁体字。竖排只支持“一列正立的汉字”（牌匾那种）；艺术字能读一部分，不保证。

管线只过一遍原图：检测 → 裁剪 → 识别，没有多尺度，也没有针对个别图的后处理规则。10–260 像素高的文字都在训练范围内，
小于 10px 的字请加 `--scale 2`。输入可以是整张截图，也可以是裁得很紧的小图（文字贴着图片边缘）。

## 快速开始

```bash
git clone https://github.com/Xinjian-Jiang/chinese-ocr.git && cd chinese-ocr
python3.12 -m venv venv
./venv/bin/pip install -r requirements.txt
echo "$PWD/src" > venv/lib/python3.12/site-packages/ocr_src.pth   # 让 src/ 里的模块可以互相 import
./venv/bin/python -I src/fetch_data.py models                       # 从 GitHub Release 下载模型到 models/，逐个校验 SHA256
```

模型也可以在 [Releases](https://github.com/Xinjian-Jiang/chinese-ocr/releases) 页面手动下载，放进 `models/`。

只做 CPU 推理的话，`requirements.txt` 里只需要前四个包（`numpy onnxruntime opencv-python-headless pillow`）。

### 方式一：只用 CPU，不需要 PyTorch

需要 `models/` 下的 `det.onnx`、`rec.onnx`、`charset.txt`。

```bash
./venv/bin/python -I src/ocr_lite.py 截图.png            # 输出文字
./venv/bin/python -I src/ocr_lite.py 截图.png --json     # 带坐标和置信度
./venv/bin/python -I src/ocr_lite.py 截图.png --scale 2  # 字很小（<10px）时先放大再检测
```

```python
from ocr_lite import OCRLite
ocr = OCRLite()                        # 默认 32 线程，要改传 threads=N
print(ocr.read_text("截图.png"))
for item in ocr.read("截图.png"):      # item: {"box": (x0,y0,x1,y1), "text", "conf", "det"}；竖排的框多一个 "vertical": True
    print(item)
```

### 方式二：PyTorch + 显卡

```bash
./venv/bin/python -I src/ocr.py 截图.png --vis 对照图.png    # 加载 models/det.pt、models/rec.pt
```

`--vis` 会生成左右对照图：左边是原图加检测框，右边是识别结果（绿 = 置信度 ≥ 0.9，黄 ≥ 0.7，红 < 0.7）。

### 方式三：C++，不依赖任何第三方库

`cpp/` 是 `ocr_lite.py` 的 C++20 重写，只用标准库，直接读 `models/` 下的 ONNX 文件，结果与 Python 版一致。见 [cpp/README.md](cpp/README.md)。

## 成绩

全部是程序生成的测试，题目固定，用 `python -I src/fetch_data.py eval` 下载后可以复现（命令见“评测”一节）。

| 测试 | 结果 |
|---|---|
| 浏览器渲染的独立测试页，12 张共 327 段文字，读对率 | 93.3% |
| 同上，tesseract 5（chi_sim+eng，`--psm 11`），作参照 | 14.1% |
| 合成整页 860 张（即检测验证集）：检测到 / 误检 | 93.1% / 118 个 |
| 同上，不贴边的 5964 个框：完全读对 / 字符准确率 | 75.9% / 87.3% |
| 贴边小图（文字离图片边缘 0–3px）10 / 12 / 14 / 16 / 20 / 28 / 40 / 64px，完全读对 | 83 / 93 / 91 / 87 / 87 / 88 / 90 / 97% |
| 识别验证集 4000 行（留出字体）：字符准确率 / 整行全对 | 98.29% / 90.8% |
| 检测验证集 860 张：F1@0.5 / @0.7 | 96.32% / 93.59% |

- 所有测试都只用留出的字体和照片（见“素材来源与许可”），训练时从没见过。表里的数字都是在 CPU 上测的；显卡上用 bf16 推理，两个验证集会差 ±0.03 个百分点。
- 浏览器测试页是用无头浏览器渲染的网页截图（`src/browser_test.py`），版式、字体渲染都和训练数据的生成器无关。
- 合成整页（检测验证集）覆盖训练数据生成器的全部场景：13 种画布尺寸，角标、压暗、竖排、叠字、8px 起的小字都有，比真实界面难得多。
  读对只统计不贴画布边的框（贴边的字被画布截断了，答案却是整段文字），比较时忽略空格；口径见 `det_data.score_e2e`。

速度（Threadripper 9980X，全流程）：1056×2048 的截图 CPU 8 线程 0.68 秒、显卡（RTX 5070 Ti）0.11 秒；1600×900 是 0.45 / 0.07 秒；
3840×2048 CPU 1.67 秒。C++ 版在 8 线程以上更快，见 cpp/README.md。

### 输出约定

- 罗马数字 Ⅰ–Ⅻ 输出为 `I`、`II`、`III`…；丨、│ 输出为 `|`（`charset.LABEL_MAP`）。它们和另一种写法在多数字体里是同一张图
  （147 款带罗马数字的字体里 117 款的 Ⅰ 与字母 I 字形相同），模型只能两边分票，所以答案统一成一种写法。
- 昵称两侧的螺旋形装饰符（泰文 ๑、老挝文 ໑、高棉文 ១）输出为 `@`，「๑昵称๑」读成「@昵称@」。图上真的是 `@` 时也读成 `@`。

### 已知弱点

- 10–12px 的小字；压在高频纹理照片上且没有描边的文字。
- 形近的拉丁字符（`l`/`I`/`1`、`O`/`0`）、全角与半角标点、`…` 与 `...`。
- 紧贴数字的箭头（`↑194%`）有时被当成图标丢掉；一行里第一个字单独换了颜色时偶尔被切掉。
- 被图标的画盖住一部分的字：检测能框出来，但被盖住的那个字常常读错或读丢。
- 文字上方紧挨着一条横线或边框折角时，首字可能多读出一点（「万」读成「方」、「王」读成「主」）。固定词表的场景建议调用方按词表纠正。

## 结构

```
输入图 ──▶ 检测模型 ──▶ 核概率图 + 四边距离 + 竖排标志 ──▶ 连通域 ──▶ 文字框
                                                              │ 裁剪并缩放到 48 像素高（竖排的先切成一格一字再横着拼起来）
                                                              ▼
                              文字 ◀── CTC 解码 ◀── 识别模型（CNN → Transformer → 分类）
```

- 检测（`src/det_model.py` 的 DetNet）：六级残差主干（1/2 … 1/64）+ 双向特征金字塔，在 1/2 分辨率上输出 7 张图：
  文字“核”（每个文字框向内收缩后的中心区域，相邻的行在这张图上互不粘连）、完整文字区域（只做辅助监督）、竖排标志、
  以及每个像素到所在文字框左/上/右/下四条边的距离。后处理（`ocr_lite.decode_boxes`，约 50 行）：核图二值化取连通域，
  框的每条边取“靠近这条边的那些核内像素”回归出的位置的中位数。
- 识别（`src/rec_model.py`）：瓶颈残差 CNN 把 48×W 的图压成长度 W/4 的特征序列，3 层 Transformer 编码器融合整行上下文，
  线性层分类，CTC 解码。输入是 RGB，不做二值化，所以不怕彩色底彩色字。

推理管线（`src/ocr_lite.py`）里除了两个模型只有这几件事：

- 核的平均概率低于 0.75 的连通域不要（真文字都在 0.8 以上，装饰边框和两段文字之间的碎片都在 0.7 以下）；
- 同一行里左右相邻的两个框如果重叠，改用核的端点推算相邻的那条边；大面积重叠的两个框只留分数高的；
- 识别时按宽度分桶组批，与训练一致（混批会让窄行右侧补很宽的黑边，行尾读出多余标点）；
- 行首、行尾置信度低于 0.35 的字符丢弃；紧挨着的全角/半角同一符号只留一个；
- 竖排的框按“高 ÷ 宽”估计字数，n−1、n、n+1 三种切法都试，取读出的字数与格数相符且置信度最高的。

## 训练数据

全部实时合成，没有人工标注。

- 文本（`src/textgen.py`）：约三成真实语料片段，其余是随机汉字串、被篡改的句子、数字/日期/金额、重复字符串、形近字串、
  “像词但不是词”的短标签、名称 + 等级/标记（「果过Ⅲ」「富★★」）、两侧带装饰符的昵称。
  这样做是为了让模型忠实于图像，而不是靠上下文把生僻组合“纠正”成常见词。
- 渲染（`src/render.py`）：随机字体、字号（10–80px，小字号加权）、前景/背景色、渐变、色块、真实照片背景、描边、发光、
  阴影、假粗体/斜体、亚像素彩边、模糊、JPEG 压缩、相邻行残边。没有上下文的随机串避开“把形近字符画成一样”的字体
  （`Renderer.render(strict=True)`；856 款训练字体里有 84 款的 `I`、`l` 同形）。装饰符从泰文 / 老挝文 / 高棉文字体取字形和正文混排。
- 图标负样本（`src/icons.py`）：用符号字体的字形当“要无视的图标”，但按形状比对剔除和字符集符号形近的字形（★ ● ■ ◆ ▲、箭头、装饰符的同形字）。
  `python -I src/icons.py 输出.png` 可以看剔掉了哪些。
- 检测数据（`src/det_data.py`，基础部件在 `src/det_parts.py`）：照片、面板拼贴、程序纹理上稀疏地贴文字，加入线条、按钮框、
  单色和彩色图标等非文字干扰物。照着界面截图里容易出错的版式补的场景：物品格（边框 + 图 + 数量角标 + 名称，名称后的标记、折到下一行单独居中的标记、
  横跨图标底部的等级角标、图标的画盖住角标的一部分）、紧贴文字的彩色图标、整页压暗后盖一块弹窗、半透明横幅压在已有文字上、
  竖排（含牌匾字列上下的装饰图形）、描边文字压住前一段的尾巴、居中的多行属性、两列表格、标题两侧对称的装饰、低对比度文字、
  宽按钮正中的「…」、小徽章里的单个数字、段落末尾折下来的单个标点、整页先小后放大造成的软边（10%，最多 3 倍）。
  负样本：分隔线和边框花边、带高光的圆珠。
- 检测标签的约定：
  - 框是“行框”而不是墨迹外接框：纵向至少覆盖基线上 0.80 字号到基线下 0.08 字号。单独的「一」「。」因此也得到正常行高的框，
    裁给识别模型时不会被拉伸变形。
  - 同一行的两段文字算一个框还是两个框，看间距和样式：样式相同的，间距小于 0.6 个字号并、大于 0.85 分；后一段换了颜色或
    描边的，小于 0.35 并、大于 0.55 分；两个界限之间不产生样本。这是照着真实界面量出来定的：并排的按钮间距约 1.0 个字号，
    「数值  （+差值）」约 0.65–0.9 且换色描边。
  - 装饰符只有挨着至少两个别的字才算字，落单的不标。压暗后对比度不到 70（三通道差之和）的字不计损失。

## 踩过的坑

- **贴边的字**：合成数据里文字如果离画布边缘永远有一段距离，模型会学成“贴边的不是字”——文字占满画面的小图检测概率 0.000，
  放到大画布中央则是 1.000。整页布局的测试图暴露不出这个问题，所以测试里专门有贴边小图。
- **小模型补不完**：一个 228 万参数的检测模型每加一类数据微调一次，就会在别的边界情况上翻转，推理端规则越补越多（三尺度、接缝去重、孤立符号重裁……）。
  换成约十倍大、直接回归四条边的 DetNet 后，这些规则全部不需要了，IoU≥0.7 的 F1 从 85% 升到 93–94%。
- **合并还是分开，界限定在哪很要紧**：“同一行两段并成一个框”的间距上限定成 1.2 个字号时，并排的按钮（间距 1.0）被并在一起；
  模型拿不准时回归出的边界落在两种答案之间，重叠处的字被读两次。改成上面“按样式区分”的界限才解决。
- **“漏检”有时是标签的错**：肉眼几乎看不见的压暗文字标成正样本，模型学不会还拖累召回率，所以不计损失。
- **图标负样本别伤到真字符**：符号字体里有三十多个和 ★ 同形的星、大量和 ●■◆▲ 同形的字形、各种箭头，不剔除就当成图标喂进去，模型就不认 ★ 和 `↑194%` 里的箭头了。
- **干扰项里别放同形字符**：昵称装饰的样本里拿别的圆形字符当干扰项时，如果字母 O 也在里面、又不避开 O/0 同形的字体，
  模型会把数字里的 0 读成 O。
- **截短的训练文本会留下落单的装饰符**：检测会学成“一个圈就是字”，把图标上带高光的圆珠框出来读成 `@`。
- **微调的代价**：针对某类界面的微调会让合成基准掉 0.1–3 个百分点，要同时盯着目标场景和合成基准。

## 重新训练

```bash
python -I src/fetch_data.py                      # 下载全部素材（约 2.7 GB，见下表），已有且校验通过的跳过
python -I src/prep_corpus.py data/corpus_raw/zh.parquet data/corpus_raw/en.parquet   # 处理语料 → data/corpus/
python -I src/fonts.py                            # 扫描字体、计算覆盖 → data/fonts.json
python -I src/train_rec.py --run rec --total-samples 26e6 --minutes 420    # 识别从头训；同名 --run 会自动断点续训
python -I src/train_det.py --run det --total-pages 1.7e6 --minutes 300     # 检测从头训
python -I src/export_onnx.py --det runs/det/best.pt --rec runs/rec/best.pt --out 输出目录   # 导出 ONNX 并校验（不写参数时导出 models/*.pt 到 models/）
```

在发布的模型上微调：

```bash
python -I src/train_rec.py --run rec_ft --init models/rec.pt --lr 1e-4 --total-samples 4e6 --minutes 60
python -I src/train_det.py --run det_ft --init models/det.pt --lr 1.5e-4 --total-pages 3.2e5 --minutes 80
```

所有命令都用 `./venv/bin/python -I` 运行。字符集 `data/charset.txt` 已在仓库里（`python -I src/charset.py` 可以重新生成）。

发布的模型是这样训出来的（RTX 5070 Ti）：识别从头训 2600 万张文字行（约 3.4 小时），再微调 115 万张；
检测从头训 170 万页（约 4.1 小时），再分两次微调共 58 万页。

训练定时存档（`runs/<名字>/last.pt`，识别每 30 分钟、检测每 20 分钟），收到 SIGTERM/Ctrl+C 会先存档再退出。
检测训练开头两三分钟吞吐很低（cuDNN 在给 13 种画布形状挑算法），之后约 115 页/秒。识别和检测共用一块显卡时要排队训，别同时跑。

## 评测

```bash
python -I src/fetch_data.py eval                 # 下载固定的评测集（约 1 GB）
python -I src/bench.py models 名字                # 一次跑完浏览器测试页、合成整页、贴边小图，结果在 runs/bench/名字/
python -I src/bench.py runs/det/best.pt 名字      # 换成别的检测存档（自动导出 ONNX），--rec 指定识别模型目录
```

其他：

```bash
python -I src/eval_report.py runs/rec/best.pt 输出目录      # 识别：分类型、分字号、重复计数、指定样例
python -I src/eval_e2e.py 输出目录 [--tess chi_sim+eng --tessdata data/tessdata]   # 合成整页（PyTorch 版），可与 tesseract 对比
python -I src/browser_test.py eval data/browser_test -v     # 浏览器测试页，并与 tesseract 对比
python -I src/browser_test.py make 目录 12                   # 重新渲染一套浏览器测试页（需要 Chrome / Chromium / Edge）
python -I src/tight_crop_test.py                            # 贴边小图，按字号统计
python -I src/det_vis.py models/det.pt 输出.png              # 把检测验证集上错得最多的几页画出来
```

## 目录

```
src/          全部源码：推理（ocr_lite.py、ocr.py）、数据合成、训练、评测、下载（fetch_data.py）
cpp/          不依赖第三方库的 C++ 推理实现
models/       charset.txt、SHA256SUMS；det.onnx / rec.onnx / det.pt / rec.pt 由 fetch_data.py 从 GitHub Release 下载
data/         sources.json（全部素材的下载地址和 SHA256）、charset.txt；其余由 fetch_data.py 下载或由脚本生成
runs/         训练和评测时自动生成
```

## 素材来源与许可

本仓库的代码以 MIT 许可发布，见 [LICENSE](LICENSE)。

仓库里不包含下列素材本身，`src/fetch_data.py` 按 `data/sources.json` 里固定的地址和 SHA256 下载；模型权重中也不包含它们的内容。

| 素材 | 来源 | 许可 |
|---|---|---|
| 字体（中文 34 个字面、拉丁 138 个字族） | Ubuntu 24.04 软件源里 76 个字体包的固定版本（Noto、文泉驿、文鼎 PL、霞鹜文楷、得意黑、Liberation、DejaVu、Lato……），Google Fonts 4 款（马善政、站酷） | SIL OFL / Apache 2.0 / GPL+字体例外 / Arphic Public License 等，各包的许可在解包后的 `usr/share/doc/<包名>/copyright` |
| 语料 | 中文、英文维基百科各一个分片（wikimedia/wikipedia 20231101，`train-00000`） | CC BY-SA 4.0 |
| 背景照片 | Lorem Picsum 993 张 | Unsplash License |
| tesseract 语言包（只用于对比） | tesseract-ocr/tessdata_fast | Apache 2.0 |

留作验证、不参与训练的素材：字体 LXGW WenKai、文泉驿正黑、Liberation Serif、Lato、Cousine、Cabin；按文件名排序的最后 60 张照片。
