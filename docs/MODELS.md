# 在 SPR2801S 上跑自己的分类器

[首页](../README.md) · [训练器](../reborn/network.py) · [导出器](../reborn/torch_export.py) · [ONNX 导入器](../reborn/onnx_import.py) · [编译器](../reborn/compiler.py)

## 从哪一步开始

- 想用几张图片定义自己的类别且手里只有 SDK，先试首页的 `index --classes`。
- 想让棒子执行自己训练的卷积，先用下面的 28 × 28 训练器。训练时就模拟低精度运算。
- 已有 PyTorch 或 ONNX 分类器，先对照下表。符合结构的模型可以校准后导出，转换会损失精度，需要在独立测试集上验证。

### 已实现的模型布局

| 输入分辨率 | 每个池化块的卷积数 | 各块输出通道上限 | 卷积核掩码 |
| --- | --- | --- | --- |
| 28 × 28 | 1、1 | 128、512 | 两层各选 1 或 3 位，默认 3、3 |
| 224 × 224 | 1、1、1、1、1 | 64、128、128、128、512 | 默认每层 3 位 |
| 224 × 224 | 2、2、3、3、3 | 64、128、256、512、512 | 前 7 层 3 位，后 6 层 1 位 |

这是当前转换器允许的范围。已实测的样例见下文，每一种通道组合都需重新验证。最后一种布局有 VGG16 式的 13 层卷积，只接一层全连接，不能直接载入原版多层全连接的 VGG16 权重。

| 步骤 | 支持条件与执行位置 |
| --- | --- |
| 输入 | 灰度或三通道，NCHW。校准用 float32，范围 0 到 1。推理用 8 位像素。图片按 EXIF 校正后双线性缩放，色彩图在设备端按 B、G、R 三平面输入 |
| Conv / Conv2d | 每层都是普通 3 × 3 卷积，stride 1，零填充 1，dilation 1，groups 1，可带偏置 |
| BatchNormalization | 可选，必须紧跟卷积。导出时把推理统计量折入卷积 |
| Relu | 每层卷积后必须有，量化后激活值为 0 到 31 的整数 |
| MaxPool | 每块末尾用 2 × 2 最大池化，stride 2，零边距，不向上取整 |
| 分类头 | Flatten 从第 1 维开始，展平为 C × 7 × 7。单个 Linear 或 ONNX Gemm / MatMul，2 至 1000 类。原生路径用 NumPy，旧 SDK 路径用主机插件做全连接和 softmax |
| 其他 | 推理模式 PyTorch 的 Identity 和 Dropout 可省略。ONNX 支持 Identity、常量矩阵 Transpose 和末尾类别维 Softmax |

这里的限制来自当前实现。本版本没有实现残差相加、拼接、1 × 1 卷积、分组或深度卷积、平均池化、动态形状变换、检测头和注意力。常见 ResNet、MobileNet、YOLO 和 Transformer 不能直接转换。未支持的图会被拒绝。需要检测等功能时，可以在 Python 端读取固定的 7 × 7 特征图，再独立开发主机后处理。

## 训练一个模型

在项目根目录的虚拟环境内安装训练依赖。下面是实测版本。训练和导出都能脱离 SDK 和设备运行。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
python -m reborn train --data mnist --epochs 5 --run runs/new
python -m reborn eval --run runs/new --backend cpu --limit 100
```

默认 3 个 CPU 线程、种子 2801、批量 128，优化器 AdamW，余弦学习率。首次使用从 [torchvision 使用的 MNIST 镜像](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py)下载压缩的 IDX 文件，逐文件核对摘要。离线环境可将原文件放进 `.cache/mnist/`，名称和摘要见 [data.py](../reborn/data.py)。训练按轮写出 `checkpoint.pt`，结束自动生成 `weights.npz`。需要重新导出时可用 `python -m reborn export runs/new/checkpoint.pt -o runs/new/weights.npz`。

原生路径不需要 GTI SDK 或 MDK。接上通过设备检查的棒子后可直接运行下面的命令。第一行可选，用于保存兼容旧版 SDK 的模型。

```bash
python -m reborn build runs/new/weights.npz --run runs/new
python -m reborn predict examples/seven.png --run runs/new
python -m reborn eval --run runs/new --limit 0 --report runs/new/report.json
```

### 用自己的图片训练

```text
photos/
  train/
    blue/*.jpg
    green/*.jpg
    red/*.jpg
  test/
    blue/*.jpg
    green/*.jpg
    red/*.jpg
```

类别名按目录名排序，训练和测试的类别集合须一致。每个类别下直接放图片，支持 PNG、JPEG、BMP、WebP。请分开放置训练照片和测试照片。小模型会将图片缩放到 28 × 28。默认灰度，彩色加 `--color`。`--bits 31` 表示第一层 3 位、第二层 1 位，也可用 `33`、`13` 或 `11`。这些位数指掩码，每个卷积核还带一个比例系数。

下例自动生成 36 张训练图和 9 张测试图。使用自己的数据时将 `runs/rgb` 换成 `photos` 即可。

```bash
python -m examples.colors
python -m reborn train --data runs/rgb --run runs/mixed --epochs 8 --bits 31 --color
python -m reborn build runs/mixed/weights.npz --run runs/mixed
python -m reborn eval --data runs/rgb --run runs/mixed --limit 0
```

## 已有模型的转换

### PyTorch

使用原生 `nn.Sequential`，可嵌套。调用 `net.eval()` 后传入实际模型、与模型预处理一致的校准张量和类别顺序。彩色 PyTorch 接口按 BGR，模型第一层也要按 BGR 排列。遵守上表的每一项约束。

```python
from reborn.torch_export import export_sequential

export_sequential(net.eval(), calibration, labels, "runs/custom/weights.npz")
```

可直接运行的例子在 [export_rgb.py](../examples/export_rgb.py)，使用固定颜色滤波器验证批归一化折叠和通道顺序。

```bash
python -m examples.export_rgb
python -m reborn build runs/rgb/weights.npz --run runs/rgb
python -m reborn eval --run runs/rgb --data runs/rgb --limit 0
python -m examples.export_rgb --vgg
python -m reborn build runs/vgg/weights.npz --run runs/vgg
python -m reborn eval --run runs/vgg --data runs/vgg --limit 0
```

### ONNX

需要 PyTorch 和 ONNX。单文件、标准 opset 11 以上、单输入单输出、内嵌 float32 权重、固定 C/H/W。输入按 RGB 解释，需要 BGR 时加 `--bgr`。类别文件每行一个名称，顺序与输出对应。省略文件时用数字编号。如果用 `eval`，标签顺序要与测试集目录名排序一致。

```bash
python -m pip install onnx==1.24.0
python -m examples.export_rgb --onnx
python -m reborn onnx runs/rgb/colors.onnx --bgr --labels runs/rgb/labels.txt \
  --calibration runs/rgb/train -o runs/onnx/weights.npz
python -m reborn build runs/onnx/weights.npz --run runs/onnx
python -m reborn eval --data runs/rgb --run runs/onnx --limit 0
```

校准支持一张图片或一个目录。按路径排序后等间距取最多 16 张，逐层用校准数据的正激活峰值确定量化比例。请使用有代表性的训练样本。程序不会推断自定义均值和方差，也不会替你验证原始浮点模型的准确率。0.1.0 的 SDK 合成图实测报告包括[混合位宽训练](mixed.json)、[五层卷积](rgb.json)、[十三层卷积](vgg.json)和 [ONNX 导入](onnx.json)。每条路径各测 9 张，适合检查转换与通信。

## 如何对照硬件

1. `weights.npz` 使用无 pickle 的 NumPy 数组，含 OIHW 权重、偏置、掩码位宽、移位、全连接参数和标签。量化感知训练采用直通估计器，3 位核系数取 0、±1、±2、±4 再乘共享比例，1 位取正负共享比例。每层卷积后裁剪并四舍五入。
2. 编译器补齐通道并生成 5 个物理块。28 × 28 图先用最近邻放大 8 倍，再经过 3 组中心单位卷积和最大池化回到 28 × 28。224 × 224 模型直接走 5 组。最后输出为 512 × 7 × 7。通道补齐不能简单删掉，早期缩窄物理布局的试验出现过行缺失和 USB 重枚举。
3. `build` 默认在单独进程使用本项目的 NumPy 编码器与 Python 封装器，保留 `net.json`、`chip.dat`、`compiler.log` 和 `manifest.json`。生成的 `features.model` 返回卷积特征，`classifier.model` 加入完整主机分类头。SDK 内使用 `class_编号` 占位标签，CLI 按 NPZ 映射真实名称。
4. 默认 `eval --backend native-compare` 比较所有样本的有效特征，检查未用通道为零。显式指定 `--backend native` 跳过 NumPy 卷积，`--backend cpu` 完全不访问设备。兼容模式 `--backend compare` 使用旧 SDK，另取前 64 张或全部较小的测试集跑完整 SDK 分类。特征不同、完整分类首选不同或首选概率误差超过 0.0001 会返回失败。
5. 想确认实际访问 USB，可在 Linux 上运行 `strace -f -qq -yy -e trace=ioctl python -m reborn predict examples/seven.png`。在本机单图进程中观察到 23 次 SG_IO，含模型加载、发送和读回。调试记录可能包含数据片段，分享时请留意。

如果想在 Python 中接入别的任务，可直接读出特征。本例返回形状为 32 × 7 × 7 的 uint8 数组。

```python
from pathlib import Path
from reborn.data import picture
from reborn.native import cnn
from reborn.weights import load, image_size

run = Path("examples/mnist")
p = load(run / "weights.npz")
with cnn(p) as infer:
    features = infer(picture("examples/seven.png", p["w1"].shape[1], size=image_size(p)))
    print(features.shape, features.dtype)
```
