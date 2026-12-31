# SPR2801 Reborn 0.2.0

[English](docs/EN.md) · [训练和算子](docs/MODELS.md) · [原生运行库](docs/NATIVE.md) · [万张实测](docs/native-mnist.json) · [0BSD](LICENSE)

**一根匹配的二手 SPR2801S USB 棒、Linux、Python、NumPy 和 Pillow 就能跑起来。** 0.2.0 新增独立的低比特卷积编码器、模型封装器和 eUSB 运行库。用自己的权重编译、推理和建图片索引都无需原厂工具。发行包带有手写数字和合成色块两个示例模型。

实测的是 Lightspeeur 2801S，USB ID `05e3:0769`，SCSI 修订版 `SR17`。当前支持的是顺序低比特卷积分类器。模型布局和 ONNX 限制见[算子表](docs/MODELS.md)。

## 快速上手

**请先确认手里确实是 AI 棒。不要将它当 U 盘挂载、分区或格式化。** 它会被 Linux 枚举为 USB 存储设备，推理协议使用 SCSI 读写命令，误用在真磁盘上可能损坏数据。请只接入一根匹配设备。原生运行库会核对多个描述符、介质属性和占用情况，拒绝未验证的版本。检查细节见[设备保护](docs/NATIVE.md)。

仓库直接包含两个轻量模型，普通 Git 克隆即可，无子模块和 LFS 依赖。拿到离线包时可以用 `git clone spr2801-reborn-0.2.0.bundle reborn`，也可直接解压源码 ZIP。

进入项目根目录，准备 Python 3.11 或以上版本。下列步骤使用 Linux，安装依赖后可离线完成。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m reborn doctor
python -m reborn predict examples/seven.png --run examples/mnist
```

预期输出为 `examples/seven.png   7   97.60%   [native]`。程序会把 NPZ 权重编码到内存，上传一次，然后依次处理给出的图片。批量处理时把多个文件放进同一条命令。芯片负责卷积与池化，主机负责预处理、全连接和 softmax。

- 没有棒子也可以加 `--backend cpu` 运行。原生模式出错会停止，不会自动切到 CPU。
- 识别自己的数字时，请准备居中的单个数字并留一圈边距。白底黑字加 `--invert`。程序不会自动分割多位数。
- `--json` 输出每行一条结果。省略 `--run` 时优先读取 `runs/mnist`，该目录不存在时使用随包的 `examples/mnist`。自己的实验请使用独立目录。
- 从 0.1.0 升级时注意，`doctor`、`predict`、`eval` 和 `build` 现在默认使用原生路径。旧版 SDK 选项见下文。

## 不下载数据的彩色演示

生成 36 张训练图和另外 9 张测试图，用随包的混合位宽网络验证彩色输入和实机输出。可直接换成自己的同结构模型与图片。

```bash
python -m examples.colors
python -m reborn predict runs/rgb/test/green/1.png --run examples/rgb
python -m reborn eval --run examples/rgb --data runs/rgb --limit 0
```

### 以图搜图和按照片学新类别

```bash
python -m reborn index runs/rgb/train --run examples/rgb -o runs/gallery-rgb.npz
python -m reborn search runs/gallery-rgb.npz runs/rgb/test/green/1.png --run examples/rgb -k 3
python -m reborn index runs/rgb/train --run examples/rgb --classes -o runs/classes-rgb.npz
python -m reborn search runs/classes-rgb.npz runs/rgb/test/green/1.png --run examples/rgb -k 2
```

第一种索引保存路径和归一化的 7 × 7 × C 特征。第二种用每个一级子目录作为一个类别，保存该类特征的归一化均值。查询按余弦相似度排序，`cosine` 不能当成概率。陌生物体也会返回最近的类别。建库与查询必须使用相同的 `--run` 和权重，程序会核对摘要。

示例模型只学过数字或色块，通用照片检索需要针对自己的图片[训练模型](docs/MODELS.md)，也可选用旧 SDK 的 CDVA。索引可能包含私人文件名和特征，请按自己的需要保存。

## 训练、编译和验证

训练需要 PyTorch，已有 NPZ 可跳过训练。可按[模型指南](docs/MODELS.md)使用 `photos/train/类别名/` 和 `photos/test/类别名/` 训练自己的 28 × 28 分类器，也可以从 PyTorch Sequential 或受支持的 ONNX 模型导出 28 × 28、224 × 224 的权重。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
python -m reborn train --data runs/rgb --color --bits 31 --epochs 8 --run runs/my-colors
python -m reborn eval --run runs/my-colors --data runs/rgb --limit 0
```

如果需要保存编译文件，以下命令无需插棒，也无需安装训练框架。

```bash
python -m reborn encode examples/mnist/weights.npz -o runs/native/chip.dat
python -m reborn build examples/mnist/weights.npz --run runs/mnist
python -m reborn inspect runs/mnist/classifier.model
```

`encode` 只输出芯片数据。`build` 还生成 SDK 兼容的特征模型、完整分类模型、网络描述和摘要清单。原生推理始终从已验证结构的 `weights.npz` 重新编码，不直接向设备发送外部二进制文件。

### 实机结果

测试环境为 Debian 13 x86-64、Intel N100、Python 3.13.5、USB 5 Gb/s。运行全量核对时会下载并校验 [MNIST](https://www.tensorflow.org/datasets/catalog/mnist) 测试集，缓存到 `.cache/mnist/`。可先将 `--limit 0` 换成 `--limit 100`。

```bash
python -m reborn eval --run examples/mnist --backend native-compare --limit 0 --report runs/results.json
```

| 项目 | 结果 |
| --- | --- |
| [训练记录](docs/mnist-training.txt) | 60,000 张，CPU 训练 5 轮 |
| [原生 USB 推理](docs/native-mnist.json) | 9,886 / 10,000 正确，**98.86%** |
| 量化 NumPy 参考与实机比对 | 15,680,000 个有效特征值，差异 0，首选类别差异 0 |
| 原生取特征调用 | 平均 **23.29 ms**，P95 **26.09 ms** |
| [编译文件对照](docs/native-compat.json) | 数字、混合精度、彩色、ONNX、13 层五组示例的 15 个输出文件全部逐字节相同 |
| [0.1.0 SDK 对照记录](docs/mnist-10000.json) | 同一数字模型正确 9,886 / 10,000，另核对完整 SDK 分类头 64 张 |

这里的耗时包含输入展开、分块、USB 往返、等待和特征检查，不含编译、加载、读图、CPU 参考计算及分类头。数据只代表这一台设备。量化与原始浮点网络之间可能有精度损失。

## 已有旧版软件的可选用法

以上流程不需要旧软件。为方便已有授权环境的用户核对结果，保留了兼容接口。可将 `SPR2801_SDK_LIB` 指向本机的 Linux x86-64 推理库目录，或将该目录链接为 `local/sdk-lib`。仅载入你自己信任的库。先运行上面的 `build`，再执行下面的命令。

```bash
python -m reborn doctor --runtime-only
python -m reborn predict examples/seven.png --backend chip --run runs/mnist
python -m reborn eval --backend compare --run runs/mnist --limit 100
```

- 如需对照旧编译器，可将 `SPR2801_MDK` 指向本机旧工具根目录，或使用 `local/mdk` 链接。运行 `python -m reborn doctor --sdk` 检查，再运行 `python -m reborn build examples/mnist/weights.npz --run runs/legacy --mdk`。
- `spr2801.py` 的 `scene`、`dog`、`cdva` 子命令分别读取本地提供的 `models/scene.model`、`models/dog.model` 和 `models/cdva.model`，请显式传入自己的图片。没有给 `index` 和 `search` 指定 `--run` 时也使用这个可选 CDVA 模型。
- 旧版接口按原有设备发现逻辑工作。只在已确认是 2801S 的硬件上使用。原生接口还有更严格的描述符检查。

## 测试与分享

```bash
python -m unittest discover -s tests -v
SPR_TEST_NATIVE=1 python -m unittest discover -s tests -v
python tools/release.py
```

第一行进行离线测试。第二行额外访问实物，启用 `SPR_TEST_DEVICE=1` 可增加旧 SDK 测试。缺少可选框架时相关测试会跳过。

**分享 `dist/` 中新生成的 ZIP 即可。** 脚本只打包明确列出的项目文件。工作目录可能包含厂商资料、私人图片与索引，请勿整体上传。

项目原创代码、示例和自行训练的示例权重采用 [0BSD](LICENSE)，允许使用、修改、商用和再分发，无需署名。参见 [0BSD 许可说明](https://opensource.org/license/0bsd)。第三方依赖和用户自备的可选工具按各自许可使用。仓库和发行包都不附带厂商软件、原厂权重、编译产物或数据集。
