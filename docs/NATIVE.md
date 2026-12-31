# 原生编译和 USB 推理

[快速上手](../README.md) · [模型限制](MODELS.md) · [逐值核对报告](native-mnist.json) · [编译结果摘要](native-compat.json)

## 设备保护

这里验证过一根 eUSB 版 SPR2801S，Linux x86-64 主机运行 Debian 13。普通 USB 存储设备也可能有类似描述符。**只有在确认实物是加速棒后才运行推理。** 程序不刷固件，不写文件系统。设备协议复用了 SCSI 读写命令，如果误发给真正的磁盘，可能破坏数据。

1. `python -m reborn doctor` 只读设备信息，要求找到唯一一个匹配的 `/dev/sgN`。检查 USB ID `05e3:0769`、设备版本 `0017`、当前验证过的序列号字段、SCSI 修订版 `SR17` 和介质属性。其他版本或序列号会被拒绝。它们的行为尚未验证。
2. 系统需要 `usb-storage` 和 `sg`。目标应显示为单个可移动块设备，无分区、无挂载且没有内核持有者。容量可能在 0 和 1 GiB 之间变化。若 udev 已记录文件系统或分区表标记，程序也会拒绝。不要尝试格式化、清除签名或手工绕过检查。
3. 推理时仅打开经验证的 SCSI generic 字符设备，核对主次设备号和 sysfs 路径。接口只支持本项目的固定传输尺寸、已知数据布局和唯一的设备通信地址。不会按用户输入的盘符操作。
4. 脚本用文件锁避免同一根棒被并发使用。权限允许时暂时暂停该设备的介质轮询，正常退出、Ctrl+C 或常规异常后恢复。`--keep-polling` 保留原设置。强制终止或掉线后如有异常，退出其他程序并重插，再运行 `doctor`。
5. 当前用户需要对应 sg 节点的读写权限。单用户桌面可请管理员审阅 [udev 示例](69-spr2801.rules)，它依赖本机登录会话。它不能验证设备身份，项目不会自动安装它。不要给所有磁盘开放权限。

只在上述硬件测试过，其他系统、固件和内核组合仍需验证。没有设备时可先用 `--backend cpu` 验证模型。不要把未知格式的权重或图库当成可信输入。

## 从权重到特征

- [encoder.py](../reborn/encoder.py) 读取经校验的量化权重。卷积按 16 个输出通道交错排列，输入通道随输出通道轮转。每条 96 位记录容纳两个 3 位掩码核或四个 1 位掩码核、共享步长和偏置位。根据五个物理块计算通道数、定点移位、池化和存储切换信息。
- [compiler.py](../reborn/compiler.py) 写出独立芯片数据、兼容格式的模型头和载荷，核对每个数据段的偏移和长度。可用 `encode` 单独导出芯片数据。正常原生推理只需要 NPZ。
- [wire.py](../reborn/wire.py) 将 224 × 224 的 BGR 图像分成 16 × 16 个小块，每块 14 × 14。首次输入包含网络配置，其余输入复用已上传的滤波器。返回数据中每个物理通道占 64 个位置，前 49 个构成 7 × 7 特征图。程序检查状态字段和填充区。
- [native.py](../reborn/native.py) 使用 Linux SG_IO。实测过早读取会出现错位或传输错误，因此在输入完成后等待 12 ms 再读回。异常会终止会话，不自动重试。建议在一次会话中处理多张图片，用完即关闭，不跨线程共享。
- [inference.py](../reborn/inference.py) 在主机上执行全连接与 softmax。默认评估还会计算量化后的 NumPy 参考结果。实测报告只统计特征调用耗时。

## 怎样复核

从没有任何可选库的干净克隆开始。前两行仅使用本机文件。第三行在确认设备身份后执行。

```bash
python -m unittest discover -s tests -v
python -m reborn encode examples/mnist/weights.npz -o runs/native/chip.dat
SPR_TEST_NATIVE=1 python -m unittest discover -s tests -v
```

单图运行时可用以下命令观察实际的设备 I/O。跟踪内容含本机路径和数据片段，建议自己保留。

```bash
mkdir -p runs
strace -f -qq -yy -e trace=ioctl,openat -o runs/check.trace \
  python -m reborn predict examples/seven.png --run examples/mnist
grep -c SG_IO runs/check.trace
```

本机数字模型产生 23 次 SG_IO，包括 21 次滤波器上传、1 次输入和 1 次读回。比较精度时执行 `python -m reborn eval --run examples/mnist --limit 0`。全量测试会首次下载测试集。若只想离线检查彩色输入，按首页运行 `python -m examples.colors` 后使用 `--data runs/rgb --run examples/rgb`。

## 给维护者

`tools/release.py` 中的文件表是发行白名单。两个示例 NPZ 和示例 PNG 都有固定的 SHA-256，意外替换时打包会中止。更新公开示例时请同时检查来源、对应报告和离线测试。使用 `git ls-files` 核对跟踪内容。数据、旧工具和个人实验放在被忽略的 `local/`、`data/`、`runs/` 目录。
