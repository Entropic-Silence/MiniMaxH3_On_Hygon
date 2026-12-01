# MiniMax-H3 在海光 BW1000 上的八卡推理

本实现使用八卡序列并行执行 DiT，以打包 QKV 投影和稠密注意力处理视频、音频与文本序列。视频解码按空间分块分配至八卡。默认运行同时生成音视频与 PyTorch 参考结果。

## 快速开始

在 Linux x86-64、Python 3.11.9 和厂商 PyTorch 2.9.0 / HIP 6.3.26093 环境中运行，使用同一节点的八张 gfx936 加速卡（每卡 64 GiB）。模型采用 MiniMax-H3 的 Diffusers 目录结构。下面的脚本优先使用指定的权重，也可在赛方节点自动发现已挂载的模型。

```bash
git clone --depth 1 --single-branch --branch final-hygon-768x928 https://github.com/Entropic-Silence/MiniMaxH3_On_Hygon.git h3-hygon
cd h3-hygon
python3 fl2va/run_bw1000.py --model /path/to/MiniMax-H3
```

运行时默认使用仓库随附的 800×965 PNG 首帧和提示词 `A dog falls asleep`，输出宽 768、高 928，50 步，seed 42。视频时长 5.167 秒，124 帧、24 FPS，并含音轨。每次运行创建独立的 `outputs/fl2va-*` 目录。其 `result.json` 包含媒体规格、原生和参考实现的耗时以及官方 SSIM；两份视频的位置分别见 `runs.native.directory` 和 `runs.reference.directory` 下的 `output.mp4`。

| 参数 | 行为 |
|---|---|
| `--verify-assets` | 校验发行文件的字节数及 SHA-256，可在普通 CPU 机器上执行 |
| `--native-only` | 生成优化成片并校验媒体规格 |
| `--output <目录>` | 将本次运行写入指定的新目录 |
| `--input-source guide` | 使用随附的 800×965 JPEG 首帧 |
| `--verified-r2` | 用原 627×756 PNG 重放上一版对照；记录见 [r2-evidence.json](fl2va/r2-evidence.json) |

## 源码与构建

可读的调度、加载与解码实现见 [modules](fl2va/source/modules)，八卡形状适配和投影构建脚本见 [final-768x928](fl2va/source/final-768x928)，[输入选择](fl2va/source/official-input/run_final_profile.py) 将实际首帧与校验值关联。仓库附带已编译的 gfx936 运行文件，可直接启动。使用下面的命令从公开的源码及固定内核文件重建运行入口和共享运行包。

```bash
work=$(mktemp -d)
python3 fl2va/source/official-input/build_official_entries.py --base fl2va/source/final-768x928 --dest "$work/entries"
python3 fl2va/source/repack.py "$work/modules.zip"
```

所有输入、入口、运行文件的 SHA-256 见 [runtime-lock.json](fl2va/runtime-lock.json)。启动时逐项验证后才加载模型。模型权重由运行环境提供。

[源码版本表](fl2va/components.json)列出 InfiniCore、InfiniLM、NineToothed、InfiniRT、InfiniOps、InfiniCCL、H3Attention 和 Diffusers 的公开仓库、分支及完整提交号。
