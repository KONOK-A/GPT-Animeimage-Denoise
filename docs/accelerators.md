# 硬件加速与平台支持

GAID 默认采用 `--device auto`，按 **CUDA / ROCm → Apple MPS → CPU** 顺序选择设备；命令行可用 `--device` 显式指定（`auto`、`cpu`、`cuda`、`cuda:N` 或 `mps`）。

## 平台支持总览

| 平台与加速器 | PyTorch 构建 | `--device` 取值 | 加速范围 |
| --- | --- | --- | --- |
| Windows / Linux · NVIDIA GPU | CUDA 12.8（`torch==2.11.0+cu128`） | `auto` / `cuda` / `cuda:N` | 分区模型、SAM2、超分与 L0 全链路 |
| Windows 11 · AMD GPU | AMD ROCm 7.2.1（`torch==2.9.1+rocm7.2.1`） | `auto` / `cuda` / `cuda:N` | 分区模型、SAM2、超分与 L0 全链路 |
| Linux x86-64 · AMD GPU | PyTorch ROCm 7.2（`torch==2.11.0+rocm7.2`） | `auto` / `cuda` / `cuda:N` | 分区模型、SAM2、超分与 L0 全链路 |
| macOS 14+ · Apple Silicon | PyPI 原生 arm64（`torch==2.11.0`） | `auto` / `mps` | L0（单精度 FFT，显存不足回退 CPU）与超分；分区模型与 SAM2 跑 CPU |
| 全平台 · CPU | CPU wheel（`cu128` 换为 `cpu`） | `auto` / `cpu` | 全功能可用；超分末段按可用内存自适应分批 |

> Windows NVIDIA CUDA 与纯 CPU 安装见 [README 安装](../README.md#安装)。ROCm 与 MPS 路径已完成静态与模拟验证，实际性能与显存占用以目标硬件为准。

可在工作台「设置 → 工作台 → 环境诊断」（或 `gaid doctor`）核对 PyTorch 构建、选中设备与算子测试。下图为 Windows CUDA 实测（本机路径已遮盖）：

![Windows 实际诊断结果：PyTorch 构建为 CUDA 12.8，推理设备为 cuda，算子测试通过](screenshots/workbench-diagnostics.png)

## Windows 11 上的 AMD ROCm

使用 AMD 官方 ROCm 7.2.1 Python 3.12 x64 wheel（`torch 2.9.1+rocm7.2.1`、`torchvision 0.24.1+rocm7.2.1`），显卡与驱动要求见 [AMD Windows 兼容性列表](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/compatibility/compatibilityrad/windows/windows_compatibility.html)。

1. 项目根目录创建虚拟环境：`py -3.12 -m venv .venv`。
2. 按 [AMD Windows PyTorch 安装说明](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2.1/docs/install/installrad/windows/install-pytorch.html) 执行两组安装命令（ROCm 运行库 + PyTorch），将其中的 `pip` 替换为 `& .\.venv\Scripts\python.exe -m pip`，仅需安装 `torch` 与 `torchvision`。
3. 安装 GAID 并验证识别：

```powershell
& .\.venv\Scripts\python.exe -m pip install -e .
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
```

版本号应含 `rocm` 且末尾为 `True`。PyTorch 将 ROCm 设备映射为 `cuda`（[HIP 设备说明](https://docs.pytorch.org/docs/2.11/notes/hip.html)），命令行用 `--device cuda` 或 `--device cuda:0`，工作台仍可双击 `start-workbench.vbs` 启动。

## Linux 上的 AMD ROCm

在 AMD 支持的 Linux x86-64 环境安装驱动后，使用 PyTorch ROCm 7.2 源安装：

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/rocm7.2
./.venv/bin/python -m pip install -e .
./.venv/bin/python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
```

GAID 默认设置 `MIOPEN_FIND_MODE=FAST` 以减少首次遇到新尺寸时的卷积搜索耗时；启动前手动设置的值优先。

## Apple Silicon 上的 MPS

需要 **Apple Silicon**、**macOS 14+**、原生 **arm64 Python 3.12** 与 Xcode 命令行工具（[Apple PyTorch MPS 说明](https://developer.apple.com/metal/pytorch/)）：

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install torch==2.11.0 torchvision==0.26.0
./.venv/bin/python -m pip install -e .
./.venv/bin/python -c "import torch; print(torch.backends.mps.is_available())"
./.venv/bin/gaid process ./image.png --out ./outputs/whole --whole --device mps
```

## 在 Linux 或 macOS 上启动工作台

```bash
./.venv/bin/python -m tools.assets fetch   # 按部位精修需要；仅整图模式可跳过
./.venv/bin/gaid ui
```
