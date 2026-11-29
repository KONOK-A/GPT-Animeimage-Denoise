# 命令行

先按 [README](../README.md#安装) 安装项目。以下命令在项目根目录的 PowerShell 中运行。

在 Linux 或 macOS 上，将命令前缀 `.\.venv\Scripts\gaid.exe` 换成 `./.venv/bin/gaid`，路径使用正斜杠。 [ROCm 和 MPS 安装](accelerators.md)

```powershell
.\.venv\Scripts\gaid.exe --version
.\.venv\Scripts\gaid.exe --help
.\.venv\Scripts\gaid.exe process --help
```

## 环境诊断

```powershell
.\.venv\Scripts\gaid.exe doctor
.\.venv\Scripts\gaid.exe doctor --whole --device cpu --json
.\.venv\Scripts\gaid.exe doctor --verify-models
```

程序会检查当前 Python 环境、影像依赖、PyTorch 和 torchvision 的导入情况，并在实际选中的设备上运行一个小算子。默认检查分区模型文件存在性和异常的空文件。加 `--verify-models` 时会逐个核对 SHA-256，完整分区模型约 3.3 GB。诊断过程只读，可以在离线环境运行。缺少可选的 ESRGAN 或 APISR 权重时，报告会列出文件名。

- `--whole` 用于整图纯 L0，跳过分区模型。
- `--model-dir` 为本次指定模型目录。省略时用环境变量 `GPT_ANIMEIMAGE_DENOISE_MODEL_DIR`，再省略时用调用目录下的 `models/`。
- `--installation` 检查用户级 Skill 的 `gaid-installation.json`。未传 `--model-dir` 时，优先用记录里的模型目录。
- `--json` 输出单份报告。发现需要修复的问题时退出码为 `1`。报告的 `issues` 包含级别、问题类型和修复方法。

如果项目移动后原来的 `gaid` 命令无法启动，用能运行的 Python 3.12 从当前项目目录直接执行诊断。也可以加 `--installation` 指出旧的 Skill 记录。

```powershell
py -3.12 .\src\gpt_animeimage_denoise\doctor.py
```

在新项目目录按 README 重建虚拟环境并安装后，再用新环境运行 `gaid doctor`。如果使用用户级 Skill，也要用新环境重新运行 `tools/install_agent_skill.py`，更新解释器和模型目录。

## 按人物部位去噪

先 [准备分区模型](models.md)。

```powershell
.\.venv\Scripts\gaid.exe process .\image.png --out .\outputs\single
.\.venv\Scripts\gaid.exe batch --directory .\images --out .\outputs\batch --method esrgan-l0
```

默认处理皮肤、面部和头发。每张图在输出目录下有独立子目录，其中 `result.png` 是成品，`weight.png` 是处理权重，`report.json` 记录参数和输入信息。`batch --directory` 会递归扫描原图，跳过文件名标有 `denoise` 等处理后缀的图片。输出目录须位于输入目录之外，批量结果可在 `summary.csv` 中查看。

### 常用参数

下表为默认 `fusion` 模式的设置。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `--method` | `l0` | 还可选 `esrgan`、`esrgan-l0` 或 `apisr` |
| `--device` | `auto` | 依次选择可用的 CUDA 或 ROCm、MPS、CPU。可指定 `cpu`、`cuda`、`cuda:N` 或 `mps`，其中 ROCm 使用 `cuda` |
| `--strength` | `1` | 整体混合强度，范围 0–1 |
| `--l0` | `0.0005` | L0 平滑强度，调大会压掉更多纹理 |
| `--downscale` | `0.6` | ESRGAN 推理前的缩放比例，仅用于含 ESRGAN 的方案 |
| `--structure-protection` | `0.2` | 线条保护比例，范围 0–1 |
| `--restoration-gain` | `0.25` | 渐变恢复比例，范围 0–1 |
| `--sigma` | `12` | 渐变恢复的滤波尺度，以短边 2048 像素为基准 |

CPU 运行 ESRGAN 或 APISR 时，GAID 根据系统的可用内存决定超分末段每批处理的行数。可用内存较少时，会分多批处理放大后的特征图。每批沿用当前分块的图像上下文和重叠权重。

### 应用校正

将工作台导出的 `corrections.json` 与蒙版一起保留。给 `process` 加 `--edits .\corrections\corrections.json`，即可对同一源图应用校正。源图文件的 SHA-256 和定向后的 `[宽, 高]` 须与 JSON 匹配，蒙版须与定向后的源图同尺寸。也可参照 [校正模板](../examples/correction.template.json) 自行填写。

批量使用 `--edits-dir`，每份校正 JSON 需填写对应案例的 `id`。程序按 `id` 配对并核对源图哈希。可用 `batch --manifest` 复用由 `gaid inventory` 生成的 `manifest.json`，固定批次的图片清单和 ID。

### 选择分区策略

`process` 和 `batch` 的默认融合策略为 `edge-guided`。可指定候选策略修复有双侧证据的细缝，并复核被白底参考撤回的衣料。输出报告中的 `component_repair` 分别记录细缝、两类交界和衣饰恢复的像素数。 [候选策略文件](../examples/component-guided.policy.json)

```powershell
.\.venv\Scripts\gaid.exe process .\image.png --policy .\examples\component-guided.policy.json --out .\outputs\candidate
```

将 `--policy` 的文件换为 `examples/contour-guided.policy.json`，可使用工作台「按部位精修」的自动轮廓分区策略。报告中的 `boundary_assignment` 记录自动归属和剩余待确认的原因，其中 `tiny_pixels` 统计最多 12 个原图像素的连通小块补齐了多少像素。存在独立墨线保护时，`boundary_line_protection.png` 标出默认保留原图的像素。用户在工作台明确补选这些像素时可覆盖自动保护。 [轮廓分区策略文件](../examples/contour-guided.policy.json)

给 `gaid inventory` 加 `--files-from .\files.txt` 可以只冻结选定原图。该 UTF-8 文件每行是一条相对输入目录的图片路径，清单会记录原图哈希与近重复分组。

## 整图去噪

给 `process` 或 `batch` 加 `--whole`，即可跳过部位分区和分区模型。默认纯 L0 无需模型权重。选择 ESRGAN 或 APISR 时只需对应的降噪模型。

```powershell
.\.venv\Scripts\gaid.exe process .\image.png --out .\outputs\whole --whole
.\.venv\Scripts\gaid.exe batch --directory .\images --out .\outputs\whole-batch --whole
```

全图可见像素均可参与降噪，`--method`、`--strength`、线条保护和渐变恢复等设置照常生效。完全透明的像素保持原状，成品保留定向后的原尺寸、Alpha 和 ICC。部位校正、分区路径和 `--profile` 用于部位分区模式。

整图案例以 `-whole` 结尾。`result.png`、`weight.png` 和 `report.json` 位于案例目录，报告中的 `profile` 为 `whole`。可以用 `preview` 从同一案例调整强度。

### 独立 `gaid-whole` 入口

```powershell
.\.venv\Scripts\gaid-whole.exe .\image.png --out .\outputs\whole --method l0_0.0005 --device cpu
```

整图模式无需分区模型。默认 `esrgan60_l0` 将图缩到 60%，用 Real-ESRGAN 放大后回到原尺寸，再做 L0 平滑。`--all` 会运行全部五种整图方案，并保存一张对比图。纯 L0 可选 `l0_0.0005` 或 `l0_0.001`。

`--l0` 须为有限正数。程序在读取图片和加载模型之前校验这个参数。

## 从缓存预览

用 `process` 完成一张图后，将命令输出中的案例子目录传给 `preview`，并保留旁边的 `.cache`。

```powershell
.\.venv\Scripts\gaid.exe preview .\outputs\single\image-0123456789 --out .\outputs\preview.png --strength 0.7
```

预览在 CPU 上复用已保存的选区和浮点候选。可调 `--strength`、`--restoration-gain` 和 `--sigma`，省略时沿用案例参数。要自由调整整体强度，先以 `--strength 1` 生成案例。每次预览指定新的 PNG 路径。更换算法、L0 或选区需重新处理。
