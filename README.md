# GPT AnimeImage Denoise

**GPT AnimeImage Denoise（GAID）** 是一款本地运行的二次元插画降噪工具，专门清理 GPT 生图模型在平涂色面上留下的**鱼鳞纹与斑驳颗粒**，同时保留清晰的描线、发丝高光、五官与服饰纹理。支持**本地网页工作台单图精修**、**命令行批量处理**以及 **Codex / Claude Code** 调用。

[效果对比](#效果对比) · [核心能力](#核心能力) · [安装](#安装) · [工作台](#工作台) · [命令行](#命令行) · [AI Agent](#ai-agent) · [文档导航](#文档导航) · [使用的模型](#使用的模型)

---

## 效果对比

以下两张例图均取自 GAID 实际输出，右侧为 **200% 原像素** 放大对比：平涂色面上的鱼鳞纹与颗粒被平滑清除，发丝、睫毛、描线与眼部高光保持锐利；成品自动保留定向后的原图尺寸、Alpha 通道与 ICC 色彩配置。

![降噪效果对比：柠檬汽水例图按部位精修与咖啡馆例图整图降噪的 200% 原像素放大对比](docs/screenshots/denoise-showcase.png)

## 核心能力

GAID 提供**整图降噪**与**按部位精修**两种模式，可按需选择或随时切换：

| 对比维度 | 整图降噪（`--whole`） | 按部位精修（默认 `fusion`） |
| --- | --- | --- |
| 适用场景 | 零门槛快速去噪，或整体平涂风格统一 | 重点清理皮肤、面部、头发，严格保护眼嘴、服饰纹样与背景 |
| 模型依赖 | 默认纯 L0 **无需下载模型** | 需约 3.3 GB 本地分区模型（[模型准备](docs/models.md)） |
| 自动保护 | 线条保护 + 渐变恢复，透明像素保持原状 | 人物部位分区、外物识别、交界像素级归属与独立描线保原图 |
| 精细控制 | 调整引擎、L0 强度、线条保护与渐变恢复 | 画笔、套索、磁性套索、SAM2 精修选区，支持分部位强度与锁定 |

在相同 `esrgan-l0` 引擎下对比两种模式，按部位精修在清理皮肤与发丝的同时，能将玻璃瓶气泡、背景网点、草莓蛋糕等非人物细节逐像素保留为原图：

![整图降噪与按部位精修效果对比：柠檬汽水手指与玻璃瓶交界、咖啡馆草莓蛋糕在 esrgan-l0 下的 200% 原像素与差异热图对照](docs/screenshots/whole-vs-parts.png)

- **多引擎可选**：默认纯 L0（线稿最保真），可选 `Real-ESRGAN x4plus Anime 6B`（`esrgan` / `esrgan-l0`）与 `APISR 2×`（`apisr`）。
- **工作台与 CLI 互通**：支持分割线对比、固定对照 A/B 与节点式编辑，并可互导二值校正（`corrections.json`）。
- **跨平台加速**：支持 Windows / Linux / macOS，自动选用 CUDA、ROCm、Apple MPS 或自适应内存的 CPU。

<details>
<summary>展开查看四种降噪引擎横向对比（原图 / <code>l0</code> / <code>esrgan</code> / <code>esrgan-l0</code> / <code>apisr</code>）</summary>

相同默认参数下 200% 原像素横向对比（选型建议见 [命令行手册：降噪引擎对比](docs/cli.md#降噪引擎对比)）：

![四种降噪引擎横向对比：柠檬汽水发丝与咖啡馆眼部在原图、l0、esrgan、esrgan-l0 与 apisr 下的 200% 对比](docs/screenshots/engines-compare.png)

</details>

## 安装

环境要求：**Python 3.12**。克隆或解压源码后，在包含 `pyproject.toml` 的目录打开 PowerShell。

以下命令安装 **NVIDIA CUDA 12.8** 版 PyTorch（[版本说明](https://pytorch.org/get-started/previous-versions/#v2110)）；仅使用 CPU 时将 `cu128` 改为 `cpu`：

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& .\.venv\Scripts\python.exe -m pip install -e .
```

> **AMD ROCm（Windows 11 / Linux）** 与 **Apple Silicon MPS** 安装见 [硬件加速与平台支持](docs/accelerators.md)。

### 检查安装

```powershell
.\.venv\Scripts\gaid.exe doctor
.\.venv\Scripts\gaid.exe doctor --whole
```

`doctor` 会只读检查 Python 解释器、PyTorch 构建、设备算子与模型目录并给出修复建议；仅用整图纯 L0 时加 `--whole`。若移动目录后 `gaid.exe` 无法启动，可直接从源码运行诊断，详见 [环境诊断](docs/cli.md#环境诊断)。

### 切换 CPU 或 CUDA 版 PyTorch

先关闭工作台及其他占用该 `.venv` 的 GAID 进程，在项目根目录执行以下命令切至 CUDA 12.8（切回 CPU 将 `cuda` 改为 `cpu`）：

```powershell
& .\.venv\Scripts\python.exe -X utf8 .\tools\switch_pytorch.py cuda
```

脚本会先完整下载目标 `torch` 与 `torchvision` wheel，确认成功后再本地替换（下载失败不破坏原环境），完成后自动验证 `auto` 设备。

### 首次出图（无需下载模型）

将测试图片（如 `image.png`）放到项目根目录，运行整图纯 L0：

```powershell
.\.venv\Scripts\gaid.exe process .\image.png --out .\outputs\whole --whole
```

输出位于 `outputs/whole/` 下的案例子目录，包含成品 `result.png`、实际权重 `weight.png` 与参数报告 `report.json`。下图展示柠檬汽水例图蓝色衣袖的同一裁片：`weight.png` 越亮表示降噪权重越高，衣褶描线附近自动呈灰色以保护线条。

![整图纯 L0 的三栏实际输出，依次为衣袖原图、衣袖成品和实际处理权重](docs/screenshots/cli-whole-crop.png)

### 准备分区模型

使用「按部位精修」或命令行按部位去噪前，下载约 **3.3 GB** 的分区模型至 `models/`（已有本机模型可直接复用，见 [模型准备](docs/models.md)）：

```powershell
& .\.venv\Scripts\python.exe -m tools.assets fetch
```

## 使用

### 工作台

Windows 双击 [start-workbench.vbs](start-workbench.vbs) 后台启动并打开浏览器；需查看终端日志时运行 [start-workbench.cmd](start-workbench.cmd)。Linux / macOS 运行 `./.venv/bin/gaid ui`。

![工作台成品检查界面：柠檬汽水例图左侧为原图，右侧为按部位精修的成品 B](docs/screenshots/workbench-compare.png)

1. **打开图片**：点击「打开」、拖入或粘贴图片，后台自动出图；可在「设置 → 新图默认值」指定默认模式或设为「每次选择」。
2. **对比检查**：拖动分割线对比原图与成品 B，可「固定为对照 A」做多方案对比（滚轮缩放、空格拖拽、按住 `X` 暂看原图）。
3. **精修与导出**：整图模式点「降噪效果」调参；按部位模式点「编辑流程」精修分区与权重，完成后「导出 PNG」。

完整操作、自动轮廓分区与快捷键见 [工作台手册](docs/workbench.md)。

### 命令行

准备好分区模型后，支持单图或递归批量处理（`--out` 须位于输入目录之外）：

```powershell
# 按人物部位处理单张图（默认皮肤、面部、头发）
.\.venv\Scripts\gaid.exe process .\image.png --out .\outputs\single

# 递归批量处理目录
.\.venv\Scripts\gaid.exe batch --directory .\images --out .\outputs\batch

# 整图纯 L0（跳过部位分区，无需分区模型）
.\.venv\Scripts\gaid.exe process .\image.png --out .\outputs\whole --whole
```

保留输出目录下的 `.cache` 后，可用 `gaid preview` 在 CPU 上快速微调混合强度与渐变恢复，无需重复推理。查看版本、参数、校正复用与分区策略请运行 `gaid process --help` 或查阅 [命令行手册](docs/cli.md)。

### AI Agent

在仓库根目录运行一次用户级 Skill 安装器，即可在任意工作目录让 Agent 调用本机 GAID（仅装单个客户端加 `--agent codex` 或 `--agent claude`）：

```powershell
& .\.venv\Scripts\python.exe -X utf8 .\tools\install_agent_skill.py
```

| 客户端 | 调用方式 | 默认用户级 Skill 目录 |
| --- | --- | --- |
| Codex | `$gpt-animeimage-denoise` | `~/.agents/skills/` |
| Claude Code | `/gpt-animeimage-denoise` | `~/.claude/skills/`（优先使用 `CLAUDE_CONFIG_DIR/skills/`） |

使用示例：「跳过部位分区，给 `D:\images\插画.png` 整图去噪，交付原尺寸 PNG」，或直接承接当前会话中生图工具的原图；成品默认输出到当前任务目录的 `outputs/agent-denoise/`。

安装器会在 `gaid-installation.json` 记录解释器、仓库与模型路径；更新 Skill、更换模型目录或重建 `.venv` 后重新运行安装器即可（移动仓库后需先在新位置重建 `.venv`）。详见 [Skill 说明](.agents/skills/gpt-animeimage-denoise/SKILL.md) 与 [复用本机模型](docs/models.md#复用本机模型)。

## 文档导航

| 文档 | 内容说明 |
| --- | --- |
| [工作台手册](docs/workbench.md) | 工作台启动、对比、整图/按部位精修、选区工具、快捷键、设置与校正互通 |
| [命令行手册](docs/cli.md) | `doctor` / `process` / `batch` / `preview` / `inventory` / `gaid-whole` 完整参数与引擎对比 |
| [模型准备](docs/models.md) | 分区模型与可选超分模型的下载、SHA-256 校验、目录结构与本机复用 |
| [硬件加速与平台支持](docs/accelerators.md) | NVIDIA CUDA、Windows/Linux AMD ROCm、Apple Silicon MPS 与 CPU 配置 |
| [开发说明](docs/development.md) | 源码结构、Python / 前端单元测试、wheel 构建与分区优化验收流程 |
| [批量降噪对比工具](tools/batch_acceptance/README.md) | 同权重对比纯 L0 与 Real-ESRGAN+L0 的静态审阅与消融工具 |
| [分区对比工具](tools/segmentation_review/README.md) | 并排对比 See-through、Mask2Former v4 与融合分区的静态审阅工具 |

## 使用的模型

| 模型 | 用途 | 是否必需 | 上游许可与说明 |
| --- | --- | --- | --- |
| [SkyTNT ISNet](https://github.com/SkyTNT/anime-segmentation) | 人物与背景分割 | 按部位精修必需 | 源码 Apache-2.0，权重未单列许可 |
| [AnimeSeg Mask2Former v4](https://huggingface.co/suzukimain/AnimeSeg) | 人物部位分割 | 按部位精修必需 | 未声明通用许可证 |
| [See-through](https://huggingface.co/24yearsold/l2d_sam_iter2#licence) | 辅助识别部位与外物 | 按部位精修必需 | Apache-2.0 |
| [SAM 2.1 Hiera Large](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/README.md#license) | 修正轮廓与点选外物 | 按部位精修必需 | Apache-2.0 |
| [Real-ESRGAN x4plus Anime 6B](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4) | 可选降噪模型 | 选用 `esrgan` / `esrgan-l0` 时自动下载 | [源码 BSD-3-Clause](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE) |
| [APISR 2× RRDB](https://github.com/Kiteretsu77/APISR#license) | 可选降噪模型 | 选用 `apisr` 时自动下载 | 源码 GPL-3.0，作者注明学术用途，[权重镜像](https://huggingface.co/camenduru/APISR)未声明许可 |

## 开发

测试、wheel 打包与调试工具见 [开发说明](docs/development.md)。修改 `.agents/skills/gpt-animeimage-denoise/SKILL.md` 后，从项目根目录同步 Claude Code 入口：

```powershell
Copy-Item -LiteralPath '.agents/skills/gpt-animeimage-denoise/SKILL.md' -Destination '.claude/skills/gpt-animeimage-denoise/SKILL.md'
```

## 致谢与许可证

源码采用 [MIT 许可证](LICENSE)（含 KONOK-A 与 CXP-2024 版权声明），模型许可见上表及各自上游页面。整图降噪方案参考了 [CXP-2024/gpt-anime-denoise](https://github.com/CXP-2024/gpt-anime-denoise)。
