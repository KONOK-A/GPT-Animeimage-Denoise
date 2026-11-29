# 命令行

先按 [README 安装步骤](../README.md#安装) 完成安装。以下示例为项目根目录下的 PowerShell 命令；Linux / macOS 将 `.\.venv\Scripts\gaid.exe` 替换为 `./.venv/bin/gaid` 并使用正斜杠（见 [硬件加速与平台支持](accelerators.md)）。

[命令总览](#命令总览) · [环境诊断](#环境诊断) · [按人物部位去噪](#按人物部位去噪) · [整图去噪](#整图去噪) · [从缓存预览](#从缓存预览) · [输出目录结构](#输出目录结构)

---

## 命令总览

| 命令 | 作用 | 是否需要分区模型 |
| --- | --- | --- |
| `gaid doctor` | 只读检查 Python、PyTorch、推理设备与模型 | 否（整图检查加 `--whole`） |
| `gaid process <图片> --out <目录>` | 单张图去噪（默认按部位，加 `--whole` 为整图） | 按部位需要；`--whole` 纯 L0 否 |
| `gaid batch --directory <目录> --out <目录>` | 递归批量去噪，或经 `--manifest` 按清单处理 | 按部位需要；`--whole` 纯 L0 否 |
| `gaid preview <案例目录> --out <新PNG>` | 复用 `.cache` 在 CPU 上快速调强度与渐变恢复 | 否 |
| `gaid inventory <目录> --out <目录>` | 扫描目录生成含哈希与近重复分组的 `manifest.json` | 否 |
| `gaid ui` | 启动本地浏览器工作台 | 否（缺模型时可用整图模式） |
| `gaid-whole <图片或目录>` | 独立整图去噪入口，支持 `--all` 生成 5 方案对比 | 否 |
| `gaid-eval` | 开发者评测与策略对比命令（见 [开发说明](development.md)） | 视子命令而定 |

查看版本或参数帮助：

```powershell
.\.venv\Scripts\gaid.exe --version
.\.venv\Scripts\gaid.exe --help
.\.venv\Scripts\gaid.exe process --help
```

## 环境诊断

```powershell
.\.venv\Scripts\gaid.exe doctor                         # 完整检查（含分区模型存在性与非空检查）
.\.venv\Scripts\gaid.exe doctor --whole --device cpu --json
.\.venv\Scripts\gaid.exe doctor --verify-models         # 逐一校验模型 SHA-256（约 3.3 GB）
```

`doctor` 完全只读且可离线运行，检查 Python、影像依赖、PyTorch / torchvision 与选中设备的小算子测试，并列出缺失的可选 ESRGAN / APISR 权重名：

- `--whole`：仅检查整图纯 L0，跳过分区模型。
- `--model-dir <目录>`：覆盖模型根目录（省略时依次取 `GPT_ANIMEIMAGE_DENOISE_MODEL_DIR` 与 `./models`）。
- `--installation <路径>`：核查用户级 Skill 的 `gaid-installation.json`（未传 `--model-dir` 时优先读其模型目录）。
- `--json`：输出单份 JSON 报告；存在需修复问题时退出码为 `1`，`issues` 给出级别、类型与修复方法。

**目录移动后的恢复**：若原 `gaid.exe` 无法启动，直接从新仓库用 Python 3.12 运行诊断（可附 `--installation`）：

```powershell
py -3.12 .\src\gpt_animeimage_denoise\doctor.py
```

随后按 [README](../README.md#安装) 重建 `.venv` 并安装，再跑 `gaid doctor`；使用用户级 Skill 时需用新环境重跑 `tools/install_agent_skill.py`。

## 按人物部位去噪

使用默认 `fusion` 模式前需先 [准备分区模型](models.md)。

```powershell
.\.venv\Scripts\gaid.exe process .\image.png --out .\outputs\single
.\.venv\Scripts\gaid.exe batch --directory .\images --out .\outputs\batch --method esrgan-l0
```

默认仅清理**皮肤、面部和头发**，保护眼嘴、服饰、外物与背景。`batch --directory` 递归扫描原图并跳过已带 `denoise` 等处理后缀的文件；**`--out` 须位于输入目录之外**，结果汇总见 `summary.csv` 与 `records.json`。

下图为咖啡馆例图脸部裁片：`weight.png` 中眼睛与嘴巴呈纯黑（权重为 `0`），完整保留眼部高光与嘴部细节。

![咖啡馆例图的原图、按部位去噪成品和处理权重，权重图中眼睛和嘴部呈黑色](screenshots/cli-part-weight.png)

### 常用参数

以下为默认 `fusion` 模式常用选项（`process` 与 `batch` 通用）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--method` / `--denoiser` | `l0` | 降噪算法：`l0`、`esrgan`、`esrgan-l0`、`apisr`（及预设 `esrgan60_l0`、`esrgan60`、`l0_0.001`、`l0_0.0005`） |
| `--device` | `auto` | 自动选 CUDA/ROCm → MPS → CPU；可指定 `cpu`、`cuda`、`cuda:N` 或 `mps`（ROCm 用 `cuda`） |
| `--strength` | `1` | 整体混合强度（`0–1`） |
| `--l0` / `--lambda` | `0.0005` | L0 平滑强度（有限正数），越大平滑越强 |
| `--downscale` | `0.6` | ESRGAN 推理前缩放比例（`0–1`），仅用于含 ESRGAN 方案；APISR 用原尺寸 |
| `--structure-protection` | `0.2` | 自动线条保护比例（`0–1`，`reference` 模式默认 `1`） |
| `--restoration-gain` | `0.25` | 高斯残差渐变恢复比例（`0–1`，`reference` 模式默认 `1`） |
| `--sigma` | `12` | 渐变恢复滤波尺度（以短边 2048 px 为基准换算） |
| `--profile` | `fusion` | 分区配置：`fusion`（默认）或 `reference`；与 `--whole` 互斥 |
| `--assets` / `--anime-assets` | `<模型根>/v2`、`<模型根>/AnimeSeg` | 覆盖分区模型子目录 |

> **CPU 内存自适应**：CPU 运行 ESRGAN / APISR 时会按系统可用内存分批处理超分末段特征图，同时保持分块上下文与重叠权重一致。

### 降噪引擎对比

| 引擎（`--method`） | 特点 | 推荐场景 |
| --- | --- | --- |
| `l0`（默认） | 纯数学平滑，零额外模型；去鱼鳞纹同时极细眉线、发梢与眼部高光最保真 | 绝大多数插画的首选 |
| `esrgan` | 缩至 60% 经 Real-ESRGAN 重建回原尺寸，色面干净、线条略偏硬 | 需轻度重建轮廓但不额外做 L0 平滑 |
| `esrgan-l0` | Real-ESRGAN 叠加 L0，平涂色面最顺滑，描线略加深 | 重度鱼鳞纹平涂图；建议配合按部位精修保眼嘴与道具 |
| `apisr` | 2× 超分锐化最强，高光边缘易勾出黑边 | 仅适合偏好强锐化重绘风格的特定素材 |

下图以柠檬汽水（发丝与额头）和咖啡馆（刘海、眉毛与眼部）在相同默认参数下做 200% 原像素横向对比：

![四种降噪引擎横向对比：柠檬汽水发丝与咖啡馆眼部在原图、l0、esrgan、esrgan-l0 与 apisr 下的 200% 对比](screenshots/engines-compare.png)

### 选择分区策略

默认融合策略为 `edge-guided`，可通过 `--policy` 切换仓库内置的已验证策略：

| 策略文件 | 策略模式 | 说明 |
| --- | --- | --- |
| 省略 `--policy` | `edge-guided` | 默认稳定基线融合策略 |
| [examples/component-guided.policy.json](../examples/component-guided.policy.json) | `component-guided` | 修复双侧证据细缝并复核被白底参考撤回的衣料；`report.json` 中 `component_repair` 记录修复像素数 |
| [examples/contour-guided.policy.json](../examples/contour-guided.policy.json) | `contour-guided` | 与工作台一致的自动轮廓分区：对 ≤12 px 有依据碎块逐像素归属，存在独立保线时输出 `boundary_line_protection.png`；`report.json` 中 `boundary_assignment` 记录统计（含 `tiny_pixels`） |

```powershell
.\.venv\Scripts\gaid.exe process .\image.png --policy .\examples\contour-guided.policy.json --out .\outputs\contour
.\.venv\Scripts\gaid.exe process .\image.png --policy .\examples\component-guided.policy.json --out .\outputs\candidate
```

### 应用校正

可将工作台导出的 `corrections.json` 与配套二值 PNG 蒙版传给命令行复用，或参照 [校正模板](../examples/correction.template.json) 编写：

```powershell
.\.venv\Scripts\gaid.exe process .\image.png --edits .\corrections\corrections.json --out .\outputs\edited
.\.venv\Scripts\gaid.exe batch --manifest .\outputs\inventory\manifest.json --edits-dir .\corrections --out .\outputs\edited-batch
```

- 源图 `source_sha256`、定向后 `[宽, 高]` 须与 JSON 匹配，蒙版须与定向源图同尺寸；批量 `--edits-dir` 需在每份 JSON 填写对应案例 `id`。
- 用 `gaid inventory` 可冻结批次清单、ID、哈希与近重复分组（加 `--files-from .\files.txt` 仅冻结 UTF-8 列表中的相对路径）：

```powershell
.\.venv\Scripts\gaid.exe inventory .\images --out .\outputs\inventory
.\.venv\Scripts\gaid.exe batch --manifest .\outputs\inventory\manifest.json --out .\outputs\batch
```

## 整图去噪

给 `process` 或 `batch` 加 `--whole` 即可跳过分区模型。默认纯 L0 **无需权重**；选用 ESRGAN / APISR 时仅按需自动下载对应降噪权重。

```powershell
.\.venv\Scripts\gaid.exe process .\image.png --out .\outputs\whole --whole
.\.venv\Scripts\gaid.exe batch --directory .\images --out .\outputs\whole-batch --whole
```

- 全图可见像素参与降噪，完全透明像素保持原状；`--method`、`--strength`、线条保护与渐变恢复照常生效。
- 案例目录以 `-whole` 结尾，`report.json` 中 `profile` 为 `whole`，同样支持 `preview`。`--edits`、分区目录与 `--profile` 仅用于部位分区模式。

下图为柠檬汽水蓝色衣袖的纯 L0 整图输出：`weight.png` 越亮权重越高，衣褶描线处自动呈灰色减轻平滑。

![蓝色衣袖的同位置裁片，依次对照原图、整图降噪成品和实际处理权重](screenshots/cli-whole-crop.png)

### 独立 `gaid-whole` 入口

对应 `src/denoise.py`，无需分区模型，适合快速整图处理或一次性对比 5 种整图方案：

```powershell
.\.venv\Scripts\gaid-whole.exe .\image.png --out .\outputs\whole --method l0_0.0005 --device cpu
.\.venv\Scripts\gaid-whole.exe .\image.png --out .\outputs\whole-all --all
```

默认 `esrgan60_l0`（缩至 60% → Real-ESRGAN → 还原原尺寸 → L0）；纯 L0 可选 `l0_0.0005` / `l0_0.001`。`--l0` 须为有限正数，在读图与加载模型前即完成校验。

## 从缓存预览

保留 `process` 输出根目录下的 `.cache` 后，可用 `preview` 在 CPU 上复用选区与浮点候选，快速微调 `--strength`、`--restoration-gain` 与 `--sigma`（省略项沿用案例参数）：

```powershell
.\.venv\Scripts\gaid.exe preview .\outputs\single\image-0123456789 --out .\outputs\preview.png --strength 0.7
```

建议先以 `--strength 1` 生成案例以便自由下调强度；每次预览须指定案例与缓存之外的新 PNG 路径。更换算法、L0 或选区需重新运行 `process`。

## 输出目录结构

```text
outputs/single/
├── .cache/                     # 可复用的分区证据与浮点候选（供 preview / 重跑复用）
├── image-<hash>/               # 案例子目录（整图模式以 -whole 结尾）
│   ├── original.png            # 定向后的原图副本
│   ├── result.png              # 原尺寸降噪成品（保留 Alpha 与 ICC）
│   ├── weight.png              # 实际处理权重图（越亮越高，纯黑保原图）
│   ├── report.json             # 参数、哈希、指标与分区统计
│   └── boundary_line_protection.png  # 启用独立描线保护且存在保护像素时生成
├── records.json                # 本次运行记录
└── summary.csv                 # 汇总表
```
