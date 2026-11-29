# 模型准备

GAID 的模型分为**分区模型（按部位精修必需）**与**可选神经网络降噪模型**两类：

| 类别 | 包含模型 | 体积 | 获取方式 |
| --- | --- | --- | --- |
| **整图纯 L0** | 无模型依赖 | 0 MB | 安装即可用（工作台「整图降噪」或 CLI `--whole`） |
| **分区模型** | SkyTNT ISNet、AnimeSeg Mask2Former v4、See-through、SAM 2.1 Hiera Large | 约 3.3 GB | `python -m tools.assets fetch` 下载并校验 |
| **可选降噪模型** | Real-ESRGAN x4plus Anime 6B、APISR 2× RRDB | 各约 18 MB | 首次选用 `esrgan` / `esrgan-l0` / `apisr` 时自动下载 |

用途与上游许可见 [README 使用的模型](../README.md#使用的模型)；精确来源、路径与 SHA-256 清单见 [model_manifest.json](../src/gpt_animeimage_denoise/model_manifest.json)。

## 下载与检查

完成 [安装](../README.md#安装) 后在项目根目录执行（Linux / macOS 用 `./.venv/bin/python`）：

```powershell
& .\.venv\Scripts\python.exe -m tools.assets fetch   # 补齐缺失的分区模型，复用已校验文件
& .\.venv\Scripts\python.exe -m tools.assets verify  # 校验本地模型完整度与 SHA-256
.\.venv\Scripts\gaid.exe doctor --verify-models      # 一并检查环境、设备与模型 SHA-256
```

也可在工作台 **设置 → 工作台 → 环境诊断** 勾选「校验模型 SHA-256」并运行；通过时「分区模型」一行显示「已核对 SHA-256」（详见 [环境诊断](cli.md#环境诊断)，下图已遮盖本机路径）：

![工作台实际环境诊断：已启用模型 SHA-256 校验，报告显示分区模型已核对 SHA-256](screenshots/workbench-diagnostics.png)

## 目录结构

模型默认保存在仓库根目录的 `models/`：

```text
models/
├── AnimeSeg/                           # AnimeSeg Mask2Former v4 权重与配置
├── v2/
│   ├── sam2/                           # SAM 2.1 Hiera Large 权重与源码
│   ├── see_through/                    # See-through 权重与源码
│   └── skytnt/                         # SkyTNT ISNet 权重与源码
├── RealESRGAN_x4plus_anime_6B.pth      # 可选，选用 ESRGAN 方案时自动下载
└── 2x_APISR_RRDB_GAN_generator.pth     # 可选，选用 APISR 方案时自动下载
```

## 复用本机模型

### 方式一：环境变量直接指向（不重复占空间）

当前 PowerShell 会话启动的工作台与命令行均会继承该设置；在设置后运行 `tools/install_agent_skill.py` 也会将该目录写入 `gaid-installation.json`：

```powershell
$env:GPT_ANIMEIMAGE_DENOISE_MODEL_DIR = 'D:\existing-install\models'
& .\.venv\Scripts\python.exe -m tools.assets verify
```

### 方式二：复制到当前项目（保留独立副本）

`import` 会复制并校验锁定资产；若目标位置已有同名文件且 SHA-256 不一致，命令会报错并保留原文件：

```powershell
& .\.venv\Scripts\python.exe -m tools.assets import 'D:\existing-install\models' --dest models
```
