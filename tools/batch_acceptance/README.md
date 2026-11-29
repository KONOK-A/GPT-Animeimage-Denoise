# 批量降噪对比工具

在**完全一致的人物分区与浮点权重**下对比纯 L0 与 Real-ESRGAN + L0，并生成静态审阅网页，同步查看原图、模型证据、融合分区、实际权重、降噪候选与最终成品。

## 环境准备

- 推理需要 **CUDA** 与 [本地分区模型](../../docs/models.md)（首次运行按需下载 Real-ESRGAN 权重）。
- 将待对比样图直接放入仓库根目录的 `inputs/`。

## 运行与生成审阅页面

在仓库根目录 PowerShell 中执行（默认 `--l0 0.0005`、`--downscale 0.6`，完整参数见 `run_comparison --help`）：

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m tools.batch_acceptance.run_comparison --input .\inputs --out .\outputs\acceptance
& $py -m tools.batch_acceptance.build_review --run .\outputs\acceptance
Copy-Item .\tools\batch_acceptance\web\* .\outputs\acceptance\
```

用浏览器打开 `outputs/acceptance/index.html` 审阅并导出意见 JSON。如需重新导出网页，请保留原图、`native/`（含 `.cache/`）、`trace/` 与批次清单；更换样图、参数、代码或模型后请使用新的 `--out` 目录。

下图为「最终出图」下的咖啡馆例图对比：三栏同步定位，绿色核对条表明两算法共用同一份分区与浮点权重；切至「实际权重」可先检查被改写的像素范围。

![批次去噪验收页面：并排显示咖啡馆例图的原图、纯 L0 成品和 ESRGAN 加 L0 成品](../../docs/screenshots/batch-acceptance-final.png)

## 追加样图到已有批次

原批次导出后，可在相同代码、参数与模型下追加样图（写入 `extensions/` 后合并回原网页）：

```powershell
& $py -m tools.batch_acceptance.append_comparison --parent .\outputs\acceptance --name additional --inputs .\more\sample.png
& $py -m tools.batch_acceptance.build_review --run .\outputs\acceptance\extensions\additional
& $py -m tools.batch_acceptance.merge_reviews --parent .\outputs\acceptance --extension .\outputs\acceptance\extensions\additional
```

## 线条保护与渐变恢复消融对比

从审阅目录 `manifest.json` 选择 1–3 个案例 ID，直接复用缓存的浮点候选生成消融对照图：

```powershell
& $py -m tools.batch_acceptance.denoise_ablation --run .\outputs\acceptance --out .\outputs\ablation --ids batch_0001
```
