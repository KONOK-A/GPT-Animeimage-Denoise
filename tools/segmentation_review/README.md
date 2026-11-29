# 分区对比工具

将 **See-through**、**Mask2Former v4** 与 **实际融合分区** 生成为静态对照网页，支持分部位查看、切换原图/白底视图、排查外物与待确认区域，并可导出审阅判断 JSON（复用已有推理缓存）。

## 对比模型证据与融合结果

在仓库根目录使用 **PowerShell 7** 执行：将样图放入 `inputs/` 并完成 [模型准备](../../docs/models.md)。完整对比仅接受合格开发集样本（`status=eligible` 且 `split=tune`）：

```powershell
$gaid = '.\.venv\Scripts\gaid.exe'
$py = '.\.venv\Scripts\python.exe'

# 1. 扫描输入并筛选合格开发样本
& $gaid inventory .\inputs --out .\outputs\inventory
$inventory = Get-Content -Raw -LiteralPath .\outputs\inventory\manifest.json | ConvertFrom-Json
$items = @($inventory.items | Where-Object { $_.status -eq 'eligible' -and $_.split -eq 'tune' })
@{ items = $items } | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath .\outputs\development-manifest.json -Encoding utf8

# 2. 运行 fusion 分区并保存输入清单
& $gaid batch --manifest .\outputs\development-manifest.json --out .\outputs\native --profile fusion
Copy-Item -LiteralPath .\outputs\development-manifest.json -Destination .\outputs\native\input-manifest.json

# 3. 导出静态对照网页
& $py -m tools.segmentation_review.build_full_comparison --native .\outputs\native --out .\outputs\segmentation-review
Copy-Item .\tools\segmentation_review\full_web\* .\outputs\segmentation-review\
```

打开 `outputs/segmentation-review/index.html` 即可审阅。保留 `native/.cache/` 与原图以便重新导出；页面内视图与阈值切换仅影响展示，不改写已保存的融合结果。

下图为柠檬汽水例图在「服饰」与「共同原图」视角下的三栏对比；勾选「叠加fusion待确认」可检查衣料与发丝交界处的待确认区域。

![分区对比页面：在柠檬汽水例图上并排显示 See-through、Mask2Former 与融合服饰分区](../../docs/screenshots/review-fixed-fusion.png)

## 仅对比两套底层模型

将相对于仓库根目录的源图路径、完整 SHA-256 与双视图 `evidence-*.npz` 缓存路径写入 `request.json`（可选字段 `see_original_cache` 指向 See-through 原图分数缓存，省略时仅显示白底结果）：

```json
{
  "cases": [
    {
      "id": "sample",
      "path": "inputs/sample.png",
      "sha256": "<source-sha256>",
      "evidence_cache": "outputs/native/.cache/evidence-<cache-id>.npz"
    }
  ]
}
```

生成后打开 `outputs/model-review/index.html`：

```powershell
& .\.venv\Scripts\python.exe -m tools.segmentation_review.build_assets --request .\request.json --out .\outputs\model-review
Copy-Item .\tools\segmentation_review\web\* .\outputs\model-review\
```
