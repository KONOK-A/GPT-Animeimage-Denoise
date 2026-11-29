# 开发说明

按 [README](../README.md#安装) 安装。在项目根目录运行以下命令。Python 单元测试无需下载分区模型，前端测试使用 Node.js 24。

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests
node --test 'tests/web/*.cjs'
```

## 源码位置

- [`src/gpt_animeimage_denoise/`](../src/gpt_animeimage_denoise) 包含人物分区、降噪和命令行入口。
- [`workbench/`](../src/gpt_animeimage_denoise/workbench) 包含本地服务，`web/` 为浏览器界面。
- [`src/denoise.py`](../src/denoise.py) 是整图去噪入口。
- [`tests/`](../tests) 包含 Python 和前端测试。

## 构建 wheel

```powershell
& .\.venv\Scripts\python.exe -m pip wheel --no-deps --wheel-dir dist .
```

wheel 提供 `gaid`、`gaid-whole` 和 `gaid-eval`。准备模型的命令在源码仓库执行。

## 调试图像结果

- [分区对比](../tools/segmentation_review/README.md) 查看模型输出与最终分区。
- [批量对比](../tools/batch_acceptance/README.md) 检查成品、降噪候选与实际权重。

### 验收待确认区域优化

用同一份冻结清单、模型、设备和处理设置生成两份未编辑的 `fusion` 输出。基线使用原有 `edge-guided`，候选使用[分区策略](../examples/component-guided.policy.json)。比较命令会核对源图与预测文件的哈希，在原图尺寸统计碎块、分组和实际降噪权重。

```powershell
$run = '.\outputs\segmentation-optimization'
.\.venv\Scripts\gaid-eval.exe compare-fusion --manifest "$run\dataset\manifest.json" --baseline "$run\baseline" --candidate "$run\candidate" --out "$run\comparison.json"
```

先看每图重点组相对旧原始块数的降幅，同时核对真实块数与极细块数。报告也列出旧蒙版采用同一套分组时的结果。极细块按八连通统计，块内像素到最近非待确认像素的最大距离至多为 2 个原图像素。

用冻结基线生成本地审阅包。仓库中的[裁片坐标](../tools/segmentation_acceptance/regions.json)对应本次 40 张原图和冻结的分组。

```powershell
.\.venv\Scripts\python.exe -m tools.segmentation_acceptance.prepare_regions build --manifest "$run\dataset\manifest.json" --baseline "$run\baseline" --regions .\tools\segmentation_acceptance\regions.json --out "$run\review"
```

打开 `review/index.html` 对照原图修正各裁片，标出需保留原图的描线，逐片核对后导出 `review-approval.json`。将确认文件应用到新的目录，再对同一批预测执行带标注的验收。

```powershell
.\.venv\Scripts\python.exe -m tools.segmentation_acceptance.prepare_regions apply --review "$run\review" --approval ".\review-approval.json" --out "$run\approved"
.\.venv\Scripts\gaid-eval.exe compare-fusion --manifest "$run\dataset\manifest.json" --baseline "$run\baseline" --candidate "$run\candidate" --review "$run\approved\review_manifest.json" --out "$run\comparison-approved.json"
```

分析普通交界的负担时，用 `python -m tools.segmentation_acceptance.compare_boundaries` 比较同一批原图的两份预测。`--baseline` 指向上文的 `$run/candidate`（`component-guided`），`--candidate` 指向 `contour-guided` 的预测目录。用 `--manifest` 传入冻结清单，用 `--out` 指定报告。比较器根据基线标签确定边界带，在同一批像素上统计前后的待确认面积，并核对墨线的实际处理权重。用户反馈过的裁片单列为已知回归。

保留集用来衡量语义、边界和误处理，调优集的蓝裙、白上衣和提篮裁片用来复查具体回归。报告会区分减负指标、已批准的画质结果和待核对项目。
