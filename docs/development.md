# 开发说明

先按 [README 安装步骤](../README.md#安装) 创建 `.venv` 并以可编辑模式（`pip install -e .`）安装。

## 运行测试

在仓库根目录执行。Python 单元测试**无需分区模型**，前端测试需要 **Node.js 24**：

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests
node --test 'tests/web/*.cjs'
```

## 源码结构

| 路径 | 职责 |
| --- | --- |
| [`src/gpt_animeimage_denoise/`](../src/gpt_animeimage_denoise) | 人物融合分区、轮廓归属（`boundary_assignment.py`）、降噪与滤波、诊断及 `gaid` / `gaid-eval` 入口 |
| [`src/gpt_animeimage_denoise/workbench/`](../src/gpt_animeimage_denoise/workbench) | 本地工作台 HTTP 服务、会话与草稿缓存；`web/` 为浏览器前端 |
| [`src/denoise.py`](../src/denoise.py) | 独立整图去噪入口（`gaid-whole`），配合 `l0_cuda.py` 与 `tiled_inference.py` |
| [`tools/`](../tools) | 模型资产管理（`assets`）、PyTorch 切换器、Skill 安装器及可视化审阅工具 |
| [`examples/`](../examples) | 已验证分区策略 JSON 与命令行校正模板 |
| [`tests/`](../tests) | Python 单元测试与 `tests/web/` 前端测试 |

## 构建 wheel

```powershell
& .\.venv\Scripts\python.exe -m pip wheel --no-deps --wheel-dir dist .
```

wheel 提供 `gaid`、`gaid-whole` 与 `gaid-eval` 入口；模型准备命令（`python -m tools.assets ...`）需在源码仓库执行。

## 调试与可视化审阅工具

- [分区对比工具](../tools/segmentation_review/README.md)：并排查看 See-through、Mask2Former v4 与融合分区。
- [批量降噪对比工具](../tools/batch_acceptance/README.md)：同权重对比纯 L0 与 Real-ESRGAN+L0，支持线条保护与渐变恢复消融。

## 分区优化验收流程

修改分区融合策略或轮廓归属逻辑后，在冻结样本集上按以下步骤完成定量对比与人工验收。

### 1. 无标注结构对比（`edge-guided` vs `component-guided`）

使用同一份冻结清单、模型、设备与设置生成两份未编辑 `fusion` 输出：基线用默认 `edge-guided`，候选使用 [component-guided.policy.json](../examples/component-guided.policy.json)。`compare-fusion` 会核对源图与预测哈希，并在原图尺寸统计碎块、重点分组与实际权重：

```powershell
$run = '.\outputs\segmentation-optimization'
.\.venv\Scripts\gaid-eval.exe compare-fusion `
  --manifest "$run\dataset\manifest.json" `
  --baseline "$run\baseline" `
  --candidate "$run\candidate" `
  --out "$run\comparison.json"
```

重点关注每图「重点待确认组」相对旧原始块数的降幅，并核对真实块数与极细块数（报告同步给出旧蒙版套用同套分组规则的对比）。极细块按八连通统计，定义为块内像素到最近非待确认像素的最大距离 ≤2 原图像素。

### 2. 裁片人工审阅与带标注验收

基于冻结基线生成本地裁片审阅包（[regions.json](../tools/segmentation_acceptance/regions.json) 对应冻结的 40 张原图与分组）：

```powershell
.\.venv\Scripts\python.exe -m tools.segmentation_acceptance.prepare_regions build `
  --manifest "$run\dataset\manifest.json" `
  --baseline "$run\baseline" `
  --regions .\tools\segmentation_acceptance\regions.json `
  --out "$run\review"
```

打开 `$run/review/index.html` 对照原图修正预标注并标出需保原图的描线，确认后导出 `review-approval.json`。下图仅载入两张例图演示：裁片「咖啡座的眼睛与嘴」中左侧为咖啡馆例图原图，右侧为旧版分区叠加，嘴边青绿色细线为建议保线，可用「保留原图」画笔微调。

![分区验收裁片审阅页面：左侧为咖啡馆例图脸部原图，右侧为旧版分区与保线叠加](screenshots/development-region-review.png)

应用确认文件后重新执行带标注验收：

```powershell
.\.venv\Scripts\python.exe -m tools.segmentation_acceptance.prepare_regions apply `
  --review "$run\review" `
  --approval ".\review-approval.json" `
  --out "$run\approved"

.\.venv\Scripts\gaid-eval.exe compare-fusion `
  --manifest "$run\dataset\manifest.json" `
  --baseline "$run\baseline" `
  --candidate "$run\candidate" `
  --review "$run\approved\review_manifest.json" `
  --out "$run\comparison-approved.json"
```

### 3. 普通交界减负与保线验证（`component-guided` vs `contour-guided`）

验证 [contour-guided.policy.json](../examples/contour-guided.policy.json) 在普通交界上的减负与保线表现：

```powershell
.\.venv\Scripts\python.exe -m tools.segmentation_acceptance.compare_boundaries `
  --manifest "$run\dataset\manifest.json" `
  --baseline "$run\candidate" `
  --candidate "$run\contour" `
  --out "$run\boundary-comparison.json"
```

- `--baseline` 为 `component-guided` 目录，`--candidate` 为 `contour-guided` 目录。
- 比较器按基线标签划定边界带，在同一批像素上统计前后待确认面积与墨线实际权重，单列已知回归裁片。
- 保留集衡量语义、边界与误处理，调优集的蓝裙、白上衣和提篮裁片复查具体回归；报告区分减负指标、已批准画质结果与待核对项。
