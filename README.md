# Efficient-SID 单图扩张中的结构保持

[课程报告 PDF](report/Efficient-SID_课程项目报告.pdf) · [可编辑的 Markdown](report/Efficient-SID_课程项目报告.md) · [组内详解 PDF](report/Efficient-SID_组内详解.pdf) · [组内详解 Markdown](report/Efficient-SID_组内详解.md)

[十分钟动画答辩](slides/Efficient-SID_十分钟动画答辩.pptx) · [讲稿 PDF](slides/Efficient-SID_十分钟动画答辩讲稿.pdf) · [可编辑讲稿](slides/Efficient-SID_十分钟动画答辩讲稿.docx) · [九图实验 Notebook](reproduce/nine_OAC.ipynb) · [全部实验结果](data/Efficient_SID_nine_OAC_288groups_9c3a7e.zip)

给定一张参考图，怎样在宽度扩大到 1.5 倍时减少主体拉伸、部件错接和局部重复？我们复现了免训练的 Efficient-SID，并比较了两种粗尺度布局策略。对于苹果、螃蟹、幼苗和风铃，可以增加完整个体。对于毛毛虫，可以增加体节。评价时要结合每张图的扩张目标，区分合理增生和结构异常。

## 九组展示样例

从 9 张输入、每张 32 个种子得到的 288 组对照中人工选取。每行三种方法使用同一张输入和同一个种子。[选图记录](data/choices.csv)给出了原始文件名。点击图片可打开原尺寸结果。

| 样本与种子 | 原图 | O · 原版 Efficient-SID | A · 局部重组型 | C · 布局保持型 |
|---|:---:|:---:|:---:|:---:|
| 红花 · 70398 | ![红花 input](gallery/flower_bed_input.jpg) | ![红花 EfficientSID](gallery/flower_bed_70398_EfficientSID.png) | ![红花 A](gallery/flower_bed_70398_A.png) | ![红花 C](gallery/flower_bed_70398_C.png) |
| 螃蟹 · 7603 | ![螃蟹 input](gallery/crabs_input.jpg) | ![螃蟹 EfficientSID](gallery/crabs_7603_EfficientSID.png) | ![螃蟹 A](gallery/crabs_7603_A.png) | ![螃蟹 C](gallery/crabs_7603_C.png) |
| 苹果 · 77112 | ![苹果 input](gallery/apples_input.jpg) | ![苹果 EfficientSID](gallery/apples_77112_EfficientSID.png) | ![苹果 A](gallery/apples_77112_A.png) | ![苹果 C](gallery/apples_77112_C.png) |
| 樱桃果冻 · 59066 | ![樱桃果冻 input](gallery/cherry_jelly_input.jpg) | ![樱桃果冻 EfficientSID](gallery/cherry_jelly_59066_EfficientSID.png) | ![樱桃果冻 A](gallery/cherry_jelly_59066_A.png) | ![樱桃果冻 C](gallery/cherry_jelly_59066_C.png) |
| 毛毛虫 · 89334 | ![毛毛虫 input](gallery/caterpillar_input.jpg) | ![毛毛虫 EfficientSID](gallery/caterpillar_89334_EfficientSID.png) | ![毛毛虫 A](gallery/caterpillar_89334_A.png) | ![毛毛虫 C](gallery/caterpillar_89334_C.png) |
| 子弹穿玻璃 · 59188 | ![子弹穿玻璃 input](gallery/bullet_glass_input.jpg) | ![子弹穿玻璃 EfficientSID](gallery/bullet_glass_59188_EfficientSID.png) | ![子弹穿玻璃 A](gallery/bullet_glass_59188_A.png) | ![子弹穿玻璃 C](gallery/bullet_glass_59188_C.png) |
| 胡萝卜 · 11 | ![胡萝卜 input](gallery/carrots_input.jpg) | ![胡萝卜 EfficientSID](gallery/carrots_11_EfficientSID.png) | ![胡萝卜 A](gallery/carrots_11_A.png) | ![胡萝卜 C](gallery/carrots_11_C.png) |
| 幼苗 · 59066 | ![幼苗 input](gallery/seedlings_input.jpg) | ![幼苗 EfficientSID](gallery/seedlings_59066_EfficientSID.png) | ![幼苗 A](gallery/seedlings_59066_A.png) | ![幼苗 C](gallery/seedlings_59066_C.png) |
| 风铃 · 48066 | ![风铃 input](gallery/wind_chimes_input.jpg) | ![风铃 EfficientSID](gallery/wind_chimes_48066_EfficientSID.png) | ![风铃 A](gallery/wind_chimes_48066_A.png) | ![风铃 C](gallery/wind_chimes_48066_C.png) |

## 三种方法的差别

| 方案 | 初始布局 | 最粗层短边参数 | 去噪层图像块边长（细到粗，按层数截取） | η |
|---|---|---:|---|---:|
| O · 原版 Efficient-SID | 双三次缩放 | 15 | 15 / 15 / 15 | 1.00 |
| A · 局部重组型 | 内容感知变形 | 15 | 15 / 13 / 11 | 0.25 |
| C · 布局保持型 | 内容感知变形 | 30 | 15 / 13 | 0.25 |

![原版与两种改进方法的算法架构](report/figures/architecture_comparison.png)

从[重定向入口](src/efficient_sid/applications/retarget.py)可以追踪初始布局的生成过程。[内容感知变形模块](src/efficient_sid/retarget_prior.py)负责分配新增宽度。三组实验都使用像素空间精确匹配、float32 和每个去噪层 15 步。具体参数覆盖和噪声复用逻辑见 Notebook 第 2 节。

## 查看与复现

1. **浏览所有结果**　下载顶部的结果压缩包，完整解压后打开 `index.html`。可按样本切换，查看同一种子下的 O、A、C 三张结果。[生成记录](data/runs.csv)共 864 条，[实验配置](data/experiment.json)包含全部种子与运行环境。
2. **在 Colab 试跑**　下载九图实验 Notebook，在 Colab 选择「文件 → 上传笔记本」，选择 T4 GPU。先在第 1 节填入 `CUSTOM_SEEDS = "11"`，运行全部单元格，即可得到 9 组、27 张结果。输入、代码和配置已内嵌。
3. **复现完整实验**　将 `CUSTOM_SEEDS` 留空，保持默认的 `N_SEEDS = 32` 和抽样设置。运行结束后下载结果包。若要复现某行展示样例，把该行种子填入 `CUSTOM_SEEDS` 即可，程序会对九张图分别运行。
4. **核对统计**　在安装 NumPy 和 Pillow 的环境中，从仓库根目录运行下方命令。汇总表中的跨种子差异衡量结果随种子变化的幅度，图像结构由人工判断。

```bash
python reproduce/summarize.py data/Efficient_SID_nine_OAC_288groups_9c3a7e.zip summary
```

## 报告素材索引

[报告插图目录](report/figures)共 19 张图。课程报告使用其中 13 张，其余可用于解释算法和补充实验。图 1 至图 13 的编号以课程报告为准。

| 用途 | 图表和原始记录 |
|---|---|
| 从闭式去噪到多尺度生成 | [图 1 整图与图像块](report/figures/sid-denoiser.png) · [图 2 多尺度生成](report/figures/sid-method.png) · [单步流程](report/figures/sid-step.png) · [噪声强度与匹配权重](report/figures/guide_weights.png) |
| 结构问题与测试输入 | [图 3 项目主页的小丑鱼](report/figures/clownfish.png) · [图 4 本组海报复现](report/figures/poster.png) · [图 5 十三张输入](report/figures/inputs13.png) · [九张主实验输入](src/inputs) |
| 改进方法 | [图 6 数据路径](report/figures/pipeline.png) · [图 7 逐尺度结果](report/figures/trace.png) · [图 8 三方案对照](report/figures/architecture_comparison.png) · [幼苗的逐列变形](report/figures/guide_warp.png) |
| 幼苗与风铃 | [图 9 种子 11](report/figures/pair11.png) · [图 10 种子 23](report/figures/pair23.png) |
| 全量统计 | [图 11 与直接拉伸的差异及跨种子差异](report/figures/mae_comparison.png) · [跨种子差异单图](report/figures/variation.png) · [拉伸对照数据](data/uniform_mae.csv) · [各图各方案统计](data/nine_summary.csv) |
| 人工选定的同种子展示 | [图 12 前四组](report/figures/final1.png) · [图 13 后五组](report/figures/final2.png) · [九组合图](gallery/comparisons/SID_九图定稿.png) · [单张原图与结果](gallery) · [选图记录](data/choices.csv) |
| 早期七图实验 | [初测对比](gallery/comparisons/all_7_natural_comparison_s11.png) · [混合方案对比](gallery/comparisons/all_7_hybrid_comparison_s11.png) · [实验记录](data/early.csv) |
| 补充对照 | [十三组，种子 11](gallery/comparisons/SID_13_s11.png) · [六组，种子 23](gallery/comparisons/SID_6_s23.png) · [各图来源](gallery/comparisons/SID_sources.csv) |
| 辅助实验 | [像素环](report/figures/ring.png) · [像素环与分辨率开销](report/figures/limits.png) · [分辨率记录](data/resolution.csv) · [轮廓引导](data/contour.csv) · [四图固定层对照](data/anchor4.csv) · [七图回归](data/anchor7.csv) |

早期实验及补充对照来自不同批次。引用时可按来源表核对输入、方案和种子。主实验统计仅使用九图结果包中的 864 张输出，人工选定的九组只用于展示。结果包解压后，每张输入位于对应样本目录下的 `input.jpg`，各个种子目录内有三张生成图及各方案的配置。

## 过程材料与来源

- [早期答辩稿](slides/Efficient-SID_计算机视觉课程答辩.pptx) · [选题 Proposal](slides/Efficient_SID_研究Proposal.pptx) · [模型原理动画讲解](slides/Efficient-SID_模型机理与能力边界_动画讲解.pptx) · [早期对照实验](reproduce/earlier)
- [源码与输入](src)取自九图 Notebook 内嵌的同一份快照。修改这里的文件不会自动更新 Notebook。
- 原作由 Qiu、Kutulakos 和 Lindell 提出。参见 [Efficient-SID 项目主页](https://haojunqiu.github.io/efficient-SID/)和[上游代码](https://github.com/haojunqiu/efficient-SID-code)。[原始许可与第三方声明](src/LICENSE)随源码保留。
