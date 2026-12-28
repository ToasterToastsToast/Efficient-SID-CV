# Efficient-SID 单图扩张中的结构保持

[组内详解](report/Efficient-SID_组内详解.md) · [课程报告](report/Efficient-SID_课程项目报告.md) · [答辩 PPT](slides/Efficient-SID_计算机视觉课程答辩.pptx) · [九图实验 Notebook](reproduce/nine_OAC.ipynb) · [全部实验结果](data/Efficient_SID_nine_OAC_288groups_9c3a7e.zip)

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

## 过程材料与来源

- [选题 Proposal](slides/Efficient_SID_研究Proposal.pptx) · [模型原理动画讲解](slides/Efficient-SID_模型机理与能力边界_动画讲解.pptx) · [早期对照实验](reproduce/earlier)
- [源码与输入](src)取自九图 Notebook 内嵌的同一份快照。修改这里的文件不会自动更新 Notebook。
- 原作由 Qiu、Kutulakos 和 Lindell 提出。参见 [Efficient-SID 项目主页](https://haojunqiu.github.io/efficient-SID/)和[上游代码](https://github.com/haojunqiu/efficient-SID-code)。[原始许可与第三方声明](src/LICENSE)随源码保留。
