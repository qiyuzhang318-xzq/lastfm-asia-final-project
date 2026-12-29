# 音乐兴趣、社交关系与用户群体特征研究

基于 LastFM Asia Social Network 数据集的课程项目。

## 研究内容

1. **用户音乐兴趣特征分析**：兴趣广度、艺人受欢迎度、小众艺人占比及群体差异；
2. **音乐兴趣与社交关系分析**：兴趣相似性与好友边、同群体连带、网络位置的关系；
3. **用户群体识别**：比较音乐兴趣、无标签网络结构与联合特征的预测能力，并用逻辑回归和随机森林完成调参、测试与消融。

## 主要结果

| 内容 | 核心结果 |
| --- | --- |
| 用户兴趣 | 人均喜欢 395.4 位艺人；173 位用户无艺人记录；18 个群体的三项兴趣指标差异显著，但 ε² 仅为 0.040—0.070 |
| 好友关系 | 好友对平均余弦相似度 0.2577，随机非好友对 0.1171，Cliff's δ=0.662 |
| 同群体连带 | 87.39% 的好友边连接同群体用户；网络模块度 0.751 |
| 群体识别 | 按训练集 CV 选出的逻辑回归（兴趣+网络）：测试准确率 87.34%、Macro-F1 0.7798 |
| 特征贡献 | 单用兴趣 Macro-F1=0.6047，单用网络=0.7604；联合模型主要依赖网络结构，兴趣提供增量信息 |
| 零艺人冷启动 | 测试集 35 位零艺人用户：单用兴趣全部预测为同一类、准确率 0；加入网络后提升至 71.43% |

匿名目标统一写作 G0—G17，匿名艺人写作 A编号。由于原始数据未提供映射，本项目不猜测其具体国家、语种或音乐流派。

## 数据来源与变量

- 来源页：<https://snap.stanford.edu/data/feather-lastfm-social.html>
- 引用：Rozemberczki, B., & Sarkar, R. (2020). *Characteristic Functions on Graphs: Birds of a Feather, from Statistical Descriptors to Parametric Models*. arXiv:2005.07959.
- 采集背景：公开 LastFM API 于 2020 年 3 月采集，节点为亚洲地区 LastFM 用户，边为互相关注关系。

原始数据位于 `lastfm_asia/lasftm_asia/`：

| 文件 | 字段 | 含义 |
| --- | --- | --- |
| `lastfm_asia_target.csv` | `id`, `target` | 用户编号；目标群体编码 0—17 |
| `lastfm_asia_edges.csv` | `node_1`, `node_2` | 一条无向好友边的两个端点 |
| `lastfm_asia_features.json` | 用户编号 -> 艺人编号列表 | 每位用户喜欢的匿名艺人集合 |
| `README.txt` | 数据集说明 | 原数据附带说明与引用 |

数据规模为 7,624 位用户、27,806 条无向好友边、7,842 位匿名艺人和 3,014,361 条用户—艺人关联。用户与艺人之间只有“是否喜欢”的二元关系，没有播放次数、时长、评分、流派或语种字段。

## 环境

项目在 Windows、Python 3.14.6 下测试，依赖版本见 `requirements.txt`：

```powershell
python -m pip install -r requirements.txt
```

建议使用 Python 3.11 或更高版本。代码在导入数值库前将 BLAS/OpenMP 与随机森林执行线程固定为单线程，实测完整运行约需 16 分钟；这是为了避免不同环境下临界样本预测和离散调参结果漂移。

## 运行与检查

在仓库根目录依次执行：

```powershell
# 重新生成 results/ 中的 CSV、JSON 和 figures/ 中的 6 幅图
python run_analysis.py

# 检查数据规模、群体占比、最佳模型和 6 幅图是否齐全
python -m unittest discover -s tests -v
```

运行成功的末尾会显示：

```text
[完成] 结果已写入 ...\results，图表已写入 ...\figures，总用时 ...s
```

也可直接运行 `python src/lastfm_study.py`，效果与 `python run_analysis.py` 相同。所有随机过程固定 `SEED=20261227`，包括训练/测试划分、随机非好友对与特征置换。

## 目录

```text
.
├─ lastfm_asia/lasftm_asia/       原始数据
├─ src/
│  ├─ __init__.py                 标明 src 是 Python 包
│  └─ lastfm_study.py             报告全部分析代码，含逐块中文注释
├─ results/                       14 个 CSV/JSON 结果文件
├─ figures/                       报告中的 6 幅图
├─ tests/test_artifacts.py        结果一致性与完整性检查
├─ run_analysis.py                一键运行入口
├─ requirements.txt
└─ README.md
```

## 代码阅读顺序

`src/lastfm_study.py` 用编号注释分块，建议按以下顺序检查：

1. **第 0—2 块：依赖、参数、数据类**
   - `DataValidationError`：自定义异常；
   - `LastFMAsiaData`：读取三个文件，校验编号、自环、重复边，并构造 CSR 用户—艺人矩阵与 NetworkX 无向图。
2. **第 3—4 块：工具与兴趣特征**
   - `build_user_features`：计算艺人受欢迎度、用户主流度和小众艺人占比；
   - `analyse_dataset`：输出数据概览、18 组画像和 Kruskal-Wallis 检验；
   - `analyse_group_similarity`：计算群体兴趣质心余弦相似度。
3. **第 5 块：社交关系**
   - `pair_intersections`、`similarity_scores`：计算精准交集、余弦与 Jaccard 相似度；
   - `sample_non_edges`：均匀抽取随机非好友对照；
   - `analyse_social_links`：好友/非好友比较、同群体连带、好友逻辑回归和网络位置相关。
4. **第 6 块：群体识别**
   - `build_network_features`：39 维无标签网络结构特征；
   - `make_feature_matrices`：构造兴趣、网络、联合三套特征；
   - `run_model_grid`：逻辑回归与随机森林的分层三折调参；
   - `evaluate_models`：独立测试集指标、逐类指标和混淆矩阵；
   - `modality_permutation`：打乱一整块特征，衡量模型对两类输入的依赖。
5. **第 7 块：绘图**
   - `plot_data_overview` 至 `plot_confusion` 分别对应报告图 1—图 6。
6. **第 8 块：`main` 主流程**
   - 按“读取 → 兴趣分析 → 社会关系 → 建模评估 → 保存结果”的顺序调用上述函数。

## 输出文件

| 文件 | 指标 |
| --- | --- |
| `results/summary.json` | 数据概览、群体相似度、社交分析和模型核心数字 |
| `results/group_summary.csv` | 18 个群体的规模、兴趣广度、受欢迎度、小众占比与平均度 |
| `results/interest_group_tests.csv` | 三项指标的 Kruskal-Wallis H、p 值与 ε² |
| `results/group_taste_similarity.csv` | 18×18 群体兴趣质心余弦相似度 |
| `results/similarity_comparison.csv` | 好友对与随机非好友对的余弦/Jaccard 比较 |
| `results/similarity_pairs.csv` | 实际好友与随机非好友的相似度明细 |
| `results/link_logit_model.csv` | 控制同群体与度数后的好友关系逻辑回归 |
| `results/network_position_correlations.csv` | 网络位置与兴趣指标的 Spearman 相关及 FDR q 值 |
| `results/tuning_results.csv` | 54 个交叉验证候选配置 |
| `results/zero_artist_subgroup.csv` | 零艺人用户在兴趣与联合模型中的子组表现 |
| `results/model_results.csv` | 2 种算法 × 3 种特征集的测试集指标 |
| `results/per_class_metrics_best.csv` | 最优模型各群体的精确率、召回率与 F1 |
| `results/confusion_matrix_best.csv` | 最优模型 18×18 混淆矩阵 |
| `results/modality_permutation.csv` | 联合模型两类特征块置换结果 |

## 研究边界

- 数据是 2020 年 3 月的横截面快照，同质性、好友影响和共同环境选择不能区分，结果不作因果解释。
- 艺人和群体均匿名，结论不涉及具体语种、流派或国家文化判断。
- 谱嵌入不使用标签，但由整张图计算，属于转导式评估；冷启动新用户更适合参考单用兴趣的逻辑回归结果。
- G4 只有 16 人、测试集仅 3 人，其类别指标不确定性较高。更稳健的后续工作可加入重复分层交叉验证、分层 bootstrap 与节点聚类稳健标准误。
- 好友关系逻辑回归的 12.8 万条“人—对”观测共享节点，优势比只用于描述调整后的关联方向和强度，标准误未作节点聚类校正。
