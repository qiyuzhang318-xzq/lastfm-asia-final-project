"""LastFM Asia 课程项目：从原始数据到统计结果、图表和模型评估。

这个文件就是报告中全部分析内容的实现，阅读顺序与报告一致：

1. ``LastFMAsiaData`` 读取并校验用户、好友边、用户—艺人数据；
2. ``build_user_features`` 与 ``analyse_dataset`` 分析兴趣特征及群体差异；
3. ``analyse_group_similarity`` 比较不同群体的兴趣质心；
4. ``analyse_social_links`` 检验兴趣相似度、好友边与网络位置的关系；
5. ``build_network_features`` 至 ``modality_permutation`` 完成群体识别；
6. ``main`` 按顺序调用上述函数并保存 results/ 与 figures/。

在项目根目录运行：

    python run_analysis.py

所有随机过程固定 SEED，并固定单线程数值路径；完整运行实测约需 16 分钟。
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 第 0 块：导入依赖
# 标准库负责文件、JSON、时间和类型；第三方库负责矩阵、统计、网络和画图。
# ---------------------------------------------------------------------------
import os
# 固定底层线性代数线程数，避免不同机器的并行归约顺序改变少数临界样本预测。
# 必须在导入 numpy / scipy / sklearn 之前设置。
for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import csv
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LogNorm
from scipy import sparse, stats
from scipy.sparse.linalg import eigsh
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 第 1 块：路径与全局参数
# 修改数据位置、随机种子、负样本数或置换次数时，只需要改这里。
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
# 原始数据沿用课程压缩包目录名 lasftm_asia（注意原目录名本身含拼写 lasftm）。
DATA_DIR = ROOT / "lastfm_asia" / "lasftm_asia"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
SEED = 20261227          # 固定训练/测试划分、负样本与置换的随机种子
N_NEGATIVE_PAIRS = 100_000  # 从非边中均匀抽取的对照好友对数量
N_PERMUTATIONS = 10      # 打乱一整块特征后重复评估的次数

# 统一图表配色；只影响外观，不影响统计结果。
COLORS = {
    "navy": "#1F4E79",
    "blue": "#4C78A8",
    "teal": "#2A9D8F",
    "orange": "#E76F51",
    "gold": "#E9C46A",
    "gray": "#7F8C8D",
    "light": "#D9E6F2",
}


# ---------------------------------------------------------------------------
# 第 2 块：数据校验异常与数据类
# 把“读取 + 校验 + 编码”封装成类，避免主流程反复处理原始文件。
# ---------------------------------------------------------------------------
class DataValidationError(ValueError):
    """原始文件缺失、格式错误或关系不一致时抛出的自定义异常。"""


class LastFMAsiaData:
    """保存 LastFM Asia 数据，并将三种原始文件转换成统一的节点编号表示。"""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        # 先建立空状态；只有 load() 校验成功后才真正填入数据。
        self.data_dir = Path(data_dir)
        self.targets = np.empty(0, dtype=int)
        self.edges = np.empty((0, 2), dtype=int)
        self.features: dict[int, list[int]] = {}
        self.artist_ids: list[int] = []
        self.artist_index: dict[int, int] = {}
        self.artist_matrix: sparse.csr_matrix | None = None
        self.graph = nx.Graph()

    def load(self) -> "LastFMAsiaData":
        """读取三个原始文件；任何会破坏用户编号对齐的问题都立即报错。"""
        # 2.1 定位并读取 target、边缘列表、用户—艺人 JSON。
        target_path = self.data_dir / "lastfm_asia_target.csv"
        edge_path = self.data_dir / "lastfm_asia_edges.csv"
        feature_path = self.data_dir / "lastfm_asia_features.json"
        try:
            targets = self._read_targets(target_path)
            edges = self._read_edges(edge_path)
            features = self._read_features(feature_path)
        except (OSError, json.JSONDecodeError, csv.Error) as exc:
            raise DataValidationError(f"原始数据读取失败：{exc}") from exc

        # 2.2 校验用户编号：目标与特征必须都是 0..7623 的同一批节点。
        node_count = len(targets)
        expected_nodes = set(range(node_count))
        if node_count == 0 or set(features) != expected_nodes:
            raise DataValidationError("用户编号不连续，或特征与目标文件的用户集合不一致。")
        if edges.size and (edges.min() < 0 or edges.max() >= node_count):
            raise DataValidationError("好友边包含越界用户编号。")
        if np.any(edges[:, 0] == edges[:, 1]):
            raise DataValidationError("好友边包含自环。")

        # 2.3 无向边统一写成 (较小节点, 较大节点)，再合并方向相反的重复边。
        canonical_edges = np.sort(edges, axis=1)
        canonical_edges = np.unique(canonical_edges, axis=0)
        duplicate_count = len(edges) - len(canonical_edges)
        if duplicate_count:
            warnings.warn(f"已合并 {duplicate_count} 条重复的无向好友边。", stacklevel=2)

        # 2.4 收集全部匿名艺人，建立“原始艺人编号 -> 矩阵列号”的映射。
        artist_ids = sorted({artist for artists in features.values() for artist in artists})
        if not artist_ids:
            raise DataValidationError("用户特征为空，未找到任何艺人编号。")
        artist_index = {artist: column for column, artist in enumerate(artist_ids)}
        # 2.5 把每个用户的艺人列表展开成 COO 三元组，再生成压缩稀疏行矩阵。
        # 矩阵元素为 1 表示“喜欢”，不是播放次数；0 表示未观察到喜欢。
        rows: list[int] = []
        cols: list[int] = []
        for user in range(node_count):
            artists = features[user]
            if len(artists) != len(set(artists)):
                raise DataValidationError(f"用户 {user} 的艺人列表存在重复值。")
            rows.extend([user] * len(artists))
            cols.extend(artist_index[artist] for artist in artists)
        matrix = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float64), (rows, cols)),
            shape=(node_count, len(artist_ids)),
        )

        # 2.6 同步构建无向 NetworkX 图，供度数、PageRank、聚类等计算使用。
        graph = nx.Graph()
        graph.add_nodes_from(range(node_count))
        graph.add_edges_from(map(tuple, canonical_edges.tolist()))
        if graph.number_of_edges() != len(canonical_edges):
            raise DataValidationError("无向好友图构建后边数与校验结果不一致。")

        # 2.7 所有校验通过后一次性写回对象属性，供后续函数调用。
        self.targets = targets
        self.edges = canonical_edges
        self.features = features
        self.artist_ids = artist_ids
        self.artist_index = artist_index
        self.artist_matrix = matrix
        self.graph = graph
        self.duplicate_count = duplicate_count
        return self

    @staticmethod
    def _read_targets(path: Path) -> np.ndarray:
        """读取 id,target，要求 id 从 0 连续且与行顺序完全一致。"""
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows or set(rows[0]) != {"id", "target"}:
            raise DataValidationError("target 文件字段必须为 id 与 target。")
        ids = np.array([int(row["id"]) for row in rows])
        if not np.array_equal(ids, np.arange(len(rows))):
            raise DataValidationError("target 文件的用户编号必须从 0 连续排列。")
        return np.array([int(row["target"]) for row in rows], dtype=int)

    @staticmethod
    def _read_edges(path: Path) -> np.ndarray:
        """读取 node_1,node_2，并转为形状为 (边数, 2) 的整数数组。"""
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["node_1", "node_2"]:
                raise DataValidationError("edges 文件字段必须为 node_1 与 node_2。")
            return np.array(
                [(int(row["node_1"]), int(row["node_2"])) for row in reader],
                dtype=int,
            ).reshape(-1, 2)

    @staticmethod
    def _read_features(path: Path) -> dict[int, list[int]]:
        """JSON 的键在文件里是字符串，这里统一转换成整数用户编号。"""
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {int(node): [int(artist) for artist in artists] for node, artists in raw.items()}


# ---------------------------------------------------------------------------
# 第 3 块：通用工具（目录、绘图风格、多重检验校正）
# ---------------------------------------------------------------------------
def ensure_directories() -> None:
    """创建结果目录；已存在时不会删除旧文件。"""
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)


def configure_plotting() -> None:
    """统一中文字体、坐标轴和图形背景，避免中文显示成方框。"""
    mpl.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei"],
            "font.family": "sans-serif",
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, filename: str) -> None:
    """用 220 DPI 保存并关闭图形，防止批量绘图时内存持续增长。"""
    fig.savefig(FIGURES_DIR / filename, dpi=220, bbox_inches="tight")
    plt.close(fig)


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    """计算 Benjamini-Hochberg FDR 校正后的 q 值。

    报告共做了 12 项“网络位置 × 兴趣指标”相关检验。直接看原始 p 值会
    放大假阳性风险；本函数先把 p 值排序，再按排名缩放并做单调化处理。
    """
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0, 1)
    return result


# ---------------------------------------------------------------------------
# 第 4 块：兴趣特征分析
# ---------------------------------------------------------------------------
def build_user_features(data: LastFMAsiaData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算艺人受欢迎度，以及每位用户的主流度和 niche 占比。

    返回：
    - artist_popularity：每个艺人被多少用户喜欢；
    - mainstream：用户喜欢艺人的平均受欢迎度；零艺人用户记为 NaN；
    - niche_share：用户喜欢艺人中处于受欢迎度下四分位的比例。
    """
    matrix = data.artist_matrix
    if matrix is None:
        raise RuntimeError("必须先调用 load()。")
    # 4.1 列求和得到 p_a；以全体艺人 p_a 的 25% 分位定义“小众艺人”。
    artist_popularity = np.asarray(matrix.sum(axis=0)).ravel()
    popularity_threshold = float(np.quantile(artist_popularity, 0.25))
    niche_mask = artist_popularity <= popularity_threshold
    # 4.2 CSR 的 indptr 相邻差就是每行非零元素数，即兴趣广度 B(u)。
    breadth = np.diff(matrix.indptr)
    mainstream = np.full(len(breadth), np.nan, dtype=float)
    niche_share = np.full(len(breadth), np.nan, dtype=float)
    # 4.3 对 173 位零艺人用户不执行 0/0 除法，保持缺失值 NaN。
    has_artists = breadth > 0
    mainstream[has_artists] = (
        np.asarray(matrix[has_artists].multiply(artist_popularity).sum(axis=1)).ravel()
        / breadth[has_artists]
    )
    niche_share[has_artists] = (
        np.asarray(matrix[has_artists][:, niche_mask].sum(axis=1)).ravel()
        / breadth[has_artists]
    )
    return artist_popularity, mainstream, niche_share


def analyse_dataset(
    data: LastFMAsiaData,
    artist_popularity: np.ndarray,
    mainstream: np.ndarray,
    niche_share: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """生成数据概览、18 组画像，并对三项兴趣指标做 Kruskal-Wallis 检验。

    输出两个对象给主流程：
    - profile/字典：写入 summary.json；
    - group_summary/列表：写入 group_summary.csv 并供图 2 使用。
    """
    # 4.4 基础规模：节点、边、密度、连通性、度数与艺人长尾信息。
    matrix = data.artist_matrix
    breadth = np.diff(matrix.indptr)
    degree = np.array([data.graph.degree(node) for node in range(len(data.targets))])
    targets = data.targets
    groups = sorted(np.unique(targets).tolist())
    profile = {
        "nodes": int(len(targets)),
        "edges": int(data.graph.number_of_edges()),
        "density": float(nx.density(data.graph)),
        "connected_components": int(nx.number_connected_components(data.graph)),
        "transitivity": float(nx.transitivity(data.graph)),
        "average_clustering": float(nx.average_clustering(data.graph)),
        "average_degree": float(degree.mean()),
        "median_degree": float(np.median(degree)),
        "max_degree": int(degree.max()),
        "unique_artists": int(matrix.shape[1]),
        "likes": int(matrix.nnz),
        "likes_per_user_mean": float(breadth.mean()),
        "likes_per_user_std": float(breadth.std(ddof=1)),
        "likes_per_user_median": float(np.median(breadth)),
        "likes_per_user_min": int(breadth.min()),
        "likes_per_user_max": int(breadth.max()),
        "users_without_artists": int((breadth == 0).sum()),
        "artist_popularity_min": int(artist_popularity.min()),
        "artist_popularity_median": float(np.median(artist_popularity)),
        "artist_popularity_mean": float(artist_popularity.mean()),
        "artist_popularity_max": int(artist_popularity.max()),
        "top_artist_id": int(data.artist_ids[int(np.argmax(artist_popularity))]),
        "top_artist_users": int(artist_popularity.max()),
        "top_10_artist_incidence_share": float(
            np.sort(artist_popularity)[-10:].sum() / artist_popularity.sum()
        ),
        "niche_popularity_threshold": float(np.quantile(artist_popularity, 0.25)),
        "class_count": int(len(groups)),
        "largest_group": f"G{int(np.bincount(targets).argmax())}",
        "largest_group_share": float(np.bincount(targets).max() / len(targets)),
        "smallest_group": f"G{int(np.bincount(targets).argmin())}",
        "smallest_group_size": int(np.bincount(targets).min()),
        "duplicate_undirected_edges_removed": int(data.duplicate_count),
    }

    # 4.5 按目标标签逐组计算样本量、兴趣广度、主流度、小众占比和平均度。
    group_summary = []
    for group in groups:
        mask = targets == group
        group_summary.append(
            {
                "group": f"G{group}",
                "n": int(mask.sum()),
                "share": float(mask.mean()),
                "breadth_mean": float(breadth[mask].mean()),
                "breadth_std": float(breadth[mask].std(ddof=1)),
                "breadth_median": float(np.median(breadth[mask])),
                "artist_popularity_mean": float(np.nanmean(mainstream[mask])),
                "niche_share_mean": float(np.nanmean(niche_share[mask])),
                "degree_mean": float(degree[mask].mean()),
            }
        )
    write_csv(RESULTS_DIR / "group_summary.csv", group_summary)

    # 4.6 对每个兴趣指标分别做 Kruskal-Wallis 检验，并计算效应量 ε²。
    # 主流度/小众占比先去掉零艺人用户的 NaN，避免检验结果变成 NaN。
    test_rows = []
    for variable, values in [
        ("兴趣广度（艺人数量）", breadth),
        ("艺人平均受欢迎度", mainstream),
        ("小众艺人占比", niche_share),
    ]:
        samples = [values[targets == group] for group in groups]
        samples = [sample[np.isfinite(sample)] for sample in samples]
        statistic, p_value = stats.kruskal(*samples)
        valid_count = sum(len(sample) for sample in samples)
        epsilon_squared = max(
            0.0, (statistic - len(groups) + 1) / (valid_count - len(groups))
        )
        test_rows.append(
            {
                "variable": variable,
                "kruskal_h": float(statistic),
                "p_value": float(p_value),
                "epsilon_squared": float(epsilon_squared),
            }
        )
    write_csv(RESULTS_DIR / "interest_group_tests.csv", test_rows)

    return profile, group_summary


def analyse_group_similarity(data: LastFMAsiaData) -> dict[str, Any]:
    """计算 18 个群体兴趣质心的余弦相似度矩阵。

    质心 = 组内用户在各艺人列上的平均喜欢比例。先 L2 归一化再两两点积，
    得到图 3 热图；同时返回最相似/最不相似群体及非对角平均值。
    """
    # 4.7 逐组构造质心；稀疏矩阵 mean 后转成普通一维向量。
    matrix = data.artist_matrix
    targets = data.targets
    groups = sorted(np.unique(targets).tolist())
    centroids = []
    for group in groups:
        centroid = np.asarray(matrix[targets == group].mean(axis=0)).ravel()
        centroid = centroid / np.linalg.norm(centroid)
        centroids.append(centroid)
    centroids = np.vstack(centroids)
    similarity = centroids @ centroids.T

    # 4.8 保存带群体名的 18×18 相似度表，并提取对角线外的极值。
    labels = [f"G{group}" for group in groups]
    rows = []
    for i, label_i in enumerate(labels):
        row = {"group": label_i}
        row.update({label_j: float(similarity[i, j]) for j, label_j in enumerate(labels)})
        rows.append(row)
    write_csv(RESULTS_DIR / "group_taste_similarity.csv", rows)

    pair_values = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            pair_values.append((similarity[i, j], labels[i], labels[j]))
    pair_values.sort()
    return {
        "least_similar_pair": [pair_values[0][1], pair_values[0][2]],
        "least_similar_cosine": float(pair_values[0][0]),
        "most_similar_pair": [pair_values[-1][1], pair_values[-1][2]],
        "most_similar_cosine": float(pair_values[-1][0]),
        "mean_off_diagonal_cosine": float(
            (similarity.sum() - np.trace(similarity)) / (len(groups) * (len(groups) - 1))
        ),
    }


# ---------------------------------------------------------------------------
# 第 5 块：兴趣相似度与社交关系分析
# ---------------------------------------------------------------------------
def pair_intersections(
    matrix: sparse.csr_matrix, left: np.ndarray, right: np.ndarray
) -> np.ndarray:
    """对两组对齐的用户编号，逐个求其艺人集合交集大小。"""
    # CSR 每行 indices 已排序，intersect1d(assume_unique=True) 只计共同艺人。
    result = np.empty(len(left), dtype=np.int32)
    indptr, indices = matrix.indptr, matrix.indices
    for position, (i, j) in enumerate(zip(left.tolist(), right.tolist())):
        row_i = indices[indptr[i] : indptr[i + 1]]
        row_j = indices[indptr[j] : indptr[j + 1]]
        result[position] = np.intersect1d(row_i, row_j, assume_unique=True).size
    return result


def similarity_scores(
    matrix: sparse.csr_matrix, left: np.ndarray, right: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """根据交集大小计算二元余弦相似度和 Jaccard 相似度。

    余弦 = |A∩B| / sqrt(|A||B|)；Jaccard = |A∩B| / |A∪B|。
    只要一方兴趣广度为 0，两种相似度都通过 where 参数安全地记为 0。
    """
    inter = pair_intersections(matrix, left, right)
    breadth = np.diff(matrix.indptr)
    left_size = breadth[left]
    right_size = breadth[right]
    denominator = np.sqrt(left_size * right_size)
    cosine = np.divide(inter, denominator, out=np.zeros(len(inter), dtype=float), where=denominator > 0)
    union = left_size + right_size - inter
    jaccard = np.divide(inter, union, out=np.zeros(len(inter), dtype=float), where=union > 0)
    return np.asarray(cosine, dtype=float), np.asarray(jaccard, dtype=float)


def sample_non_edges(graph: nx.Graph, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """均匀抽取指定数量的不同非好友对。

    不构造约 2,900 万条全部非边，而是生成随机节点对并用编码集合去重；
    同时排除自环和图中已经存在的边。
    """
    n_nodes = graph.number_of_nodes()
    existing = {
        min(u, v) * n_nodes + max(u, v)
        for u, v in graph.edges()
    }
    chosen: set[int] = set()
    result: list[tuple[int, int]] = []
    while len(result) < n_samples:
        batch_size = max(1000, int((n_samples - len(result)) * 1.3))
        left = rng.integers(0, n_nodes, size=batch_size)
        right = rng.integers(0, n_nodes, size=batch_size)
        for u, v in zip(left.tolist(), right.tolist()):
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            code = a * n_nodes + b
            if code in existing or code in chosen:
                continue
            chosen.add(code)
            result.append((a, b))
            if len(result) == n_samples:
                break
    return np.asarray(result, dtype=int)


def analyse_social_links(
    data: LastFMAsiaData,
    breadth: np.ndarray,
    mainstream: np.ndarray,
    niche_share: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """完成兴趣相似度、同群体连带和网络位置相关的全部检验。

    处理顺序：
    1. 对 27,806 条好友边和 100,000 条随机非边计算相似度并比较；
    2. 计算同群体边占比、度数加权随机基准和网络模块度；
    3. 拟合“是否好友”的逻辑回归，估计控制后的相似度优势比；
    4. 计算度数、PageRank、聚类系数、三角形数与兴趣指标的 Spearman 相关。
    """
    # 5.1 计算两组相似度，并逐指标做 Mann-Whitney U 与 Cliff's delta。
    matrix = data.artist_matrix
    graph = data.graph
    rng = np.random.default_rng(SEED)
    edges = np.sort(data.edges, axis=1)
    non_edges = sample_non_edges(graph, N_NEGATIVE_PAIRS, rng)
    edge_cosine, edge_jaccard = similarity_scores(matrix, edges[:, 0], edges[:, 1])
    non_cosine, non_jaccard = similarity_scores(matrix, non_edges[:, 0], non_edges[:, 1])

    rows = []
    for name, observed, random_pairs in [
        ("余弦相似度", edge_cosine, non_cosine),
        ("Jaccard 相似度", edge_jaccard, non_jaccard),
    ]:
        u_stat, p_value = stats.mannwhitneyu(observed, random_pairs, alternative="two-sided")
        cliffs_delta = 2 * u_stat / (len(observed) * len(random_pairs)) - 1
        rows.append(
            {
                "metric": name,
                "edge_mean": float(observed.mean()),
                "edge_median": float(np.median(observed)),
                "nonedge_mean": float(random_pairs.mean()),
                "nonedge_median": float(np.median(random_pairs)),
                "mean_difference": float(observed.mean() - random_pairs.mean()),
                "mann_whitney_p": float(p_value),
                "cliffs_delta": float(cliffs_delta),
                "negative_pairs": int(len(random_pairs)),
            }
        )
    write_csv(RESULTS_DIR / "similarity_comparison.csv", rows)

    # 5.2 建立 127,806 行的好友/非好友逻辑回归数据。
    # 四个自变量：余弦相似度、同群体、两端度数之和、两端度数差绝对值。
    degree = np.array([graph.degree(node) for node in range(len(data.targets))], dtype=float)
    same_group = (data.targets[edges[:, 0]] == data.targets[edges[:, 1]]).astype(float)
    all_left = np.concatenate([edges[:, 0], non_edges[:, 0]])
    all_right = np.concatenate([edges[:, 1], non_edges[:, 1]])
    all_cosine = np.concatenate([edge_cosine, non_cosine])
    all_same = (data.targets[all_left] == data.targets[all_right]).astype(float)
    all_is_edge = np.concatenate(
        [np.ones(len(edges), dtype=int), np.zeros(len(non_edges), dtype=int)]
    )
    link_features = np.column_stack(
        [
            all_cosine,
            all_same,
            np.log1p(degree[all_left]) + np.log1p(degree[all_right]),
            np.abs(np.log1p(degree[all_left]) - np.log1p(degree[all_right])),
        ]
    )
    scaler = StandardScaler()
    link_scaled = scaler.fit_transform(link_features)
    link_model = LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")
    link_model.fit(link_scaled, all_is_edge)
    feature_names = ["余弦相似度", "同群体", "对数度数之和", "对数度数差绝对值"]
    # 逻辑变量先标准化，系数可解释为“自变量增加 1 个标准差”的 log-odds。
    # C=1e6 近似不施加 L2 惩罚，目的只是估计调整后关联。
    link_rows = []
    for index, name in enumerate(feature_names):
        per_standardized = float(link_model.coef_[0, index])
        raw_scale = float(scaler.scale_[index])
        per_raw_unit = per_standardized / raw_scale
        link_rows.append(
            {
                "term": name,
                "sample_standard_deviation": raw_scale,
                "coefficient_per_1sd": per_standardized,
                "coefficient_per_1_raw_unit": per_raw_unit,
                "odds_ratio_per_1sd": float(np.exp(per_standardized)),
                "odds_ratio_per_1_raw_unit": float(np.exp(per_raw_unit)),
                "odds_ratio_per_0.1_raw": float(
                    np.exp(per_raw_unit * 0.1)
                )
                if index == 0
                else np.nan,
            }
        )
    write_csv(RESULTS_DIR / "link_logit_model.csv", link_rows)

    # 5.3 同群体连带基准：按各群体总度数份额随机配对两个端点。
    group_degree_share = np.array(
        [
            degree[data.targets == group].sum() / degree.sum()
            for group in sorted(np.unique(data.targets))
        ]
    )
    expected_same_weighted = float(np.square(group_degree_share).sum())
    actual_same = float(same_group.mean())
    modularity = nx.community.modularity(
        graph,
        [set(np.flatnonzero(data.targets == group).tolist()) for group in np.unique(data.targets)],
        weight=None,
    )

    # 5.4 网络位置指标：度、PageRank、局部聚类系数、三角形数。
    centrality = {
        "degree": degree,
        "pagerank": np.array(
            [value for _, value in sorted(nx.pagerank(graph, alpha=0.85).items())]
        ),
        "clustering": np.array(
            [value for _, value in sorted(nx.clustering(graph).items())]
        ),
        "triangles": np.array([value for _, value in sorted(nx.triangles(graph).items())]),
    }
    # 5.5 对 4×3=12 项关系做 Spearman 秩相关，并统一做 FDR 校正。
    correlation_rows = []
    interest_metrics = {
        "兴趣广度": breadth,
        "艺人平均受欢迎度": mainstream,
        "小众艺人占比": niche_share,
    }
    for position_name, position_values in centrality.items():
        for taste_name, taste_values in interest_metrics.items():
            valid = np.isfinite(position_values) & np.isfinite(taste_values)
            rho, p_value = stats.spearmanr(
                position_values[valid], taste_values[valid]
            )
            correlation_rows.append(
                {
                    "network_position": position_name,
                    "interest_feature": taste_name,
                    "spearman_rho": float(rho),
                    "p_value": float(p_value),
                }
            )
    adjusted = bh_adjust(np.array([row["p_value"] for row in correlation_rows]))
    for row, q_value in zip(correlation_rows, adjusted):
        row["fdr_q_value"] = float(q_value)
    write_csv(RESULTS_DIR / "network_position_correlations.csv", correlation_rows)

    # 5.6 汇总供报告生成器使用的关键结果；完整系数同时写入 CSV。
    summary = {
        "similarity": rows[0],
        "jaccard": rows[1],
        "non_edges_sampled": int(len(non_edges)),
        "same_group_edge_share": actual_same,
        "same_group_random_degree_weighted": expected_same_weighted,
        "same_group_excess_percentage_points": (actual_same - expected_same_weighted) * 100,
        "group_modularity": float(modularity),
        "link_model": link_rows,
        "correlations": correlation_rows,
        "most_negative_correlation": min(correlation_rows, key=lambda x: x["spearman_rho"]),
        "most_positive_correlation": max(correlation_rows, key=lambda x: x["spearman_rho"]),
    }
    return summary, edge_cosine, non_cosine


# ---------------------------------------------------------------------------
# 第 6 块：群体识别特征构造与模型评估
# ---------------------------------------------------------------------------
def build_network_features(data: LastFMAsiaData, dimensions: int = 32) -> tuple[np.ndarray, list[str]]:
    """构造 39 维无标签网络特征。

    前 7 维为度、log 度、三角形数、聚类系数、PageRank、k-core、邻居平均度；
    后 32 维为对称归一化邻接矩阵的最大特征向量。全程不使用 target 标签，
    但特征向量由整张图计算，所以这是转导式节点分类设定。
    """
    # 6.1 逐节点计算 7 个基础图指标；返回值按节点 0..7623 排序对齐。
    graph = data.graph
    n_nodes = graph.number_of_nodes()
    nodes = range(n_nodes)
    degree = np.array([graph.degree(node) for node in nodes], dtype=float)
    triangles = np.array(
        [value for _, value in sorted(nx.triangles(graph).items())], dtype=float
    )
    clustering = np.array(
        [value for _, value in sorted(nx.clustering(graph).items())], dtype=float
    )
    pagerank = np.array(
        [value for _, value in sorted(nx.pagerank(graph, alpha=0.85).items())], dtype=float
    )
    core = np.array(
        [value for _, value in sorted(nx.core_number(graph).items())], dtype=float
    )
    neighbor_degree_mean = np.array(
        [np.mean([graph.degree(neighbor) for neighbor in graph[node]]) for node in nodes],
        dtype=float,
    )

    # 6.2 构造 D^{-1/2} A D^{-1/2}，用 eigsh 求最大的 32 个非平凡结构方向。
    adjacency = nx.to_scipy_sparse_array(graph, nodelist=list(nodes), dtype=float, format="csr")
    inv_sqrt_degree = sparse.diags(1.0 / np.sqrt(degree))
    normalized_adjacency = inv_sqrt_degree @ adjacency @ inv_sqrt_degree
    rng = np.random.default_rng(SEED)
    eigenvalues, eigenvectors = eigsh(
        normalized_adjacency,
        k=dimensions + 1,
        which="LA",
        v0=rng.normal(size=n_nodes),
        tol=1e-7,
        maxiter=3000,
    )
    order = np.argsort(eigenvalues)[::-1][:dimensions]
    spectral = eigenvectors[:, order].real
    # 特征向量整体乘 -1 不影响结构，这里固定符号便于复现和画图。
    for column in range(dimensions):
        pivot = np.argmax(np.abs(spectral[:, column]))
        if spectral[pivot, column] < 0:
            spectral[:, column] *= -1

    # 6.3 横向拼接基础指标与谱嵌入，输出稠密 float32 矩阵。
    features = np.column_stack(
        [
            degree,
            np.log1p(degree),
            triangles,
            clustering,
            pagerank,
            core,
            neighbor_degree_mean,
            spectral,
        ]
    )
    names = [
        "degree",
        "log_degree",
        "triangles",
        "clustering",
        "pagerank",
        "core_number",
        "neighbor_degree_mean",
        *[f"spectral_{index:02d}" for index in range(1, dimensions + 1)],
    ]
    if not np.isfinite(features).all():
        raise DataValidationError("网络结构特征出现非有限值。")
    return features.astype(np.float32), names


def make_feature_matrices(
    artist_matrix: sparse.csr_matrix,
    network_features: np.ndarray,
    train_indices: np.ndarray,
) -> dict[str, sparse.csr_matrix]:
    """生成报告中的三套特征矩阵：兴趣、网络、兴趣+网络。

    TF-IDF 与 StandardScaler 只在训练行上 fit，再变换全体节点，避免测试标签
    泄漏。TF-IDF 降低“几乎人人都喜欢”的艺人的权重，并做 L2 行归一化。
    """
    # 6.4 兴趣：稀疏 TF-IDF；网络：标准化后转 CSR；联合：按列横向拼接。
    transformer = TfidfTransformer(sublinear_tf=True, norm="l2", smooth_idf=True)
    transformer.fit(artist_matrix[train_indices])
    tfidf = transformer.transform(artist_matrix).astype(np.float32)
    scaler = StandardScaler()
    scaler.fit(network_features[train_indices])
    network = sparse.csr_matrix(scaler.transform(network_features).astype(np.float32))
    return {
        "兴趣特征": tfidf.tocsr(),
        "网络特征": network,
        "兴趣+网络": sparse.hstack([tfidf, network], format="csr"),
    }


def run_model_grid(
    matrices: dict[str, sparse.csr_matrix],
    train_indices: np.ndarray,
    y_train: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], Any]]:
    """对 2 种算法 × 3 种特征集做分层三折交叉验证与网格搜索。

    评分固定为 Macro-F1。每个算法/特征组合保留交叉验证最优模型，并保存
    全部候选的均值、标准差和排名；最终测试集在这里完全不参与调参。
    """
    # 6.5 搜索空间：逻辑回归 7×2=14 个候选；随机森林 2×2=4 个候选。
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    grids = {
        "逻辑回归": {
            "estimator": LogisticRegression(
                max_iter=2000, tol=1e-6, solver="lbfgs", random_state=SEED
            ),
            "param_grid": {
                "C": [0.1, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0],
                "class_weight": [None, "balanced"],
            },
        },
        "随机森林": {
            "estimator": RandomForestClassifier(
                n_estimators=180,
                max_features="sqrt",
                class_weight="balanced_subsample",
                random_state=SEED,
                # 单线程配合每个树固定种子，保证不同机器结果一致。
                n_jobs=1,
            ),
            "param_grid": {
                "max_depth": [20, None],
                "min_samples_leaf": [1, 3],
            },
        },
    }
    # 6.6 逐个算法和特征集运行 GridSearchCV；refit=True 会用最佳参数重训。
    tuning_rows: list[dict[str, Any]] = []
    fitted: dict[tuple[str, str], Any] = {}
    for model_name, spec in grids.items():
        for feature_name, matrix in matrices.items():
            started = time.time()
            search = GridSearchCV(
                spec["estimator"],
                spec["param_grid"],
                scoring="f1_macro",
                cv=cv,
                n_jobs=1,
                refit=True,
                error_score="raise",
            )
            search.fit(matrix[train_indices], y_train)
            elapsed = time.time() - started
            fitted[(model_name, feature_name)] = search.best_estimator_
            for row in search.cv_results_["params"]:
                index = next(
                    i
                    for i, candidate in enumerate(search.cv_results_["params"])
                    if candidate == row
                )
                tuning_rows.append(
                    {
                        "model": model_name,
                        "feature_set": feature_name,
                        "params": json.dumps(row, ensure_ascii=False, sort_keys=True),
                        "mean_cv_macro_f1": float(search.cv_results_["mean_test_score"][index]),
                        "std_cv_macro_f1": float(search.cv_results_["std_test_score"][index]),
                        "rank": int(search.cv_results_["rank_test_score"][index]),
                        "best_cv_macro_f1": float(search.best_score_),
                        "selected_params": json.dumps(
                            search.best_params_, ensure_ascii=False, sort_keys=True
                        ),
                        "fit_seconds": float(elapsed),
                    }
                )
            print(
                f"[调参] {model_name} | {feature_name}: CV Macro-F1="
                f"{search.best_score_:.4f}, 用时 {elapsed:.1f}s",
                flush=True,
            )
    return tuning_rows, fitted


def evaluate_models(
    matrices: dict[str, sparse.csr_matrix],
    fitted: dict[tuple[str, str], Any],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    y: np.ndarray,
    cv_scores: dict[tuple[str, str], float],
) -> tuple[list[dict[str, Any]], str, str, np.ndarray, list[dict[str, Any]]]:
    """在未参与调参的 20% 测试集上比较 6 个已训练模型。

    返回：
    - 6 行总体指标；最佳模型名称与特征集；
    - 最佳模型的行归一化混淆矩阵；
    - 最佳模型每个群体的 precision/recall/F1/support。
    """
    # 6.7 统一预测并计算准确率、平衡准确率、Macro-F1、加权 F1。
    # 最优模型只按训练集交叉验证 Macro-F1 选择，测试集只做最终确认。
    results = []
    for (model_name, feature_name), estimator in fitted.items():
        predictions = estimator.predict(matrices[feature_name][test_indices])
        results.append(
            {
                "model": model_name,
                "feature_set": feature_name,
                "cv_macro_f1": float(cv_scores[(model_name, feature_name)]),
                "accuracy": float(accuracy_score(y[test_indices], predictions)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y[test_indices], predictions)
                ),
                "macro_f1": float(f1_score(y[test_indices], predictions, average="macro")),
                "weighted_f1": float(f1_score(y[test_indices], predictions, average="weighted")),
            }
        )
    results.sort(key=lambda row: (row["cv_macro_f1"], row["macro_f1"]), reverse=True)
    write_csv(RESULTS_DIR / "model_results.csv", results)
    best = results[0]
    best_model, best_feature = best["model"], best["feature_set"]
    best_estimator = fitted[(best_model, best_feature)]
    best_predictions = best_estimator.predict(matrices[best_feature][test_indices])

    # 6.8 只对最优模型进一步生成逐类指标与 18×18 混淆矩阵。
    labels = sorted(np.unique(y).tolist())
    report = classification_report(
        y[test_indices],
        best_predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    for label in labels:
        row = report[str(label)]
        per_class_rows.append(
            {
                "group": f"G{label}",
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1-score"]),
                "support": int(row["support"]),
            }
        )
    write_csv(RESULTS_DIR / "per_class_metrics_best.csv", per_class_rows)
    matrix = confusion_matrix(y[test_indices], best_predictions, labels=labels)
    normalized = matrix / matrix.sum(axis=1, keepdims=True)
    rows = []
    for i, true_label in enumerate(labels):
        row = {"true_group": f"G{true_label}"}
        row.update(
            {f"G{predicted}": int(matrix[i, j]) for j, predicted in enumerate(labels)}
        )
        rows.append(row)
    write_csv(RESULTS_DIR / "confusion_matrix_best.csv", rows)
    return results, best_model, best_feature, normalized, per_class_rows


def modality_permutation(
    estimator: Any,
    combined: sparse.csr_matrix,
    test_indices: np.ndarray,
    y_test: np.ndarray,
    n_artist_features: int,
) -> list[dict[str, Any]]:
    """随机打乱联合模型的一整块特征，度量模型对两类输入的预测依赖。

    例如打乱兴趣块：保持每个测试样本的网络行不变，但把兴趣行随机重新配对；
    重复 10 次观察 Macro-F1 相对基线的下降。它不是可加的方差分解，只回答
    “破坏这块输入与样本的对应关系后，模型掉多少分”。
    """
    # 6.9 联合矩阵前 7,842 列为兴趣，其余 39 列为网络。
    rng = np.random.default_rng(SEED)
    X_test = combined[test_indices].tocsr()
    interest = X_test[:, :n_artist_features]
    network = X_test[:, n_artist_features:]
    baseline = f1_score(y_test, estimator.predict(X_test), average="macro")
    rows = []
    for block_name in ["兴趣特征", "网络特征"]:
        scores = []
        for _ in range(N_PERMUTATIONS):
            permutation = rng.permutation(len(test_indices))
            if block_name == "兴趣特征":
                permuted = sparse.hstack(
                    [interest[permutation], network], format="csr"
                )
            else:
                permuted = sparse.hstack(
                    [interest, network[permutation]], format="csr"
                )
            scores.append(
                float(f1_score(y_test, estimator.predict(permuted), average="macro"))
            )
        rows.append(
            {
                "permuted_block": block_name,
                "baseline_macro_f1": float(baseline),
                "permuted_macro_f1_mean": float(np.mean(scores)),
                "permuted_macro_f1_std": float(np.std(scores, ddof=1)),
                "mean_drop": float(baseline - np.mean(scores)),
                "relative_drop": float((baseline - np.mean(scores)) / baseline),
                "repeats": N_PERMUTATIONS,
            }
        )
    write_csv(RESULTS_DIR / "modality_permutation.csv", rows)
    return rows


def analyse_zero_artist_subgroup(
    data: LastFMAsiaData,
    breadth: np.ndarray,
    test_indices: np.ndarray,
    y: np.ndarray,
    matrices: dict[str, sparse.csr_matrix],
    fitted: dict[tuple[str, str], Any],
) -> dict[str, Any]:
    """检查零艺人用户在逻辑回归兴趣/联合模型中的测试表现。

    这些用户的兴趣向量完全相同且全为 0，因此单用兴趣的模型必然给出同一个
    常数预测；联合模型仍可利用其好友网络特征产生不同预测。该子组结果用于
    说明冷启动用户不能只依赖兴趣画像。
    """
    zero_indices = test_indices[breadth[test_indices] == 0]
    rows = []
    for feature_name in ("兴趣特征", "兴趣+网络"):
        estimator = fitted[("逻辑回归", feature_name)]
        predictions = estimator.predict(matrices[feature_name][zero_indices])
        predicted, counts = np.unique(predictions, return_counts=True)
        rows.append(
            {
                "model": "逻辑回归",
                "feature_set": feature_name,
                "test_users": int(len(zero_indices)),
                "unique_predictions": int(len(predicted)),
                "most_common_prediction": f"G{int(predicted[np.argmax(counts)])}",
                "most_common_share": float(counts.max() / len(predictions)),
                "accuracy": float(accuracy_score(y[zero_indices], predictions)),
                "majority_class_accuracy": float(
                    np.bincount(y[zero_indices]).max() / len(zero_indices)
                ),
            }
        )
    write_csv(RESULTS_DIR / "zero_artist_subgroup.csv", rows)
    return {"test_users": int(len(zero_indices)), "models": rows}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """用带 BOM 的 UTF-8 写 CSV，保证 Windows Excel 直接打开中文不乱码。"""
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# 第 7 块：绘图函数（图号与报告中的图 1—图 6 一一对应）
# ---------------------------------------------------------------------------
def plot_data_overview(data: LastFMAsiaData, breadth: np.ndarray) -> None:
    """图 1：群体规模、用户兴趣广度直方图、好友度直方图。"""
    # 7.1 左图：18 组水平条形图，最大群体用橙色强调。
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    group_counts = np.bincount(data.targets, minlength=18)
    labels = [f"G{index}" for index in range(len(group_counts))]
    y_positions = np.arange(len(labels))
    bar_colors = [COLORS["orange"] if count == group_counts.max() else COLORS["blue"] for count in group_counts]
    axes[0].barh(y_positions, group_counts, color=bar_colors, alpha=0.9)
    axes[0].set_yticks(y_positions, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("用户数")
    axes[0].set_title("(a) 群体规模高度不均衡")
    axes[0].grid(axis="x", alpha=0.2)
    for y, count in zip(y_positions, group_counts):
        axes[0].text(count + 25, y, str(count), va="center", fontsize=8)
    axes[0].set_xlim(0, group_counts.max() * 1.18)

    # 7.2 中图：兴趣广度分布，并标出均值与中位数。
    axes[1].hist(breadth, bins=35, color=COLORS["teal"], edgecolor="white")
    axes[1].axvline(np.mean(breadth), color=COLORS["orange"], linestyle="--", linewidth=2, label=f"均值={np.mean(breadth):.0f}")
    axes[1].axvline(np.median(breadth), color=COLORS["navy"], linestyle=":", linewidth=2, label=f"中位数={np.median(breadth):.0f}")
    axes[1].set_xlabel("每位用户喜欢的艺人数")
    axes[1].set_ylabel("用户数")
    axes[1].set_title("(b) 兴趣广度分布")
    axes[1].legend(fontsize=8)

    # 7.3 右图：好友度数分布，展示明显右偏。
    degree = np.array([data.graph.degree(node) for node in range(len(data.targets))])
    axes[2].hist(degree, bins=np.arange(0, degree.max() + 4, 4), color=COLORS["gold"], edgecolor="white")
    axes[2].axvline(np.median(degree), color=COLORS["navy"], linestyle=":", linewidth=2, label=f"中位数={np.median(degree):.0f}")
    axes[2].set_xlabel("好友数（度）")
    axes[2].set_ylabel("用户数")
    axes[2].set_title("(c) 好友网络呈右偏")
    axes[2].legend(fontsize=8)
    fig.suptitle("LastFM Asia 数据结构概览", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig01_data_overview.png")


def plot_group_profiles(group_summary: list[dict[str, Any]]) -> None:
    """图 2：把各群体的三项兴趣均值画成点图，点大小表示群体样本量。"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.3), sharey=True)
    labels = [row["group"] for row in group_summary]
    y_positions = np.arange(len(labels))
    metrics = [
        ("breadth_mean", "人均兴趣广度", COLORS["blue"]),
        ("artist_popularity_mean", "艺人平均受欢迎度", COLORS["orange"]),
        ("niche_share_mean", "小众艺人占比", COLORS["teal"]),
    ]
    for ax, (key, title, color) in zip(axes, metrics):
        values = np.array([row[key] for row in group_summary])
        sizes = np.array([row["n"] for row in group_summary])
        scatter_sizes = 35 + 110 * np.sqrt(sizes / sizes.max())
        ax.hlines(y_positions, values.min(), values, color="#D5DBDB", linewidth=1.2)
        ax.scatter(values, y_positions, s=scatter_sizes, color=color, alpha=0.88, edgecolor="white", linewidth=0.8)
        mean_value = values.mean()
        ax.axvline(mean_value, color=COLORS["gray"], linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
        ax.set_xlabel("组均值")
    axes[0].set_yticks(y_positions, labels)
    axes[0].invert_yaxis()
    fig.suptitle("各群体兴趣画像（点大小表示群体用户数，虚线为未加权群体均值）", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig02_group_profiles.png")


def plot_group_similarity() -> None:
    """图 3：读取已保存的群体质心相似度矩阵并画热图。"""
    rows = read_csv(RESULTS_DIR / "group_taste_similarity.csv")
    labels = [row["group"] for row in rows]
    matrix = np.array([[float(row[label]) for label in labels] for row in rows])
    fig, ax = plt.subplots(figsize=(9.3, 7.6))
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=max(0, matrix.min()), vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title("群体音乐兴趣质心的余弦相似度")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if matrix[i, j] > 0.72 else "#24323D")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("余弦相似度")
    fig.tight_layout()
    save_figure(fig, "fig03_group_taste_similarity.png")


def plot_similarity_and_network(
    data: LastFMAsiaData,
    breadth: np.ndarray,
    edge_cosine: np.ndarray,
    non_cosine: np.ndarray,
    network_correlations: list[dict[str, Any]],
) -> None:
    """图 4：好友/非好友相似度分布，以及度数与兴趣广度的六边形密度图。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    upper = min(0.65, float(np.quantile(np.concatenate([edge_cosine, non_cosine]), 0.995)))
    bins = np.linspace(0, upper, 45)
    axes[0].hist(non_cosine, bins=bins, density=True, alpha=0.55, color=COLORS["gray"], label="随机非好友对（抽样）")
    axes[0].hist(edge_cosine, bins=bins, density=True, alpha=0.62, color=COLORS["orange"], label="实际好友对")
    axes[0].axvline(edge_cosine.mean(), color=COLORS["orange"], linestyle="--", linewidth=2)
    axes[0].axvline(non_cosine.mean(), color=COLORS["gray"], linestyle="--", linewidth=2)
    axes[0].set_xlabel("音乐兴趣余弦相似度")
    axes[0].set_ylabel("概率密度")
    axes[0].set_title("(a) 好友对具有更高的兴趣相似度")
    axes[0].legend()

    degree = np.array([data.graph.degree(node) for node in range(len(data.targets))])
    correlation = next(
        row
        for row in network_correlations
        if row["network_position"] == "degree" and row["interest_feature"] == "兴趣广度"
    )
    hexbin = axes[1].hexbin(degree, breadth, gridsize=28, cmap="viridis", norm=LogNorm(), mincnt=1)
    axes[1].set_xlabel("好友数（度）")
    axes[1].set_ylabel("兴趣广度（喜欢的艺人数）")
    axes[1].set_title(f"(b) 度与兴趣广度：Spearman ρ={correlation['spearman_rho']:.3f}")
    colorbar = fig.colorbar(hexbin, ax=axes[1], pad=0.02)
    colorbar.set_label("用户数（对数刻度）")
    fig.tight_layout()
    save_figure(fig, "fig04_similarity_network.png")


def plot_model_results(results: list[dict[str, Any]]) -> None:
    """图 5：2 种算法 × 3 种特征集的测试集 Macro-F1 分组柱状图。"""
    model_order = ["逻辑回归", "随机森林"]
    feature_order = ["兴趣特征", "网络特征", "兴趣+网络"]
    colors = [COLORS["blue"], COLORS["teal"], COLORS["orange"]]
    x = np.arange(len(model_order))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10.5, 5.3))
    for offset, feature, color in zip([-width, 0, width], feature_order, colors):
        values = [
            next(row["macro_f1"] for row in results if row["model"] == model and row["feature_set"] == feature)
            for model in model_order
        ]
        bars = ax.bar(x + offset, values, width, label=feature, color=color, alpha=0.9)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, model_order)
    ax.set_ylim(0, min(1.0, max(row["macro_f1"] for row in results) + 0.12))
    ax.set_ylabel("测试集 Macro-F1")
    ax.set_title("不同算法与特征组合的群体识别性能")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    save_figure(fig, "fig05_model_comparison.png")


def plot_confusion(normalized: np.ndarray) -> None:
    """图 6：最优模型按真实群体行归一化后的混淆矩阵。"""
    labels = [f"G{i}" for i in range(normalized.shape[0])]
    fig, ax = plt.subplots(figsize=(10.4, 8.2))
    image = ax.imshow(normalized, cmap="magma_r", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("预测群体")
    ax.set_ylabel("真实群体")
    ax.set_title("最优模型在测试集上的行归一化混淆矩阵")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("各真实群体的预测比例（召回视角）")
    fig.tight_layout()
    save_figure(fig, "fig06_confusion_best.png")


def read_csv(path: Path) -> list[dict[str, str]]:
    """读取 UTF-8 BOM CSV，返回字符串字典列表。"""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def clean_for_json(value: Any) -> Any:
    """递归把 numpy 数值转成原生类型；NaN/Inf 转成 None 以生成合法 JSON。"""
    if isinstance(value, dict):
        return {str(key): clean_for_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_for_json(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def main() -> None:
    """主流程：严格按“读取 → 探索 → 关系 → 建模 → 保存”顺序执行。"""
    # 8.1 初始化目录、字体和计时器，然后读取原始数据。
    ensure_directories()
    configure_plotting()
    started = time.time()
    data = LastFMAsiaData().load()
    # 8.2 兴趣特征、群体概览、组间检验和群体质心相似度。
    artist_popularity, mainstream, niche_share = build_user_features(data)
    breadth = np.diff(data.artist_matrix.indptr)
    profile, group_summary = analyse_dataset(
        data, artist_popularity, mainstream, niche_share
    )
    # 8.3 好友/非好友相似度、同群体连带、逻辑回归与网络位置相关。
    group_similarity = analyse_group_similarity(data)
    social_summary, edge_cosine, non_cosine = analyse_social_links(
        data, breadth, mainstream, niche_share
    )

    # 8.4 先生成图 1—图 4；它们只依赖探索与关系分析结果。
    plot_data_overview(data, breadth)
    plot_group_profiles(group_summary)
    plot_group_similarity()
    plot_similarity_and_network(
        data, breadth, edge_cosine, non_cosine, social_summary["correlations"]
    )

    # 8.5 分层划分 80% 训练、20% 测试；测试集在调参阶段不参与。
    y = data.targets
    all_indices = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        all_indices, test_size=0.20, stratify=y, random_state=SEED
    )
    # 8.6 构造三套特征矩阵，对所有算法/特征组合调参并在测试集评估。
    network_features, network_names = build_network_features(data)
    matrices = make_feature_matrices(data.artist_matrix, network_features, train_indices)
    tuning_rows, fitted = run_model_grid(matrices, train_indices, y[train_indices])
    write_csv(RESULTS_DIR / "tuning_results.csv", tuning_rows)
    cv_scores = {
        (row["model"], row["feature_set"]): float(row["best_cv_macro_f1"])
        for row in tuning_rows
        if row["rank"] == 1
    }
    results, best_model, best_feature, normalized_cm, per_class = evaluate_models(
        matrices, fitted, train_indices, test_indices, y, cv_scores
    )
    # 8.7 生成图 5（模型比较）和图 6（最佳模型混淆矩阵）。
    plot_model_results(results)
    plot_confusion(normalized_cm)

    # 8.8 用最佳算法族的联合模型做两类特征块置换，衡量预测依赖。
    best_estimator = fitted[(best_model, "兴趣+网络")]
    permutation_rows = modality_permutation(
        best_estimator,
        matrices["兴趣+网络"],
        test_indices,
        y[test_indices],
        data.artist_matrix.shape[1],
    )
    zero_subgroup = analyse_zero_artist_subgroup(
        data, breadth, test_indices, y, matrices, fitted
    )

    # 8.9 保存相似度原始对照值，供复核分布或重新画图。
    paired_rows = []
    for i in range(len(edge_cosine)):
        paired_rows.append(
            {"relation": "好友", "cosine": float(edge_cosine[i])}
        )
    for i in range(len(non_cosine)):
        paired_rows.append(
            {"relation": "随机非好友", "cosine": float(non_cosine[i])}
        )
    write_csv(RESULTS_DIR / "similarity_pairs.csv", paired_rows)

    # 8.10 汇总所有关键数字到 summary.json，作为报告与测试的唯一数据源。
    best_result = results[0]
    majority_class = int(np.bincount(y[test_indices]).argmax())
    baseline_predictions = np.full(len(test_indices), majority_class, dtype=int)
    baseline_accuracy = float(accuracy_score(y[test_indices], baseline_predictions))
    baseline_macro_f1 = float(
        f1_score(y[test_indices], baseline_predictions, average="macro")
    )
    summary = {
        "profile": profile,
        "group_similarity": group_similarity,
        "social": social_summary,
        "model": {
            "seed": SEED,
            "train_size": int(len(train_indices)),
            "test_size": int(len(test_indices)),
            "test_share": 0.20,
            "cv_folds": 3,
            "best_model": best_model,
            "best_feature_set": best_feature,
            "best_result": best_result,
            "model_results": results,
            "modality_permutation": permutation_rows,
            "zero_artist_subgroup": zero_subgroup,
            "majority_class_baseline": f"G{majority_class}",
            "accuracy_baseline_most_frequent": baseline_accuracy,
            "macro_f1_baseline_most_frequent": baseline_macro_f1,
            "tuning_candidate_count": len(tuning_rows),
            "selection_rule": "highest training-set CV Macro-F1; test set only for final confirmation",
            "rf_tuning_trees": 180,
            "rf_final_trees": 180,
            "network_feature_count": len(network_names),
            "artist_feature_count": int(data.artist_matrix.shape[1]),
        },
        "runtime_seconds": time.time() - started,
    }
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(clean_for_json(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[完成] 结果已写入 {RESULTS_DIR}，图表已写入 {FIGURES_DIR}，"
        f"总用时 {time.time() - started:.1f}s；运行测试：python -m unittest discover -s tests -v"
    )


if __name__ == "__main__":
    # 直接运行本文件时执行完整流程；被其他脚本 import 时只提供函数和类。
    main()
