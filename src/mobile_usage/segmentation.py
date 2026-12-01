"""用户分群：K-means 用户分层（AIPL）、分层画像与分层流转。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler

from .config import PERIODS, SEED

FEATS3 = ['duration', 'up_flow', 'down_flow']
FEATS7 = FEATS3 + ['usage_count', 'avg_duration', 'avg_up_flow', 'avg_down_flow']
SIL_SAMPLE = 10000  # 轮廓系数的抽样数
AIPL_NAMES = ['A 认知（浅度用户）', 'I 兴趣（轻度用户）', 'P 使用（中度用户）', 'L 忠诚（重度用户）']
OFFLINE_NAME = '离线用户（零流量）'


def cluster_features(sessions, users=None):
    """按用户汇总常用 APP 会话：总时长、上下行流量、使用次数及次均值。"""
    f = sessions.groupby('user_id').agg(duration=('duration', 'sum'), up_flow=('up_flow', 'sum'),
                                        down_flow=('down_flow', 'sum'), usage_count=('duration', 'size'))
    if users is not None:
        f = f.reindex(users, fill_value=0)
    for col in FEATS3:
        f[f'avg_{col}'] = f[col] / f['usage_count'].clip(lower=1)
    return f


def is_offline(feats):
    # 常用 APP 上下行流量全为 0：只使用离线 APP 的用户
    return (feats['up_flow'] + feats['down_flow']).to_numpy() == 0


def scale_features(online):
    """log1p 变换缓解长尾，再 Min-Max 归一化到 [0, 1]。"""
    scaler = MinMaxScaler().fit(np.log1p(online[FEATS7]))
    scaled = pd.DataFrame(scaler.transform(np.log1p(online[FEATS7])), columns=FEATS7, index=online.index)
    return scaler, scaled


def find_knee(x, y):
    # Kneedle：归一化 SSE 曲线上偏离首尾连线最远的点
    x, y = np.asarray(x, float), np.asarray(y, float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    return int(np.argmax((1 - xn) - yn))


def k_selection(X, k_range=range(2, 11), seed=SEED):
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        rows.append({'K': k, 'SSE': km.inertia_,
                     '轮廓系数': silhouette_score(X, km.labels_, sample_size=min(SIL_SAMPLE, len(X)), random_state=seed),
                     'CH指数': calinski_harabasz_score(X, km.labels_), 'DB指数': davies_bouldin_score(X, km.labels_)})
    df_k = pd.DataFrame(rows)
    return df_k, int(df_k['K'].iloc[find_knee(df_k['K'], df_k['SSE'])])


def order_by_mean(labels, values):
    # 簇号映射：按簇内 values 的均值升序重排为 0..K-1
    order = pd.Series(values).groupby(labels).mean().sort_values().index
    return {old: new for new, old in enumerate(order)}


@dataclass
class TierModel:
    """沿用拟合好的变换与聚类中心给用户归层：在线用户为 1..K（按总时长均值升序），离线用户为 0。"""
    scaler: MinMaxScaler
    kmeans: KMeans
    tier_map: dict

    @property
    def k(self):
        return self.kmeans.n_clusters

    def train_labels(self):
        return pd.Series(self.kmeans.labels_).map(self.tier_map).to_numpy()

    def assign(self, feats):
        online = ~is_offline(feats)
        tier = np.zeros(len(feats), int)
        X = self.scaler.transform(np.log1p(feats.loc[online, FEATS7]))[:, :len(FEATS3)]
        tier[online] = pd.Series(self.kmeans.predict(X)).map(self.tier_map).to_numpy() + 1
        return pd.Series(tier, index=feats.index)


def fit_tiers(scaler, X, durations, k):
    kmeans = KMeans(n_clusters=k, n_init=20, max_iter=1000, tol=1e-6, random_state=0).fit(X)
    return TierModel(scaler, kmeans, order_by_mean(kmeans.labels_, durations))


def period_tiers(sessions, users, model, scale=2):
    """给一个观测期的用户归层：使用量按 scale 折算为 30 天口径（次均指标不变），沿用 30 天拟合的变换与聚类中心。"""
    f = cluster_features(sessions, users)
    f[FEATS3 + ['usage_count']] *= scale
    return model.assign(f)


def cluster_quality(X, labels, seed=SEED):
    return {'轮廓系数': silhouette_score(X, labels, sample_size=min(SIL_SAMPLE, len(X)), random_state=seed),
            'CH指数': calinski_harabasz_score(X, labels), 'DB指数': davies_bouldin_score(X, labels),
            '最大簇占比': pd.Series(labels).value_counts(normalize=True).max()}


def stability_ari(X, labels, k, n_rounds=10, frac=0.8, seed=SEED):
    """在子样本上重复聚类，用调整兰德指数（ARI）衡量划分的稳定性。"""
    rng = np.random.default_rng(seed)
    aris = []
    for b in range(n_rounds):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        aris.append(adjusted_rand_score(labels[idx], KMeans(n_clusters=k, n_init=10, random_state=b).fit(X[idx]).labels_))
    return np.array(aris)


def tier_names(k):
    return [OFFLINE_NAME] + (AIPL_NAMES if k == 4 else [f'活跃度等级 {i + 1}' for i in range(k)])


def segment_profile(sessions, catalog, segments, feats, names, n_days=30):
    """各层 20 类 APP 的时长结构、4 个时段的使用分布、总流量与使用次数。"""
    class_dur = (sessions.assign(app_class=sessions['app_id'].map(catalog.cls_map))
                 .groupby(['user_id', 'app_class'])['duration'].sum().unstack(fill_value=0)
                 .reindex(columns=catalog.classes, fill_value=0))
    period_dur = (sessions.groupby(['user_id', 'start_period'])['duration'].sum().unstack(fill_value=0)
                  .reindex(columns=range(4), fill_value=0))
    period_dur.columns = PERIODS
    stat = segments.rename('cluster').to_frame().join(class_dur).join(period_dur)
    stat['总流量'] = feats['up_flow'] + feats['down_flow']
    stat['使用次数'] = feats['usage_count']
    stat = stat.fillna(0)
    grp = stat.groupby('cluster')
    cls_sum = grp[catalog.classes].sum()
    class_share = cls_sum.div(cls_sum.sum(axis=1), axis=0)
    period_share = grp[PERIODS].sum().div(grp[PERIODS].sum().sum(axis=1), axis=0)
    overall_period = stat[PERIODS].sum() / stat[PERIODS].sum().sum()
    profile = pd.DataFrame({
        '用户分层': grp.size().index.map(dict(enumerate(names))),
        '用户数': grp.size(),
        '用户占比': grp.size() / len(stat),
        '日均使用时长(分钟)': cls_sum.sum(axis=1) / grp.size() / n_days / 60,
        '人均总流量': grp['总流量'].mean(),
        '人均使用次数': grp['使用次数'].mean(),
        'Top4 APP类别(时长占比)': [', '.join(f'{c}({v:.0%})' for c, v in row.nlargest(4).items())
                              for _, row in class_share.iterrows()],
        '相对活跃时段': (period_share / overall_period).idxmax(axis=1),
    })
    return profile, class_share, period_share


def tier_flow(tier_p1, tier_p2, names):
    """分层流转矩阵（行：前 15 天分层，列：后 15 天分层）及其按行归一化的流转率。"""
    label = dict(enumerate(names))
    flow = (pd.crosstab(tier_p1.map(label), tier_p2.map(label))
            .reindex(index=names, columns=names, fill_value=0))
    flow.index.name, flow.columns.name = '前15天', '后15天'
    return flow, flow.div(flow.sum(1).clip(lower=1), axis=0)


def flow_summary(tier_p1, tier_p2):
    both = (tier_p1 > 0) & (tier_p2 > 0)
    return {'两个时段都在线': int(both.sum()), '保持': (tier_p1 == tier_p2)[both].mean(),
            '升级': (tier_p2 > tier_p1)[both].mean(), '降级': (tier_p2 < tier_p1)[both].mean(),
            '在线转离线': int(((tier_p1 > 0) & (tier_p2 == 0)).sum())}
