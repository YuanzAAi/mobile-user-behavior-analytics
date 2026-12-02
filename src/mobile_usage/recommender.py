"""APP 推荐：多路召回（热门 / 个人历史 / ItemKNN / PureSVD / EASE）+ LightGBM 排序。"""
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

from .config import SEED
from .evaluation import set_prf
from .features import window_sessions

TOPK, N_CAND, BLOCK = 10, 50, 2048
DISC = 1 / np.log2(np.arange(2, TOPK + 2))
SCORE_MODELS = ['ItemKNN', 'PureSVD', 'EASE']
RETRIEVERS = ['Popularity'] + SCORE_MODELS
UC_FEATS = ['c_days', 'c_share_duration', 'c_eff_daily', 'c_recency']
U_FEATS = ['u_days', 'u_duration_sum', 'u_napps']
RANK_FEATS_A = ([f'{n}_{t}' for n in SCORE_MODELS for t in ('score', 'rank')]
                + ['in_history', 'hist_days', 'hist_duration', 'hist_count', 'hist_recency',
                   'item_pop', 'item_pop_recent5', 'item_growth', 'item_cat'] + UC_FEATS + U_FEATS + ['u_n_items'])
RANK_FEATS_B = [f for f in RANK_FEATS_A if f != 'in_history' and not f.startswith('hist_')]
TASK_NAMES = {'A': 'A. 具体 APP 使用预测', 'B': 'B. 新 APP 推荐'}
RANKER_NAME = 'LightGBM 排序（多路召回）'


@dataclass
class ItemSpace:
    """users：参与推荐的用户编码（升序）；items：物品池 APP（升序）；item_cat：物品的类别编码。"""
    users: np.ndarray
    items: np.ndarray
    item_cat: np.ndarray
    n_classes: int


def build_item_space(df, day_lo, day_hi, users, catalog, min_users=10):
    """物品池：历史窗口内使用用户数超过 min_users 的常用 APP（只限定候选范围，不进入任何特征）。"""
    d = window_sessions(df, day_lo, day_hi, completed=True)
    app_users = d.loc[d['app_id'].isin(catalog.ids), ['user_id', 'app_id']].drop_duplicates().groupby('app_id').size()
    items = np.sort(app_users.index[app_users > min_users].to_numpy())
    return ItemSpace(users, items, catalog.cls_code.reindex(items).to_numpy(), catalog.n_classes)


def interactions(df, day_lo, day_hi, space, completed=True):
    """隐式反馈矩阵：交互强度为用户使用该 APP 的天数（log1p）；同时返回 用户×APP 的历史统计。
    completed 见 features.window_sessions：作为历史取 True，作为标准答案取 False。"""
    d = window_sessions(df, day_lo, day_hi, completed)
    d = d[d['user_id'].isin(space.users) & d['app_id'].isin(space.items)]
    g = pd.DataFrame({'u': np.searchsorted(space.users, d['user_id'].to_numpy()),
                      'i': np.searchsorted(space.items, d['app_id'].to_numpy()),
                      'day': d['start_day'].to_numpy() - day_lo,
                      'duration': d['duration'].to_numpy(float)})
    agg = g.groupby(['u', 'i']).agg(days=('day', 'nunique'), duration=('duration', 'sum'),
                                    count=('day', 'size'), last=('day', 'max')).reset_index()
    agg['recency'] = (day_hi - day_lo) - agg['last']
    X = sparse.csr_matrix((np.log1p(agg['days'].to_numpy()).astype(np.float32), (agg['u'], agg['i'])),
                          shape=(len(space.users), len(space.items)))
    return X, agg.drop(columns='last')


# ---- 召回模型 ----

class Popularity:
    def fit(self, X):
        self.pop = np.asarray((X > 0).sum(0)).ravel().astype(np.float32)
        return self

    def score(self, Xb):
        return np.tile(self.pop, (Xb.shape[0], 1))

    def n_params(self):
        return self.pop.size


class History:
    # 按历史使用天数排序，热度只用于打破平局
    def fit(self, X):
        self.pop = Popularity().fit(X).pop / max(X.shape[0], 1)
        return self

    def score(self, Xb):
        return Xb.toarray() + 1e-3 * self.pop

    def n_params(self):
        return self.pop.size


class ItemKNN:
    def __init__(self, k=100):
        self.k = k

    def fit(self, X):
        G = (X.T @ X).toarray()
        norm = np.sqrt(np.diag(G)) + 1e-9
        S = G / norm[:, None] / norm[None, :]
        np.fill_diagonal(S, 0)
        k = min(self.k, S.shape[0] - 1)
        rows = np.argpartition(-S, k, axis=0)[:k]  # 每个目标 APP 只保留最相似的 k 个 APP
        cols = np.broadcast_to(np.arange(S.shape[1]), rows.shape)
        self.S = sparse.csr_matrix((S[rows, cols].ravel(), (rows.ravel(), cols.ravel())), shape=S.shape, dtype=np.float32)
        return self

    def score(self, Xb):
        return (Xb @ self.S).toarray()

    def n_params(self):
        return self.S.nnz


class PureSVD:
    def __init__(self, k=64):
        self.k = k

    def fit(self, X):
        _, self.s, Vt = randomized_svd(X, n_components=self.k, n_iter=5, random_state=SEED)
        self.V = Vt.T.astype(np.float32)
        return self

    def score(self, Xb):
        return np.asarray(Xb @ self.V) @ self.V.T

    def n_params(self):
        return self.V.size


class EASE:
    # 闭式解的线性自编码器：B = I − P·diag(1/diag(P))，P = (XᵀX + λI)⁻¹
    def __init__(self, lam=500.0):
        self.lam = lam

    def fit(self, X):
        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = P / -np.diag(P)
        np.fill_diagonal(B, 0)
        self.B = B.astype(np.float32)
        return self

    def score(self, Xb):
        return np.asarray(Xb @ self.B)

    def n_params(self):
        return self.B.size


RECALL_GRID = {'ItemKNN': (ItemKNN, [50, 100, 200, 400]), 'PureSVD': (PureSVD, [32, 64, 128, 256]),
               'EASE': (EASE, [50.0, 200.0, 500.0, 1000.0, 3000.0])}


# ---- 评价 ----

def topk_items(scores, k=TOPK):
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, top, 1), axis=1)
    return np.take_along_axis(top, order, 1)


def ranking_metrics(hit, n_true):
    # ndcg_u：逐用户 NDCG（无标准答案的用户为 NaN），供配对检验与分层统计
    ok = n_true > 0
    ndcg_u = np.full(len(n_true), np.nan)
    hit, n_true = hit[ok], n_true[ok].astype(np.int64)
    idcg = np.cumsum(DISC)[np.minimum(n_true, TOPK) - 1]
    ndcg_u[ok] = (hit * DISC).sum(1) / idcg
    return {'Recall@10': (hit.sum(1) / n_true).mean(), 'NDCG@10': ndcg_u[ok].mean(),
            'HitRate@10': hit.any(1).mean(), 'Precision@10': hit.sum(1).mean() / TOPK, '评估用户数': int(ok.sum()),
            'ndcg_u': ndcg_u}


def evaluate_model(model, users, task, X, Y, n_items):
    """任务 A：全部 APP 参与排序；任务 B：排除历史用过的 APP，只评估新 APP。"""
    hits, n_true, recs = [], [], []
    for s in range(0, len(users), BLOCK):
        b = users[s:s + BLOCK]
        Xb = X[b]
        sc = model.score(Xb)
        target = Y[b].toarray() > 0
        if task == 'B':
            hist = Xb.toarray() > 0
            sc[hist] = -np.inf
            target &= ~hist
        top = topk_items(sc)
        hits.append(np.take_along_axis(target, top, 1))
        n_true.append(target.sum(1))
        recs.append(top)
    res = ranking_metrics(np.vstack(hits), np.concatenate(n_true))
    res['覆盖率'] = len(np.unique(np.vstack(recs))) / n_items
    return res


def tune_recall(X, Y, val_users, n_items):
    """在验证用户上以新 APP 推荐（任务 B）的 NDCG@10 为目标选择各召回模型的超参数。"""
    rows = []
    for name, (cls, values) in RECALL_GRID.items():
        for v in values:
            res = evaluate_model(cls(v).fit(X), val_users, 'B', X, Y, n_items)
            rows.append({'模型': name, '超参数': v, 'NDCG@10': res['NDCG@10'], 'Recall@10': res['Recall@10']})
    df = pd.DataFrame(rows)
    best = {name: values[int(np.argmax(df.loc[df['模型'] == name, 'NDCG@10'].to_numpy()))]
            for name, (_, values) in RECALL_GRID.items()}
    return df, best


def fit_recall(X, best):
    models = {'Popularity': Popularity().fit(X), 'History': History().fit(X)}
    for name, (cls, _) in RECALL_GRID.items():
        models[name] = cls(best[name]).fit(X)
    return models


# ---- 候选集与排序 ----

def item_stats(agg, space):
    n_items = len(space.items)
    pop = np.bincount(agg['i'], minlength=n_items)
    recent = np.bincount(agg.loc[agg['recency'] < 5, 'i'], minlength=n_items)
    return pd.DataFrame({'item_pop': pop, 'item_pop_recent5': recent, 'item_growth': recent / np.maximum(pop, 1),
                         'item_cat': space.item_cat})


def build_candidates(users, X, agg, ctab, models, space, window_days, Y=None):
    """候选 = 历史用过的 APP ∪ 每路召回的前 N_CAND 个新 APP；ctab 为同一历史窗口的 用户×类别 特征表。"""
    n_items, n_cls = len(space.items), space.n_classes
    parts = []
    for s in range(0, len(users), BLOCK):
        b = users[s:s + BLOCK]
        Xb = X[b]
        hist = Xb.toarray() > 0
        scores = {n: models[n].score(Xb) for n in RETRIEVERS}
        cand = hist.copy()
        for sc in scores.values():
            top = np.argpartition(np.where(hist, np.inf, -sc), N_CAND, axis=1)[:, :N_CAND]
            np.put_along_axis(cand, top, True, axis=1)
        r, i = np.nonzero(cand)
        part = {'u': b[r].astype(np.int32), 'i': i.astype(np.int32), 'in_history': hist[r, i].astype(np.int8)}
        for n in SCORE_MODELS:
            sc = scores[n]
            rank = np.empty(sc.shape, np.int32)
            np.put_along_axis(rank, np.argsort(-sc, axis=1), np.arange(sc.shape[1], dtype=np.int32)[None, :], axis=1)
            part[f'{n}_score'] = sc[r, i].astype(np.float32)
            part[f'{n}_rank'] = rank[r, i]
        if Y is not None:
            part['label'] = (Y[b].toarray() > 0)[r, i].astype(np.int8)
        parts.append(pd.DataFrame(part))
    cand = pd.concat(parts, ignore_index=True)
    u, i = cand['u'].to_numpy(np.int64), cand['i'].to_numpy(np.int64)
    hist_stats = agg.set_index(agg['u'].to_numpy(np.int64) * n_items + agg['i'].to_numpy(np.int64))
    key = u * n_items + i
    for col, fill in [('days', 0), ('duration', 0), ('count', 0), ('recency', window_days)]:
        cand[f'hist_{col}'] = hist_stats[col].reindex(key).fillna(fill).to_numpy(np.float32)
    ist = item_stats(agg, space)
    for col in ist.columns:
        cand[col] = ist[col].to_numpy()[i]
    row = u * n_cls + space.item_cat[i]
    for col in UC_FEATS:
        cand[col] = ctab[col].to_numpy()[row]
    for col in U_FEATS:
        cand[col] = ctab[col].to_numpy()[u * n_cls]
    cand['u_n_items'] = np.asarray((X > 0).sum(1)).ravel()[u]
    return cand


def train_ranker(c, feats, fit_users, val_users, quick=False, seed=SEED):
    """LightGBM 二分类预测“下一窗口是否使用”，早停在验证用户上确定。"""
    fit, val = c['u'].isin(fit_users), c['u'].isin(val_users)
    model = LGBMClassifier(n_estimators=300 if quick else 3000, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=-1)
    model.fit(c.loc[fit, feats], c.loc[fit, 'label'], eval_set=[(c.loc[val, feats], c.loc[val, 'label'])],
              eval_metric='auc', callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def top_by_user(c, score, k):
    top = c.assign(score=score).sort_values(['u', 'score'], ascending=[True, False])
    top['rank'] = top.groupby('u').cumcount() + 1
    return top[top['rank'] <= k]


def evaluate_ranker(c, prob, users, Ymat, n_items):
    top = top_by_user(c[['u', 'i', 'label']], prob, TOPK)
    hit = np.zeros((len(users), TOPK), bool)
    hit[np.searchsorted(users, top['u'].to_numpy()), top['rank'].to_numpy() - 1] = top['label'].to_numpy() > 0
    res = ranking_metrics(hit, np.asarray(Ymat[users].sum(1)).ravel())
    res['覆盖率'] = top['i'].nunique() / n_items
    return res


def set_threshold(label, prob, n_true_total, quantiles=np.linspace(0.5, 0.995, 100)):
    """在验证用户上按预测集合的 F1 选取概率阈值。"""
    grid = np.unique(np.quantile(prob, quantiles))
    return float(grid[np.argmax([set_prf(label, prob >= t, n_true_total)[2] for t in grid])])


def lgb_n_params(model):
    # 全部树的分裂阈值与叶子值（节点数）
    return sum(2 * t['num_leaves'] - 1 for t in model.booster_.dump_model()['tree_info'])


def recommend_new(cand, ranker, feats, exclude_agg, n_items, k=TOPK):
    """排除历史窗口内用过的 APP 与 exclude_agg 中的 用户×APP，按排序模型得分为每个用户取前 k 个。"""
    used = exclude_agg['u'].to_numpy(np.int64) * n_items + exclude_agg['i'].to_numpy(np.int64)
    key = cand['u'].to_numpy(np.int64) * n_items + cand['i'].to_numpy(np.int64)
    cand = cand[(cand['in_history'] == 0) & ~np.isin(key, used)]
    return top_by_user(cand, ranker.predict_proba(cand[feats])[:, 1], k)
