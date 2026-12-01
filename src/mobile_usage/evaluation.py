"""评价指标与配对自助法显著性检验。"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, r2_score, recall_score, roc_auc_score

from .config import SEED


def nmse(y, p):
    # NMSE = sqrt(SSE / SST)，原始量纲
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()))


def clf_row(stage, desc, ytr, oof, yte, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {'阶段': stage, '改进内容': desc, '训练集CV_准确率': accuracy_score(ytr, (oof >= thr).astype(int)),
            '训练集CV_AUC': roc_auc_score(ytr, oof), '测试集_准确率': accuracy_score(yte, pred),
            '测试集_召回率': recall_score(yte, pred), '测试集_F1': f1_score(yte, pred), '测试集_AUC': roc_auc_score(yte, prob)}


def reg_row(stage, desc, ytr, oof, yte, pred):
    return {'阶段': stage, '改进内容': desc, '训练集CV_NMSE': nmse(ytr, oof), '测试集_NMSE': nmse(yte, pred),
            '测试集_R2': r2_score(yte, pred)}


def best_threshold(y_true, score):
    # 在 OOF 得分的分位点上选取准确率最高的分类阈值
    grid = np.unique(np.quantile(score, np.linspace(0.01, 0.99, 197)))
    acc = [accuracy_score(y_true, (score >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(acc))])


def set_prf(label, pred, n_true_total):
    tp, n_pred = int((label & pred).sum()), int(pred.sum())
    precision, recall = tp / max(n_pred, 1), tp / max(n_true_total, 1)
    return precision, recall, 2 * precision * recall / max(precision + recall, 1e-12)


def category_metrics(g):
    """单个类别的测试集指标：模型与“沿用前15天”规则对比。"""
    return pd.Series({
        '后15天使用率': g['use'].mean(),
        '准确率_模型': accuracy_score(g['use'], g['use_pred']), '准确率_规则': accuracy_score(g['use'], g['persist_use']),
        'AUC_模型': roc_auc_score(g['use'], g['use_prob']) if g['use'].nunique() > 1 else np.nan,
        'F1_模型': f1_score(g['use'], g['use_pred']), 'F1_规则': f1_score(g['use'], g['persist_use']),
        'NMSE_模型': nmse(g['effective_daily_duration'], g['effective_daily_duration_pred']),
        'NMSE_规则': nmse(g['effective_daily_duration'], g['persist_eff'])})


def set_metrics(df, pred_col):
    """把每个用户预测的 20 类使用集合与真实集合对比：Jaccard 相似度、完全命中率、人均预测类别数。"""
    use, pred = df['use'].astype(bool), df[pred_col].astype(bool)
    g = pd.DataFrame({'user_id': df['user_id'], 'inter': use & pred, 'union': use | pred, 'diff': use != pred,
                      'n_pred': pred}).groupby('user_id').sum()
    jaccard = np.where(g['union'] > 0, g['inter'] / g['union'].clip(lower=1), 1.0)
    return {'Jaccard相似度': jaccard.mean(), '完全命中率': (g['diff'] == 0).mean(), '人均预测类别数': g['n_pred'].mean()}


# ---- 配对自助法：每个指标写成“样本权重 → 指标值”的函数，两种方法共用同一组权重 ----

def acc_fn(y, pred):
    hit = (np.asarray(y) == np.asarray(pred)).astype(float)
    return lambda w: (w * hit).sum() / w.sum()


def auc_fn(y, score):
    # 只排序一次并合并并列得分，之后每次抽样用 bincount 计算加权 AUC
    order = np.argsort(np.asarray(score), kind='mergesort')
    s, pos = np.asarray(score)[order], np.asarray(y)[order].astype(bool)
    grp = np.concatenate([[0], np.cumsum(s[1:] != s[:-1])])

    def f(w):
        w = w[order]
        wp, wn = np.bincount(grp, w * pos), np.bincount(grp, w * ~pos)
        return (wp * (np.cumsum(wn) - 0.5 * wn)).sum() / (wp.sum() * wn.sum())
    return f


def nmse_fn(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)

    def f(w):
        mean_w = (w * y).sum() / w.sum()
        return np.sqrt((w * (y - p) ** 2).sum() / (w * (y - mean_w) ** 2).sum())
    return f


def mean_fn(v):
    v = np.asarray(v, float)
    return lambda w: (w * v).sum() / w.sum()


def f1_fn(tp, n_pred, n_true):
    # 集合 F1 = 2·TP / (预测数 + 真实数)，按用户加权汇总
    tp, size = np.asarray(tp, float), np.asarray(n_pred + n_true, float)
    return lambda w: 2 * (w * tp).sum() / (w * size).sum()


def paired_bootstrap(fa, fb, groups, n_boot=1000, seed=SEED, higher_better=True):
    """按 groups（用户）做配对 Poisson 自助法：同一用户的全部行共享 Poisson(1) 权重，取差值的 2.5%/97.5% 分位数。"""
    uniq, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        w = rng.poisson(1.0, len(uniq)).astype(float)[inv]
        diffs[k] = fa(w) - fb(w)
    ones = np.ones(len(inv))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    better, worse = (lo > 0, hi < 0) if higher_better else (hi < 0, lo > 0)
    return {'A 指标值': fa(ones), 'B 指标值': fb(ones), '差值(A−B)': fa(ones) - fb(ones), '95%CI下限': lo, '95%CI上限': hi,
            '结论': '显著提升' if better else ('显著下降' if worse else '差异不显著')}
