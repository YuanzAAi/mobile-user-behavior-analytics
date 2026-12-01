"""人群圈选（新增 / 流失）与分层运营策略。"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TARGET_SHARES = [0.05, 0.1, 0.2]
# 层内目标数或评估用户数不足时，提升度与 NDCG 的波动过大，不予报告
MIN_TARGETS = 30
MIN_EVAL_USERS = 30


def targeting_rows(y, score, shares=TARGET_SHARES):
    """按得分从高到低圈选前 q 比例：命中率、提升度（命中率 / 基础比例）与目标捕获率。"""
    y = np.asarray(y)
    hits = np.cumsum(y[np.argsort(-np.asarray(score), kind='mergesort')])
    rows = []
    for q in shares:
        n = int(np.ceil(q * len(y)))
        rows.append({'圈选比例': q, '圈选数': n, '命中率': hits[n - 1] / n, '提升度': hits[n - 1] / n / y.mean(),
                     '目标捕获率': hits[n - 1] / hits[-1]})
    return rows, hits


def targeting_table(groups):
    """groups：{人群: (掩码, 目标, 得分)}，返回圈选评价表与累积增益曲线。"""
    lift_rows, gain_curves = [], {}
    for name, (mask, y, score) in groups.items():
        rows, hits = targeting_rows(y[mask], score[mask])
        lift_rows += [{'人群': name, '用户×类别数': int(mask.sum()), '基础比例': y[mask].mean(),
                       '组内AUC': roc_auc_score(y[mask], score[mask]), **r} for r in rows]
        gain_curves[name] = (np.arange(1, mask.sum() + 1) / mask.sum(), hits / hits[-1])
    return pd.DataFrame(lift_rows), gain_curves


def top10_lift(mask, y, score, min_targets=MIN_TARGETS):
    if y[mask].sum() < min_targets:
        return np.nan
    return targeting_rows(y[mask], score[mask], [0.1])[0][0]['提升度']


def group_mean(values, mask, min_count=MIN_EVAL_USERS):
    ok = mask & ~np.isnan(values)
    return values[ok].mean() if ok.sum() >= min_count else np.nan


def tier_action(t, up, down, top_tier):
    if t == 0:
        return '唤醒：以新 APP 推荐触达，观察是否转为联网使用'
    if t == top_tier:
        return '留存：按流失圈选定向召回，守住最高层'
    if down > up:
        return '防降级：降级率高于升级率，优先按流失圈选定向召回'
    return '促升级：升级率高于降级率，优先新增圈选与新 APP 推荐'
