"""特征选择：TreeSHAP 重要性排序与去冗余，按分组交叉验证得分确定特征集合。"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import roc_auc_score

from .config import SEED
from .evaluation import nmse
from .modeling import iter_folds, lgb_model

K_GRID = [5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80]


def shap_importance(X, y, task, sample=5000, seed=SEED):
    """LightGBM + TreeSHAP：返回各特征的平均 |SHAP| 以及抽样行的 SHAP 值（供蜂群图使用）。"""
    import shap

    model = (LGBMClassifier if task == 'clf' else LGBMRegressor)(
        n_estimators=400, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=seed, verbose=-1, n_jobs=-1).fit(X, y)
    Xs = X.sample(min(sample, len(X)), random_state=seed)
    sv = shap.TreeExplainer(model).shap_values(Xs)
    sv = np.asarray(sv[-1] if isinstance(sv, list) else sv)
    if sv.ndim == 3:
        sv = sv[..., -1]
    return pd.Series(np.abs(sv).mean(0), index=X.columns), sv, Xs


def rank_nonredundant(importance, corr, threshold=0.95):
    """按重要性从高到低依次入选，跳过与已入选特征 Spearman |ρ| 超过阈值的冗余特征。"""
    kept = []
    for f in importance.sort_values(ascending=False).index:
        if importance[f] > 0 and all(abs(corr.loc[f, k]) < threshold for k in kept):
            kept.append(f)
    return kept


def selection_curve(X, y, task, fold, corr, max_k):
    """候选特征集合：SHAP 排序（去冗余）的前 k 个特征（k 取自 K_GRID），以及全部特征，按分组交叉验证比较。
    每折的排序只用该折训练部分重新计算，验证折的标签不参与排序。分类看 AUC，回归看 NMSE。"""
    folds = list(iter_folds(fold))
    ranked = [rank_nonredundant(shap_importance(X.iloc[tr], y.iloc[tr], task)[0], corr) for tr, _ in folds]
    m = min([len(r) for r in ranked] + [max_k])
    rows = []
    for k in [k for k in K_GRID if k <= m] + [None]:
        oof = np.zeros(len(y))
        for (tr, va), rk in zip(folds, ranked):
            cols = list(X.columns) if k is None else rk[:k]
            model = lgb_model(task).fit(X.iloc[tr][cols], y.iloc[tr])
            oof[va] = model.predict_proba(X.iloc[va][cols])[:, 1] if task == 'clf' else model.predict(X.iloc[va][cols])
        rows.append({'特征集': '全部特征' if k is None else f'SHAP 前 {k}', '特征数': X.shape[1] if k is None else k,
                     '得分': roc_auc_score(y, oof) if task == 'clf' else nmse(y, oof)})
    return pd.DataFrame(rows)


def best_feature_set(curve, ranked, columns, task):
    """取交叉验证得分最优的特征集合（候选按特征数升序排列，得分相同时取特征更少者）；
    入选特征取调参子集全体上的 SHAP 排序前 k 个。"""
    i = curve['得分'].idxmax() if task == 'clf' else curve['得分'].idxmin()
    name, k = curve.loc[i, '特征集'], int(curve.loc[i, '特征数'])
    return name, list(columns) if name == '全部特征' else ranked[:k]
