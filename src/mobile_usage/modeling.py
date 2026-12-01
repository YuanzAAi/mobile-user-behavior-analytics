"""按用户分组的交叉验证、Optuna 调参、零膨胀（hurdle）模型与集成学习。"""
import json
import queue
import subprocess
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from .config import SEED
from .evaluation import best_threshold, crossfit_threshold_pred, nmse


def detect_gpus():
    try:
        out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return []
    return [i for i, line in enumerate(out.splitlines()) if line.startswith('GPU')]


# ---- 按用户分组的交叉验证 ----

def fold_ids(row_users, n_splits, seed=SEED):
    # 按用户分折：同一用户的 20 行总落在同一折
    uniq, inv = np.unique(row_users, return_inverse=True)
    return (np.random.default_rng(seed).permutation(len(uniq)) % n_splits)[inv]


def iter_folds(fold):
    for k in np.unique(fold):
        yield np.where(fold != k)[0], np.where(fold == k)[0]


@dataclass
class CVPlan:
    """训练用户分为两部分：调参子集用于特征选择与 Optuna 调参（3 折）；其余用户为选择集，
    阈值、集成成员与最终模型只按选择集的 OOF 预测选择。全部训练行做 5 折 OOF。"""
    fold5: np.ndarray
    tune_idx: np.ndarray
    fold3_tune: np.ndarray
    select_idx: np.ndarray


def make_cv_plan(row_users, train_users, tune_size=9000, seed=SEED):
    size = min(tune_size, len(train_users) // 3)
    tune_users = np.random.default_rng(seed).choice(train_users, size=size, replace=False)
    in_tune = np.isin(row_users, tune_users)
    tune_idx = np.where(in_tune)[0]
    return CVPlan(fold_ids(row_users, 5, seed), tune_idx, fold_ids(row_users[tune_idx], 3, seed), np.where(~in_tune)[0])


def lgb_model(task):
    return (LGBMClassifier if task == 'clf' else LGBMRegressor)(random_state=SEED, verbose=-1, n_jobs=-1)


def lgb_oof(X, y, task, fold):
    oof = np.zeros(len(y))
    for tr, va in iter_folds(fold):
        m = lgb_model(task).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1] if task == 'clf' else m.predict(X.iloc[va])
    return oof


def lgb_eval(Xtr, ytr, Xte, task, fold):
    """默认参数的 LightGBM：训练集分组 OOF 预测与测试集预测，用于消融实验。"""
    m = lgb_model(task).fit(Xtr, ytr)
    return lgb_oof(Xtr, ytr, task, fold), (m.predict_proba(Xte)[:, 1] if task == 'clf' else m.predict(Xte))


# ---- 模型定义与 Optuna 搜索空间 ----

def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def scaled(est):
    # 线性模型在 Pipeline 内做带符号 log1p 变换 + 标准化，变换只在训练折上拟合
    return make_pipeline(FunctionTransformer(signed_log1p), StandardScaler(), est)


def xgb_device(gpu):
    return 'cpu' if gpu is None else f'cuda:{gpu}'


def cat_device(gpu):
    return {} if gpu is None else {'task_type': 'GPU', 'devices': str(gpu)}


LGB_FIXED = dict(subsample_freq=1, random_state=SEED, verbose=-1, n_jobs=-1)
XGB_FIXED = dict(tree_method='hist', random_state=SEED, n_jobs=-1)
CAT_FIXED = dict(random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=-1)


def lgb_space_common(trial):
    return {'n_estimators': trial.suggest_int('n_estimators', 200, 1500, log=True),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 8, 255, log=True),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 500, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 30, log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True)}


def xgb_space_common(trial):
    return {'n_estimators': trial.suggest_int('n_estimators', 200, 1500, log=True),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'min_child_weight': trial.suggest_float('min_child_weight', 1, 50, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 30, log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True)}


def cat_space_common(trial):
    return {'iterations': trial.suggest_int('iterations', 300, 1500, log=True),
            'learning_rate': trial.suggest_float('learning_rate', 0.02, 0.2, log=True),
            'depth': trial.suggest_int('depth', 4, 8),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 30, log=True)}


def xgb_reg_space(trial):
    p = xgb_space_common(trial)
    p['objective'] = trial.suggest_categorical('objective', ['reg:squarederror', 'reg:tweedie'])
    if p['objective'] == 'reg:tweedie':
        p['tweedie_variance_power'] = trial.suggest_float('tweedie_variance_power', 1.05, 1.95)
    return p


def lgb_reg_space(trial):
    p = lgb_space_common(trial)
    p['objective'] = trial.suggest_categorical('objective', ['regression', 'tweedie'])
    if p['objective'] == 'tweedie':
        p['tweedie_variance_power'] = trial.suggest_float('tweedie_variance_power', 1.05, 1.95)
    return p


def cat_reg_space(trial):
    p = cat_space_common(trial)
    p['loss'] = trial.suggest_categorical('loss', ['RMSE', 'Tweedie'])
    if p['loss'] == 'Tweedie':
        p['variance_power'] = trial.suggest_float('variance_power', 1.05, 1.95)
    return p


def cat_reg_params(p):
    p = dict(p)
    loss, vp = p.pop('loss', 'RMSE'), p.pop('variance_power', None)
    return {**p, 'loss_function': loss if vp is None else f'Tweedie:variance_power={vp}'}


def hurdle_space(trial):
    p = lgb_space_common(trial)
    p['objective'] = trial.suggest_categorical('objective', ['regression', 'gamma', 'tweedie'])
    return p


class HurdleRegressor(BaseEstimator, RegressorMixin):
    """两阶段 hurdle 模型：E[y] = P(使用) × E[y | 使用]，第二阶段只在使用者上拟合时长。"""

    def __init__(self, clf, reg, clf_cols, reg_cols):
        self.clf, self.reg, self.clf_cols, self.reg_cols = clf, reg, clf_cols, reg_cols

    def fit(self, X, y):
        y = np.asarray(y, float)
        pos = y > 0
        self.clf_ = clone(self.clf).fit(X[self.clf_cols], pos.astype(int))
        self.reg_ = clone(self.reg).fit(X.loc[pos, self.reg_cols], y[pos])
        return self

    def predict(self, X):
        return self.clf_.predict_proba(X[self.clf_cols])[:, 1] * np.maximum(self.reg_.predict(X[self.reg_cols]), 0)


def classifier_specs():
    return {
        'Logistic Regression': dict(
            build=lambda p, g=None: scaled(LogisticRegression(C=p.get('C', 1.0), max_iter=3000)),
            space=lambda t: {'C': t.suggest_float('C', 1e-3, 1e2, log=True)}, budget=(20, 150), default={'C': 1.0}),
        'XGBoost': dict(
            build=lambda p, g=None: XGBClassifier(device=xgb_device(g), **XGB_FIXED, **p), space=xgb_space_common,
            budget=(60, 600), gpu=True),
        'LightGBM': dict(
            build=lambda p, g=None: LGBMClassifier(**LGB_FIXED, **p), space=lgb_space_common, budget=(50, 700)),
        'CatBoost': dict(
            build=lambda p, g=None: CatBoostClassifier(**CAT_FIXED, **cat_device(g), **p), space=cat_space_common,
            budget=(30, 600), gpu=True),
    }


def regressor_specs(hurdle_clf_params, feats_clf, feats_reg):
    """hurdle 模型的第一阶段复用分类任务调好的 LightGBM 参数。"""
    return {
        'Ridge Regression': dict(
            build=lambda p, g=None: scaled(Ridge(alpha=p.get('alpha', 1.0))),
            space=lambda t: {'alpha': t.suggest_float('alpha', 1e-2, 1e4, log=True)}, budget=(25, 100),
            default={'alpha': 1.0}),
        'XGBoost Regression': dict(
            build=lambda p, g=None: XGBRegressor(device=xgb_device(g), **XGB_FIXED, **p), space=xgb_reg_space,
            budget=(60, 600), gpu=True),
        'LightGBM Regression': dict(
            build=lambda p, g=None: LGBMRegressor(**LGB_FIXED, **p), space=lgb_reg_space, budget=(50, 700)),
        'CatBoost Regression': dict(
            build=lambda p, g=None: CatBoostRegressor(**CAT_FIXED, **cat_device(g), **cat_reg_params(p)),
            space=cat_reg_space, budget=(30, 600), gpu=True),
        'Two-Stage Hurdle': dict(
            build=lambda p, g=None: HurdleRegressor(LGBMClassifier(**LGB_FIXED, **hurdle_clf_params),
                                                    LGBMRegressor(**LGB_FIXED, **p), feats_clf, feats_reg),
            space=hurdle_space, budget=(30, 600), cols=list(dict.fromkeys(feats_clf + feats_reg))),
    }


# ---- 调参与评估 ----

def predict_out(model, X, task):
    # 时长非负：回归预测截断到 0 以上
    return model.predict_proba(X)[:, 1] if task == 'clf' else np.maximum(model.predict(X), 0)


def cv_score(y, pred, task):
    return roc_auc_score(y, pred) if task == 'clf' else -nmse(y, pred)


def run_cv(spec, params, X, y, task, fold, gpu=None):
    oof = np.zeros(len(y))
    for tr, va in iter_folds(fold):
        model = spec['build'](params, gpu).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = predict_out(model, X.iloc[va], task)
    return oof


def run_pairwise_cv(spec, params, X, y, task, fold, rows, gpu=None):
    """Stacking 的嵌套评估用：每对折 (j, k) 用其余折训练一次模型。inner[k] 中第 j 折的预测来自
    不含 j、k 两折的模型；只预测 rows（选择集）中的行，其余位置为 NaN。"""
    ks = np.unique(fold)
    keep = np.zeros(len(y), bool)
    keep[rows] = True
    inner = np.full((ks.max() + 1, len(y)), np.nan, dtype=np.float32)
    for a, j in enumerate(ks):
        for k in ks[a + 1:]:
            tr = (fold != j) & (fold != k)
            model = spec['build'](params, gpu).fit(X.iloc[tr], y.iloc[tr])
            for p, q in [(j, k), (k, j)]:
                idx = np.where((fold == p) & keep)[0]
                inner[q, idx] = predict_out(model, X.iloc[idx], task)
    return inner


class Tuner:
    """Optuna（TPE）调参：每个模型给定试验次数与时间预算，支持 GPU 的模型在多张 GPU 上并行试验；
    以最优参数在全部训练用户上做 5 折 OOF 预测（另对每对折各训练一次，供 Stacking 嵌套评估），
    再拟合全部训练用户预测测试集；模型比较只看选择集上的 OOF 得分。"""

    def __init__(self, plan, gpus, quick=False, seed=SEED):
        self.plan, self.gpus, self.quick, self.seed = plan, gpus, quick, seed
        self.pool = queue.Queue()
        for g in (gpus or [None]):
            self.pool.put(g)

    def tune(self, spec, X, y, task):
        import optuna

        if spec.get('space') is None:
            return {}, 0
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        n_trials, timeout = (2, 25) if self.quick else spec['budget']
        use_gpu = spec.get('gpu', False)
        Xt, yt = X.iloc[self.plan.tune_idx], y.iloc[self.plan.tune_idx]

        def objective(trial):
            params = spec['space'](trial)
            gpu = self.pool.get() if use_gpu else None
            try:
                return cv_score(yt, run_cv(spec, params, Xt, yt, task, self.plan.fold3_tune, gpu), task)
            finally:
                if use_gpu:
                    self.pool.put(gpu)

        study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=self.seed))
        if spec.get('default'):
            study.enqueue_trial(spec['default'])
        study.optimize(objective, n_trials=n_trials, timeout=timeout, catch=(Exception,),
                       n_jobs=max(1, len(self.gpus)) if use_gpu else 1)
        n_done = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        if n_done == 0:
            print(f'  {len(study.trials)} 次试验均失败，改用默认参数 {spec.get("default", {})}')
            return spec.get('default', {}), 0
        return study.best_params, n_done

    def fit_evaluate(self, specs, train, test, target, task, feats):
        models, ytr, sel = {}, train[target], self.plan.select_idx
        for name, spec in specs.items():
            cols = spec.get('cols', feats)
            Xtr, Xte = train[cols], test[cols]
            t0 = time.time()
            params, n_done = self.tune(spec, Xtr, ytr, task)
            gpu = self.gpus[0] if spec.get('gpu') and self.gpus else None
            oof = run_cv(spec, params, Xtr, ytr, task, self.plan.fold5, gpu)
            inner = run_pairwise_cv(spec, params, Xtr, ytr, task, self.plan.fold5, sel, gpu)
            model = spec['build'](params, gpu).fit(Xtr, ytr)
            models[name] = {'params': params, 'trials': n_done, 'oof': oof, 'inner': inner,
                            'test': predict_out(model, Xte, task), 'model': model, 'seconds': time.time() - t0,
                            'cv': cv_score(ytr.iloc[sel], oof[sel], task)}
            print(f'{name:<34s} 试验 {n_done:>3d} 次 | 选择集 CV {"AUC" if task == "clf" else "NMSE"} '
                  f'{abs(models[name]["cv"]):.4f} | 用时 {models[name]["seconds"]:.0f}s')
        return models


# ---- 集成学习与汇总 ----

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def meta_predict(meta, X):
    return meta.predict_proba(X)[:, 1] if hasattr(meta, 'predict_proba') else meta.predict(X)


def nested_stacking_oof(models, base, y, plan, fit_meta, transform=None):
    """嵌套评估元模型：第 k 折的元模型只用不含第 k 折训练的基模型预测（inner[k]）拟合。
    返回选择集上的 OOF 预测，以及各元模型在自身训练行上的预测 held（held[k] 不依赖第 k 折标签，供交叉拟合阈值）。"""
    transform = transform or (lambda x: x)
    sel, fold = plan.select_idx, plan.fold5
    P_oof = np.column_stack([models[m]['oof'] for m in base])
    out = np.full(len(y), np.nan)
    held = np.full(models[base[0]]['inner'].shape, np.nan, dtype=np.float32)
    for k in np.unique(fold):
        tr, va = sel[fold[sel] != k], sel[fold[sel] == k]
        X_tr = transform(np.column_stack([models[m]['inner'][k, tr] for m in base]))
        meta = fit_meta(X_tr, y[tr])
        out[va] = meta_predict(meta, transform(P_oof[va]))
        held[k, tr] = meta_predict(meta, X_tr)
    return out, held


def add_classifier_ensembles(models, ytr, plan):
    """软投票：选择集 OOF AUC 最高的 3 个模型取平均；Stacking：以各模型概率的 logit 训练逻辑回归元模型。
    评估第 k 折时不使用第 k 折的标签：软投票的成员按 inner[k]（不含第 k 折训练的基模型预测）排序选出，
    元模型按嵌套方式评估；两种集成同样记录 inner[k]，供交叉拟合阈值使用。"""
    base, y, sel, fold = list(models), ytr.to_numpy(), plan.select_idx, plan.fold5
    P_oof = np.column_stack([models[m]['oof'] for m in base])
    P_test = np.column_stack([models[m]['test'] for m in base])
    vote_oof = np.full(len(y), np.nan)
    vote_inner = np.full(models[base[0]]['inner'].shape, np.nan, dtype=np.float32)
    for k in np.unique(fold):
        tr, va = sel[fold[sel] != k], sel[fold[sel] == k]
        inner_k = np.column_stack([models[m]['inner'][k, tr] for m in base])
        members = sorted(range(len(base)), key=lambda i: roc_auc_score(y[tr], inner_k[:, i]), reverse=True)[:3]
        vote_oof[va] = P_oof[va][:, members].mean(1)
        vote_inner[k, tr] = inner_k[:, members].mean(1)
    top3 = sorted(base, key=lambda m: models[m]['cv'], reverse=True)[:3]
    models['Soft Voting'] = {'oof': vote_oof, 'inner': vote_inner,
                             'test': P_test[:, [base.index(m) for m in top3]].mean(1),
                             'params': {'members': top3}, 'trials': 0, 'seconds': 0}

    def fit_meta(X, t):
        return LogisticRegression(C=1.0, max_iter=2000).fit(X, t)

    stack_oof, stack_inner = nested_stacking_oof(models, base, y, plan, fit_meta, logit)
    meta = fit_meta(logit(P_oof[sel]), y[sel])
    models['Stacking'] = {'oof': stack_oof, 'inner': stack_inner, 'test': meta.predict_proba(logit(P_test))[:, 1],
                          'params': dict(zip(base, meta.coef_[0].round(3))), 'trials': 0, 'seconds': 0}
    return base


def summarize_classifiers(models, ytr, yte, plan):
    """选择集上比较模型：AUC，以及交叉拟合阈值下的准确率（第 k 折的阈值由 inner[k] 在其余折上选出，
    不使用第 k 折的标签）。测试集阈值在全部选择集 OOF 上按准确率选取，测试集只用于报告。"""
    sel = plan.select_idx
    y_sel, fold_sel = ytr.to_numpy()[sel], plan.fold5[sel]
    test_rows, cv_rows = [], []
    for name, r in models.items():
        score = r['oof'][sel]
        r['cv'] = roc_auc_score(y_sel, score)
        heldout = r.pop('inner')[:, sel]
        r['cv_accuracy'] = accuracy_score(y_sel, crossfit_threshold_pred(y_sel, score, fold_sel, heldout))
        r['threshold'] = best_threshold(y_sel, score)
        pred = (r['test'] >= r['threshold']).astype(int)
        test_rows.append({'model': name, 'accuracy': accuracy_score(yte, pred), 'recall': recall_score(yte, pred),
                          'f1': f1_score(yte, pred), 'auc': roc_auc_score(yte, r['test'])})
        cv_rows.append({'model': name, 'cv_accuracy': r['cv_accuracy'], 'cv_auc': r['cv'], 'threshold': r['threshold'],
                        'optuna_trials': r['trials'], 'seconds': round(r['seconds']),
                        'best_params': json.dumps(r['params'], ensure_ascii=False, default=str)})
    return pd.DataFrame(test_rows), pd.DataFrame(cv_rows)


def add_regressor_stacking(models, ytr, plan):
    """以各回归模型的预测为输入，用非负线性回归做 Stacking；选择集 OOF 按嵌套方式评估，
    测试集元模型用全部选择集 OOF 拟合。"""
    base, y, sel = list(models), ytr.to_numpy(float), plan.select_idx
    R_oof = np.column_stack([models[m]['oof'] for m in base])
    R_test = np.column_stack([models[m]['test'] for m in base])

    def fit_meta(X, t):
        return LinearRegression(positive=True).fit(X, t)

    stack_oof = np.maximum(nested_stacking_oof(models, base, y, plan, fit_meta)[0], 0)
    meta = fit_meta(R_oof[sel], y[sel])
    models['Stacking'] = {'oof': stack_oof, 'test': np.maximum(meta.predict(R_test), 0),
                          'params': dict(zip(base, meta.coef_.round(4))), 'trials': 0, 'seconds': 0}
    for m in base:
        models[m].pop('inner')
    return base


def summarize_regressors(models, ytr, yte, plan):
    sel = plan.select_idx
    y_sel = ytr.to_numpy(float)[sel]
    test_rows, cv_rows = [], []
    for name, r in models.items():
        r['cv'] = -nmse(y_sel, r['oof'][sel])
        test_rows.append({'regressor': name, 'nmse': nmse(yte, r['test']), 'r2': r2_score(yte, r['test'])})
        cv_rows.append({'regressor': name, 'cv_nmse': -r['cv'], 'cv_r2': r2_score(y_sel, r['oof'][sel]),
                        'optuna_trials': r['trials'], 'seconds': round(r['seconds']),
                        'best_params': json.dumps(r['params'], ensure_ascii=False, default=str)})
    return pd.DataFrame(test_rows), pd.DataFrame(cv_rows)
