"""用户×类别 样本构建与特征工程：特征只取第 1–15 天，标签只取第 16–30 天。"""
import numpy as np
import pandas as pd

BASIC6 = ['daily_down_flow', 'up_flow_max', 'down_flow_max', 'use_duration_max', 'down_flow_mean', 'up_flow_mean']
TARGET_CLF, TARGET_REG = 'use', 'eff_daily_duration'


def first_last(active):
    n = active.shape[1]
    return active.argmax(1), n - 1 - active[:, ::-1].argmax(1)


def day_profile(day_dur, day_act, prefix):
    # 逐日使用矩阵上的 RFM 与趋势特征：活跃天数、最近一次距窗口末尾的天数、首末活跃跨度、平均间隔、近 3 天、线性趋势
    n_days = day_dur.shape[1]
    k = day_act.sum(1)
    has = k > 0
    first, last = first_last(day_act)
    t = np.arange(n_days) - (n_days - 1) / 2
    return {f'{prefix}days': k,
            f'{prefix}recency': np.where(has, n_days - 1 - last, n_days),
            f'{prefix}tenure': np.where(has, last - first, 0),
            f'{prefix}gap': np.where(k > 1, (last - first) / np.maximum(k - 1, 1), n_days),
            f'{prefix}recent3_days': day_act[:, -3:].sum(1),
            f'{prefix}recent3_duration': day_dur[:, -3:].sum(1),
            f'{prefix}trend': (day_dur * t).sum(1) / (t ** 2).sum(),
            f'{prefix}day_max': day_dur.max(1),
            f'{prefix}day_std': day_dur.std(1)}


def window_sessions(df, day_lo, day_hi, completed):
    """会话按开始日归入窗口；completed=True 时只保留窗口最后一天结束前已结束的会话（截止时刻可观测的部分）。"""
    keep = df['start_day'].between(day_lo, day_hi)
    if completed:
        keep &= df['end_day'] <= day_hi
    return df[keep]


def user_category_table(df, users, day_lo, day_hi, catalog, full=True, completed=True):
    """每个 用户×类别 一行（行号 = 用户序号×20 + 类别编码）：该时段的使用标记、有效日均时长与 6 个基础统计特征；
    full=True 时加入类别行为特征与用户整体画像。completed 见 window_sessions：特征取 True，标签取 False。"""
    df = window_sessions(df, day_lo, day_hi, completed)
    n_cls = catalog.n_classes
    n_days, U, N = day_hi - day_lo + 1, len(users), len(users) * n_cls
    d = df[df['user_id'].isin(users) & df['app_id'].isin(catalog.ids)]
    key = np.searchsorted(users, d['user_id'].to_numpy()) * n_cls + d['app_id'].map(catalog.cls_code).to_numpy()
    day = d['start_day'].to_numpy() - day_lo
    dur, up, down = (d[c].to_numpy(float) for c in ['duration', 'up_flow', 'down_flow'])
    cnt = np.bincount(key, minlength=N)
    dur_sum, up_sum, down_sum = (np.bincount(key, w, minlength=N) for w in (dur, up, down))
    day_dur = np.bincount(key * n_days + day, dur, minlength=N * n_days).reshape(N, n_days)
    day_act = np.bincount(key * n_days + day, minlength=N * n_days).reshape(N, n_days) > 0
    days = day_act.sum(1)
    mx = (pd.DataFrame({'key': key, 'duration': dur, 'up_flow': up, 'down_flow': down}).groupby('key').max()
          .reindex(range(N), fill_value=0))
    t = pd.DataFrame({'user_id': np.repeat(users, n_cls), 'cat_code': np.tile(np.arange(n_cls), U)})
    t['use'] = (cnt > 0).astype(np.int8)
    t['eff_daily_duration'] = np.where(days > 0, dur_sum / np.maximum(days, 1), 0)
    t['daily_down_flow'] = np.where(days > 0, down_sum / np.maximum(days, 1), 0)
    t['up_flow_max'] = mx['up_flow'].to_numpy()
    t['down_flow_max'] = mx['down_flow'].to_numpy()
    t['use_duration_max'] = mx['duration'].to_numpy()
    t['down_flow_mean'] = down_sum / np.maximum(cnt, 1)
    t['up_flow_mean'] = up_sum / np.maximum(cnt, 1)
    if not full:
        return t

    # ---- 类别行为特征 ----
    feats = {'c_count': cnt, 'c_duration_sum': dur_sum, 'c_up_flow_sum': up_sum, 'c_down_flow_sum': down_sum,
             'c_duration_mean': dur_sum / np.maximum(cnt, 1),
             'c_napps': np.bincount(pd.DataFrame({'k': key, 'a': d['app_id'].to_numpy()}).drop_duplicates()['k'],
                                    minlength=N)}
    feats.update(day_profile(day_dur, day_act, 'c_'))
    period = np.bincount(key * 4 + d['start_period'].to_numpy(), dur, minlength=N * 4).reshape(N, 4)
    for p in range(4):
        feats[f'c_period_share_{p}'] = period[:, p] / np.maximum(dur_sum, 1)
    for i in range(n_days):
        feats[f'c_dur_d{i + 1}'] = day_dur[:, i]

    # ---- 用户整体画像（全部 APP） ----
    du = df[df['user_id'].isin(users)]
    uu = np.searchsorted(users, du['user_id'].to_numpy())
    uday = du['start_day'].to_numpy() - day_lo
    udur = du['duration'].to_numpy(float)
    u_cnt = np.bincount(uu, minlength=U)
    u_dur = np.bincount(uu, udur, minlength=U)
    u_day_dur = np.bincount(uu * n_days + uday, udur, minlength=U * n_days).reshape(U, n_days)
    u_day_cnt = np.bincount(uu * n_days + uday, minlength=U * n_days).reshape(U, n_days)
    u_period = np.bincount(uu * 4 + du['start_period'].to_numpy(), udur, minlength=U * 4).reshape(U, 4)
    cat_dur = dur_sum.reshape(U, n_cls)
    uf = {'u_count': u_cnt, 'u_duration_sum': u_dur,
          'u_up_flow_sum': np.bincount(uu, du['up_flow'].to_numpy(float), minlength=U),
          'u_down_flow_sum': np.bincount(uu, du['down_flow'].to_numpy(float), minlength=U),
          'u_napps': pd.Series(du['app_id'].to_numpy()).groupby(uu).nunique().reindex(range(U), fill_value=0).to_numpy(),
          'u_ncats': (cnt.reshape(U, n_cls) > 0).sum(1),
          'u_mean_day_count': u_day_cnt.mean(1), 'u_max_day_count': u_day_cnt.max(1),
          'u_common_share_duration': cat_dur.sum(1) / np.maximum(u_dur, 1)}
    uf.update(day_profile(u_day_dur, u_day_cnt > 0, 'u_'))
    uf['u_eff_daily_duration'] = u_dur / np.maximum(uf['u_days'], 1)
    for p in range(4):
        uf[f'u_period_share_{p}'] = u_period[:, p] / np.maximum(u_dur, 1)
    cat_share = cat_dur / np.maximum(cat_dur.sum(1, keepdims=True), 1)
    for j, c in enumerate(catalog.classes):
        uf[f'share_{c}'] = cat_share[:, j]
    for name, v in uf.items():
        feats[name] = np.repeat(np.asarray(v, float), n_cls)
    feats['c_share_duration'] = dur_sum / np.maximum(feats['u_duration_sum'], 1)
    feats['c_share_count'] = cnt / np.maximum(feats['u_count'], 1)
    t = pd.concat([t, pd.DataFrame(feats).astype(np.float32)], axis=1)
    return t.rename(columns={'use': 'c_used', 'eff_daily_duration': 'c_eff_daily'}).drop(columns='c_used')


def build_samples(df_feat, df_label, catalog, feat_window, label_window):
    """只保留两个时段都有记录的用户（后 15 天没有任何记录意味着设备未被监测，而不是“没有使用”）。"""
    users = np.intersect1d(df_feat['user_id'].unique(), df_label['user_id'].unique())
    data = user_category_table(df_feat, users, *feat_window, catalog)
    labels = user_category_table(df_label, users, *label_window, catalog, full=False, completed=False)
    data[TARGET_CLF] = labels['use'].to_numpy()
    data[TARGET_REG] = labels['eff_daily_duration'].to_numpy()
    return data, labels, users


def add_category_priors(data, is_train, catalog):
    """类别先验，只用训练用户第 1–15 天的数据：该类的使用人数占比、使用者有效日均时长中位数、类内常用 APP 数。"""
    prior = data[is_train].groupby('cat_code').apply(
        lambda g: pd.Series({'cat_user_rate': (g['c_days'] > 0).mean(),
                             'cat_eff_median': g.loc[g['c_days'] > 0, 'c_eff_daily'].median()}))
    prior['cat_napps'] = catalog.table['app_class'].map({c: i for i, c in enumerate(catalog.classes)}).value_counts()
    for col in prior.columns:
        data[col] = data['cat_code'].map(prior[col]).astype(np.float32)
    return data
