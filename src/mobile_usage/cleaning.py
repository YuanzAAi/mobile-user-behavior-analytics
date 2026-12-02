"""会话日志的业务合理性审查与修复。"""
import numpy as np
import pandas as pd

from .config import REFERENCE_WINDOWS


def audit_table(df, rules):
    """rules: {检查项: (处理方式, 布尔掩码)}，统计每一项涉及的记录、用户与时长占比。"""
    total = df['duration'].sum()
    rows = []
    for name, (action, mask) in rules.items():
        mask = np.asarray(mask)
        rows.append({'检查项': name, '处理': action, '记录数': int(mask.sum()), '记录占比(%)': mask.mean() * 100,
                     '涉及用户数': df.loc[mask, 'user_id'].nunique(),
                     '时长占比(%)': df.loc[mask, 'duration'].sum() / total * 100})
    return pd.DataFrame(rows)


def reference_clock_error(df, day_lo, day_hi):
    # 参照日志只有起止天：起止天超出窗口、跨度 < 0 或 > 1 天、单次超过 24 小时判为设备时钟错乱
    span = df['end_day'] - df['start_day']
    return (~df['start_day'].between(day_lo - 1, day_hi) | ~df['end_day'].between(day_lo, day_hi)
            | (span < 0) | (span > 1) | (df['duration'] > 86400)).to_numpy()


def audit_reference_logs(data_dir, windows=REFERENCE_WINDOWS):
    """审查 21 天参照日志，返回审查表与第一段日志中时长最长的若干条错乱记录。"""
    rows, worst = [], None
    for tag, (lo, hi) in windows.items():
        df = pd.read_parquet(data_dir / f'df_{tag}.parquet', columns=['user_id', 'start_day', 'end_day', 'duration'])
        bad = reference_clock_error(df, lo, hi)
        rows.append(audit_table(df, {'设备时钟错乱（起止天超出窗口 / 跨度<0或>1天 / 单次>24h）': ('剔除', bad)})
                    .assign(日志='参照日志（21 天）', 时段=f'第{lo}-{hi}天'))
        if worst is None:
            worst = df[bad].nlargest(6, 'duration').assign(时长折合年数=lambda d: d['duration'] / 86400 / 365)
    return pd.concat(rows, ignore_index=True), worst


def session_checks(df, day_lo, day_hi):
    start_day = df['start_day'].to_numpy(np.int64)
    end_day = df['end_day'].to_numpy(np.int64)
    elapsed = (end_day - start_day) * 86400 + df['end_sec'].to_numpy(np.int64) - df['start_sec'].to_numpy(np.int64)
    duration = df['duration'].to_numpy(np.int64)
    # 跨午夜会话：窗口前一天（第0天）开始的会话起始天被记为第1天，于是结束时刻早于开始时刻
    midnight = (start_day == 1) & (end_day == 1) & (elapsed < 0) if day_lo == 1 else np.zeros(len(df), bool)
    start_fixed = np.where(midnight, 0, start_day)
    elapsed_fixed = np.where(midnight, elapsed + 86400, elapsed)
    span = end_day - start_fixed
    clock = ((start_fixed < day_lo - 1) | (start_fixed > day_hi) | (end_day < day_lo) | (end_day > day_hi + 1)
             | (span < 0) | (span > 1) | (elapsed_fixed < 0) | (elapsed_fixed > 86400) | (duration > 86400))
    # 时长明显超过起止时刻之差：同一会话被重复上报，按 用户×APP×起止时刻 分组求和后时长成倍放大
    doubled = (duration > elapsed_fixed + 60) & ~clock
    return {'midnight': midnight, 'doubled': doubled, 'clock': clock, 'start_day': start_fixed,
            'elapsed': elapsed_fixed, 'raw_elapsed': elapsed}


def main_log_audit(raw, checks, windows):
    rows = []
    for tag, (lo, hi) in windows.items():
        ck = checks[tag]
        rows.append(audit_table(raw[tag], {
            '跨午夜会话的起始天被改写为第1天（结束时刻早于开始时刻）': ('修复：起始天改回第0天', ck['midnight']),
            '时长超过起止时刻之差 60s 以上（重复上报的会话被求和）': ('修复：时长 = 起止时刻之差', ck['doubled']),
            '设备时钟错乱（起止天超出窗口 / 起止间隔<0或>24h / 单次>24h）': ('剔除', ck['clock']),
            'app_type 缺失': ('按该 APP 众数类型填补', raw[tag]['app_type'].isna()),
        }).assign(日志='主日志（30 天）', 时段=f'第{lo}-{hi}天'))
    return pd.concat(rows, ignore_index=True)


def repair_evidence(df, ck):
    """跨午夜修复后的时长对账、重复上报记录的放大倍数，以及两类问题的示例记录。"""
    mid_gap = np.abs(ck['elapsed'][ck['midnight']] - df['duration'].to_numpy()[ck['midnight']])
    ratio = df['duration'].to_numpy()[ck['doubled']] / np.maximum(ck['elapsed'][ck['doubled']], 1)
    stats = {'midnight_gap_median': float(np.median(mid_gap)), 'doubled_ratio_median': float(np.median(ratio)),
             'doubled_integer_share': float(np.isclose(ratio, np.round(ratio), atol=0.05).mean())}
    examples = pd.concat([
        df[ck['midnight']].head(3).assign(问题='跨午夜改写', 起止时刻之差=ck['raw_elapsed'][ck['midnight']][:3]),
        df[ck['doubled']].head(4).assign(问题='重复上报求和', 起止时刻之差=ck['raw_elapsed'][ck['doubled']][:4]),
    ])
    return stats, examples


def app_type_mode(raw):
    return (pd.concat([df[['app_id', 'app_type']] for df in raw.values()])
            .dropna().groupby('app_id')['app_type'].agg(lambda s: s.mode().iloc[0]))


def repair_records(df, ck, type_mode):
    keep = ~ck['clock']
    out = df.loc[keep].copy()
    out['start_day'] = ck['start_day'][keep].astype(np.int8)
    out['duration'] = np.where(ck['doubled'], ck['elapsed'], df['duration'].to_numpy())[keep]
    miss = out['app_type'].isna()
    out.loc[miss, 'app_type'] = out.loc[miss, 'app_id'].map(type_mode).fillna(1)
    out['app_type'] = out['app_type'].astype(np.int8)
    out['start_period'] = (out['start_sec'] // 21600).astype(np.int8)
    out['end_period'] = (out['end_sec'] // 21600).astype(np.int8)
    return out.reset_index(drop=True)


def clean_summary(raw, clean, checks, windows):
    return pd.DataFrame({
        '修复前记录数': [len(raw[t]) for t in windows],
        '修复记录数': [int((checks[t]['midnight'] | checks[t]['doubled']).sum()) for t in windows],
        '剔除记录数': [int(checks[t]['clock'].sum()) for t in windows],
        '修复后记录数': [len(clean[t]) for t in windows],
        '修复前最大单次时长(小时)': [raw[t]['duration'].max() / 3600 for t in windows],
        '修复后最大单次时长(小时)': [clean[t]['duration'].max() / 3600 for t in windows],
        '总时长变化(%)': [(clean[t]['duration'].sum() / raw[t]['duration'].sum() - 1) * 100 for t in windows],
    }, index=[f'第{t.replace("_", "-")}天' for t in windows])


def offline_app_check(sessions, common_app_ids, reference_ids):
    """30 天内全部会话都没有流量的 APP（离线游戏、工具等），与 21 天日志得到的单机名单对照。"""
    totals = sessions.groupby('app_id')[['up_flow', 'down_flow']].sum()
    zero = totals.index[(totals['up_flow'] == 0) & (totals['down_flow'] == 0)]
    return {'n_apps': len(totals), 'n_offline': len(zero), 'n_offline_common': int(np.isin(zero, common_app_ids).sum()),
            'overlap': float(np.isin(zero, reference_ids).mean())}
