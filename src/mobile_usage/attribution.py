"""异动识别（稳健 z 分数）与 LMDI 归因。"""
import numpy as np
import pandas as pd

# 总时长 = 活跃用户数 × 人均活跃天数 × 活跃日人均时长
FACTORS = [('活跃用户数', 'active_users'), ('人均活跃天数', 'days_per_user'), ('活跃日人均时长', 'minutes_per_active_day')]


def robust_z(x):
    x = np.asarray(x, float)
    med = np.median(x)
    return (x - med) / (1.4826 * np.median(np.abs(x - med)))


def log_mean(a, b):
    # 对数平均权重：LMDI 分解中各因子贡献之和恰好等于总量变化
    return a if np.isclose(a, b) else (a - b) / (np.log(a) - np.log(b))


def flag_anomalies(daily, cols=('dau', 'minutes_per_user'), threshold=3.0):
    """以全部天数的中位数与 MAD 计算稳健 z 分数，任一指标 |z| 超过阈值的日期判为异动日。"""
    daily = daily.copy()
    for col in cols:
        daily[f'z_{col}'] = robust_z(daily[col])
    daily['anomaly'] = (daily[[f'z_{c}' for c in cols]].abs() > threshold).any(axis=1)
    return daily


def dimension_gap(table, key, day, normal_days):
    wide = table.pivot(index='day', columns=key, values='hours').fillna(0)
    return wide.loc[day] - wide.loc[normal_days].mean()


def anomaly_attribution(daily, dims):
    """以非异动日均值为基线：异动日的总时长缺口用 LMDI 拆成 DAU 效应与人均时长效应，再按各维度拆解缺口来源。

    dims：{维度名: (按天汇总的时长表, 维度列名, 取值的显示函数)}
    """
    normal = daily.loc[~daily['anomaly']]
    base_dau, base_hours = normal['dau'].mean(), normal['total_hours'].mean()
    by_day = daily.set_index('day')
    rows, drill = [], []
    for day in daily.loc[daily['anomaly'], 'day']:
        r = by_day.loc[day]
        w = log_mean(r['total_hours'], base_hours)
        row = {'异动日': day, 'DAU': r['dau'], '人均时长(分钟)': r['minutes_per_user'],
               '总时长缺口(小时)': r['total_hours'] - base_hours,
               'DAU效应(小时)': w * np.log(r['dau'] / base_dau),
               '人均时长效应(小时)': w * np.log(r['total_hours'] / r['dau'] / (base_hours / base_dau))}
        for dim, (table, key, fmt) in dims.items():
            gap = dimension_gap(table, key, day, normal['day'])
            share = gap / gap.sum()
            row[f'主要来源（{dim}）'] = '、'.join(f'{fmt(k)}({v:.0%})' for k, v in share.nlargest(2).items())
            drill += [{'异动日': day, '维度': dim, '取值': fmt(k), '缺口(小时)': gap[k], '占总缺口': share[k]}
                      for k in gap.index]
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(drill)


def lmdi_factors(ads_period, factors=FACTORS):
    """第 2 期相对第 1 期的总时长变化按乘积因子做 LMDI 分解，各因子贡献之和等于总变化。"""
    t1, t2 = ads_period.loc[1, 'total_hours'], ads_period.loc[2, 'total_hours']
    w = log_mean(t2, t1)
    return pd.Series({name: w * np.log(ads_period.loc[2, col] / ads_period.loc[1, col]) for name, col in factors})


def period_attribution(ads_period, factor_effects, members, factors=FACTORS):
    """周期变化归因表：LMDI 因子贡献与各维度成员的时长变化，各维度内的变化之和等于总变化。

    members：{维度名: DataFrame[hours_p1, hours_p2]（以成员为索引）}；变化率对因子是因子自身的变化，对成员是该成员时长的变化。
    """
    rows = [{'维度': '指标因子', '取值': name, '变化(小时)': factor_effects[name],
             '变化率(%)': (ads_period.loc[2, col] / ads_period.loc[1, col] - 1) * 100} for name, col in factors]
    for dim, df in members.items():
        rows += [{'维度': dim, '取值': k, '变化(小时)': r['hours_p2'] - r['hours_p1'],
                  '变化率(%)': (r['hours_p2'] / r['hours_p1'] - 1) * 100} for k, r in df.iterrows()]
    out = pd.DataFrame(rows)
    out['占总变化'] = out['变化(小时)'] / (ads_period.loc[2, 'total_hours'] - ads_period.loc[1, 'total_hours'])
    return out
