"""SQLite 数仓：会话明细（DWD）→ 用户×类别×天汇总（DWS）→ 指标结果（ADS），SQL 存放在仓库的 sql/ 目录。"""
import sqlite3

import pandas as pd

from .config import SQL_DIR

METRIC_SYSTEM = [
    ('北极星', '总有效使用时长（小时）', '会话时长之和 = 活跃用户数 × 人均活跃天数 × 活跃日人均时长', 'total_hours'),
    ('规模', '期内活跃用户数', '期内至少有 1 次常用 APP 会话的用户数', 'active_users'),
    ('规模', '日均活跃用户数（DAU）', '每日活跃用户数的期内均值', 'avg_dau'),
    ('粘性', '人均活跃天数', '活跃用户·天 / 期内活跃用户数', 'days_per_user'),
    ('深度', '活跃日人均时长（分钟）', '总时长 / 活跃用户·天', 'minutes_per_active_day'),
    ('深度', '活跃日人均次数', '会话数 / 活跃用户·天', 'sessions_per_active_day'),
    ('深度', '次均时长（分钟）', '总时长 / 会话数', 'minutes_per_session'),
    ('广度', '人均使用类别数', '期内活跃用户使用过的类别数均值', 'cats_per_user'),
    ('广度', '人均使用 APP 数', '期内活跃用户使用过的常用 APP 数均值', 'apps_per_user'),
]


def read_sql_file(name):
    return (SQL_DIR / f'{name}.sql').read_text(encoding='utf-8')


def query(con, name):
    return pd.read_sql_query(read_sql_file(name), con)


def build_warehouse(clean, windows, catalog, user_tier):
    """会话按开始日期计入所属观测期，窗口前一天开始的跨午夜会话不计入日度指标。

    user_tier：DataFrame[user_id, tier]，写入维度表 dim_user。
    """
    con = sqlite3.connect(':memory:')
    con.executescript(read_sql_file('dwd_schema'))
    for period, (tag, (lo, hi)) in enumerate(windows.items(), start=1):
        d = clean[tag]
        d = d[d['app_id'].isin(catalog.ids) & d['start_day'].between(lo, hi)]
        pd.DataFrame({'period': period, 'day': d['start_day'].astype(int), 'user_id': d['user_id'], 'app_id': d['app_id'],
                      'cat': d['app_id'].map(catalog.cls_map), 'slot': d['start_period'], 'duration': d['duration']}
                     ).to_sql('dwd_session', con, if_exists='append', index=False, chunksize=1_000_000)
    user_tier.to_sql('dim_user', con, if_exists='append', index=False)
    con.executescript(read_sql_file('dws_build'))
    return con


def metric_table(ads_period):
    """ads_period：ads_period_metrics.sql 的结果（以 period 为索引）。"""
    return pd.DataFrame([{'层级': level, '指标': name, '定义': rule, '第1-15天': ads_period.loc[1, col],
                          '第16-30天': ads_period.loc[2, col],
                          '变化(%)': (ads_period.loc[2, col] / ads_period.loc[1, col] - 1) * 100}
                         for level, name, rule, col in METRIC_SYSTEM])


def table_sizes(con):
    return pd.read_sql_query('''
        SELECT 'dwd_session' AS 表名, COUNT(*) AS 行数 FROM dwd_session
        UNION ALL SELECT 'dws_user_cat_day', COUNT(*) FROM dws_user_cat_day
        UNION ALL SELECT 'dws_user_cat_period', COUNT(*) FROM dws_user_cat_period
        UNION ALL SELECT 'dim_user', COUNT(*) FROM dim_user''', con)
