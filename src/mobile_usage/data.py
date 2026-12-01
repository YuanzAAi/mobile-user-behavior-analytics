"""数据加载：APP 类别表、会话日志与用户编码。"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import SEED, WINDOWS


@dataclass
class AppCatalog:
    """20 类常用 APP 的类别表，每个 APP 只保留一个类别。"""
    table: pd.DataFrame
    raw_rows: int
    duplicated_rows: int
    multi_class_apps: int
    ids: np.ndarray = field(init=False)
    cls_map: pd.Series = field(init=False)
    classes: list = field(init=False)
    cls_code: pd.Series = field(init=False)

    def __post_init__(self):
        self.ids = self.table['app_id'].unique()
        self.cls_map = self.table.set_index('app_id')['app_class']
        self.classes = sorted(self.table['app_class'].unique())
        self.cls_code = self.cls_map.map({c: i for i, c in enumerate(self.classes)})

    @property
    def n_classes(self):
        return len(self.classes)


def load_app_catalog(data_dir):
    raw = pd.read_csv(data_dir / 'app_class.csv', header=None, names=['app_id', 'app_class'])
    return AppCatalog(table=raw.drop_duplicates('app_id').reset_index(drop=True), raw_rows=len(raw),
                      duplicated_rows=int(raw.duplicated().sum()),
                      multi_class_apps=int((raw.drop_duplicates().groupby('app_id').size() > 1).sum()))


def load_sessions(data_dir, quick=False, seed=SEED):
    """读取第 1–15 天与第 16–30 天的会话日志，用户 ID 编码为整数以加速分组聚合（输出时再映射回原始 ID）。

    quick=True 时随机抽取 1/8 的用户，用于快速走通全流程。
    """
    raw = {tag: pd.read_parquet(data_dir / f'df_{tag}.parquet') for tag in WINDOWS}
    user_ids = np.union1d(raw['1_15']['user_id'].unique(), raw['16_30']['user_id'].unique())
    for df in raw.values():
        df['user_id'] = pd.Categorical(df['user_id'], categories=user_ids).codes.astype(np.int32)
    if quick:
        keep = np.random.default_rng(seed).choice(len(user_ids), size=len(user_ids) // 8, replace=False)
        raw = {tag: df[df['user_id'].isin(keep)].reset_index(drop=True) for tag, df in raw.items()}
    return raw, user_ids


def with_user_names(df, user_ids):
    return df.assign(user_id=user_ids[df['user_id'].to_numpy()])
