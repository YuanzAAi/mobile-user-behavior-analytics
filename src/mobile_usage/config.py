"""路径、随机种子与全局常量。"""
import os
import time
from pathlib import Path

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = PROJECT_ROOT / 'sql'

# 主日志：第 1–15 天为特征窗口，第 16–30 天为标签窗口
WINDOWS = {'1_15': (1, 15), '16_30': (16, 30)}
# 同一批用户另一段 21 天的日志，只用于数据审查的对照
REFERENCE_WINDOWS = {'1_11': (1, 11), '12_21': (12, 21)}
# 按会话开始时刻每 6 小时划分的时段
PERIODS = ['凌晨', '上午', '下午', '晚上']


def find_data_dir():
    """依次查找环境变量 MOBILE_USAGE_DATA、仓库内的 data/ 目录与 Kaggle 输入目录。"""
    env = os.environ.get('MOBILE_USAGE_DATA')
    if env:
        return Path(env)
    local = PROJECT_ROOT / 'data'
    if (local / 'df_1_15.parquet').exists():
        return local
    hits = sorted(Path('/kaggle/input').glob('**/df_1_15.parquet'))
    if hits:
        return hits[0].parent
    raise FileNotFoundError('未找到 df_1_15.parquet：请将数据放入 data/ 目录，或设置环境变量 MOBILE_USAGE_DATA')


def output_dirs(root=None):
    """图表（figures）、汇总表（tables）与逐用户预测结果（predictions）的输出目录。

    指定 root、环境变量 MOBILE_USAGE_OUTPUT 或在 Kaggle 上运行时，统一写到 root 下的三个子目录；
    否则写回仓库：图表 → docs/figures（展示页共用），汇总表 → results，逐用户预测 → outputs/predictions。
    """
    root = root or os.environ.get('MOBILE_USAGE_OUTPUT') or ('/kaggle/working' if Path('/kaggle/working').is_dir() else None)
    if root is None:
        dirs = {'figures': PROJECT_ROOT / 'docs' / 'figures', 'tables': PROJECT_ROOT / 'results',
                'predictions': PROJECT_ROOT / 'outputs' / 'predictions'}
    else:
        dirs = {name: Path(root) / name for name in ('figures', 'tables', 'predictions')}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


class Timer:
    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        print(f'[{self.label}] 用时 {time.time() - self.t0:.1f}s')
