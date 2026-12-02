"""上线 AB 实验设计：CUPED 方差缩减、样本量计算与 A/A、功效模拟。"""
import numpy as np
import pandas as pd
from scipy import stats

from .config import SEED
from .features import window_sessions

Z_SUM = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)  # 双侧 α = 0.05、功效 80%


def user_daily_minutes(df, users, app_ids, day_lo, day_hi, completed):
    """窗口内常用 APP 的人均日使用分钟数；completed 见 features.window_sessions，实验前协变量取 True。"""
    d = window_sessions(df, day_lo, day_hi, completed)
    d = d[d['app_id'].isin(app_ids)]
    minutes = d.groupby('user_id')['duration'].sum().reindex(users, fill_value=0).to_numpy(float) / 60
    return minutes / (day_hi - day_lo + 1)


class ABDesign:
    """以用户为随机化单元、50/50 分流；x_pre 为实验前的同一指标，用作 CUPED 协变量。"""

    def __init__(self, x_pre, y_exp):
        self.x_pre, self.y_exp = x_pre, y_exp
        self.rho = np.corrcoef(x_pre, y_exp)[0, 1]
        self.mean, self.sd = y_exp.mean(), y_exp.std(ddof=1)

    def users_per_arm(self, var, mde):
        # n = 2(z₀.₉₇₅ + z₀.₈)²σ² / (δ·μ)²
        return int(np.ceil(2 * Z_SUM ** 2 * var / (mde * self.mean) ** 2))

    def simulate(self, effect, rng):
        """一次随机分组：实验组施加相对效应，分别对原始指标与 CUPED 调整后的指标做 Welch t 检验。"""
        x, y0 = self.x_pre, self.y_exp
        treat = rng.permutation(len(y0)) < len(y0) // 2
        y = y0 * np.where(treat, 1 + effect, 1)
        theta = np.cov(x, y)[0, 1] / x.var(ddof=1)
        y_cuped = y - theta * (x - x.mean())
        return [stats.ttest_ind(v[treat], v[~treat], equal_var=False).pvalue for v in (y, y_cuped)]

    def design_table(self, mdes, n_sim, seed=SEED):
        rng = np.random.default_rng(seed)
        rows = []
        for mde in [0.0] + list(mdes):
            p = np.array([self.simulate(mde, rng) for _ in range(n_sim)])
            rows.append({'场景': 'A/A（无效应）' if mde == 0 else f'相对提升 {mde:.0%}', '相对效应': mde,
                         '每组所需用户数_原始': self.users_per_arm(self.sd ** 2, mde) if mde else np.nan,
                         '每组所需用户数_CUPED': self.users_per_arm(self.sd ** 2 * (1 - self.rho ** 2), mde) if mde else np.nan,
                         '检出率_原始': (p[:, 0] < 0.05).mean(), '检出率_CUPED': (p[:, 1] < 0.05).mean()})
        return pd.DataFrame(rows)
