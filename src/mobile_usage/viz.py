"""图表：中文字体、保存与各分析环节的绘图函数。"""
import tempfile
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve

from .config import PERIODS

CJK_FONT_URL = 'https://github.com/notofonts/noto-cjk/raw/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf'


def setup_style():
    """优先使用系统已安装的中文字体；Linux 镜像通常没有，下载开源思源宋体（Noto Serif CJK SC）。"""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ['Noto Serif CJK SC', 'Source Han Serif SC', 'Microsoft YaHei', 'PingFang SC']
                 if name in installed), None)
    if font is None:
        path = Path(tempfile.gettempdir()) / 'NotoSerifCJKsc-Regular.otf'
        if not path.exists():
            urllib.request.urlretrieve(CJK_FONT_URL, path)
        font_manager.fontManager.addfont(str(path))
        font = font_manager.FontProperties(fname=str(path)).get_name()
    sns.set_theme(style='whitegrid', font=font, rc={'axes.unicode_minus': False})
    return font


def save(fig, path, dpi=200):
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.show()
    plt.close('all')


# ---- 1–2 用户分层 ----

def feature_transform(raw, scaled, cols, labels):
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for j, (col, label) in enumerate(zip(cols, labels)):
        sns.histplot(raw[col], bins=60, ax=axes[0, j])
        axes[0, j].set_title(f'{label}（原始）')
        sns.histplot(scaled[col], bins=60, ax=axes[1, j])
        axes[1, j].set_title(f'{label}（log1p + Min-Max）')
    plt.tight_layout()
    return fig


def elbow(df_k, k_best):
    fig, ax1 = plt.subplots(figsize=(9, 6))
    ax1.plot(df_k['K'], df_k['SSE'], marker='o', color='tab:blue', label='SSE')
    ax1.set_xlabel('K')
    ax1.set_ylabel('SSE')
    ax2 = ax1.twinx()
    ax2.plot(df_k['K'], df_k['轮廓系数'], marker='s', color='tab:orange', label='轮廓系数')
    ax2.set_ylabel('轮廓系数')
    ax2.grid(False)
    ax1.axvline(k_best, color='gray', ls='--')
    fig.legend(loc='upper right', bbox_to_anchor=(0.88, 0.88))
    plt.title(f'手肘法确定 K 值（K={k_best}）')
    return fig


def clusters_3d(X, labels, centers, names):
    k = len(centers)
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    palette = sns.color_palette('tab10', k)
    for j in range(k):
        m = labels == j
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=2, alpha=0.5, color=palette[j], label=names[j])
    ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2], c='black', marker='x', s=150, depthshade=False)
    ax.set_xlabel('Duration')
    ax.set_ylabel('Up Flow')
    ax.set_zlabel('Down Flow')
    ax.set_box_aspect(None, zoom=0.88)  # 留出 z 轴标签空间，避免被裁切
    ax.set_title('K-means 聚类结果（log1p + Min-Max 空间）')
    ax.legend(markerscale=5)
    return fig


def segment_profile(class_share, period_share, names):
    rename = dict(enumerate(names))
    fig, axes = plt.subplots(1, 2, figsize=(22, 0.8 * len(class_share) + 2.5), gridspec_kw={'width_ratios': [2.2, 1]})
    sns.heatmap(class_share.rename(index=rename), annot=True, fmt='.0%', cmap='YlGnBu',
                annot_kws={'fontsize': 8}, cbar=False, ax=axes[0])
    axes[0].set_title('各层用户 20 类 APP 使用时长占比')
    axes[0].set_xlabel('APP 类别')
    axes[0].set_ylabel('')
    period_share.rename(index=rename).plot(kind='barh', stacked=True, color=sns.color_palette('deep', 4), ax=axes[1])
    for c in axes[1].containers:
        axes[1].bar_label(c, labels=[f'{v:.0%}' if v > 0.04 else '' for v in c.datavalues], label_type='center', color='w')
    axes[1].invert_yaxis()  # 与左侧热力图的行顺序（自上而下）对齐
    axes[1].set_title('各层用户各时段使用时长占比')
    axes[1].set_yticklabels([])
    axes[1].set_ylabel('')
    axes[1].legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    plt.tight_layout()
    return fig


def tier_flow(flow_rate):
    fig = plt.figure(figsize=(10, 7))
    sns.heatmap(flow_rate, annot=True, fmt='.1%', cmap='Blues', cbar=False)
    plt.title('用户分层流转矩阵（行：前15天分层，列：后15天分层，按行归一化）')
    plt.xticks(rotation=15)
    return fig


# ---- 3 指标体系与异动归因 ----

def daily_dashboard(daily, cat_day, slot_day, n_top=6):
    top_cats = cat_day.groupby('cat')['hours'].sum().nlargest(n_top).index
    share_wide = cat_day.pivot(index='day', columns='cat', values='share').fillna(0)
    share_plot = share_wide[top_cats].assign(其他=1 - share_wide[top_cats].sum(1))
    slot_wide = slot_day.pivot(index='day', columns='slot', values='hours').fillna(0).rename(columns=dict(enumerate(PERIODS)))
    slot_share = slot_wide.div(slot_wide.sum(1), axis=0)
    anomaly_points = daily[daily['anomaly']]

    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    for ax, col, title in [(axes[0, 0], 'dau', '日活跃用户数（DAU）'), (axes[0, 1], 'minutes_per_user', '活跃用户人均使用时长（分钟）')]:
        ax.plot(daily['day'], daily[col], marker='o', ms=4, label=title)
        ax.scatter(anomaly_points['day'], anomaly_points[col], color='tab:red', s=70, zorder=3, label='异动日')
        ax.axvline(15.5, color='gray', ls='--', lw=1)
        ax.set_title(title)
        ax.set_xlabel('天')
    axes[0, 1].plot(daily['day'], daily['minutes_per_user_ma7'], color='tab:orange', lw=1.5, label='7 日滑动均值')
    for ax in axes[0]:
        ax.legend(loc='lower left')
    axes[1, 0].stackplot(share_plot.index, share_plot.T.to_numpy(), labels=share_plot.columns, alpha=0.85)
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_title(f'各类别时长占比（时长前 {n_top} 类 + 其他）')
    axes[1, 0].set_xlabel('天')
    axes[1, 0].legend(ncol=n_top + 1, loc='upper center', bbox_to_anchor=(0.5, -0.12))
    slot_share.plot(kind='bar', stacked=True, ax=axes[1, 1], width=0.85, color=sns.color_palette('deep', 4), rot=0)
    axes[1, 1].set_title('各时段时长占比')
    axes[1, 1].set_xlabel('天')
    axes[1, 1].legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.12))
    plt.tight_layout()
    return fig


def anomaly_drilldown(drill, day, dims):
    fig, axes = plt.subplots(1, len(dims), figsize=(20, 6), gridspec_kw={'width_ratios': [1.6, 1.2, 1][:len(dims)]})
    for ax, dim in zip(axes, dims):
        part = drill[(drill['异动日'] == day) & (drill['维度'] == dim)].sort_values('缺口(小时)')
        ax.barh(part['取值'], part['缺口(小时)'], color=np.where(part['缺口(小时)'] < 0, 'tab:red', 'tab:green'))
        ax.axvline(0, color='black', lw=0.8)
        ax.set_title(f'按{dim}拆解')
        ax.set_xlabel('相对非异动日均值的时长缺口（小时）')
    fig.suptitle(f'异动最显著的第 {day} 天：总时长缺口的来源')
    plt.tight_layout()
    return fig


def period_change(factor_effects, total_change, slot_delta, cat_delta):
    fig, axes = plt.subplots(1, 3, figsize=(22, 6), gridspec_kw={'width_ratios': [1, 0.8, 2]})
    effects = pd.concat([factor_effects, pd.Series({'总变化': total_change})])
    bars = axes[0].bar(effects.index, effects.to_numpy(), color=['tab:blue'] * len(factor_effects) + ['tab:gray'])
    axes[0].bar_label(bars, fmt='%+.0f')
    axes[0].axhline(0, color='black', lw=0.8)
    axes[0].margins(y=0.12)
    axes[0].set_title('总时长变化的 LMDI 因子分解（小时）')
    for ax, delta, title, xlabel in [(axes[1], slot_delta, '各时段的总时长变化（小时）', '开始时段'),
                                     (axes[2], cat_delta, '各类别的总时长变化（小时，第16-30天 − 第1-15天）', 'APP 类别')]:
        ax.bar(delta.index, delta.to_numpy(), color=np.where(delta < 0, 'tab:red', 'tab:green'))
        ax.axhline(0, color='black', lw=0.8)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
    plt.tight_layout()
    return fig


# ---- 4–8 样本、特征选择与模型评价 ----

def label_distribution(cat_rates, y_reg):
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.5), gridspec_kw={'width_ratios': [2, 1]})
    cat_rates.plot(kind='bar', ax=axes[0], width=0.8, color=['tab:blue', 'tab:green', 'tab:orange'])
    axes[0].set_title('各类别第16–30天的使用率、留存率与新增率（训练用户）')
    axes[0].set_xlabel('APP 类别')
    axes[0].tick_params(axis='x', rotation=0)
    sns.histplot(np.log10(y_reg[y_reg > 0] / 60), bins=60, ax=axes[1])
    axes[1].set_xlabel('log10(有效日均时长 / 分钟)')
    axes[1].set_title(f'使用者的有效日均时长分布（另有 {(y_reg == 0).mean():.1%} 的行为 0）')
    plt.tight_layout()
    return fig


def shap_summary(sv, Xs, title, max_display=20):
    import shap

    shap.summary_plot(sv, Xs, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(12, 9)
    plt.title(title)
    return fig


def selection_curves(curves, chosen):
    """curves / chosen：{标题: 曲线表} / {标题: 入选的特征集名称}"""
    fig, axes = plt.subplots(1, len(curves), figsize=(15, 5))
    for ax, (title, curve) in zip(axes, curves.items()):
        ranked = curve[curve['特征集'] != '全部特征']
        full = curve[curve['特征集'] == '全部特征']
        pick = curve[curve['特征集'] == chosen[title]]
        ax.plot(ranked['特征数'], ranked['得分'], marker='o', label='SHAP 排序前 k 个（去冗余）')
        ax.scatter(full['特征数'], full['得分'], marker='D', color='tab:orange', s=60, zorder=3, label='全部特征')
        ax.axvline(pick['特征数'].iloc[0], color='gray', ls='--', label=f'选用：{chosen[title]}')
        ax.set_xlabel('特征数')
        ax.set_title(title)
        ax.legend()
    plt.tight_layout()
    return fig


def metric_bars(df, name_col, metrics, title):
    n = len(df)
    width = 0.8 / n
    x = np.arange(len(metrics))
    colors = sns.color_palette('tab20', n)
    fig = plt.figure(figsize=(16, 8))
    for i, (_, row) in enumerate(df.iterrows()):
        plt.bar(x + (i - (n - 1) / 2) * width, row[metrics].astype(float), width=width, label=row[name_col], color=colors[i])
    vals = df[metrics].to_numpy(float)
    plt.ylim(max(0, vals.min() - 0.05), min(1.02, vals.max() + 0.03) if vals.max() <= 1 else vals.max() * 1.05)
    plt.xticks(x, metrics)
    plt.ylabel('得分')
    plt.title(title)
    plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    return fig


def roc_curves(models, y, highlight):
    fig = plt.figure(figsize=(9, 8))
    for name, r in models.items():
        fpr, tpr, _ = roc_curve(y, r['test'])
        plt.plot(fpr, tpr, lw=2.2 if name in highlight else 1, label=f'{name}（AUC={roc_auc_score(y, r["test"]):.4f}）')
    plt.plot([0, 1], [0, 1], 'k--', lw=0.8)
    plt.xlabel('假正率 FPR')
    plt.ylabel('真正率 TPR')
    plt.title('测试集 ROC 曲线')
    plt.legend(fontsize=8, loc='lower right')
    return fig


def confusion(y, pred, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, norm, title in [(axes[0], None, '样本数'), (axes[1], 'true', '按真实类别归一化')]:
        ConfusionMatrixDisplay(confusion_matrix(y, pred, normalize=norm), display_labels=['未使用', '使用']).plot(
            ax=ax, cmap='Blues', values_format='.2%' if norm else ',d', colorbar=False)
        ax.grid(False)
        ax.set_xlabel('预测')
        ax.set_ylabel('真实')
        ax.set_title(title)
    fig.suptitle(f'最优模型 {model_name} 测试集混淆矩阵')
    plt.tight_layout()
    return fig


def regression_fit(y, pred, title):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].hexbin(np.log10(1 + y / 60), np.log10(1 + pred / 60), gridsize=60, bins='log', cmap='viridis', mincnt=1)
    lim = np.log10(1 + max(y.max(), pred.max()) / 60)
    axes[0].plot([0, lim], [0, lim], 'w--', lw=1)
    axes[0].set_xlabel('真实值 log10(1 + 分钟)')
    axes[0].set_ylabel('预测值 log10(1 + 分钟)')
    axes[0].set_title('逐行（用户×类别）预测值与真实值')
    bins = pd.qcut(pred, 20, duplicates='drop')
    calib = pd.DataFrame({'pred': pred / 60, 'true': y / 60}).groupby(bins, observed=True).mean()
    axes[1].plot(calib['pred'], calib['true'], marker='o', label='分箱均值')
    axes[1].plot([0, calib.to_numpy().max()], [0, calib.to_numpy().max()], 'k--', lw=1, label='y = x')
    axes[1].set_xlabel('预测有效日均时长（分钟，按预测值分 20 箱）')
    axes[1].set_ylabel('真实有效日均时长均值（分钟）')
    axes[1].set_title('分箱校准曲线')
    axes[1].legend()
    fig.suptitle(title)
    plt.tight_layout()
    return fig


def per_category(per_cat, clf_name, reg_name):
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.5))
    acc = per_cat[['准确率_模型', '准确率_规则']]
    acc.plot(kind='bar', ax=axes[0], width=0.8, color=['tab:blue', 'tab:gray'])
    axes[0].set_ylim(acc.min().min() - 0.05, 1.0)
    axes[0].set_title(f'各类别测试集准确率（{clf_name} vs 沿用前15天）')
    per_cat[['NMSE_模型', 'NMSE_规则']].plot(kind='bar', ax=axes[1], width=0.8, color=['tab:purple', 'tab:gray'])
    axes[1].axhline(1.0, color='tab:red', ls=':', lw=1)
    axes[1].set_title(f'各类别测试集 NMSE（{reg_name} vs 沿用前15天，越小越好）')
    for ax in axes:
        ax.set_xlabel('APP 类别')
        ax.tick_params(axis='x', rotation=0)
    plt.tight_layout()
    return fig


def targeting(gain_curves, df_lift):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for name, (x, g) in gain_curves.items():
        axes[0].plot(x, g, label=name)
    axes[0].plot([0, 1], [0, 1], 'k--', lw=0.8, label='随机圈选')
    axes[0].set_xlabel('圈选比例（按模型得分从高到低）')
    axes[0].set_ylabel('目标捕获率')
    axes[0].set_title('累积增益曲线（测试用户）')
    axes[0].legend()
    (df_lift.pivot(index='圈选比例', columns='人群', values='提升度').rename(index=lambda q: f'Top {q:.0%}')
     .plot(kind='bar', ax=axes[1], rot=0))
    axes[1].axhline(1, color='gray', ls='--', lw=1)
    for cont in axes[1].containers:
        axes[1].bar_label(cont, fmt='%.2f', fontsize=9)
    axes[1].set_title('圈选提升度（命中率 / 组内基础比例）')
    axes[1].set_xlabel('')
    plt.tight_layout()
    return fig


# ---- 9 推荐系统与实验设计 ----

def recommender_metrics(df_rec_eval, task_names):
    fig, axes = plt.subplots(1, len(task_names), figsize=(18, 6))
    for ax, name in zip(axes, task_names.values()):
        part = df_rec_eval[df_rec_eval['任务'] == name].set_index('模型')[['NDCG@10', 'Recall@10', 'HitRate@10']]
        part.plot(kind='bar', ax=ax, width=0.8)
        for cont in ax.containers:
            ax.bar_label(cont, fmt='%.3f', fontsize=7, padding=1)
        ax.set_ylim(0, part.to_numpy().max() * 1.2)
        ax.legend(ncol=3, loc='upper center')
        ax.set_title(f'测试用户：{name}')
        ax.set_xlabel('')
        ax.tick_params(axis='x', rotation=20)
    plt.tight_layout()
    return fig


def feature_importance(imp, title, top=15):
    fig = plt.figure(figsize=(10, 6))
    imp.sort_values().tail(top).plot(kind='barh', color='tab:blue')
    plt.title(title)
    return fig


def ab_design(df_design, users_per_arm_now, n_sim):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    power = df_design[df_design['相对效应'] > 0]
    for col, label in [('每组所需用户数_原始', '原始指标'), ('每组所需用户数_CUPED', 'CUPED')]:
        axes[0].plot(power['相对效应'] * 100, power[col], marker='o', label=label)
    axes[0].axhline(users_per_arm_now, color='gray', ls='--', lw=1, label='当前每组用户数')
    axes[0].set_yscale('log')
    axes[0].set_xlabel('相对最小可检测效应 MDE（%）')
    axes[0].set_ylabel('每组所需用户数（对数轴）')
    axes[0].set_title('样本量：α = 0.05（双侧），功效 80%')
    axes[0].legend()
    df_design.set_index('场景')[['检出率_原始', '检出率_CUPED']].plot(kind='bar', ax=axes[1], rot=0,
                                                                  color=['tab:gray', 'tab:blue'])
    axes[1].axhline(0.05, color='tab:red', ls=':', lw=1)
    axes[1].axhline(0.8, color='tab:green', ls=':', lw=1)
    for cont in axes[1].containers:
        axes[1].bar_label(cont, fmt='%.2f', fontsize=8)
    axes[1].set_title(f'{n_sim} 次随机分组模拟：检出率（A/A 即假阳性率）')
    axes[1].set_xlabel('')
    plt.tight_layout()
    return fig


# ---- 10 汇总 ----

def ablation(df_clf, df_reg, ref_clf, ref_reg):
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.5))
    for ax, df, metrics, ref in [
            (axes[0], df_clf, [('测试集_准确率', 'o'), ('测试集_AUC', 's')], ('测试集_准确率', ref_clf)),
            (axes[1], df_reg, [('测试集_NMSE', 'o')], ('测试集_NMSE', ref_reg))]:
        steps = df[df['阶段'] != '参照']
        for col, marker in metrics:
            ax.plot(steps['阶段'], steps[col], marker=marker, label=col.replace('测试集_', ''))
            for x, v in zip(steps['阶段'], steps[col]):
                ax.annotate(f'{v:.3f}', (x, v), textcoords='offset points', xytext=(0, 7), ha='center', fontsize=9)
        ax.axhline(ref[1][ref[0]], color='gray', ls='--', lw=1, label=f'参照规则 {ref[0].replace("测试集_", "")}')
        ax.legend(loc='best')
    axes[0].set_title('分类：逐项改进后的测试集指标')
    axes[1].set_title('回归：逐项改进后的测试集 NMSE（越小越好）')
    plt.tight_layout()
    return fig
