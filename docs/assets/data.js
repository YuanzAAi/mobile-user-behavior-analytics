/* ==========================================================================
   预测、圈选、消融与显著性指标，以及概览小图所用的序列（数值来自 results/ 下的结果表）
   页面中带 data-metric 属性的元素由 app.js 按字段名填充。
   ========================================================================== */
window.MOBILE_METRICS = {
  // 1. 分类模型：后 15 天是否使用某类（results/ablation_classification.csv）
  cls_acc: "0.884",
  cls_auc: "0.943",
  cls_rule_acc: "0.878",
  cls_rule_auc: "0.873",

  // 2. 时长回归：有效日均时长 NMSE（results/ablation_regression.csv）
  reg_nmse: "0.580",
  reg_rule_nmse: "0.700",
  reg_drop_pct: "17.1%",

  // 3. 概率圈选：Top 10% 提升度与命中率（results/targeting_lift.csv）
  lift_new_top10: "3.43×",
  lift_new_hit: "31.4%",
  lift_new_base: "9.2%",
  lift_churn_top10: "3.33×",
  lift_churn_hit: "56.7%",
  lift_churn_base: "17.0%",

  // 4. 消融增量与配对自助法检验（results/significance_tests.csv）
  fe_auc_delta: "+0.0064",
  fe_nmse_delta: "−0.053",
  fe_sig_label: "均显著",
  tune_auc_delta: "+0.0003",
  tune_auc_sig: "显著",
  tune_nmse_delta: "−0.0055",
  tune_nmse_sig: "显著",
  tune_acc_sig: "准确率 +0.0005（显著）",
};

window.MOBILE_SERIES = {
  // 每日总有效使用时长（小时），第 1–30 天；第 15 天后为第二期（results/daily_dashboard.csv）
  daily_hours: [54908, 53765, 51942, 51736, 52132, 53396, 40172, 48850, 54051, 52743, 53363, 54403, 52261, 51413, 52518, 52651, 44711, 45407, 53829, 40680, 34030, 44719, 52683, 50192, 50235, 44936, 32056, 49950, 51098, 48399],
  anomaly_days: [7, 20, 21, 26, 27],

  // 圈选提升度：Top 5% / 10% / 20%（results/targeting_lift.csv）
  lift_new: [4.20, 3.43, 2.71],
  lift_churn: [3.65, 3.33, 2.90],

  // 新 APP 推荐 NDCG@10：热门 / EASE / 排序模型（results/recommender_metrics.csv）
  ndcg_new_app: [0.196, 0.209, 0.246],

  // 检测 2% 相对提升时每组所需用户数：原始指标 / CUPED（results/ab_test_design.csv）
  ab_sample_size: [36164, 11407],
};
