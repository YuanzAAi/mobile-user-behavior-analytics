-- ADS：两个时段的指标体系
-- 北极星：总时长 = 活跃用户数 × 人均活跃天数 × 活跃日人均时长；辅以规模、粘性、深度、广度指标
WITH user_day AS (
    SELECT period, day, user_id, SUM(duration) AS duration, SUM(sessions) AS sessions
    FROM dws_user_cat_day
    GROUP BY period, day, user_id),
base AS (
    SELECT period, COUNT(DISTINCT user_id) AS active_users, COUNT(*) AS active_user_days,
           SUM(duration) AS duration, SUM(sessions) AS sessions
    FROM user_day
    GROUP BY period),
dau AS (
    SELECT period, AVG(n) AS avg_dau
    FROM (SELECT period, day, COUNT(*) AS n FROM user_day GROUP BY period, day)
    GROUP BY period),
breadth AS (
    SELECT period, AVG(n_cat) AS cats_per_user
    FROM (SELECT period, user_id, COUNT(*) AS n_cat FROM dws_user_cat_period GROUP BY period, user_id)
    GROUP BY period),
apps AS (
    SELECT period, AVG(n_app) AS apps_per_user
    FROM (SELECT period, user_id, COUNT(DISTINCT app_id) AS n_app FROM dwd_session GROUP BY period, user_id)
    GROUP BY period)
SELECT period,
       duration / 3600.0 AS total_hours,
       active_users,
       avg_dau,
       active_user_days * 1.0 / active_users AS days_per_user,
       duration / 60.0 / active_user_days AS minutes_per_active_day,
       sessions * 1.0 / active_user_days AS sessions_per_active_day,
       duration / 60.0 / sessions AS minutes_per_session,
       cats_per_user,
       apps_per_user
FROM base JOIN dau USING (period) JOIN breadth USING (period) JOIN apps USING (period)
ORDER BY period;
