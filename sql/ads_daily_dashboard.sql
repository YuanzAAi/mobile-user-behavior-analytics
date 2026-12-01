-- ADS：日度看板，窗口函数计算 7 日滑动均值与日环比
WITH user_day AS (
    SELECT day, user_id, SUM(duration) AS duration, SUM(sessions) AS sessions, COUNT(*) AS n_cat
    FROM dws_user_cat_day
    GROUP BY day, user_id),
daily AS (
    SELECT day, COUNT(*) AS dau, SUM(duration) AS duration, SUM(sessions) AS sessions, AVG(n_cat) AS cats_per_user
    FROM user_day
    GROUP BY day)
SELECT day,
       dau,
       duration / 3600.0 AS total_hours,
       duration / 60.0 / dau AS minutes_per_user,
       sessions * 1.0 / dau AS sessions_per_user,
       duration / 60.0 / sessions AS minutes_per_session,
       cats_per_user,
       AVG(duration / 60.0 / dau) OVER (ORDER BY day ROWS BETWEEN 3 PRECEDING AND 3 FOLLOWING) AS minutes_per_user_ma7,
       dau * 1.0 / LAG(dau) OVER (ORDER BY day) - 1 AS dau_change
FROM daily
ORDER BY day;
