-- DWS：用户 × 类别 × 天，以及用户 × 类别 × 观测期（第 1–15 天 / 第 16–30 天）的汇总
CREATE TABLE dws_user_cat_day AS
SELECT period, day, user_id, cat, COUNT(*) AS sessions, SUM(duration) AS duration
FROM dwd_session
GROUP BY period, day, user_id, cat;

CREATE TABLE dws_user_cat_period AS
SELECT period, user_id, cat, SUM(sessions) AS sessions, SUM(duration) AS duration, COUNT(*) AS days
FROM dws_user_cat_day
GROUP BY period, user_id, cat;

CREATE INDEX idx_ucp ON dws_user_cat_period (user_id, cat, period);
