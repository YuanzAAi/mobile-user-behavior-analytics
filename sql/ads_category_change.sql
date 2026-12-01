-- ADS：各类别两个时段的渗透率、留存率、新增用户占比与时长变化
WITH users AS (
    SELECT period, COUNT(DISTINCT user_id) AS n FROM dws_user_cat_period GROUP BY period),
pen AS (
    SELECT cat,
           SUM(period = 1) AS users_p1,
           SUM(period = 2) AS users_p2,
           SUM(CASE WHEN period = 1 THEN duration ELSE 0 END) / 3600.0 AS hours_p1,
           SUM(CASE WHEN period = 2 THEN duration ELSE 0 END) / 3600.0 AS hours_p2
    FROM dws_user_cat_period
    GROUP BY cat),
kept AS (
    SELECT a.cat, COUNT(*) AS retained
    FROM dws_user_cat_period a
    JOIN dws_user_cat_period b ON b.user_id = a.user_id AND b.cat = a.cat AND b.period = 2
    WHERE a.period = 1
    GROUP BY a.cat)
SELECT cat,
       users_p1 * 1.0 / (SELECT n FROM users WHERE period = 1) AS penetration_p1,
       users_p2 * 1.0 / (SELECT n FROM users WHERE period = 2) AS penetration_p2,
       COALESCE(retained, 0) * 1.0 / users_p1 AS retention,
       (users_p2 - COALESCE(retained, 0)) * 1.0 / users_p2 AS new_user_share,
       hours_p1,
       hours_p2,
       hours_p2 - hours_p1 AS delta_hours,
       (hours_p2 - hours_p1) / SUM(hours_p2 - hours_p1) OVER () AS contribution
FROM pen LEFT JOIN kept USING (cat)
ORDER BY delta_hours;
