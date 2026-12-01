-- ADS：各用户分层两个时段的总时长
SELECT u.tier,
       SUM(CASE WHEN d.period = 1 THEN d.duration ELSE 0 END) / 3600.0 AS hours_p1,
       SUM(CASE WHEN d.period = 2 THEN d.duration ELSE 0 END) / 3600.0 AS hours_p2
FROM dws_user_cat_period d JOIN dim_user u USING (user_id)
GROUP BY u.tier;
