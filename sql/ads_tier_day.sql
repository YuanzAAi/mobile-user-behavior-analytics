-- ADS：各用户分层每日时长
SELECT d.day, u.tier, SUM(d.duration) / 3600.0 AS hours
FROM dws_user_cat_day d JOIN dim_user u USING (user_id)
GROUP BY d.day, u.tier;
