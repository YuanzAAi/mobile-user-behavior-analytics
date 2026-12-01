-- ADS：各时段每日时长
SELECT day, slot, SUM(duration) / 3600.0 AS hours
FROM dwd_session
GROUP BY day, slot;
