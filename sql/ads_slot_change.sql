-- ADS：各时段两个时段的总时长
SELECT slot,
       SUM(CASE WHEN period = 1 THEN duration ELSE 0 END) / 3600.0 AS hours_p1,
       SUM(CASE WHEN period = 2 THEN duration ELSE 0 END) / 3600.0 AS hours_p2
FROM dwd_session
GROUP BY slot
ORDER BY slot;
