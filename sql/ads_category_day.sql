-- ADS：各类别每日时长、当日占比与当日排名
SELECT day, cat, SUM(duration) / 3600.0 AS hours,
       SUM(duration) * 1.0 / SUM(SUM(duration)) OVER (PARTITION BY day) AS share,
       RANK() OVER (PARTITION BY day ORDER BY SUM(duration) DESC) AS rank_in_day
FROM dws_user_cat_day
GROUP BY day, cat;
