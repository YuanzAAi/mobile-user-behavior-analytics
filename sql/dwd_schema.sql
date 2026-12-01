-- DWD：修复后的 20 类常用 APP 会话明细，一行为一次会话
CREATE TABLE dwd_session (
    period   INTEGER,  -- 1 = 第 1–15 天，2 = 第 16–30 天
    day      INTEGER,  -- 会话开始日（第几天）
    user_id  INTEGER,
    app_id   INTEGER,
    cat      TEXT,     -- APP 类别 a–t
    slot     INTEGER,  -- 开始时段：0 凌晨 / 1 上午 / 2 下午 / 3 晚上
    duration INTEGER   -- 会话时长（秒）
);

-- 维度：用户分层（30 天口径的 K-means 分层）
CREATE TABLE dim_user (
    user_id INTEGER PRIMARY KEY,
    tier    TEXT
);
