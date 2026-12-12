import json
import os
import time
from datetime import datetime, timedelta, timezone

import baostock as bs
import numpy as np
import pandas as pd

# ==========================================================
# 可微调参数（以后觉得筛出的股票太少或太多，只改这里即可）
# ==========================================================
PARAMS = {
    "MAX_PICKS": 8,            # 每日精选最多展示几只
    "MAX_BANDWIDTH": 0.22,     # 波动稳当度上限（改大=放宽，改小=更严）
    "MIN_BELOW_MA_PCT": 0.5,   # 至少比近20天平均价便宜多少%（改小=放宽）
    "MAX_BELOW_LOWER": 0.98,   # 允许轻微碰到底部边界的容忍度
    "VOL_SHRINK_RATIO": 0.95,  # 近5天交易量比近20天减少的比例（改大=放宽）
    "VOL_WARMUP_MIN": 1.15,    # 回暖时今天交易量比近5天放大的下限
    "VOL_WARMUP_MAX": 2.60,    # 回暖时今天交易量放大的上限（排除异常暴涨）
}

OUTPUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "stocks.json",
)


def to_float(val, default=np.nan):
    try:
        if val is None or val == "":
            return default
        return float(val)
    except Exception:
        return default


def fetch_industry_map():
    rs = bs.query_stock_industry()
    mapping = {}
    while rs.error_code == "0" and rs.next():
        row = rs.get_row_data()
        if len(row) >= 4:
            code = row[1]
            ind = row[3].strip() if row[3] else ""
            if ind:
                clean = "".join(ch for ch in ind if not ch.isascii())
                mapping[code] = clean[:4] if clean else ind[:4]
    return mapping


def fetch_hs300_list():
    rs = bs.query_hs300_stocks()
    stocks = []
    while rs.error_code == "0" and rs.next():
        row = rs.get_row_data()
        if len(row) >= 3:
            stocks.append((row[1], row[2]))
    return stocks


def fetch_kline(bs_code, start_date, end_date):
    fields = "date,open,high,low,close,volume,peTTM,isST"
    for attempt in range(3):
        rs = bs.query_history_k_data_plus(
            bs_code,
            fields,
            start_date=start_date,
            end_date=end_date,
            frequency="d",
            adjustflag="2",
        )
        if rs.error_code == "0":
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
            if rows:
                return pd.DataFrame(rows, columns=rs.fields)
        time.sleep(0.4 * (attempt + 1))
    return None


def calc_boll_pos(price, lower, mid, upper):
    """
    计算当前价格在布林线中的位置：
    ratio: 0.0 = 正好在最左侧上轨(最高点)，0.5 = 中轨，1.0 = 正好在最右侧下轨(最低点)
    （与用户直觉一致：左=上轨，中=中线，右=下轨，越靠右越便宜）
    """
    span = upper - lower
    if span <= 0:
        return 0.5, "中线附近"
    # 距上轨的比例：0=上轨(左)，1=下轨(右)
    pos_right = (upper - price) / span
    clamped = max(0.0, min(1.0, pos_right))
    if pos_right > 1.0:
        zone = "略低于下轨"
    elif pos_right >= 0.80:
        zone = "下半区 · 很靠近下轨"
    elif pos_right >= 0.55:
        zone = "下半区 · 偏低位置"
    elif pos_right >= 0.45:
        zone = "中线附近"
    elif pos_right >= 0.20:
        zone = "上半区 · 偏高位置"
    elif pos_right >= 0.0:
        zone = "上半区 · 靠近上轨"
    else:
        zone = "高于上轨"
    return round(clamped, 3), zone


def build_series_from_df(df_in, max_rows, date_slice=2):
    df = df_in.copy()
    ma20 = df["close"].rolling(20).mean()
    std20 = df["close"].rolling(20).std()
    up = ma20 + 2 * std20
    lo = ma20 - 2 * std20

    sub = df.tail(max_rows)
    u_sub = up.tail(max_rows).values
    m_sub = ma20.tail(max_rows).values
    l_sub = lo.tail(max_rows).values

    series = []
    for i, (_, row) in enumerate(sub.iterrows()):
        u, m, l_val = u_sub[i], m_sub[i], l_sub[i]
        if np.isnan(u) or np.isnan(m) or np.isnan(l_val):
            continue
        dt_str = str(row["date"])[date_slice:]  # YY-MM-DD
        series.append([
            dt_str,
            round(float(row["open"]), 2),
            round(float(row["high"]), 2),
            round(float(row["low"]), 2),
            round(float(row["close"]), 2),
            round(float(u), 2),
            round(float(m), 2),
            round(float(l_val), 2),
            int(round(float(row["volume"]) / 100.0)),
        ])
    return series


def resample_weekly(df):
    w = df.copy()
    w["dt"] = pd.to_datetime(w["date"])
    w = w.set_index("dt")
    agg = w.resample("W-FRI").agg({
        "date": "last",
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["close"])
    return agg.reset_index(drop=True)


def analyze_stock(code_6, name, industry, df):
    df = df.copy()
    for col in ["open", "high", "low", "close", "volume", "peTTM"]:
        df[col] = df[col].apply(to_float)
    df = df.dropna(subset=["close", "volume"])
    df = df[df["volume"] > 0].reset_index(drop=True)

    if len(df) < 120:
        return None

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    price = float(latest["close"])
    lot_cost = round(price * 100, 2)
    is_st = str(latest.get("isST", "0")) == "1"
    pe_ttm = float(latest["peTTM"]) if not np.isnan(latest["peTTM"]) else 10.0

    # 布林线计算（20日）
    ma20_series = df["close"].rolling(20).mean()
    std20_series = df["close"].rolling(20).std()
    upper_series = ma20_series + 2 * std20_series
    lower_series = ma20_series - 2 * std20_series
    bw_series = (upper_series - lower_series) / ma20_series

    ma20 = float(ma20_series.iloc[-1])
    upper = float(upper_series.iloc[-1])
    lower = float(lower_series.iloc[-1])
    lower_3 = float(lower_series.iloc[-4])
    bw_now = float(bw_series.iloc[-1])
    bw_5 = float(bw_series.iloc[-6])

    pos_right, zone_text = calc_boll_pos(price, lower, ma20, upper)
    boll_info = {
        "upper": round(upper, 2),
        "mid": round(ma20, 2),
        "lower": round(lower, 2),
        "pos": pos_right,       # 0=最左上轨，0.5=中线，1=最右下轨
        "zone_text": zone_text,
    }

    weekly_df = resample_weekly(df)
    chart_d_short = build_series_from_df(df, 65)      # 近3个月日线
    chart_w_long = build_series_from_df(weekly_df, 156)  # 近3年周线

    if is_st or pe_ttm <= 0:
        reason = "属于风险警示股，不碰" if is_st else "近一年公司处于亏损，不碰"
        return {
            "code": code_6,
            "name": name,
            "industry": industry,
            "price": round(price, 2),
            "lot_cost": lot_cost,
            "qualified": False,
            "signal": "none",
            "signal_label": "暂不建议买",
            "verdict": reason,
            "near_ceiling": False,
            "boll": boll_info,
            "score": -1,
            "summary": reason,
            "checks": [
                {"title": "长期方向", "pass": False, "text": reason},
                {"title": "近期稳当度", "pass": False, "text": "已直接排除"},
                {"title": "布林位置", "pass": False, "text": "已直接排除"},
                {"title": "买卖力道", "pass": False, "text": "已直接排除"},
            ],
            "chart_d": chart_d_short,
            "chart_d_full": chart_d_short,
            "chart_w": chart_w_long,
        }

    closes = df["close"].values
    vols = df["volume"].values

    # 大前提：近2~3年大方向整体慢慢向上，且当前处于回调中
    n = len(closes)
    half = n // 2
    first_half_avg = float(np.mean(closes[:half]))
    second_half_avg = float(np.mean(closes[half:]))
    x = np.arange(n, dtype=float)
    slope = float(np.polyfit(x, closes, 1)[0])
    recent_high_60 = float(np.max(closes[-60:]))
    pullback_from_high = (recent_high_60 - price) / recent_high_60 * 100.0

    long_trend_up = (second_half_avg > first_half_avg * 1.03) and (slope > 0)
    in_pullback = pullback_from_high >= 1.5
    pass_trend = long_trend_up and in_pullback

    if not long_trend_up:
        trend_text = "近两三年整体偏弱或横着没怎么涨，暂不符合大方向"
    elif not in_pullback:
        trend_text = "长期向上，但目前刚创近期高点，还没回调"
    else:
        trend_text = f"近两三年整体慢慢往上走，目前从近期高点回调了 {pullback_from_high:.1f}%"

    # 第1步：布林宽度稳当度
    ret_1 = (price - float(prev["close"])) / float(prev["close"]) * 100.0
    ret_5 = (price - float(closes[-6])) / float(closes[-6]) * 100.0
    ret_prev5 = (float(closes[-6]) - float(closes[-11])) / float(closes[-11]) * 100.0
    ret_3 = (price - float(closes[-4])) / float(closes[-4]) * 100.0

    sharp_drop_open = (bw_now > bw_5 * 1.35 and ret_5 < -4.0) or (ret_1 < -5.5)
    bw_ok = bw_now <= PARAMS["MAX_BANDWIDTH"]
    pass_steady = (not sharp_drop_open) and bw_ok

    if sharp_drop_open:
        steady_text = "布林线正在向下张大猛跌，先别碰"
    elif not bw_ok:
        steady_text = "布林线上下跨度较大，近期晃得比较厉害"
    else:
        steady_text = "布林线宽度平稳，没有急跌张口"

    # 第2步：布林位置
    below_ma_pct = (ma20 - price) / ma20 * 100.0
    near_ceiling = price >= upper * 0.985
    not_broken_floor = price >= lower * PARAMS["MAX_BELOW_LOWER"]
    pass_pos = (below_ma_pct >= PARAMS["MIN_BELOW_MA_PCT"]) and not_broken_floor

    if below_ma_pct < PARAMS["MIN_BELOW_MA_PCT"]:
        if near_ceiling:
            pos_text = f"{zone_text}，不追高"
        else:
            pos_text = f"{zone_text}，在中线之上或附近，不算便宜"
    elif not not_broken_floor:
        pos_text = "已经明显跌出布林下轨，先等企稳"
    else:
        pos_text = f"{zone_text}（上 {upper:.2f} · 中 {ma20:.2f} · 下 {lower:.2f}）"

    # 第3步：跌势踩刹车
    slowing_down = (ret_5 > ret_prev5) or (ret_3 >= -1.2)
    not_falling_fast = ret_5 > -5.5
    pass_brake = slowing_down and not_falling_fast

    # 第4步：买卖力道
    vol_1 = float(vols[-1])
    vol_5 = float(np.mean(vols[-5:]))
    vol_20 = float(np.mean(vols[-20:]))

    floor_flat = (lower - lower_3) / lower_3 >= -0.006 if lower_3 > 0 else False
    vol_ratio_warmup = vol_1 / vol_5 if vol_5 > 0 else 0
    vol_ratio_calm = vol_5 / vol_20 if vol_20 > 0 else 1

    is_warmup = (
        pass_brake
        and floor_flat
        and (ret_3 >= -0.6)
        and (ret_1 >= 0)
        and (PARAMS["VOL_WARMUP_MIN"] <= vol_ratio_warmup <= PARAMS["VOL_WARMUP_MAX"])
    )
    is_calm = pass_brake and (vol_ratio_calm <= PARAMS["VOL_SHRINK_RATIO"])

    pass_force = is_warmup or is_calm
    if not pass_brake:
        force_text = "还在继续往下掉，没看到刹车迹象"
    elif is_warmup:
        force_text = "近几天走平，下轨托住，买的人开始变多"
    elif is_calm:
        force_text = "跌势明显变慢，卖的人变少了"
    else:
        force_text = "跌势略有放缓，但买卖信号还不明显"

    qualified = pass_trend and pass_steady and pass_pos and pass_force

    if qualified and is_warmup:
        signal = "warmup"
        signal_label = "大概率回暖了"
        verdict = "四项全过，有回暖迹象"
        summary = "布林线平稳 · 跌势停了，买的人变多"
    elif qualified and is_calm:
        signal = "calm"
        signal_label = "跌势变慢 · 卖的人少了"
        verdict = "符合稳健回调条件，可放入观察"
        summary = "布林线平稳 · 交易变冷清，快跌不动了"
    else:
        signal = "none"
        signal_label = "暂不建议买"
        if not pass_trend:
            verdict = "卡在长期方向：" + trend_text
        elif not pass_steady:
            verdict = "卡在近期稳当度：" + steady_text
        elif not pass_pos:
            verdict = "卡在布林位置：" + pos_text
        else:
            verdict = "卡在买卖力道：" + force_text
        summary = verdict

    score = 0.0
    if qualified:
        score += 100.0 if is_warmup else 60.0
        score += pos_right * 30.0  # 越靠右(越接近下轨)分越高
        score += max(0.0, (PARAMS["MAX_BANDWIDTH"] - bw_now) * 80.0)

    chart_d_full = build_series_from_df(df, 250) if qualified else chart_d_short

    return {
        "code": code_6,
        "name": name,
        "industry": industry,
        "price": round(price, 2),
        "lot_cost": lot_cost,
        "qualified": qualified,
        "signal": signal,
        "signal_label": signal_label,
        "verdict": verdict,
        "near_ceiling": bool(near_ceiling),
        "boll": boll_info,
        "score": round(score, 2),
        "summary": summary,
        "checks": [
            {"title": "长期方向", "pass": bool(pass_trend), "text": trend_text},
            {"title": "近期稳当度", "pass": bool(pass_steady), "text": steady_text},
            {"title": "布林位置", "pass": bool(pass_pos), "text": pos_text},
            {"title": "买卖力道", "pass": bool(pass_force), "text": force_text},
        ],
        "chart_d": chart_d_short,
        "chart_d_full": chart_d_full,
        "chart_w": chart_w_long,
    }


def main():
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login failed: {lg.error_msg}")

    try:
        tz_bj = timezone(timedelta(hours=8))
        now_bj = datetime.now(tz_bj)
        end_date = now_bj.strftime("%Y-%m-%d")
        start_date = (now_bj - timedelta(days=1150)).strftime("%Y-%m-%d")

        industry_map = fetch_industry_map()
        hs300 = fetch_hs300_list()
        print(f"Fetched HS300 list: {len(hs300)} stocks")

        all_stocks = {}
        qualified_list = []

        for idx, (bs_code, name) in enumerate(hs300, 1):
            code_6 = bs_code.split(".")[-1]
            ind = industry_map.get(bs_code, "龙头")
            df = fetch_kline(bs_code, start_date, end_date)
            if df is None or df.empty:
                continue
            res = analyze_stock(code_6, name, ind, df)
            if res is None:
                continue

            stock_entry = {
                k: v for k, v in res.items() if k not in ("score", "chart_d_full")
            }
            all_stocks[code_6] = stock_entry

            if res["qualified"]:
                qualified_list.append(res)

            if idx % 50 == 0:
                print(f"Processed {idx}/{len(hs300)}...")

        if len(all_stocks) < 150:
            raise RuntimeError(f"Too few stocks fetched ({len(all_stocks)}), aborting overwrite.")

        qualified_list.sort(key=lambda x: x["score"], reverse=True)
        picks = []
        for item in qualified_list[: PARAMS["MAX_PICKS"]]:
            entry = {
                k: v for k, v in item.items() if k not in ("score", "chart_d", "chart_d_full")
            }
            entry["chart_d"] = item["chart_d_full"]  # 精选池带完整近1年日线+近3年周线
            picks.append(entry)

        output = {
            "updated_at": now_bj.strftime("%m-%d %H:%M 更新"),
            "trade_date": end_date,
            "total_scanned": len(all_stocks),
            "picks": picks,
            "all_stocks": all_stocks,
        }

        os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, separators=(",", ":"))

        print(f"Done! Scanned {len(all_stocks)} stocks, picked {len(picks)} stocks.")
    finally:
        bs.logout()


if __name__ == "__main__":
    main()
