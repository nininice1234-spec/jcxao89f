import concurrent.futures
import json
import os
import socket
import time
from datetime import datetime, timedelta, timezone

import baostock as bs
import numpy as np
import pandas as pd
import requests

# 防止任何底层网络调用死等
socket.setdefaulttimeout(15)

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

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
})


def fetch_hs300_list():
    """优先从中证指数公开接口拉取沪深300成分股，失败则回退 baostock"""
    try:
        url = "https://csi-web-dev.oss-cn-shanghai-finance-1-pub.aliyuncs.com/static/html/csindex/public/uploads/file/autofile/closeweight/000300closeweight.xls"
        resp = SESSION.get(url, timeout=15)
        if resp.status_code == 200 and len(resp.content) > 5000:
            df = pd.read_excel(resp.content)
            code_col = [c for c in df.columns if "成分券代码" in str(c) or "Code" in str(c)][0]
            name_col = [c for c in df.columns if "成分券名称" in str(c) or "Name" in str(c)][0]
            stocks = []
            for _, row in df.iterrows():
                code = str(row[code_col]).strip().zfill(6)
                name = str(row[name_col]).strip()
                prefix = "sh" if code.startswith(("6", "9")) else "sz"
                stocks.append((f"{prefix}{code}", code, name))
            if len(stocks) >= 250:
                print(f"Fetched HS300 from CSIndex: {len(stocks)}")
                return stocks
    except Exception as e:
        print(f"CSIndex fallback: {e}")

    # 备用：baostock 只拉名单（1秒完成）
    lg = bs.login()
    try:
        rs = bs.query_hs300_stocks()
        stocks = []
        while rs.error_code == "0" and rs.next():
            row = rs.get_row_data()
            if len(row) >= 3:
                bs_code = row[1]  # sh.600000
                code = bs_code.split(".")[-1]
                prefix = bs_code.split(".")[0]
                stocks.append((f"{prefix}{code}", code, row[2]))
        print(f"Fetched HS300 from baostock: {len(stocks)}")
        return stocks
    finally:
        bs.logout()


def fetch_kline_tencent(symbol, days=720):
    """通过腾讯财经免费公开前复权日线接口拉取近3年数据（全球CDN极快）"""
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,,,{days},qfq"
    for attempt in range(3):
        try:
            r = SESSION.get(url, timeout=10)
            if r.status_code != 200:
                time.sleep(0.3 * (attempt + 1))
                continue
            j = r.json()
            node = j.get("data", {}).get(symbol, {})
            rows = node.get("qfqday") or node.get("day")
            if not rows or len(rows) < 60:
                return None
            # 行格式: [date, open, close, high, low, volume, ...]
            parsed = []
            for row in rows:
                if len(row) < 6:
                    continue
                parsed.append((
                    str(row[0]),
                    float(row[1]),
                    float(row[3]),
                    float(row[4]),
                    float(row[2]),
                    float(row[5]),
                ))
            df = pd.DataFrame(parsed, columns=["date", "open", "high", "low", "close", "volume"])
            df = df[df["volume"] > 0].drop_duplicates(subset=["date"]).reset_index(drop=True)
            return df
        except Exception:
            time.sleep(0.3 * (attempt + 1))
    return None


def calc_boll_pos(price, lower, mid, upper):
    """0.0 = 最左上轨，0.5 = 中线，1.0 = 最右下轨（越靠右越便宜）"""
    span = upper - lower
    if span <= 0:
        return 0.5, "中线附近"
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


def build_series_from_df(df_in, max_rows):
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
        series.append([
            str(row["date"])[2:],
            round(float(row["open"]), 2),
            round(float(row["high"]), 2),
            round(float(row["low"]), 2),
            round(float(row["close"]), 2),
            round(float(u), 2),
            round(float(m), 2),
            round(float(l_val), 2),
            int(round(float(row["volume"]))),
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


def analyze_stock(code_6, name, df):
    if df is None or len(df) < 120:
        return None

    latest = df.iloc[-1]
    prev = df.iloc[-2]
    price = float(latest["close"])
    lot_cost = round(price * 100, 2)
    is_st = ("ST" in name.upper()) or ("退" in name)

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
        "pos": pos_right,
        "zone_text": zone_text,
    }

    weekly_df = resample_weekly(df)
    chart_d_short = build_series_from_df(df, 65)
    chart_w_long = build_series_from_df(weekly_df, 156)

    if is_st:
        reason = "属于风险警示股，不碰"
        return {
            "code": code_6,
            "name": name,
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
        score += pos_right * 30.0
        score += max(0.0, (PARAMS["MAX_BANDWIDTH"] - bw_now) * 80.0)

    chart_d_full = build_series_from_df(df, 240) if qualified else chart_d_short

    return {
        "code": code_6,
        "name": name,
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


def process_one(item):
    symbol, code_6, name = item
    df = fetch_kline_tencent(symbol, days=720)
    return analyze_stock(code_6, name, df)


def main():
    t0 = time.time()
    tz_bj = timezone(timedelta(hours=8))
    now_bj = datetime.now(tz_bj)

    hs300 = fetch_hs300_list()
    if len(hs300) < 200:
        raise RuntimeError(f"HS300 list too short: {len(hs300)}")

    all_stocks = {}
    qualified_list = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        for res in pool.map(process_one, hs300):
            if res is None:
                continue
            stock_entry = {
                k: v for k, v in res.items() if k not in ("score", "chart_d_full")
            }
            all_stocks[res["code"]] = stock_entry
            if res["qualified"]:
                qualified_list.append(res)

    if len(all_stocks) < 150:
        raise RuntimeError(f"Too few stocks fetched ({len(all_stocks)}), aborting.")

    qualified_list.sort(key=lambda x: x["score"], reverse=True)
    picks = []
    for item in qualified_list[: PARAMS["MAX_PICKS"]]:
        entry = {
            k: v for k, v in item.items() if k not in ("score", "chart_d", "chart_d_full")
        }
        entry["chart_d"] = item["chart_d_full"]
        picks.append(entry)

    output = {
        "updated_at": now_bj.strftime("%m-%d %H:%M 更新"),
        "trade_date": now_bj.strftime("%Y-%m-%d"),
        "total_scanned": len(all_stocks),
        "picks": picks,
        "all_stocks": all_stocks,
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))

    print(f"Done in {time.time() - t0:.1f}s! Scanned {len(all_stocks)} stocks, picked {len(picks)} stocks.")


if __name__ == "__main__":
    main()
