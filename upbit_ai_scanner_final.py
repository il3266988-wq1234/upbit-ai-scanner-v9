# -*- coding: utf-8 -*-
"""Upbit AI Scanner V16 - Streamlit
- Upbit KRW market, public API only (no API key, no order execution)
- 1h/4h RSI38 and RSI50+ scans, daily RSI50 within 20 days, 4h low-RSI 3-day consolidation
- Heikin-Ashi pattern context; 4h 20-day SMA uses actual candle closes
- 4h indicators and patterns include the live forming candle at request time
- Live/forming signals are marked provisional; completed-candle signals remain separately available
- 4h three-day gradual-uptrend/consolidation scan (18 candles, <=5% range)
- Daily Bollinger middle-line upward-cross history in the last 20 completed daily candles
"""
import time
import threading
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
import streamlit as st

BASE = "https://api.upbit.com/v1"
KST = timezone(timedelta(hours=9))
UTC = timezone.utc
TIMEOUT = 20
MIN_INTERVAL = 0.12
_lock = threading.Lock()
_last_call = 0.0
_session_local = threading.local()


def _thread_session():
    """ThreadPoolExecutor 각 작업 스레드가 독립 requests.Session을 재사용한다."""
    session = getattr(_session_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"Accept": "application/json", "User-Agent": "UpbitAIScanner/16.1"})
        _session_local.session = session
    return session


def api_get(path, params=None, retries=5):
    global _last_call
    last_error = None
    for attempt in range(retries):
        try:
            with _lock:
                wait = MIN_INTERVAL - (time.monotonic() - _last_call)
                if wait > 0:
                    time.sleep(wait)
                _last_call = time.monotonic()
            response = _thread_session().get(BASE + path, params=params, timeout=TIMEOUT)
            if response.status_code == 429:
                last_error = RuntimeError("HTTP 429: 업비트 API 요청 제한 응답")
                time.sleep(min(2 ** attempt, 12))
                continue
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_error = exc
            time.sleep(min(1 + attempt, 6))
    raise RuntimeError(f"Upbit API 오류 {path}: {last_error}")


def parse_utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def fetch_candles(path, market, count):
    rows, cursor = [], None
    while len(rows) < count:
        params = {"market": market, "count": min(200, count - len(rows))}
        if cursor:
            params["to"] = cursor
        page = api_get(path, params)
        if not page:
            break
        rows.extend(page)
        oldest = page[-1].get("candle_date_time_utc")
        if not oldest or len(page) < 2:
            break
        cursor = oldest
    unique = {r["candle_date_time_utc"]: r for r in rows if r.get("candle_date_time_utc")}
    return sorted(unique.values(), key=lambda x: x["candle_date_time_utc"])


def completed_rows(rows, minutes, scan_time):
    out = []
    for row in rows:
        try:
            start = parse_utc(row["candle_date_time_utc"])
            if start + timedelta(minutes=minutes) <= scan_time:
                out.append(row)
        except Exception:
            continue
    return out


def rsi(values, period=14):
    n = len(values)
    out = [None] * n
    if n <= period:
        return out
    gains = [max(values[i] - values[i - 1], 0.0) for i in range(1, n)]
    losses = [max(values[i - 1] - values[i], 0.0) for i in range(1, n)]
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period
    # 상승·하락이 모두 없는 횡보 구간은 RSI 중립값 50으로 처리.
    if avg_g == 0 and avg_l == 0:
        out[period] = 50.0
    elif avg_l == 0:
        out[period] = 100.0
    elif avg_g == 0:
        out[period] = 0.0
    else:
        out[period] = 100.0 - 100.0 / (1 + avg_g / avg_l)
    for i in range(period + 1, n):
        j = i - 1
        avg_g = (avg_g * (period - 1) + gains[j]) / period
        avg_l = (avg_l * (period - 1) + losses[j]) / period
        if avg_g == 0 and avg_l == 0:
            out[i] = 50.0
        elif avg_l == 0:
            out[i] = 100.0
        elif avg_g == 0:
            out[i] = 0.0
        else:
            out[i] = 100.0 - 100.0 / (1 + avg_g / avg_l)
    return out


def ema(values, period):
    if len(values) < period:
        return [None] * len(values)
    out = [None] * (period - 1)
    current = sum(values[:period]) / period
    out.append(current)
    alpha = 2 / (period + 1)
    for value in values[period:]:
        current = alpha * value + (1 - alpha) * current
        out.append(current)
    return out


def heikin_ashi(rows):
    result, prev_o, prev_c = [], None, None
    for row in rows:
        o, h, l, c = [float(row[k]) for k in ("opening_price", "high_price", "low_price", "trade_price")]
        hc = (o + h + l + c) / 4
        ho = (o + c) / 2 if prev_o is None else (prev_o + prev_c) / 2
        result.append({"open": ho, "high": max(h, ho, hc), "low": min(l, ho, hc), "close": hc, "green": hc > ho})
        prev_o, prev_c = ho, hc
    return result


def cross_up(series, level):
    if len(series) < 2 or series[-2] is None or series[-1] is None:
        return False
    return series[-2] < level <= series[-1] and series[-1] > series[-2]



def ha20_consolidation(ha, actual_closes, lookback=8, ma_period=120, near_pct=1.5, band_pct=2.0,
                       max_range_pct=4.5, min_turns=2):
    """4시간 하이킨아시 종가를 일반 캔들 실제 종가로 계산한 SMA120(20일선)과 비교.

    actual_closes에는 요청 시각의 진행 중 4시간봉 현재가도 마지막 값으로 포함한다.
    따라서 현재봉을 포함한 최신 SMA120과 HA 움직임의 밀착 상태를 실시간 평가한다.
    """
    ha_closes = [float(x["close"]) for x in ha]
    ma20 = []
    for i in range(len(actual_closes)):
        ma20.append(sum(actual_closes[i-ma_period+1:i+1]) / ma_period
                    if i >= ma_period-1 else None)

    if len(ha_closes) < lookback or len(ma20) < lookback or ma20[-1] is None:
        return {
            "matched": False, "distance_pct": None, "near_count": 0,
            "direction_turns": 0, "range_pct": None, "ma_slope_pct": None,
            "pattern_score": 0, "ma20": ma20[-1] if ma20 else None
        }

    recent_c = ha_closes[-lookback:]
    recent_ma = ma20[-lookback:]
    distances = [abs(c - m) / m * 100 for c, m in zip(recent_c, recent_ma) if m]
    distance_pct = distances[-1] if distances else None
    near_count = sum(d <= band_pct for d in distances)

    # HA 종가의 방향이 상승↔하락으로 바뀐 횟수
    diffs = [recent_c[i] - recent_c[i-1] for i in range(1, len(recent_c))]
    signs = [1 if d > 0 else (-1 if d < 0 else 0) for d in diffs]
    signs = [v for v in signs if v != 0]
    direction_turns = sum(signs[i] != signs[i-1] for i in range(1, len(signs)))

    recent_highs = [float(x["high"]) for x in ha[-lookback:]]
    recent_lows = [float(x["low"]) for x in ha[-lookback:]]
    range_pct = ((max(recent_highs) - min(recent_lows)) / recent_c[-1] * 100
                 if recent_c[-1] else None)

    # 기울기는 HA-SMA가 아니라 실제 종가 SMA120(20일선)의 변화율
    old_ma = ma20[-lookback]
    ma_slope_pct = ((ma20[-1] - old_ma) / old_ma * 100) if old_ma else None

    matched = bool(
        distance_pct is not None and distance_pct <= near_pct
        and near_count >= lookback - 2
        and direction_turns >= min_turns
        and range_pct is not None and range_pct <= max_range_pct
        and ma_slope_pct is not None and abs(ma_slope_pct) <= 1.0
    )

    proximity_points = max(0, 40 - (distance_pct or 99) * 20)
    near_points = near_count / lookback * 25
    turns_points = min(direction_turns / 4, 1) * 15
    range_points = max(0, 15 - (range_pct or 99) * 2)
    slope_points = max(0, 5 - abs(ma_slope_pct or 99) * 5) if ma_slope_pct is not None else 0
    pattern_score = round(proximity_points + near_points + turns_points + range_points + slope_points)

    return {
        "matched": matched, "distance_pct": distance_pct, "near_count": near_count,
        "direction_turns": direction_turns, "range_pct": range_pct,
        "ma_slope_pct": ma_slope_pct, "pattern_score": pattern_score,
        "ma20": ma20[-1],
    }


def gentle_uptrend_3d(rows, lookback=18, max_range_pct=5.0):
    """최근 18개 완성 4시간봉(약 3일)의 좁은 횡보형 완만한 우상향 패턴."""
    if len(rows) < lookback:
        return {"matched": False, "range_pct": None, "change_pct": None,
                "slope_pct": None, "higher_lows": 0, "score": 0}
    part = rows[-lookback:]
    closes = [float(x["trade_price"]) for x in part]
    highs = [float(x["high_price"]) for x in part]
    lows = [float(x["low_price"]) for x in part]
    base = closes[0] or 1.0
    range_pct = (max(highs) - min(lows)) / base * 100
    change_pct = (closes[-1] / base - 1) * 100
    # 회귀 직선의 기울기를 시작 종가 대비 %로 환산
    xs = list(range(lookback))
    xbar, ybar = sum(xs)/lookback, sum(closes)/lookback
    denom = sum((x-xbar)**2 for x in xs) or 1
    slope = sum((x-xbar)*(y-ybar) for x,y in zip(xs, closes)) / denom
    slope_pct = slope * (lookback-1) / base * 100
    higher_lows = sum(lows[i] > lows[i-1] for i in range(1, lookback))
    # 급등이 아닌 완만한 상승: 양의 순변화/회귀기울기, 범위 제한, 일정한 저점 개선
    matched = range_pct <= max_range_pct and change_pct > 0 and slope_pct > 0 and higher_lows >= 8
    score = round(max(0, min(35, (max_range_pct-range_pct)/max_range_pct*35))
                  + max(0, min(35, slope_pct*12))
                  + max(0, min(20, change_pct*5))
                  + min(10, higher_lows/17*10))
    return {"matched": bool(matched), "range_pct": range_pct,
            "change_pct": change_pct, "slope_pct": slope_pct,
            "higher_lows": higher_lows, "score": score}



def rsi_low_consolidation_3d(rows, rsi_values, lookback=18, max_rsi=40.0, max_rsi_spread=12.0, max_price_range_pct=5.0):
    """최근 18개 완성 4시간봉(약 3일) 동안 RSI가 낮은 구간에서 좁게 움직인 종목."""
    if len(rows) < lookback or len(rsi_values) < lookback:
        return {"matched": False, "rsi_avg": None, "rsi_min": None, "rsi_max": None,
                "rsi_spread": None, "price_range_pct": None, "bars": 0}
    recent_rsi = rsi_values[-lookback:]
    if any(v is None for v in recent_rsi):
        return {"matched": False, "rsi_avg": None, "rsi_min": None, "rsi_max": None,
                "rsi_spread": None, "price_range_pct": None, "bars": lookback}
    recent_rsi = [float(v) for v in recent_rsi]
    highs = [float(x["high_price"]) for x in rows[-lookback:]]
    lows = [float(x["low_price"]) for x in rows[-lookback:]]
    base = float(rows[-1]["trade_price"]) or 1.0
    price_range = (max(highs) - min(lows)) / base * 100
    rsi_avg, rsi_min, rsi_max = sum(recent_rsi) / lookback, min(recent_rsi), max(recent_rsi)
    spread = rsi_max - rsi_min
    matched = (rsi_avg <= max_rsi and rsi_max <= max_rsi + 5
               and spread <= max_rsi_spread and price_range <= max_price_range_pct)
    return {"matched": bool(matched), "rsi_avg": rsi_avg, "rsi_min": rsi_min,
            "rsi_max": rsi_max, "rsi_spread": spread, "price_range_pct": price_range,
            "bars": lookback}

def forming_snapshot(source_rows, minutes, scan_time):
    """API가 반환한 현재 진행 캔들이 있을 때만 미확정 지표를 별도 계산."""
    forming = []
    for row in source_rows:
        try:
            start = parse_utc(row["candle_date_time_utc"])
            if start <= scan_time < start + timedelta(minutes=minutes):
                forming.append(row)
        except Exception:
            pass
    if not forming:
        return {"available": False, "reason": "현재 진행 캔들 데이터가 API 응답에 없음", "row": None}
    row = max(forming, key=lambda x: x["candle_date_time_utc"])
    # 진행봉을 완성봉 배열 끝에 임시로 붙여 RSI/HA 참고값만 계산
    temp_rows = [r for r in source_rows if parse_utc(r["candle_date_time_utc"]) + timedelta(minutes=minutes) <= scan_time]
    temp_rows = sorted(temp_rows, key=lambda x: x["candle_date_time_utc"])
    temp_rows.append(row)
    temp_closes = [float(x["trade_price"]) for x in temp_rows]
    temp_rsi = rsi(temp_closes, 14)
    temp_ha = heikin_ashi(temp_rows)
    return {"available": True, "candle_start": parse_utc(row["candle_date_time_utc"]).astimezone(KST).strftime("%Y-%m-%d %H:%M KST"),
            "price": float(row.get("trade_price", 0)), "high": float(row.get("high_price", 0)),
            "low": float(row.get("low_price", 0)), "volume": float(row.get("candle_acc_trade_volume", 0)),
            "rsi": temp_rsi[-1], "ha_green": temp_ha[-1]["green"], "row": row}


def volume_surge(rows, lookback=20):
    """마지막 완성봉 거래량 / 직전 20개 완성봉 평균 거래량."""
    if len(rows) < lookback + 1:
        return {"ratio": None, "surge": False}
    prior = [float(x.get("candle_acc_trade_volume", 0) or 0) for x in rows[-lookback-1:-1]]
    latest = float(rows[-1].get("candle_acc_trade_volume", 0) or 0)
    avg = sum(prior) / len(prior) if prior else 0
    ratio = latest / avg if avg > 0 else None
    return {"ratio": ratio, "surge": bool(ratio is not None and ratio >= 1.5)}


def interval_analysis(market, path, minutes, count, scan_time, prefetched_rows=None):
    source_rows = prefetched_rows if prefetched_rows is not None else fetch_candles(path, market, count)
    source_rows = sorted(source_rows, key=lambda x: x["candle_date_time_utc"])
    rows = completed_rows(source_rows, minutes, scan_time)
    # 진행봉 잠정 분석은 요청된 4시간봉에만 적용한다.
    forming = (forming_snapshot(source_rows, minutes, scan_time) if minutes == 240
               else {"available": False, "reason": "완성봉 기준 분석", "row": None})
    if len(rows) < 30:
        raise ValueError(f"완성 캔들 부족({len(rows)}개)")

    live_rows = list(rows)
    live_row = forming.get("row") if forming.get("available") else None
    if live_row and (not live_rows or live_row["candle_date_time_utc"] != live_rows[-1]["candle_date_time_utc"]):
        live_rows.append(live_row)
    live_closes = [float(x["trade_price"]) for x in live_rows]
    confirmed_closes = [float(x["trade_price"]) for x in rows]
    confirmed_rsi = rsi(confirmed_closes, 14)
    live_rsi = rsi(live_closes, 14)
    ha_live = heikin_ashi(live_rows)
    ha_live_closes = [x["close"] for x in ha_live]
    vol = volume_surge(rows)
    if minutes == 240:
        # 20일선 밀착은 현재 진행봉을 반영한 잠정 상태로 계산하되,
        # 3일 완만한 우상향 패턴은 정의대로 최근 18개 완성봉만 사용한다.
        ha20_pattern = ha20_consolidation(ha_live, live_closes)
        gradual_pattern = gentle_uptrend_3d(rows)
        low_rsi_sideways = rsi_low_consolidation_3d(rows, confirmed_rsi)
    else:
        ha20_pattern = {"matched": False, "distance_pct": None, "near_count": 0,
                        "direction_turns": 0, "range_pct": None, "ma_slope_pct": None,
                        "pattern_score": 0, "ma20": None}
        gradual_pattern = {"matched": False, "range_pct": None, "change_pct": None,
                           "slope_pct": None, "higher_lows": 0, "score": 0}
        low_rsi_sideways = {"matched": False, "rsi_avg": None, "rsi_min": None,
                            "rsi_max": None, "rsi_spread": None, "price_range_pct": None, "bars": 0}

    e20, e50 = ema(ha_live_closes, 20), ema(ha_live_closes, 50)
    trend = bool(len(ha_live) >= 55 and ha_live[-1]["green"] and
                 e20[-1] is not None and e50[-1] is not None and
                 ha_live_closes[-1] > e20[-1] > e50[-1] and e20[-1] >= e20[-2])

    dt = parse_utc(rows[-1]["candle_date_time_utc"]).astimezone(KST)
    bb_cross_date = ""
    bb_above_after_recent_cross = False
    bb_mid_now = None
    if minutes == 1440 and len(confirmed_closes) >= 22:
        mids = [None] * len(confirmed_closes)
        for j in range(19, len(confirmed_closes)):
            mids[j] = sum(confirmed_closes[j-19:j+1]) / 20
        bb_mid_now = mids[-1]
        recent_crosses = []
        for j in range(max(20, len(confirmed_closes)-20), len(confirmed_closes)):
            if mids[j-1] is not None and mids[j] is not None and confirmed_closes[j-1] <= mids[j-1] and confirmed_closes[j] > mids[j]:
                recent_crosses.append(j)
        if recent_crosses:
            bb_above_after_recent_cross = True
            j = recent_crosses[-1]
            bb_cross_date = parse_utc(rows[j]["candle_date_time_utc"]).astimezone(KST).strftime("%Y-%m-%d %H:%M")

    # 1시간봉은 완성봉만 사용. 4시간봉은 진행봉 RSI도 잠정 신호로 별도 계산.
    signal_rsi = live_rsi if minutes == 240 and forming.get("available") else confirmed_rsi
    current_rsi = signal_rsi[-1]
    prev_rsi = signal_rsi[-2] if len(signal_rsi) >= 2 else None
    rising = current_rsi is not None and prev_rsi is not None and current_rsi > prev_rsi
    # 38~50 구간은 38을 넘은 뒤 RSI가 계속 오르는 동안 유지 검색합니다.
    rsi38_zone_confirmed = bool(minutes in (60, 240) and len(confirmed_rsi) >= 2
        and confirmed_rsi[-1] is not None and confirmed_rsi[-2] is not None
        and 38 <= confirmed_rsi[-1] < 50 and confirmed_rsi[-1] > confirmed_rsi[-2])
    rsi38_zone_live = bool(minutes == 240 and forming.get("available") and len(live_rsi) >= 2
        and live_rsi[-1] is not None and live_rsi[-2] is not None
        and 38 <= live_rsi[-1] < 50 and live_rsi[-1] > live_rsi[-2])
    rsi50_rising_confirmed = bool(minutes in (60, 240) and len(confirmed_rsi) >= 2
        and confirmed_rsi[-1] is not None and confirmed_rsi[-2] is not None
        and confirmed_rsi[-1] >= 50 and confirmed_rsi[-1] > confirmed_rsi[-2])
    rsi50_rising_live = bool(minutes == 240 and forming.get("available") and len(live_rsi) >= 2
        and live_rsi[-1] is not None and live_rsi[-2] is not None
        and live_rsi[-1] >= 50 and live_rsi[-1] > live_rsi[-2])
    # 일봉: 최근 20개 완성 일봉 안에 RSI 50 상향돌파가 있었고, 최신 RSI도 50 이상인 종목.
    daily_rsi50_recent = False
    daily_rsi50_cross_date = ""
    if minutes == 1440 and len(confirmed_rsi) >= 21 and confirmed_rsi[-1] is not None and confirmed_rsi[-1] >= 50:
        recent_crosses = [i for i in range(max(1, len(confirmed_rsi)-20), len(confirmed_rsi))
                          if confirmed_rsi[i-1] is not None and confirmed_rsi[i] is not None
                          and confirmed_rsi[i-1] < 50 <= confirmed_rsi[i] and confirmed_rsi[i] > confirmed_rsi[i-1]]
        if recent_crosses:
            daily_rsi50_recent = True
            daily_rsi50_cross_date = parse_utc(rows[recent_crosses[-1]]["candle_date_time_utc"]).astimezone(KST).strftime("%Y-%m-%d")

    return {
        "rsi": current_rsi, "rsi_prev": prev_rsi, "rsi_rising": rising,
        "rsi_confirmed": confirmed_rsi[-1], "rsi_live": live_rsi[-1],
        "rsi38_zone": rsi38_zone_confirmed, "rsi38_live_zone": rsi38_zone_live,
        "rsi50_rising": rsi50_rising_confirmed, "rsi50_live_rising": rsi50_rising_live,
        "analysis_is_live": bool(minutes == 240 and forming.get("available")),
        "volume_ratio": vol["ratio"], "volume_surge": vol["surge"],
        "daily_rsi50_recent": daily_rsi50_recent, "daily_rsi50_cross_date": daily_rsi50_cross_date,
        "trend": trend, "ha_green": ha_live[-1]["green"],
        "last_candle": dt.strftime("%Y-%m-%d %H:%M KST"),
        "analysis_candle": parse_utc(live_rows[-1]["candle_date_time_utc"]).astimezone(KST).strftime("%Y-%m-%d %H:%M KST"),
        "live_included": bool(minutes == 240 and forming.get("available")),
        "completed_count": len(rows), "analysis_count": len(live_rows), "close": live_closes[-1],
        "bb20d_cross_date": bb_cross_date, "bb20d_above_after_cross": bb_above_after_recent_cross,
        "bb20d_mid": bb_mid_now, "ha20_consolidation": ha20_pattern,
        "gradual_uptrend_3d": gradual_pattern, "rsi_low_sideways_3d": low_rsi_sideways, "forming": forming,
    }


def analyze_market(market, name, ticker, scan_time):
    """V16: 1시간봉·4시간봉 RSI38/50 상승, 일봉 RSI50 최근 20일, 4시간 RSI 하단 3일 횡보 검색."""
    result = {"market": market, "name": name, "price": ticker.get("trade_price", 0),
              "trade_value": ticker.get("acc_trade_price_24h", 0), "change24": ticker.get("signed_change_rate", 0) * 100}
    # 1시간봉은 완성봉 기준. 4시간봉은 완성봉 확정과 진행봉 잠정을 함께 확인.
    result["1시간봉"] = interval_analysis(market, "/candles/minutes/60", 60, 200, scan_time)
    result["4시간봉"] = interval_analysis(market, "/candles/minutes/240", 240, 160, scan_time)
    result["일봉"] = interval_analysis(market, "/candles/days", 1440, 65, scan_time)
    return result


def signal_count(item):
    return sum((
        int(item["1시간봉"]["rsi38_zone"]),
        int(item["1시간봉"]["rsi50_rising"]),
        int(item["4시간봉"]["rsi38_zone"]),
        int(item["4시간봉"]["rsi38_live_zone"]),
        int(item["4시간봉"]["rsi50_rising"]),
        int(item["4시간봉"]["rsi50_live_rising"]),
        int(item["일봉"]["daily_rsi50_recent"]),
        int(item["일봉"]["bb20d_above_after_cross"]),
        int(item["4시간봉"]["ha20_consolidation"]["matched"]),
        int(item["4시간봉"]["gradual_uptrend_3d"]["matched"]),
        int(item["4시간봉"]["rsi_low_sideways_3d"]["matched"]),
    ))


def money(v):
    v = float(v or 0)
    if v >= 100_000_000: return f"{v/100_000_000:,.1f}억원"
    if v >= 10_000: return f"{v/10_000:,.0f}만원"
    return f"{v:,.0f}원"


def render_card(item):
    with st.container(border=True):
        st.markdown(f"### {item['name']}  ` {item['market']} `")
        st.markdown(f"**{item['price']:,.8f}원**  ·  24시간 등락 **{item['change24']:+.2f}%**")
        # 모바일 화면에서는 가로 3열 대신 세로로 지표를 표시합니다.
        for label in ("1시간봉", "4시간봉", "일봉"):
            a = item[label]
            delta = a['rsi'] - a['rsi_prev'] if a['rsi'] is not None and a['rsi_prev'] is not None else None
            st.markdown(
                f"**{label} RSI(14):** {a['rsi']:.1f}" if a['rsi'] is not None
                else f"**{label} RSI(14):** 자료 부족"
            )
            if delta is not None:
                st.caption(f"직전 완성봉 대비 {delta:+.1f}")
        st.caption(f"24시간 거래대금: {money(item['trade_value'])}")
        tags = []
        h1, h4, d = item["1시간봉"], item["4시간봉"], item["일봉"]
        if h1["rsi38_zone"]: tags.append("1시간 RSI38~50 구간 상승 중")
        if h1["rsi50_rising"]: tags.append("1시간 RSI50 이상·상승 유지")
        if h4["rsi38_zone"]: tags.append("4시간 RSI38~50 구간 상승 중 · 완성봉")
        if h4["rsi38_live_zone"]: tags.append("4시간 RSI38~50 구간 상승 중 · 진행봉 잠정")
        if h4["rsi50_rising"]: tags.append("4시간 RSI50 이상·상승 유지 · 완성봉")
        if h4["rsi50_live_rising"]: tags.append("4시간 RSI50 이상·상승 유지 · 진행봉 잠정")
        if d["daily_rsi50_recent"]: tags.append("일봉 RSI50 이상 · 최근 20일 내 상향돌파")
        if d["bb20d_above_after_cross"]: tags.append("일봉 볼린저 중심선 최근 20일 돌파")
        if h4["trend"] and d["trend"]: tags.append("4시간·일봉 HA 상승 추세")
        if h4["ha20_consolidation"]["matched"]: tags.append("4시간 HA·실제 20일선 밀착/횡보")
        if h4["gradual_uptrend_3d"]["matched"]: tags.append("4시간 3일 완만한 우상향")
        if h4["volume_surge"] or d["volume_surge"]: tags.append("거래량 증가 참고")
        st.markdown(" · ".join(f"`{tag}`" for tag in tags) if tags else "조건 신호 없음")
        with st.expander("지표와 캔들 시각 자세히 보기"):
            for label in ("1시간봉", "4시간봉", "일봉"):
                a = item[label]
                st.markdown(f"**{label}**")
                st.write(f"RSI(14): {a['rsi']:.2f}" if a["rsi"] is not None else "RSI(14): 데이터 부족")
                st.write(f"RSI 상승 중: {'예' if a['rsi_rising'] else '아니오'} · 하이킨아시 추세: {'상승' if a['trend'] else '비상승'}")
                if label == "1시간봉":
                    st.write(f"38~50 구간 상승 중: {'해당' if a['rsi38_zone'] else '아님'} · 50 이상 상승 유지: {'해당' if a['rsi50_rising'] else '아님'}")
                elif label == "4시간봉":
                    st.write(f"완성봉 RSI38~50 상승 구간: {'해당' if a['rsi38_zone'] else '아님'} · 완성봉 RSI50 이상 상승: {'해당' if a['rsi50_rising'] else '아님'}")
                    st.write(f"진행봉 RSI38~50 상승 구간: {'잠정 해당' if a['rsi38_live_zone'] else '아님'} · 진행봉 RSI50 이상 상승: {'잠정 해당' if a['rsi50_live_rising'] else '아님'}")
                    low = a["rsi_low_sideways_3d"]
                    st.write("RSI 하단 3일 횡보: " + ("검색조건 충족" if low["matched"] else "미충족"))
                    if low["rsi_avg"] is not None:
                        st.write(f"최근 18개 완성봉 RSI 평균 {low['rsi_avg']:.1f} · 범위 {low['rsi_min']:.1f}~{low['rsi_max']:.1f} · 가격 변동폭 {low['price_range_pct']:.2f}%")
                    p = a["ha20_consolidation"]
                    st.write("HA-실제20일선 밀착·횡보: " + ("검색조건 충족" if p["matched"] else "미충족"))
                    if p["distance_pct"] is not None:
                        st.caption(f"20일선 이격 {p['distance_pct']:.2f}% · 근접봉 {p['near_count']}/8 · 방향전환 {p['direction_turns']}회 · 고저폭 {p['range_pct']:.2f}%")
                    g = a["gradual_uptrend_3d"]
                    st.write("3일 완만한 우상향: " + ("검색조건 충족" if g["matched"] else "미충족"))
                else:
                    st.write(f"일봉 RSI50 이상 · 최근 20일 내 상향돌파: {'해당' if a['daily_rsi50_recent'] else '아님'}")
                    if a["daily_rsi50_cross_date"]: st.write(f"RSI50 돌파일: {a['daily_rsi50_cross_date']}")
                    st.write(f"최근 20일 볼린저 중심선 돌파: {'발생' if a['bb20d_above_after_cross'] else '없음'}")
                    if a["bb20d_cross_date"]: st.caption(f"최근 볼린저 돌파일: {a['bb20d_cross_date']}")
                vr = a.get("volume_ratio")
                st.caption(f"완성봉 거래량/직전 20봉 평균: {vr:.2f}배" if vr is not None else "거래량 비교 데이터 부족")
                st.caption(f"마지막 완성봉: {a['last_candle']}")
                f = a.get("forming", {})
                if f.get("available"):
                    st.caption(f"진행봉(잠정): {f['candle_start']} · RSI {f['rsi']:.2f}")
                elif label == "4시간봉":
                    st.caption("진행봉 자료 미수신 · 완성봉 기준 표시")



def sma_series(values, period):
    out = [None] * len(values)
    for i in range(period - 1, len(values)):
        window = values[i-period+1:i+1]
        if all(v is not None for v in window):
            out[i] = sum(window) / period
    return out


def scan_krw_markets_for_chart():
    """가벼운 종목 선택 목록: 전체 KRW 마켓과 실시간 현재가/거래대금만 조회."""
    markets = api_get('/market/all', {'isDetails': 'false'})
    krw = [x for x in markets if x.get('market', '').startswith('KRW-')]
    codes = [x['market'] for x in krw]
    names = {x['market']: x.get('korean_name', x['market']) for x in krw}
    tickers = {}
    for i in range(0, len(codes), 100):
        batch = api_get('/ticker', {'markets': ','.join(codes[i:i+100])})
        tickers.update({x['market']: x for x in batch})
    missing_codes = sorted(set(codes) - set(tickers))
    choices = [m for m in codes if m in tickers]
    choices.sort(key=lambda m: float(tickers[m].get('acc_trade_price_24h', 0)), reverse=True)
    return names, tickers, choices, missing_codes, len(codes)


def render_four_hour_five_day_detail():
    st.subheader('4시간봉 · 최근 5일 상세 분석')
    st.caption('업비트 KRW 전체 종목에서 선택 · 조회 시각 기준 최근 120시간 표시 · 지표 계산용 과거 데이터 별도 확보')
    if st.button('종목 목록 및 현재가 새로고침', use_container_width=True):
        st.session_state.pop('detail_market_cache', None)
        st.rerun()
    if 'detail_market_cache' not in st.session_state:
        try:
            with st.spinner('업비트 원화마켓과 실시간 시세를 불러오는 중...'):
                names, tickers, choices, missing_codes, market_count = scan_krw_markets_for_chart()
                st.session_state['detail_market_cache'] = {
                    'names': names, 'tickers': tickers, 'choices': choices,
                    'missing_codes': missing_codes, 'market_count': market_count,
                    'loaded_at': datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S KST')}
        except Exception as exc:
            st.error(f'업비트 원화마켓 목록 조회 실패: {exc}')
            return
    cache = st.session_state['detail_market_cache']
    names, tickers, choices = cache['names'], cache['tickers'], cache['choices']
    st.caption(f"원화마켓 {cache['market_count']}개 · 현재가 수신 {len(choices)}개 · 목록 조회 시각 {cache['loaded_at']}")
    if cache['missing_codes']:
        st.warning(f"현재가 응답이 누락된 종목 {len(cache['missing_codes'])}개는 선택 목록에서 제외했습니다. 전체 종목 수신이 아니므로 아래 종목 수신 현황을 확인하세요.")
        with st.expander('현재가 응답 누락 종목 보기'):
            st.write(', '.join(cache['missing_codes']))
    if not choices:
        st.error('업비트 원화마켓 목록 또는 현재가를 가져오지 못했습니다.')
        return
    default_market = st.session_state.get('detail_selected_market', choices[0])
    if default_market not in choices:
        default_market = choices[0]
    selected = st.selectbox(
        '분석할 종목 선택 (24시간 거래대금순)', choices,
        index=choices.index(default_market),
        format_func=lambda m: f"{names.get(m, m)} ({m}) · {float(tickers[m].get('trade_price', 0)):,.8f}원")
    st.session_state['detail_selected_market'] = selected
    ticker = tickers[selected]
    scan_time = datetime.now(UTC)
    if st.button('선택 종목 4시간봉 최신 데이터 다시 조회', type='primary', use_container_width=True):
        st.session_state.pop('detail_chart_data', None)
        st.session_state.pop('detail_market_cache', None)
        st.rerun()
    try:
        with st.spinner(f"{names.get(selected, selected)} 4시간봉 데이터를 검증하고 차트를 만드는 중..."):
            # MA120(20일선) 계산을 위해 5일보다 긴 과거 데이터 확보
            raw = fetch_candles('/candles/minutes/240', selected, 160)
            rows = sorted(raw, key=lambda x: x['candle_date_time_utc'])
            if len(rows) < 125:
                raise ValueError(f'지표 계산용 4시간봉 데이터 부족: {len(rows)}개 (최소 125개 필요)')
            completed = completed_rows(rows, 240, scan_time)
            forming = forming_snapshot(rows, 240, scan_time)
            # 실제 조회 시각 기준 120시간으로 고정한다.
            # 업비트는 거래가 없었던 구간의 캔들을 생성하지 않으므로 단순 최근 30개는 5일보다 길어질 수 있다.
            window_start = scan_time - timedelta(hours=120)
            chart_rows = [x for x in completed
                          if parse_utc(x['candle_date_time_utc']) >= window_start]
            if len(chart_rows) < 2:
                raise ValueError(f'최근 120시간 내 완성 4시간봉이 부족합니다: {len(chart_rows)}개')
            closes = [float(x['trade_price']) for x in completed]
            opens = [float(x['opening_price']) for x in completed]
            highs = [float(x['high_price']) for x in completed]
            lows = [float(x['low_price']) for x in completed]
            ma5, ma15, ma50, ma120 = [sma_series(closes, n) for n in (5, 15, 50, 120)]
            bb_mid = sma_series(closes, 20)
            bb_upper, bb_lower = [None]*len(closes), [None]*len(closes)
            import math
            for i in range(19, len(closes)):
                w = closes[i-19:i+1]
                sd = math.sqrt(sum((v-sum(w)/20)**2 for v in w)/20)
                bb_upper[i], bb_lower[i] = bb_mid[i]+2*sd, bb_mid[i]-2*sd
            ha = heikin_ashi(completed)
            ha_closes = [x['close'] for x in ha]
            ha_ma25, ha_ma50 = sma_series(ha_closes, 25), sma_series(ha_closes, 50)
            rsi_values = rsi(closes, 14)
            rsi_signal = sma_series(rsi_values, 10)
            idx0 = len(completed)-len(chart_rows)
            dates = [parse_utc(x['candle_date_time_utc']).astimezone(KST) for x in chart_rows]
            sl = slice(idx0, len(completed))
            current_price = float(ticker.get('trade_price', closes[-1]))
            current_ticker = api_get('/ticker', {'markets': selected})
            if current_ticker:
                ticker = current_ticker[0]
                current_price = float(ticker['trade_price'])
            data_stamp = datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S KST')
        st.markdown(f"### {names.get(selected, selected)} · {selected}")
        st.metric('실시간 현재가', f"{current_price:,.8f}원", f"{float(ticker.get('signed_change_rate', 0))*100:+.2f}% (24시간)")
        st.caption(f"차트 기준: 조회 시각 직전 최근 120시간 · 실제 수신 완성봉 {len(chart_rows)}개 · 조회 시각: {data_stamp} · 현재 진행봉: {'있음(별도 참고)' if forming.get('available') else '없음'}")
        if len(chart_rows) < 25:
            st.warning(f"최근 120시간에 실제 수신된 완성봉은 {len(chart_rows)}개입니다. 업비트는 거래가 없었던 구간의 캔들을 반환하지 않으므로, 빈 구간을 임의의 가격으로 보정하지 않고 실제 데이터만 표시합니다.")
        if forming.get('available'):
            live = forming['row']
            st.info(f"진행 중인 4시간봉은 확정 차트에서 제외했습니다. 진행봉 현재가 {float(live['trade_price']):,.8f}원 · 봉 마감 전 수치 변동 가능")

        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            st.error('캔들 차트 표시를 위해 plotly 패키지가 필요합니다. requirements.txt에 plotly를 추가해야 합니다.')
            return
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035,
                            row_heights=[0.38, 0.22, 0.20, 0.20],
                            subplot_titles=('가격 · MA · 볼린저밴드', '하이킨아시 #1 · MA25', 'RSI(14) · RSI 신호선(10)', '하이킨아시 #2 · MA50'))
        def add_line(series, name, row, color=None, width=1.2, dash=None):
            vals = series[sl]
            fig.add_trace(go.Scatter(x=dates, y=vals, name=name, mode='lines',
                line={'color': color, 'width': width, **({'dash': dash} if dash else {})}), row=row, col=1)
        # 1) 일반 캔들 + 이동평균 + 볼린저밴드
        fig.add_trace(go.Candlestick(x=dates, open=opens[sl], high=highs[sl], low=lows[sl], close=closes[sl],
                                     name='4시간봉', increasing_line_color='#d94b4b', decreasing_line_color='#2878c8'), row=1, col=1)
        for ser, nm, col in [(ma5,'MA5','#e74c3c'),(ma15,'MA15','#27ae60'),(ma50,'MA50','#34495e'),(ma120,'MA120','#8e44ad'),
                             (bb_upper,'BB 상단','#d336c2'),(bb_mid,'BB 중심','#222222'),(bb_lower,'BB 하단','#d336c2')]:
            add_line(ser,nm,1,col,1.15, 'dot' if nm.startswith('BB') else None)
        # 2) HA #1
        ha_o=[x['open'] for x in ha]; ha_h=[x['high'] for x in ha]; ha_l=[x['low'] for x in ha]
        ha_c=[x['close'] for x in ha]
        fig.add_trace(go.Candlestick(x=dates, open=ha_o[sl], high=ha_h[sl], low=ha_l[sl], close=ha_c[sl],
                                     name='하이킨아시', increasing_line_color='#d94b4b', decreasing_line_color='#2878c8'), row=2, col=1)
        add_line(ha_ma25,'HA MA25',2,'#222222',1.5)
        # 3) RSI
        add_line(rsi_values,'RSI14',3,'#d64541',1.5)
        add_line(rsi_signal,'RSI 신호선10',3,'#222222',1.5)
        for level in (30,50,70):
            fig.add_hline(y=level, line_dash='dot', line_color='#999999', opacity=0.7, row=3, col=1)
        # 4) HA #2
        fig.add_trace(go.Candlestick(x=dates, open=ha_o[sl], high=ha_h[sl], low=ha_l[sl], close=ha_c[sl],
                                     name='하이킨아시', increasing_line_color='#d94b4b', decreasing_line_color='#2878c8'), row=4, col=1)
        add_line(ha_ma50,'HA MA50',4,'#222222',1.5)
        fig.update_layout(height=1120, template='plotly_white', margin={'l':10,'r':10,'t':65,'b':20},
                          xaxis_rangeslider_visible=False, xaxis2_rangeslider_visible=False,
                          xaxis3_rangeslider_visible=False, xaxis4_rangeslider_visible=False,
                          legend={'orientation':'h','yanchor':'bottom','y':1.01,'xanchor':'left','x':0},
                          hovermode='x unified')
        fig.update_yaxes(title_text='가격', row=1, col=1)
        fig.update_yaxes(title_text='HA 가격', row=2, col=1)
        fig.update_yaxes(title_text='RSI', range=[0,100], row=3, col=1)
        fig.update_yaxes(title_text='HA 가격', row=4, col=1)
        st.plotly_chart(fig, use_container_width=True)
        # 표 형태의 최신 지표 요약
        latest_rsi = rsi_values[-1]
        prev_rsi = rsi_values[-2] if len(rsi_values)>1 else None
        st.subheader('최신 완성 4시간봉 지표')
        metric_cols = st.columns(4)
        for col, label, value in zip(metric_cols, ['RSI(14)','MA5','MA50','MA120'],
             [latest_rsi, ma5[-1], ma50[-1], ma120[-1]]):
            col.metric(label, f'{value:.2f}' if value is not None else '자료 부족')
        st.write(f"RSI 방향: {'상승' if latest_rsi is not None and prev_rsi is not None and latest_rsi>prev_rsi else '하락 또는 보합'} · 하이킨아시: {'양봉' if ha[-1]['green'] else '음봉'}")
        st.caption(f"최신 완성봉 마감: {(parse_utc(completed[-1]['candle_date_time_utc'])+timedelta(hours=4)).astimezone(KST).strftime('%Y-%m-%d %H:%M:%S KST')} · 계산에 사용한 완성봉 {len(completed)}개")
    except Exception as exc:
        st.error(f'상세 차트 조회/분석 실패: {exc}')


def main():
    st.set_page_config(page_title="업비트 AI 코인 분석실 V16", page_icon="🔎", layout="centered")
    st.title("업비트 AI 코인 분석실")
    st.caption("V16 핵심 RSI 조건 반영판 · 실시간 원화마켓 분석")
    st.caption("공개 API 사용 · API Key 불필요 · 자동주문 기능 없음")
    page = st.radio("분석 화면", ["기존 통합 검색", "4시간봉 5일 상세 차트"], horizontal=True, key="main_analysis_page")
    if page == "4시간봉 5일 상세 차트":
        render_four_hour_five_day_detail()
        return
    with st.expander("분석 기준 보기", expanded=False):
        st.markdown("""- **검색 시간대는 세 가지:** 1시간봉, 4시간봉, 일봉만 검색합니다.
- **1시간봉:** 완성봉 RSI(14)가 38 이상 50 미만에서 상승 중인 종목과 RSI 50 이상에서 계속 상승 중인 종목을 각각 검색합니다.
- **4시간봉:** 1시간봉과 같은 RSI 38~50 상승 구간 및 RSI 50 이상 상승 유지 기준을 적용합니다. 완성봉 확정과 진행봉 잠정을 구분합니다.
- **일봉:** 최신 완성 일봉 RSI(14)가 50 이상이고 최근 20개 완성 일봉 안에 RSI50 상향돌파가 발생한 종목을 검색합니다. 볼린저 중심선 최근 20일 돌파 이력도 별도 표시합니다.
- **4시간 보조 검색:** 최근 18개 완성봉(약 3일)의 RSI 하단 횡보(평균 40 이하·최고 45 이하·RSI 변동폭 12 이내·가격 변동폭 5% 이내)를 별도 검색합니다. 실제 종가 SMA120(4시간봉 120개=20일선) 주변 HA 밀착·횡보도 표시합니다.
- **추세/거래량:** 하이킨아시 EMA20/EMA50 추세와 직전 20개 완성봉 대비 거래량을 참고정보로 표시합니다. 거래량은 독립 필수조건이 아닙니다.
- **시간 기준:** 1시간봉과 일봉은 완성봉 기준. 4시간봉은 완성봉 확정 결과와 진행봉 잠정 결과를 모두 제공합니다. 진행봉 신호는 마감 전 변동·취소될 수 있습니다.
- 각 검색 목록은 독립적으로 표시하며, 한 종목이 여러 목록에 중복 포함될 수 있습니다.""")
    st.info("검색 조건별 독립 분석 · 서로 다른 목록 간 중복 허용 · 각 목록 최대 10종목 · 종합점수로 조건을 합치지 않습니다.")
    top_n = st.radio("각 조건별 표시 종목 수", [5, 10], horizontal=False, index=1)
    if st.button("전체 원화마켓 실시간 분석 시작", type="primary", use_container_width=True):
        scan_time = datetime.now(UTC)
        scan_kst = scan_time.astimezone(KST)
        st.session_state.pop("scan_results", None)
        status = st.status("업비트 데이터를 조회하고 있습니다...", expanded=True)
        try:
            markets = api_get("/market/all", {"isDetails": "false"})
            krw = [x for x in markets if x.get("market", "").startswith("KRW-")]
            codes = [x["market"] for x in krw]
            names = {x["market"]: x.get("korean_name", x["market"]) for x in krw}
            tickers = {}
            for i in range(0, len(codes), 100):
                batch = api_get("/ticker", {"markets": ",".join(codes[i:i+100])})
                tickers.update({x["market"]: x for x in batch})
            status.write(f"V16 · 원화마켓 {len(codes)}개 종목 · 1시간봉/4시간봉/일봉 독립 검색")
            results, errors = [], []
            missing_initial_tickers = sorted(set(codes) - set(tickers))
            for missing_market in missing_initial_tickers:
                errors.append({"market": missing_market, "error": "초기 현재가 조회 응답 누락으로 분석 제외"})
            analyzable_codes = [m for m in codes if m in tickers]
            progress = st.progress(0)
            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = {pool.submit(analyze_market, m, names[m], tickers[m], scan_time): m for m in analyzable_codes}
                for i, future in enumerate(as_completed(futures), 1):
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        errors.append({"market": futures[future], "error": str(exc)[:180]})
                    progress.progress(i / max(len(futures), 1), text=f"분석 진행 {i}/{len(futures)} · 오류 {len(errors)}")
            # 가격/거래대금은 결과 직전 재조회. 1시간봉·일봉은 완성봉 기준, 4시간봉은 진행봉 잠정값도 별도 계산.
            latest = {}
            for i in range(0, len(codes), 100):
                batch = api_get("/ticker", {"markets": ",".join(codes[i:i+100])})
                latest.update({x["market"]: x for x in batch})
            missing_latest_tickers = sorted(set(codes) - set(latest))
            for missing_market in missing_latest_tickers:
                if not any(e["market"] == missing_market and "최종 현재가" in e["error"] for e in errors):
                    errors.append({"market": missing_market, "error": "최종 현재가 조회 응답 누락"})
            for item in results:
                t = latest.get(item["market"])
                if t:
                    item["price"] = t.get("trade_price", item["price"])
                    item["trade_value"] = t.get("acc_trade_price_24h", item["trade_value"])
                    item["change24"] = t.get("signed_change_rate", 0) * 100
                item["signal_count"] = signal_count(item)
            fully_complete = (len(results) == len(codes) and not errors
                              and not missing_initial_tickers and not missing_latest_tickers)
            status.update(label="전체 분석 완료" if fully_complete else "부분 분석 · 누락/오류 있음",
                          state="complete" if fully_complete else "error", expanded=not fully_complete)
            st.session_state["scan_results"] = {"results": results, "errors": errors,
                "requested_at": scan_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
                "price_at": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
                "market_count": len(codes), "fully_complete": fully_complete,
                "missing_initial_tickers": missing_initial_tickers,
                "missing_latest_tickers": missing_latest_tickers}
        except Exception as exc:
            status.update(label="분석 실패", state="error")
            st.error(f"분석을 완료하지 못했습니다: {exc}")
    data = st.session_state.get("scan_results")
    if data:
        st.divider()
        st.subheader("조회 시각 및 데이터 검증")
        st.markdown(f"**분석 요청 시각:** {data['requested_at']}")
        st.markdown(f"**현재가 최종 조회:** {data['price_at']}")
        st.markdown(f"**원화마켓 종목:** {data['market_count']}개")
        st.caption("1시간봉·일봉은 완성봉 기준입니다. 4시간봉은 완성봉 확정 신호와 진행봉 잠정 신호를 구분하며, 진행봉은 마감 전 변동될 수 있습니다. 현재가는 분석 종료 직전 다시 조회합니다.")
        results = data["results"]
        if not results:
            st.warning("정상 분석 결과가 없습니다. API 오류 또는 데이터 부족을 확인하세요.")
        else:
            st.markdown(f"**전체 분석:** {len(results)}개")
            st.markdown("**검색 시간대:** 3개")
            st.markdown(f"**API 오류:** {len(data['errors'])}개")
            st.subheader("시간대별 독립 검색 결과")
            groups = [
                ("1시간봉 · RSI38~50 구간 상승 중", [x for x in results if x["1시간봉"]["rsi38_zone"]], "최신 완성 1시간봉 RSI(14)가 38 이상 50 미만이며 직전 완성봉보다 상승 중인 종목. 38을 넘은 뒤 50에 도달하기 전까지 계속 검색"),
                ("1시간봉 · RSI50 이상 상승 유지", [x for x in results if x["1시간봉"]["rsi50_rising"]], "최신 완성 1시간봉 RSI(14)가 50 이상이며 직전 완성봉보다 상승 중인 종목. 50을 이미 넘은 뒤에도 상승하는 동안 계속 포함"),
                ("4시간봉 · RSI38~50 구간 상승 중(완성봉)", [x for x in results if x["4시간봉"]["rsi38_zone"]], "최신 완성 4시간봉 RSI(14)가 38 이상 50 미만이며 상승 중인 종목"),
                ("4시간봉 · RSI38~50 구간 상승 중(진행봉 잠정)", [x for x in results if x["4시간봉"]["rsi38_live_zone"]], "현재 진행 중인 4시간봉 RSI(14)가 38 이상 50 미만이며 상승 중인 잠정 상태. 봉 마감 전 변동될 수 있음"),
                ("4시간봉 · RSI50 이상 상승 유지(완성봉)", [x for x in results if x["4시간봉"]["rsi50_rising"]], "최신 완성 4시간봉 RSI(14)가 50 이상이며 상승 중. 50을 이미 넘은 뒤에도 상승세가 이어지면 계속 포함"),
                ("4시간봉 · RSI50 이상 상승 유지(진행봉 잠정)", [x for x in results if x["4시간봉"]["rsi50_live_rising"]], "현재 진행 중인 4시간봉 RSI(14)가 50 이상이며 상승 중인 잠정 상태"),
                ("일봉 · RSI50 이상(최근 20일 내 상향돌파)", [x for x in results if x["일봉"]["daily_rsi50_recent"]], "최신 완성 일봉 RSI(14)가 50 이상이고 최근 20개 완성 일봉 안에 RSI50 상향돌파가 발생한 종목"),
                ("일봉 · 볼린저 중심선 최근 20일 돌파", [x for x in results if x["일봉"]["bb20d_above_after_cross"]], "최근 20개 완성 일봉에서 볼린저 중심선을 한 번이라도 상향돌파. 현재 중심선 아래여도 포함"),
                ("4시간봉 · HA 실제 20일선 밀착/횡보", [x for x in results if x["4시간봉"]["ha20_consolidation"]["matched"]], "하이킨아시 움직임이 실제 종가 SMA120(20일선) 주변에서 작은 상승·하락을 반복하는 독립 패턴 검색"),
                ("4시간봉 · 3일 완만한 우상향", [x for x in results if x["4시간봉"]["gradual_uptrend_3d"]["matched"]], "최근 약 3일의 4시간봉에서 변동폭을 제한하고 저점 상승·양의 기울기를 확인"),
                ("4시간봉 · RSI 하단 3일 횡보", [x for x in results if x["4시간봉"]["rsi_low_sideways_3d"]["matched"]], "최근 18개 완성 4시간봉(약 3일)의 RSI 평균 40 이하, RSI 최고 45 이하, RSI 변동폭 12 이내, 가격 변동폭 5% 이내"),
            ]
            for idx, (title, items, description) in enumerate(groups):
                with st.expander(f"{title} · {len(items)}개", expanded=(idx == 0)):
                    st.caption(description)
                    if idx == 8:
                        items.sort(key=lambda x: (x["4시간봉"]["ha20_consolidation"]["pattern_score"], x["trade_value"]), reverse=True)
                    elif idx == 9:
                        items.sort(key=lambda x: (x["4시간봉"]["gradual_uptrend_3d"]["score"], x["trade_value"]), reverse=True)
                    elif idx == 10:
                        items.sort(key=lambda x: (x["4시간봉"]["rsi_low_sideways_3d"]["rsi_avg"] or 0, x["trade_value"]), reverse=True)
                    else:
                        items.sort(key=lambda x: x["trade_value"], reverse=True)
                    if not items:
                        st.info("현재 조건을 충족하는 종목이 없습니다.")
                    for item in items[:top_n]: render_card(item)

            with st.expander("전체 종목 지표표"):
                rows = []
                for x in results:
                    rows.append({"종목": x["name"], "마켓": x["market"], "현재가": x["price"],
                        "24시간 등락률(%)": round(x["change24"], 2), "24시간 거래대금": money(x["trade_value"]),
                        "1H RSI": round(x["1시간봉"]["rsi"], 2) if x["1시간봉"]["rsi"] is not None else None,
                        "1H RSI38~50 상승": "해당" if x["1시간봉"]["rsi38_zone"] else "-",
                        "1H RSI50 이상 상승": "해당" if x["1시간봉"]["rsi50_rising"] else "-",
                        "4H RSI": round(x["4시간봉"]["rsi"], 2) if x["4시간봉"]["rsi"] is not None else None,
                        "4H RSI38~50 상승": "해당" if x["4시간봉"]["rsi38_zone"] or x["4시간봉"]["rsi38_live_zone"] else "-",
                        "4H RSI50 이상 상승": "해당" if x["4시간봉"]["rsi50_rising"] or x["4시간봉"]["rsi50_live_rising"] else "-",
                        "일봉 RSI": round(x["일봉"]["rsi"], 2) if x["일봉"]["rsi"] is not None else None,
                        "일봉 RSI50 최근20일": "해당" if x["일봉"]["daily_rsi50_recent"] else "-",
                        "일봉 볼린저20일 이력": "해당" if x["일봉"]["bb20d_above_after_cross"] else "-",
                        "4H HA20 밀착": "해당" if x["4시간봉"]["ha20_consolidation"]["matched"] else "-",
                        "4H 3일 우상향": "해당" if x["4시간봉"]["gradual_uptrend_3d"]["matched"] else "-",
                        "4H RSI 하단3일 횡보": "해당" if x["4시간봉"]["rsi_low_sideways_3d"]["matched"] else "-"})
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.subheader("조회 상태")
        st.write(f"정상 분석: {len(data['results'])}/{data['market_count']}개 · 오류/누락: {len(data['errors'])}개")
        if not data.get("fully_complete", False):
            st.error("전체 원화마켓 분석 미완료: 누락 또는 오류가 있어 전체 검색 성공으로 판정하지 않았습니다.")
        if data["errors"]:
            st.warning(f"{len(data['errors'])}개 종목은 API 오류 또는 데이터 부족으로 분석되지 않았습니다. 따라서 이번 결과는 전체 원화마켓 완전 분석이 아닙니다.")
            st.dataframe(pd.DataFrame(data["errors"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
