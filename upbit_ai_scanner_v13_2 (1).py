# -*- coding: utf-8 -*-
"""Upbit AI Scanner V13.2 - Streamlit
- Upbit KRW market, public API only (no API key, no order execution)
- RSI(14): 4h 35-cross band, daily A/B patterns
- Heikin-Ashi trend context; no MACD
- Completed-candle signals retained; forming 4h/day candles shown separately
- 4h three-day gradual-uptrend/consolidation scan (18 candles, <=5% range)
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
_session = requests.Session()
_session.headers.update({"Accept": "application/json", "User-Agent": "UpbitAIScanner/13.1"})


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
            response = _session.get(BASE + path, params=params, timeout=TIMEOUT)
            if response.status_code == 429:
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
    out[period] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1 + avg_g / avg_l)
    for i in range(period + 1, n):
        j = i - 1
        avg_g = (avg_g * (period - 1) + gains[j]) / period
        avg_l = (avg_l * (period - 1) + losses[j]) / period
        out[i] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1 + avg_g / avg_l)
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



def ha20_consolidation(ha, lookback=8, ma_period=120, near_pct=1.5, band_pct=2.0,
                       max_range_pct=4.5, min_turns=2):
    """
    4시간봉 하이킨아시 종가가 실제 20일선(4시간봉 120개 SMA) 주변에 머물며
    작은 상승/하락을 반복하는 밀착·횡보 패턴을 탐지한다.
    미완성 캔들은 interval_analysis에서 이미 제거된 상태다.
    """
    closes = [float(x["close"]) for x in ha]
    ma20 = []
    for i in range(len(closes)):
        ma20.append(sum(closes[i-ma_period+1:i+1]) / ma_period if i >= ma_period-1 else None)

    if len(closes) < max(lookback + ma_period - 1, ma_period) or ma20[-1] is None:
        return {
            "matched": False, "distance_pct": None, "near_count": 0,
            "direction_turns": 0, "range_pct": None, "ma_slope_pct": None,
            "pattern_score": 0, "ma20": ma20[-1]
        }

    recent_c = closes[-lookback:]
    recent_ma = ma20[-lookback:]
    distances = [abs(c - m) / m * 100 for c, m in zip(recent_c, recent_ma) if m]
    distance_pct = distances[-1] if distances else None
    near_count = sum(d <= band_pct for d in distances)

    # HA 종가의 방향이 상승↔하락으로 바뀐 횟수
    diffs = [recent_c[i] - recent_c[i-1] for i in range(1, len(recent_c))]
    signs = [1 if d > 0 else (-1 if d < 0 else 0) for d in diffs]
    signs = [s for s in signs if s != 0]
    direction_turns = sum(signs[i] != signs[i-1] for i in range(1, len(signs)))

    # 최근 8개 HA 캔들의 실제 고가~저가 범위(종가만 보는 것보다 보수적)
    recent_highs = [float(x["high"]) for x in ha[-lookback:]]
    recent_lows = [float(x["low"]) for x in ha[-lookback:]]
    range_pct = ((max(recent_highs) - min(recent_lows)) / recent_c[-1] * 100
                 if recent_c[-1] else None)

    # HA-SMA20 기울기: 8개 봉 전 대비 변화율.
    # 횡보 조건이므로 급격한 상승뿐 아니라 급격한 하락도 배제하고 양방향 제한.
    old_ma = ma20[-lookback]
    ma_slope_pct = ((ma20[-1] - old_ma) / old_ma * 100) if old_ma else None

    matched = bool(
        distance_pct is not None and distance_pct <= near_pct
        and near_count >= lookback - 2
        and direction_turns >= min_turns
        and range_pct is not None and range_pct <= max_range_pct
        and ma_slope_pct is not None and abs(ma_slope_pct) <= 1.0
    )

    # 별도 정렬 점수: 선과의 거리, 밀착 지속, 작은 변동폭, MA 기울기를 평가
    proximity_points = max(0, 40 - (distance_pct or 99) * 20)
    near_points = near_count / lookback * 25
    turns_points = min(direction_turns / 4, 1) * 15
    range_points = max(0, 15 - (range_pct or 99) * 2)
    slope_points = max(0, 5 - abs(ma_slope_pct or 99) * 5) if ma_slope_pct is not None else 0
    pattern_score = round(proximity_points + near_points + turns_points
                          + range_points + slope_points)

    return {
        "matched": matched,
        "distance_pct": distance_pct,
        "near_count": near_count,
        "direction_turns": direction_turns,
        "range_pct": range_pct,
        "ma_slope_pct": ma_slope_pct,
        "pattern_score": pattern_score,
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
        return {"available": False, "reason": "현재 진행 캔들 데이터가 API 응답에 없음"}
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
            "rsi": temp_rsi[-1], "ha_green": temp_ha[-1]["green"]}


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
    rows = completed_rows(source_rows, minutes, scan_time)
    forming = forming_snapshot(source_rows, minutes, scan_time)
    if len(rows) < 30:
        raise ValueError(f"완성 캔들 부족({len(rows)}개)")
    closes = [float(x["trade_price"]) for x in rows]
    rs = rsi(closes, 14)
    ha = heikin_ashi(rows)
    ha_close = [x["close"] for x in ha]
    vol = volume_surge(rows)
    gradual_pattern = gentle_uptrend_3d(rows) if minutes == 240 else {"matched": False, "range_pct": None, "change_pct": None, "slope_pct": None, "higher_lows": 0, "score": 0}
    ha20_pattern = ha20_consolidation(ha) if minutes == 240 else {
        "matched": False, "distance_pct": None, "near_count": 0,
        "direction_turns": 0, "range_pct": None, "ma_slope_pct": None,
        "pattern_score": 0, "ma20": None
    }
    e20, e50 = ema(ha_close, 20), ema(ha_close, 50)
    trend = bool(len(ha) >= 55 and ha[-1]["green"] and ha_close[-1] > e20[-1] > e50[-1] and e20[-1] >= e20[-2])
    dt = parse_utc(rows[-1]["candle_date_time_utc"]).astimezone(KST)
    bb_cross_date = ""
    bb_above_after_recent_cross = False
    bb_mid_now = None
    if minutes == 1440 and len(closes) >= 22:
        # 일봉 종가 기준 20기간 단순이동평균(SMA20)을 볼린저밴드 중심선으로 사용
        mids = [None] * len(closes)
        for j in range(19, len(closes)):
            mids[j] = sum(closes[j-19:j+1]) / 20
        bb_mid_now = mids[-1]
        # 최근 완성 일봉 20개 안에서 종가가 중심선을 아래에서 위로 돌파한 이력 확인
        recent_crosses = []
        for j in range(max(20, len(closes)-20), len(closes)):
            if (mids[j-1] is not None and mids[j] is not None
                    and closes[j-1] <= mids[j-1] and closes[j] > mids[j]):
                recent_crosses.append(j)
        # 별도 목록 조건: 최근 20개 완성 일봉 안에서 중심선을 한 번이라도 상향돌파했으면 포함.
        # 최신 완성 일봉 종가가 현재 중심선 아래에 있더라도 제외하지 않는다.
        if recent_crosses:
            bb_above_after_recent_cross = True
            last_cross = recent_crosses[-1]
            bb_cross_date = parse_utc(rows[last_cross]["candle_date_time_utc"]).astimezone(KST).strftime("%Y-%m-%d %H:%M")
    current_rsi = rs[-1]
    previous_rsi = rs[-2]
    rising = current_rsi is not None and previous_rsi is not None and current_rsi > previous_rsi
    # 확정 조건: 4시간봉은 RSI 35 상향돌파 후 35~45 구간,
    # 일봉 A형은 RSI 25~35 상승, B형은 RSI 50 이상 상승 + 최근 10개 완성봉 내 50 상향돌파.
    rsi35_signal = bool(minutes == 240 and cross_up(rs, 35) and 35 <= current_rsi <= 45)
    daily_a = bool(minutes == 1440 and current_rsi is not None and 25 <= current_rsi <= 35 and rising)
    daily_b_recent_cross = False
    if minutes == 1440 and current_rsi is not None and current_rsi >= 50 and rising:
        start_idx = max(1, len(rs) - 10)
        daily_b_recent_cross = any(
            rs[j-1] is not None and rs[j] is not None and rs[j-1] < 50 <= rs[j] and rs[j] > rs[j-1]
            for j in range(start_idx, len(rs))
        )
    return {
        "rsi": current_rsi, "rsi_prev": previous_rsi, "rsi_rising": rising,
        "volume_ratio": vol["ratio"], "volume_surge": vol["surge"],
        "rsi35_signal": rsi35_signal, "daily_a": daily_a, "daily_b": daily_b_recent_cross,
        "trend": trend, "ha_green": ha[-1]["green"],
        "last_candle": dt.strftime("%Y-%m-%d %H:%M KST"),
        "completed_count": len(rows), "close": closes[-1], "bb20d_cross_date": bb_cross_date,
        "bb20d_above_after_cross": bb_above_after_recent_cross, "bb20d_mid": bb_mid_now,
        "ha20_consolidation": ha20_pattern, "gradual_uptrend_3d": gradual_pattern,
        "forming": forming,
    }


def analyze_market(market, name, ticker, scan_time):
    """V13: 4시간봉과 일봉을 조회하며, 30분봉/MACD는 사용하지 않는다."""
    result = {"market": market, "name": name, "price": ticker.get("trade_price", 0),
              "trade_value": ticker.get("acc_trade_price_24h", 0), "change24": ticker.get("signed_change_rate", 0) * 100}
    # 4시간봉 20일선은 120개 4시간봉 SMA이므로 최소 127개 완성봉이 필요. 여유분 포함 160개 조회.
    result["4시간봉"] = interval_analysis(market, "/candles/minutes/240", 240, 160, scan_time)
    result["일봉"] = interval_analysis(market, "/candles/days", 1440, 65, scan_time)
    return result


def signal_count(item):
    return int(item["4시간봉"]["rsi35_signal"]) + int(item["일봉"]["daily_a"]) + int(item["일봉"]["daily_b"])


def money(v):
    v = float(v or 0)
    if v >= 100_000_000: return f"{v/100_000_000:,.1f}억원"
    if v >= 10_000: return f"{v/10_000:,.0f}만원"
    return f"{v:,.0f}원"


def render_card(item):
    with st.container(border=True):
        with st.container():
            st.markdown(f"### {item['name']}  ` {item['market']} `")
            st.markdown(f"**{item['price']:,.8f}원**  ·  24시간 등락 **{item['change24']:+.2f}%**")
        c1, c2, c3 = st.columns(3)
        c1.metric("4시간 RSI", f"{item['4시간봉']['rsi']:.1f}", delta=f"{item['4시간봉']['rsi']-item['4시간봉']['rsi_prev']:+.1f}" if item['4시간봉']['rsi_prev'] is not None else None)
        c2.metric("일봉 RSI", f"{item['일봉']['rsi']:.1f}", delta=f"{item['일봉']['rsi']-item['일봉']['rsi_prev']:+.1f}" if item['일봉']['rsi_prev'] is not None else None)
        c3.metric("24시간 거래대금", money(item['trade_value']))
        tags = []
        if item['4시간봉']['rsi35_signal']: tags.append("4시간 RSI35 상향돌파")
        if item['일봉']['daily_a']: tags.append("일봉 A형")
        if item['일봉']['daily_b']: tags.append("일봉 B형")
        if item['일봉']['bb20d_above_after_cross']: tags.append("볼린저 중심선 돌파")
        if item['4시간봉']['trend'] and item['일봉']['trend']: tags.append("4H·일봉 HA 상승")
        if item["4시간봉"]["ha20_consolidation"]["matched"]:
            tags.append("4시간 HA20 밀착·횡보")
        if item["4시간봉"]["gradual_uptrend_3d"]["matched"]:
            tags.append("4시간봉 3일 완만한 우상향")
        if item["4시간봉"]["volume_surge"] or item["일봉"]["volume_surge"]:
            tags.append("거래량 증가(4H/일봉)")
        st.markdown(" · ".join(f"`{tag}`" for tag in tags) if tags else "조건 신호 없음")
        with st.expander("지표와 캔들 시각 자세히 보기"):
            d1, d2 = st.columns(2)
            for col, tf in ((d1, "4시간봉"), (d2, "일봉")):
                a = item[tf]
                with col:
                    st.markdown(f"**{tf}**")
                    st.write(f"RSI 상승 중: {'예' if a['rsi_rising'] else '아니오'}")
                    st.write(f"하이킨아시 추세: {'상승' if a['trend'] else '비상승'}")
                    vr = a.get("volume_ratio")
                    st.write(f"마지막 완성봉 거래량 / 직전 20봉 평균: {vr:.2f}배" if vr is not None else "거래량 비교 데이터 부족")
                    if tf == "4시간봉":
                        p = a["ha20_consolidation"]
                        st.write("HA20 밀착형: " + ("✅ 검색조건 충족" if p["matched"] else "—"))
                        if p["distance_pct"] is not None:
                            st.caption(f"HA20 이격 {p['distance_pct']:.2f}% · 최근 8봉 중 ±2% 이내 {p['near_count']}개 · 방향전환 {p['direction_turns']}회 · 고저폭 {p['range_pct']:.2f}% · 패턴점수 {p['pattern_score']}/100")
                    st.caption("마지막 완성봉: " + a['last_candle'])
                    f = a.get("forming", {})
                    if f.get("available"):
                        st.caption(f"진행봉 시작: {f['candle_start']} · 현재 캔들 종가(잠정): {f['price']:,.8f} · RSI(잠정): {f['rsi']:.1f} · HA: {'양봉' if f['ha_green'] else '음봉'}")
                    else:
                        st.caption("진행봉: API 응답에서 확인되지 않음")
                    if tf == "4시간봉":
                        g = a["gradual_uptrend_3d"]
                        st.write("3일 완만한 우상향: " + ("✅ 검색조건 충족" if g["matched"] else "—"))
                        if g["range_pct"] is not None:
                            st.caption(f"18봉 변동폭 {g['range_pct']:.2f}% · 순변화 {g['change_pct']:+.2f}% · 회귀기울기 {g['slope_pct']:+.2f}% · 저점 상승 {g['higher_lows']}회 · 패턴점수 {g['score']}/100")
            bb_state = "최근 20개 완성 일봉 내 중심선 상향돌파 이력 있음" if item['일봉']['bb20d_above_after_cross'] else "조건 미충족"
            st.write("일봉 볼린저: " + bb_state)
            if item['일봉']['bb20d_cross_date']:
                st.write("최근 돌파일: " + item['일봉']['bb20d_cross_date'])


def main():
    st.set_page_config(page_title="업비트 AI 코인 분석실 V13.2", page_icon="🔎", layout="centered")
    st.title("UPBIT AI SCANNER  ·  V13.2")
    st.caption("실시간 원화마켓 분석  |  공개 API · API Key 불필요 · 자동주문 없음")
    with st.expander("분석 기준 보기", expanded=False):
        st.markdown("""- **4시간봉:** RSI 14가 35선을 상향 돌파하고 현재 RSI가 35~45 구간
- **일봉 A형:** RSI 14가 25~35 구간이며 상승 중
- **일봉 B형:** RSI 14가 50 이상이며 상승 중, 최근 10개 완성 일봉 안에서 50 상향돌파
- **추세:** 하이킨아시 MA20·MA50 및 거래량 참고
- **신규 4시간 HA20 밀착형:** 최근 8개 완성봉 중 6개 이상이 4시간봉 HA-SMA20(120개 4시간봉 평균, 실제 20일선)의 ±2% 이내, 최신봉 이격률 1.5% 이내, 상승·하락 방향 전환 2회 이상, 최근 8봉 HA 고저폭 4.5% 이하, HA-SMA20(120개 4시간봉 기준) 기울기 절댓값 1% 이하
- **거래량 참고:** 마지막 완성봉 거래량을 직전 20개 완성봉 평균과 비교하고 1.5배 이상이면 거래량 증가로 표시합니다. 거래량은 독립 필수검색 조건이 아니라 참고 지표입니다.
- **별도 목록:** 최근 20개 완성 일봉 내 볼린저 중심선을 한 번이라도 상향돌파한 종목(현재 중심선 아래여도 포함)
- **신규 3일 완만한 우상향:** 최근 18개 완성 4시간봉 기준 전체 고저폭 5% 이하, 순변화·회귀기울기 양수, 저점 상승 8회 이상.
- 완성봉 신호는 기존대로 확정봉 기준이며, 현재 진행봉은 별도 참고정보로 표시합니다.""")
    st.info("검색 조건별 독립 분석 · 서로 다른 목록 간 중복 허용 · 각 목록 최대 10종목 · 종합점수로 조건을 합치지 않습니다.")
    top_n = st.radio("각 조건별 표시 종목 수", [5, 10], horizontal=True, index=1)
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
            status.write(f"V13.2 · 원화마켓 {len(codes)}개 종목 · 4시간봉/일봉 분석 · 4시간 HA20 밀착형과 3일 완만한 우상향 별도 검색")
            results, errors = [], []
            progress = st.progress(0)
            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = {pool.submit(analyze_market, m, names[m], tickers.get(m, {}), scan_time): m for m in codes}
                for i, future in enumerate(as_completed(futures), 1):
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        errors.append({"market": futures[future], "error": str(exc)[:180]})
                    progress.progress(i / len(futures), text=f"분석 진행 {i}/{len(futures)} · 오류 {len(errors)}")
            # 가격/거래대금은 결과 직전 재조회. 지표는 고정된 scan_time 기준 완성봉.
            latest = {}
            for i in range(0, len(codes), 100):
                batch = api_get("/ticker", {"markets": ",".join(codes[i:i+100])})
                latest.update({x["market"]: x for x in batch})
            for item in results:
                t = latest.get(item["market"])
                if t:
                    item["price"] = t.get("trade_price", item["price"])
                    item["trade_value"] = t.get("acc_trade_price_24h", item["trade_value"])
                    item["change24"] = t.get("signed_change_rate", 0) * 100
                item["signal_count"] = signal_count(item)
            status.update(label="분석 완료", state="complete", expanded=False)
            st.session_state["scan_results"] = {"results": results, "errors": errors,
                "requested_at": scan_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
                "price_at": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
                "market_count": len(codes)}
        except Exception as exc:
            status.update(label="분석 실패", state="error")
            st.error(f"분석을 완료하지 못했습니다: {exc}")
    data = st.session_state.get("scan_results")
    if data:
        st.divider()
        st.subheader("조회 시각 및 데이터 검증")
        c1, c2, c3 = st.columns(3)
        c1.metric("분석 요청 시각", data["requested_at"])
        c2.metric("현재가 최종 조회", data["price_at"])
        c3.metric("원화마켓 종목", f"{data['market_count']}개")
        st.caption("확정 신호는 최신 완성봉 기준입니다. 4시간봉·일봉 진행 캔들은 별도 참고정보로 표시하며, 진행봉 데이터는 봉 마감 전 변동될 수 있습니다. 현재가는 분석 종료 직전 다시 조회합니다.")
        results = data["results"]
        if not results:
            st.warning("정상 분석 결과가 없습니다. API 오류 또는 데이터 부족을 확인하세요.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("전체 분석", f"{len(results)}개")
            m2.metric("조건별 독립 검색", "6개")
            m3.metric("API 오류", f"{len(data['errors'])}개")
            st.subheader("조건별 독립 검색 결과")
            groups = [
                ("4시간 RSI 35 상향돌파", [x for x in results if x["4시간봉"]["rsi35_signal"]], "4시간봉 RSI 14가 35를 상향돌파한 뒤 35~45 구간"),
                ("일봉 A형 · RSI 25~35", [x for x in results if x["일봉"]["daily_a"]], "일봉 RSI 14가 25~35 구간에서 상승 중"),
                ("일봉 B형 · RSI 50 상향돌파", [x for x in results if x["일봉"]["daily_b"]], "일봉 RSI 14가 50 이상 상승 중이며 최근 10개 완성봉 안에서 50 상향돌파"),
                ("일봉 볼린저 중심선 돌파", [x for x in results if x["일봉"]["bb20d_above_after_cross"]], "최근 20개 완성 일봉에서 중심선을 한 번이라도 상향돌파한 종목. 현재 중심선 아래여도 포함"),
                ("4시간 HA20 밀착·횡보", [x for x in results if x["4시간봉"]["ha20_consolidation"]["matched"]], "4시간 하이킨아시 종가가 HA-SMA20(120개 4시간봉 평균, 실제 20일선) 주변에서 작은 상승·하락을 반복하는 독립 검색. RSI 조건과 무관"),
                ("4시간 3일 완만한 우상향", [x for x in results if x["4시간봉"]["gradual_uptrend_3d"]["matched"]], "최근 18개 완성 4시간봉(약 3일), 전체 고저폭 5% 이하이며 순변화·회귀기울기 양수, 저점 상승 8회 이상"),
            ]
            for idx, (title, items, description) in enumerate(groups):
                with st.expander(f"{title} · {len(items)}개", expanded=(idx == 4)):
                    st.caption(description)
                    if idx == 4:
                        items.sort(key=lambda x: (x["4시간봉"]["ha20_consolidation"]["pattern_score"], x["trade_value"]), reverse=True)
                    elif idx == 5:
                        items.sort(key=lambda x: (x["4시간봉"]["gradual_uptrend_3d"]["score"], x["trade_value"]), reverse=True)
                    else:
                        items.sort(key=lambda x: x["trade_value"], reverse=True)
                    if not items:
                        st.info("현재 조건을 충족하는 종목이 없습니다.")
                    for item in items[:top_n]: render_card(item)

            with st.expander("전체 종목 지표표"):
                rows = []
                for x in results:
                    rows.append({"종목": x["name"], "마켓": x["market"], "24시간 거래대금": money(x["trade_value"]),
                        "4H RSI": round(x["4시간봉"]["rsi"], 2), "4H RSI35": "발생" if x["4시간봉"]["rsi35_signal"] else "-",
                        "일봉 RSI": round(x["일봉"]["rsi"], 2), "일봉 A형": "해당" if x["일봉"]["daily_a"] else "-",
                        "일봉 B형": "해당" if x["일봉"]["daily_b"] else "-",
                        "4H HA20 밀착": "해당" if x["4시간봉"]["ha20_consolidation"]["matched"] else "-",
                        "HA20 이격(%)": round(x["4시간봉"]["ha20_consolidation"]["distance_pct"], 2) if x["4시간봉"]["ha20_consolidation"]["distance_pct"] is not None else None,
                        "HA20 패턴점수": x["4시간봉"]["ha20_consolidation"]["pattern_score"],
                        "4H 거래량배수": round(x["4시간봉"]["volume_ratio"], 2) if x["4시간봉"]["volume_ratio"] is not None else None,
                        "일봉 거래량배수": round(x["일봉"]["volume_ratio"], 2) if x["일봉"]["volume_ratio"] is not None else None,
                        "4H HA": "상승" if x["4시간봉"]["trend"] else "비상승",
                        "일봉 HA": "상승" if x["일봉"]["trend"] else "비상승"})
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.subheader("조회 상태")
        st.write(f"정상 분석: {len(data['results'])}개 · 오류: {len(data['errors'])}개")
        if data["errors"]:
            st.warning(f"{len(data['errors'])}개 종목은 API 오류 또는 데이터 부족으로 분석되지 않았습니다. 따라서 이번 결과는 전체 원화마켓 완전 분석이 아닙니다.")
            st.dataframe(pd.DataFrame(data["errors"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
