# -*- coding: utf-8 -*-
"""Upbit AI Scanner V9 - Streamlit
- Upbit KRW market, public API only (no API key, no order execution)
- RSI(14) rebound above 30 and cross above 50 on 30m / 4h / 1d
- Heikin-Ashi trend context; no MACD
- Every candle is filtered against one fixed scan timestamp; forming candles are excluded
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
_session.headers.update({"Accept": "application/json", "User-Agent": "UpbitAIScanner/9.0"})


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


def interval_analysis(market, path, minutes, count, scan_time, prefetched_rows=None):
    source_rows = prefetched_rows if prefetched_rows is not None else fetch_candles(path, market, count)
    rows = completed_rows(source_rows, minutes, scan_time)
    if len(rows) < 30:
        raise ValueError(f"완성 캔들 부족({len(rows)}개)")
    closes = [float(x["trade_price"]) for x in rows]
    rs = rsi(closes, 14)
    ha = heikin_ashi(rows)
    ha_close = [x["close"] for x in ha]
    e20, e50 = ema(ha_close, 20), ema(ha_close, 50)
    trend = bool(len(ha) >= 55 and ha[-1]["green"] and ha_close[-1] > e20[-1] > e50[-1] and e20[-1] >= e20[-2])
    dt = parse_utc(rows[-1]["candle_date_time_utc"]).astimezone(KST)
    bb_cross_date = ""
    if minutes == 1440 and len(closes) >= 22:
        mids = [None] * len(closes)
        for j in range(19, len(closes)):
            mids[j] = sum(closes[j-19:j+1]) / 20
        for j in range(max(20, len(closes)-20), len(closes)):
            if mids[j-1] is not None and closes[j-1] <= mids[j-1] and closes[j] > mids[j]:
                bb_cross_date = parse_utc(rows[j]["candle_date_time_utc"]).astimezone(KST).strftime("%Y-%m-%d %H:%M")
    return {
        "rsi": rs[-1], "rsi_prev": rs[-2],
        "rsi30": cross_up(rs, 30), "rsi50": cross_up(rs, 50),
        "trend": trend, "ha_green": ha[-1]["green"],
        "last_candle": dt.strftime("%Y-%m-%d %H:%M KST"),
        "completed_count": len(rows), "close": closes[-1], "bb20d_cross_date": bb_cross_date,
    }


def analyze_market(market, name, ticker, scan_time):
    result = {"market": market, "name": name, "price": ticker.get("trade_price", 0),
              "trade_value": ticker.get("acc_trade_price_24h", 0), "change24": ticker.get("signed_change_rate", 0) * 100}
    thirty_raw = fetch_candles("/candles/minutes/30", market, 1922)
    thirty_rows = completed_rows(thirty_raw, 30, scan_time)
    result["30분봉"] = interval_analysis(market, "/candles/minutes/30", 30, 1922, scan_time, prefetched_rows=thirty_raw)
    result["4시간봉"] = interval_analysis(market, "/candles/minutes/240", 240, 100, scan_time)
    result["일봉"] = interval_analysis(market, "/candles/days", 1440, 65, scan_time)
    # 30분 HA 20일선(960개) 최근 20일 내 상향돌파 여부
    ha30 = heikin_ashi(thirty_rows)
    values = [x["close"] for x in ha30]
    period = 960
    cross_date = ""
    if len(values) >= period + 2:
        ma = [None] * len(values)
        rolling = sum(values[:period])
        ma[period - 1] = rolling / period
        for i in range(period, len(values)):
            rolling += values[i] - values[i - period]
            ma[i] = rolling / period
        start = max(period, len(values) - 960)
        for i in range(start, len(values)):
            if ma[i - 1] is not None and values[i - 1] <= ma[i - 1] and values[i] > ma[i]:
                cross_date = parse_utc(thirty_rows[i]["candle_date_time_utc"]).astimezone(KST).strftime("%Y-%m-%d %H:%M")
    result["ha20d_cross"] = bool(cross_date)
    result["ha20d_cross_date"] = cross_date
    vols = [float(x["candle_acc_trade_volume"]) for x in thirty_rows]
    avg = sum(vols[-21:-1]) / 20 if len(vols) >= 21 else 0
    result["volume_ratio"] = vols[-1] / avg if avg else 0
    return result


def signal_count(item):
    return sum(bool(item[tf][key]) for tf in ("30분봉", "4시간봉", "일봉") for key in ("rsi30", "rsi50"))


def score(item):
    # 100점 참고 점수: HA 추세 30, RSI 신호 36, HA20D 돌파 20, 거래량 14
    ha_points = 10 * sum(bool(item[tf]["trend"]) for tf in ("30분봉", "4시간봉", "일봉"))
    rsi_points = 6 * signal_count(item)
    cross_points = 20 if item["ha20d_cross"] else 0
    volume_points = 14 if item["volume_ratio"] >= 1.5 else (7 if item["volume_ratio"] >= 1.2 else 0)
    return min(100, ha_points + rsi_points + cross_points + volume_points)


def money(v):
    v = float(v or 0)
    if v >= 100_000_000: return f"{v/100_000_000:,.1f}억원"
    if v >= 10_000: return f"{v/10_000:,.0f}만원"
    return f"{v:,.0f}원"


def render_card(item):
    with st.container(border=True):
        st.subheader(f"{item['name']} ({item['market']})")
        st.markdown(f"**현재가:** {item['price']:,.8f}원  · **24시간 등락:** {item['change24']:+.2f}%  · **점수:** {item['score']}/100")
        st.caption(f"24시간 거래대금 {money(item['trade_value'])} · 30분 거래량 {item['volume_ratio']:.2f}배 · 30분 HA 20일선 돌파 {item['ha20d_cross_date'] or '없음'} · 일봉 볼린저 중심선 돌파 {item['일봉']['bb20d_cross_date'] or '최근 20일 내 없음'}")
        cols = st.columns(3)
        for col, tf in zip(cols, ("30분봉", "4시간봉", "일봉")):
            a = item[tf]
            with col:
                st.markdown(f"**{tf}**")
                st.metric("RSI(14)", f"{a['rsi']:.2f}", delta=f"{a['rsi']-a['rsi_prev']:+.2f}" if a['rsi_prev'] is not None else None)
                st.write("30 반등: " + ("✅" if a["rsi30"] else "—"))
                st.write("50 돌파: " + ("✅" if a["rsi50"] else "—"))
                st.write("HA 추세: " + ("상승" if a["trend"] else "비상승"))
                st.caption("완성봉 " + a["last_candle"])


def main():
    st.set_page_config(page_title="업비트 AI 코인 분석실 V9", page_icon="🔎", layout="wide")
    st.title("🔎 업비트 AI 코인 분석실 V9")
    st.info("업비트 공개 API 사용 · API Key 불필요 · 자동 주문 기능 없음 · 검색 결과는 투자 권유가 아닙니다.")
    st.markdown("**분석 기준:** 30분봉·4시간봉·일봉 각각 RSI 30 상향 반등 및 RSI 50 상향 돌파를 독립 검색합니다. MACD는 사용하지 않습니다.")
    top_n = st.radio("표시할 상위 종목", [5, 10], horizontal=True, index=0)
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
            status.write(f"원화마켓 {len(codes)}개 종목 · 3개 시간봉 RSI/HA 분석 진행")
            results, errors = [], []
            progress = st.progress(0)
            with ThreadPoolExecutor(max_workers=4) as pool:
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
                item["score"] = score(item)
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
        st.caption("지표는 분석 요청 시각에 이미 종료된 최신 완성 캔들만 사용합니다. 진행 중인 캔들은 확정 신호에서 제외합니다. 가격은 분석 종료 직전 다시 조회합니다.")
        results = data["results"]
        if not results:
            st.warning("정상 분석 결과가 없습니다. API 오류 또는 데이터 부족을 확인하세요.")
        else:
            ranked = sorted(results, key=lambda x: (x["score"], x["signal_count"], x["trade_value"]), reverse=True)
            st.subheader(f"종합점수 TOP{top_n} · 참고 순위")
            for item in ranked[:top_n]: render_card(item)
            st.subheader("RSI 30 반등 신호")
            rebound = [x for x in results if any(x[tf]["rsi30"] for tf in ("30분봉", "4시간봉", "일봉"))]
            rebound.sort(key=lambda x: (signal_count(x), x["trade_value"]), reverse=True)
            st.write(f"검색 종목 {len(rebound)}개")
            for item in rebound[:top_n]: render_card(item)
            st.subheader("RSI 50 상향 돌파 신호")
            breakout = [x for x in results if any(x[tf]["rsi50"] for tf in ("30분봉", "4시간봉", "일봉"))]
            breakout.sort(key=lambda x: (signal_count(x), x["trade_value"]), reverse=True)
            st.write(f"검색 종목 {len(breakout)}개")
            for item in breakout[:top_n]: render_card(item)
            st.subheader("최근 20일 일봉 볼린저밴드 중심선 상향돌파")
            bb_items = [x for x in results if x["일봉"]["bb20d_cross_date"]]
            bb_items.sort(key=lambda x: x["trade_value"], reverse=True)
            st.write(f"검색 종목 {len(bb_items)}개")
            for item in bb_items[:top_n]:
                st.markdown(f"- **{item['name']} ({item['market']})** · 돌파일 {item['일봉']['bb20d_cross_date']} · 현재가 {item['price']:,.8f}원")
            st.subheader("RSI 신호 상세 현황")
            rows = []
            for x in results:
                row = {"종목": x["name"], "마켓": x["market"], "점수": x["score"]}
                for tf in ("30분봉", "4시간봉", "일봉"):
                    a = x[tf]
                    row[f"{tf} RSI"] = round(a["rsi"], 2)
                    row[f"{tf} 30반등"] = "발생" if a["rsi30"] else "-"
                    row[f"{tf} 50돌파"] = "발생" if a["rsi50"] else "-"
                    row[f"{tf} HA"] = "상승" if a["trend"] else "비상승"
                rows.append(row)
            st.dataframe(pd.DataFrame(rows).sort_values("점수", ascending=False), use_container_width=True, hide_index=True)
        st.subheader("조회 상태")
        st.write(f"정상 분석: {len(data['results'])}개 · 오류: {len(data['errors'])}개")
        if data["errors"]:
            st.dataframe(pd.DataFrame(data["errors"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
