# -*- coding: utf-8 -*-
"""Upbit AI Scanner V10 - Streamlit
- Upbit KRW market, public API only (no API key, no order execution)
- Confirmed filters: 4h RSI35 rebound (35-45), daily A (25-35 rising), daily B (>=50 and recent 10-bar cross)
- Heikin-Ashi MA20/MA50 trend context; no MACD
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
MIN_INTERVAL = 0.13
_lock = threading.Lock()
_last_call = 0.0
_session = requests.Session()
_session.headers.update({"Accept": "application/json", "User-Agent": "UpbitAIScanner/10.0"})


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
                time.sleep(min(2 ** attempt, 15) + 0.25)
                continue
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_error = exc
            time.sleep(min(1 + attempt, 8) + 0.15)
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
        # 별도 목록 조건: 최근 20일 내 상향돌파 이력이 있고 최신 완성 일봉 종가도 중심선 위
        if recent_crosses and bb_mid_now is not None and closes[-1] > bb_mid_now:
            bb_above_after_recent_cross = True
            last_cross = recent_crosses[-1]
            bb_cross_date = parse_utc(rows[last_cross]["candle_date_time_utc"]).astimezone(KST).strftime("%Y-%m-%d %H:%M")
    recent_rsi50_cross = False
    if minutes == 1440:
        # 최근 10개 완성 일봉에서 RSI 50 상향돌파 여부 확인
        recent_start = max(1, len(rs) - 10)
        recent_rsi50_cross = any(
            rs[j - 1] is not None and rs[j] is not None
            and rs[j - 1] < 50 <= rs[j] and rs[j] > rs[j - 1]
            for j in range(recent_start, len(rs))
        )
    return {
        "rsi": rs[-1], "rsi_prev": rs[-2],
        "rsi35_rebound": False, "daily_a": False, "daily_b": False,
        "rsi50_cross_recent_10": recent_rsi50_cross,
        "trend": trend, "ha_green": ha[-1]["green"],
        "last_candle": dt.strftime("%Y-%m-%d %H:%M KST"),
        "completed_count": len(rows), "close": closes[-1], "bb20d_cross_date": bb_cross_date,
        "bb20d_above_after_cross": bb_above_after_recent_cross, "bb20d_mid": bb_mid_now,
    }


def analyze_market(market, name, ticker, scan_time):
    """V10: 4시간봉과 일봉만 조회. 30분봉 요청은 완전히 제거."""
    result = {"market": market, "name": name, "price": ticker.get("trade_price", 0),
              "trade_value": ticker.get("acc_trade_price_24h", 0), "change24": ticker.get("signed_change_rate", 0) * 100}
    result["4시간봉"] = interval_analysis(market, "/candles/minutes/240", 240, 100, scan_time)
    result["일봉"] = interval_analysis(market, "/candles/days", 1440, 65, scan_time)
    classify_signals(result)
    return result


def signal_count(item):
    """Confirmed signals: 4h RSI35 rebound, daily A, daily B."""
    a4 = item["4시간봉"]
    d1 = item["일봉"]
    return int(a4["rsi35_rebound"]) + int(d1["daily_a"]) + int(d1["daily_b"])


def score(item):
    # 100점 참고 점수: HA 추세 40, RSI 조건 40, 볼린저 돌파 10, 거래대금 10
    ha_points = 20 * sum(bool(item[tf]["trend"]) for tf in ("4시간봉", "일봉"))
    signal_points = 40 * (
        int(item["4시간봉"]["rsi35_rebound"])
        + int(item["일봉"]["daily_a"])
        + int(item["일봉"]["daily_b"])
    ) / 3
    bb_points = 10 if item["일봉"]["bb20d_above_after_cross"] else 0
    liquidity_points = 10 if item["trade_value"] >= 1_000_000_000 else (5 if item["trade_value"] >= 300_000_000 else 0)
    return round(min(100, ha_points + signal_points + bb_points + liquidity_points))


def classify_signals(item):
    a4 = item["4시간봉"]
    d1 = item["일봉"]
    # 4시간봉: RSI가 직전 완성봉에서 35 이하, 현재 완성봉에서 35 초과,
    # 현재 RSI 35~45이며 상승 중이어야 함.
    a4["rsi35_rebound"] = bool(
        a4["rsi"] is not None and a4["rsi_prev"] is not None
        and a4["rsi_prev"] <= 35 < a4["rsi"]
        and 35 <= a4["rsi"] <= 45
        and a4["rsi"] > a4["rsi_prev"]
    )
    # 일봉 A형: RSI 25~35 범위에서 상승 중.
    d1["daily_a"] = bool(
        d1["rsi"] is not None and d1["rsi_prev"] is not None
        and 25 <= d1["rsi"] <= 35 and d1["rsi"] > d1["rsi_prev"]
    )
    # 일봉 B형: RSI 50 이상, 상승 중이며 최근 10개 완성 일봉 내 50 상향돌파.
    # 10개 구간에서 RSI 50 하향/상향 교차를 직접 확인한다.
    d1["daily_b"] = bool(
        d1["rsi"] is not None and d1["rsi_prev"] is not None
        and d1["rsi"] >= 50 and d1["rsi"] > d1["rsi_prev"]
        and d1.get("rsi50_cross_recent_10", False)
    )

def money(v):
    v = float(v or 0)
    if v >= 100_000_000: return f"{v/100_000_000:,.1f}억원"
    if v >= 10_000: return f"{v/10_000:,.0f}만원"
    return f"{v:,.0f}원"


def render_card(item, section="종목"):
    """모바일용 요약 행 + 눌러서 여는 상세 정보."""
    a4, d1 = item["4시간봉"], item["일봉"]
    signals = []
    if a4.get("rsi35_rebound"):
        signals.append("4H RSI35")
    if d1.get("daily_a"):
        signals.append("일봉 A")
    if d1.get("daily_b"):
        signals.append("일봉 B")
    if d1.get("bb20d_above_after_cross"):
        signals.append("볼린저")
    signal_text = " · ".join(signals) if signals else "조건 확인 중"

    title = (
        f"{item['name']}  |  {item['price']:,.8f}원  |  "
        f"{item['change24']:+.2f}%  |  {item['score']}점"
    )
    with st.expander(title, expanded=False):
        st.caption(f"{item['market']} · 24시간 거래대금 {money(item['trade_value'])}")
        st.markdown(f"**검색 신호:** {signal_text}")

        left, right = st.columns(2)
        with left:
            st.markdown("#### 4시간봉")
            st.metric(
                "RSI(14)", f"{a4['rsi']:.2f}",
                delta=f"{a4['rsi']-a4['rsi_prev']:+.2f}" if a4.get("rsi_prev") is not None else None
            )
            st.write("RSI 35 상향돌파·35~45 유지: " + ("✅ 충족" if a4.get("rsi35_rebound") else "—"))
            st.write("하이킨아시 추세: " + ("상승" if a4["trend"] else "비상승"))
            st.caption("마지막 완성봉: " + a4["last_candle"])

        with right:
            st.markdown("#### 일봉")
            st.metric(
                "RSI(14)", f"{d1['rsi']:.2f}",
                delta=f"{d1['rsi']-d1['rsi_prev']:+.2f}" if d1.get("rsi_prev") is not None else None
            )
            st.write("A형(25~35 상승): " + ("✅ 충족" if d1.get("daily_a") else "—"))
            st.write("B형(50 이상·최근 10봉 돌파): " + ("✅ 충족" if d1.get("daily_b") else "—"))
            st.write("하이킨아시 추세: " + ("상승" if d1["trend"] else "비상승"))
            st.caption("마지막 완성봉: " + d1["last_candle"])

        st.divider()
        bb_state = "최근 20일 내 상향돌파 후 중심선 위 유지" if d1.get("bb20d_above_after_cross") else "조건 미충족"
        st.write(f"**일봉 볼린저 중심선:** {bb_state}")
        if d1.get("bb20d_cross_date"):
            st.write(f"최근 돌파일: {d1['bb20d_cross_date']}")
        st.caption("매수 관심 구간·손절가·목표가는 근거 데이터(지지·저항 및 변동폭)를 추가 계산한 뒤 표시해야 하며, 현재 버전에서는 임의 가격을 만들지 않습니다.")


def main():
    st.set_page_config(page_title="업비트 AI 코인 분석실 V10", page_icon="🔎", layout="wide")
    st.title("업비트 AI 코인 분석실")
    st.caption("V10 · 금융정보 대시보드 | Upbit KRW Market")
    st.info("업비트 공개 API 실시간 조회 · API Key 불필요 · 자동 주문 없음 · 투자 판단 참고용")
    st.markdown("**분석 기준:** 4시간봉 RSI 35 상향돌파 후 35~45, 일봉 A형(25~35 상승), B형(50 이상·최근 10개 완성봉 내 상향돌파). 하이킨아시 MA20/MA50 추세와 거래량을 함께 평가합니다. MACD와 30분봉은 사용하지 않습니다.")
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
            status.write(f"원화마켓 {len(codes)}개 종목 · 2개 시간봉(4시간봉·일봉) RSI/HA 분석 진행")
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
        st.caption("지표는 분석 요청 시각에 이미 종료된 최신 완성 4시간봉·일봉만 사용합니다. 진행 중인 캔들은 확정 신호에서 제외합니다. 가격은 분석 종료 직전 다시 조회합니다.")
        results = data["results"]
        if not results:
            st.warning("정상 분석 결과가 없습니다. API 오류 또는 데이터 부족을 확인하세요.")
        else:
            ranked = sorted(results, key=lambda x: (x["score"], x["signal_count"], x["trade_value"]), reverse=True)
            st.subheader(f"종합점수 TOP{top_n}")
            st.caption("종목 한 줄을 누르면 상세 분석이 펼쳐집니다.")
            for item in ranked[:top_n]: render_card(item, "TOP")
            st.subheader("조건별 검색 결과")
            with st.expander(f"4시간봉 RSI 35 반등 · {sum(x['4시간봉']['rsi35_rebound'] for x in results)}개", expanded=False):
                rebound = [x for x in results if x["4시간봉"]["rsi35_rebound"]]
                rebound.sort(key=lambda x: (x["score"], x["trade_value"]), reverse=True)
                for item in rebound[:top_n]: render_card(item, "4H")
            with st.expander(f"일봉 A형 · RSI 25~35 상승 · {sum(x['일봉']['daily_a'] for x in results)}개", expanded=False):
                daily_a = [x for x in results if x["일봉"]["daily_a"]]
                daily_a.sort(key=lambda x: (x["score"], x["trade_value"]), reverse=True)
                for item in daily_a[:top_n]: render_card(item, "A")
            with st.expander(f"일봉 B형 · RSI 50 이상 및 최근 10봉 상향돌파 · {sum(x['일봉']['daily_b'] for x in results)}개", expanded=False):
                daily_b = [x for x in results if x["일봉"]["daily_b"]]
                daily_b.sort(key=lambda x: (x["score"], x["trade_value"]), reverse=True)
                for item in daily_b[:top_n]: render_card(item, "B")
            bb_items = [x for x in results if x["일봉"].get("bb20d_above_after_cross")]
            bb_items.sort(key=lambda x: (x["일봉"]["rsi"], x["trade_value"]), reverse=True)
            with st.expander(f"일봉 볼린저 중심선 상향돌파 후 유지 · {len(bb_items)}개", expanded=False):
                st.caption("최근 20개 완성 일봉 안에서 상향돌파했고, 최신 완성 일봉 종가도 중심선 위인 종목입니다.")
                if not bb_items:
                    st.info("현재 조건을 충족하는 종목이 없습니다.")
                for item in bb_items[:top_n]:
                    st.write(f"**{item['name']} ({item['market']})** · 최근 돌파일 {item['일봉']['bb20d_cross_date']} · 현재가 {item['price']:,.8f}원 · 중심선 {item['일봉']['bb20d_mid']:,.8f}원")
            st.subheader("RSI 신호 상세 현황")
            rows = []
            for x in results:
                row = {"종목": x["name"], "마켓": x["market"], "점수": x["score"]}
                for tf in ("4시간봉", "일봉"):
                    a = x[tf]
                    row[f"{tf} RSI"] = round(a["rsi"], 2)
                    row[f"{tf} RSI35/ A형"] = ("충족" if a.get("rsi35_rebound") or a.get("daily_a") else "-")
                    row[f"{tf} B형"] = "충족" if a.get("daily_b") else "-"
                    row[f"{tf} HA"] = "상승" if a["trend"] else "비상승"
                rows.append(row)
            st.dataframe(pd.DataFrame(rows).sort_values("점수", ascending=False), use_container_width=True, hide_index=True)
        st.subheader("조회 상태")
        st.write(f"정상 분석: {len(data['results'])}개 · 오류: {len(data['errors'])}개")
        if data["errors"]:
            st.dataframe(pd.DataFrame(data["errors"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
