# -*- coding: utf-8 -*-
"""업비트 일봉 20일선 돌파 검색기
A: 표준 캔들 볼린저밴드 중심선(SMA20) 상향 돌파 후 유지
B: 하이킨아시 종가 기준 SMA20 상향 돌파 후 유지
C: A와 B 동시 충족
신호는 완성된 일봉만 사용하며, 현재가는 별도 실시간 ticker로 표시한다.
"""
import time
import threading
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import streamlit as st

BASE = "https://api.upbit.com/v1"
KST = timezone(timedelta(hours=9))
UTC = timezone.utc
TIMEOUT = 15
MIN_INTERVAL = 0.12  # 캔들 API 초당 요청 수 제한을 여유 있게 준수
MAX_WORKERS = 5
DAILY_CANDLES = 80
BREAKOUT_LOOKBACK = 3  # 최근 3개 완성 일봉 내 상향 돌파
_lock = threading.Lock()
_last_call = 0.0
_local = threading.local()


def session():
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"Accept": "application/json", "User-Agent": "UpbitDaily20MABreakout/1.0"})
        _local.session = s
    return s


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
            response = session().get(BASE + path, params=params, timeout=TIMEOUT)
            if response.status_code == 429:
                last_error = RuntimeError("Upbit API 요청 제한(HTTP 429)")
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else min(2 ** attempt, 12)
                except (TypeError, ValueError):
                    delay = min(2 ** attempt, 12)
                time.sleep(max(1.0, min(delay, 15.0)))
                continue
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_error = exc
            time.sleep(min(attempt + 1, 6))
    raise RuntimeError(f"Upbit API 요청 실패({path}): {last_error}")


def to_utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def fetch_completed_daily(market, scan_time):
    rows = api_get("/candles/days", {"market": market, "count": DAILY_CANDLES})
    rows = sorted(rows, key=lambda x: x["candle_date_time_utc"])
    completed = []
    for row in rows:
        start = to_utc(row["candle_date_time_utc"])
        if start + timedelta(days=1) <= scan_time:
            completed.append(row)
    return completed


def sma(values, period=20):
    out = [None] * len(values)
    for i in range(period - 1, len(values)):
        window = values[i - period + 1:i + 1]
        if all(v is not None for v in window):
            out[i] = sum(window) / period
    return out


def heikin_ashi(rows):
    """완성 OHLC로 하이킨아시 OHLC 계산. 반환값은 HA 종가와 HA 시가."""
    ha_open, ha_close = [], []
    for i, row in enumerate(rows):
        o = float(row["opening_price"])
        h = float(row["high_price"])
        l = float(row["low_price"])
        c = float(row["trade_price"])
        hc = (o + h + l + c) / 4.0
        ho = (o + c) / 2.0 if i == 0 else (ha_open[-1] + ha_close[-1]) / 2.0
        ha_open.append(ho)
        ha_close.append(hc)
    return ha_open, ha_close


def breakout_and_hold(values, averages, lookback=BREAKOUT_LOOKBACK):
    """최근 lookback 완성봉 내 상향교차가 있고, 교차 이후 최신봉까지 매 봉 평균선 위면 통과."""
    n = len(values)
    if n < 22 or len(averages) != n or averages[-1] is None or values[-1] <= averages[-1]:
        return None
    first = max(1, n - lookback)
    # 가장 최근 교차를 찾되, 교차 이후 이탈한 적이 없어야 한다.
    for i in range(n - 1, first - 1, -1):
        if averages[i - 1] is None or averages[i] is None:
            continue
        if values[i - 1] <= averages[i - 1] and values[i] > averages[i]:
            if all(averages[j] is not None and values[j] > averages[j] for j in range(i, n)):
                return {"index": i, "hold_days": n - i, "distance_pct": (values[-1] / averages[-1] - 1.0) * 100.0}
            return None
    return None


def analyze_one(market, korean_name, scan_time):
    rows = fetch_completed_daily(market, scan_time)
    if len(rows) < 22:
        raise ValueError(f"완성 일봉 데이터 부족: {len(rows)}개")

    closes = [float(x["trade_price"]) for x in rows]
    bb_mid = sma(closes, 20)  # 표준 캔들 종가 SMA20 = 볼린저밴드 중심선
    bb_signal = breakout_and_hold(closes, bb_mid)

    ha_open, ha_close = heikin_ashi(rows)
    ha_mid = sma(ha_close, 20)  # HA 종가의 SMA20
    ha_signal = breakout_and_hold(ha_close, ha_mid)

    if not bb_signal and not ha_signal:
        return None

    def candle_close_time(index):
        start = to_utc(rows[index]["candle_date_time_utc"])
        return (start + timedelta(days=1)).astimezone(KST).strftime("%Y-%m-%d %H:%M")

    return {
        "market": market,
        "name": korean_name,
        "bb_signal": bb_signal is not None,
        "ha_signal": ha_signal is not None,
        "both_signal": bb_signal is not None and ha_signal is not None,
        "bb_date": candle_close_time(bb_signal["index"]) if bb_signal else "-",
        "ha_date": candle_close_time(ha_signal["index"]) if ha_signal else "-",
        "bb_hold": bb_signal["hold_days"] if bb_signal else None,
        "ha_hold": ha_signal["hold_days"] if ha_signal else None,
        "bb_distance": bb_signal["distance_pct"] if bb_signal else None,
        "ha_distance": ha_signal["distance_pct"] if ha_signal else None,
        "last_daily_close": closes[-1],
        "bb_mid": bb_mid[-1],
        "ha_last_close": ha_close[-1],
        "ha_mid": ha_mid[-1],
        "price": None,
        "change_24h_pct": None,
        "trade_value": 0.0,
    }


def self_test():
    # 경계/유지/이탈/오래된 신호를 API 없이 검증
    avg = [None] * 19 + [100.0, 100.0, 100.0, 100.0]
    assert breakout_and_hold([90.0] * 20 + [101.0, 102.0, 103.0], avg) is not None
    assert breakout_and_hold([90.0] * 20 + [101.0, 99.0, 99.0], avg) is None
    assert breakout_and_hold([90.0] * 20 + [101.0, 102.0, 103.0, 104.0], [None] * 19 + [100.0] * 5) is None
    # HA 계산의 첫 봉과 연속 계산 확인
    test_rows = [
        {"opening_price": 10, "high_price": 14, "low_price": 8, "trade_price": 12},
        {"opening_price": 12, "high_price": 16, "low_price": 10, "trade_price": 14},
    ]
    ho, hc = heikin_ashi(test_rows)
    assert hc == [11.0, 13.0]
    assert ho[0] == 11.0 and ho[1] == 11.0
    return True


def main():
    st.set_page_config(page_title="업비트 일봉 20일선 돌파 검색기", page_icon="🔎", layout="centered")
    st.title("업비트 일봉 20일선 돌파 검색기")
    st.caption("A 볼린저 중심선 · B 하이킨아시 20일선 · C 두 조건 동시 충족")
    st.caption("최근 3개 완성 일봉 내 상향 돌파 후 최신 완성 일봉까지 20일선 위 유지")
    st.caption("업비트 원화마켓 · 공개 API · API Key 불필요 · 자동주문 없음")

    top_n = st.radio("검색 종목 수", [5, 10, 15], horizontal=True, index=1)
    if st.button("실시간 검색 시작", type="primary", use_container_width=True):
        scan_time = datetime.now(UTC)
        scan_kst = scan_time.astimezone(KST)
        st.session_state.pop("daily_results", None)
        status = st.status("업비트 원화마켓의 완성 일봉을 조회하고 있습니다...", expanded=True)
        try:
            markets = api_get("/market/all", {"isDetails": "false"})
            krw = [x for x in markets if x.get("market", "").startswith("KRW-")]
            names = {x["market"]: x.get("korean_name", x["market"]) for x in krw}
            results, errors = [], []
            progress = st.progress(0)
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futures = {pool.submit(analyze_one, m, names[m], scan_time): m for m in names}
                for i, future in enumerate(as_completed(futures), 1):
                    try:
                        item = future.result()
                        if item:
                            results.append(item)
                    except Exception as exc:
                        errors.append({"마켓": futures[future], "오류": str(exc)[:180]})
                    progress.progress(i / max(len(futures), 1), text=f"검색 {i}/{len(futures)} · 오류 {len(errors)}")

            tickers = {}
            codes = list(names)
            for i in range(0, len(codes), 100):
                batch_codes = codes[i:i + 100]
                try:
                    batch = api_get("/ticker", {"markets": ",".join(batch_codes)})
                    tickers.update({x["market"]: x for x in batch})
                except Exception as exc:
                    errors.append({"마켓": f"ticker batch {i // 100 + 1}", "오류": str(exc)[:180]})

            price_time = datetime.now(UTC).astimezone(KST)
            for item in results:
                ticker = tickers.get(item["market"])
                if ticker:
                    item["price"] = float(ticker["trade_price"])
                    item["change_24h_pct"] = float(ticker.get("signed_change_rate", 0)) * 100.0
                    item["trade_value"] = float(ticker.get("acc_trade_price_24h", 0))
                else:
                    errors.append({"마켓": item["market"], "오류": "현재가 조회 결과 누락"})

            # 각 검색 유형은 독립적으로 거래대금 상위 순 정렬
            for key in ("bb", "ha", "both"):
                subset = [x for x in results if x[f"{key}_signal"]]
                subset.sort(key=lambda x: x["trade_value"], reverse=True)
                if key == "bb": bb_results = subset
                elif key == "ha": ha_results = subset
                else: both_results = subset

            status.update(label="검색 완료" if not errors else "검색 완료 · 일부 종목 오류", state="complete" if not errors else "error")
            st.session_state["daily_results"] = {
                "bb": bb_results, "ha": ha_results, "both": both_results,
                "scan_time": scan_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
                "price_time": price_time.strftime("%Y-%m-%d %H:%M:%S KST"),
                "market_count": len(krw), "errors": errors,
            }
        except Exception as exc:
            status.update(label="검색 실패", state="error")
            st.error(f"검색을 완료하지 못했습니다: {exc}")

    data = st.session_state.get("daily_results")
    if data:
        st.divider()
        st.write(f"**조회 기준 시각:** {data['scan_time']}")
        st.write(f"**현재가 조회 시각:** {data['price_time']}")
        st.write(f"**원화마켓:** {data['market_count']}개 · **조회 오류:** {len(data['errors'])}개")
        tabs = st.tabs([f"A 볼린저 ({len(data['bb'])})", f"B 하이킨아시 ({len(data['ha'])})", f"C 동시충족 ({len(data['both'])})"])
        for tab, key, label in zip(tabs, ("bb", "ha", "both"), ("볼린저 중심선", "하이킨아시 20일선", "두 조건 동시 충족")):
            with tab:
                st.caption(f"{label} · 최근 {BREAKOUT_LOOKBACK}개 완성 일봉 내 돌파 후 최신 완성 일봉까지 유지 · 거래대금 순")
                subset = data[key][:top_n]
                if not subset:
                    st.info("현재 조건을 충족하는 종목이 없습니다.")
                for rank, item in enumerate(subset, 1):
                    with st.container(border=True):
                        st.markdown(f"**{rank}. {item['name']}** · `{item['market']}`")
                        if item["price"] is None:
                            st.markdown("현재가 **조회 실패**")
                        else:
                            st.markdown(f"현재가 **{item['price']:,.8f}원** · 24시간 변동률 **{item['change_24h_pct']:+.2f}%**")
                        if key in ("bb", "both"):
                            st.write(f"볼린저 돌파: {item['bb_date']} KST · 유지 {item['bb_hold']}일 · 중심선 대비 {item['bb_distance']:+.2f}%")
                        if key in ("ha", "both"):
                            st.write(f"하이킨아시 돌파: {item['ha_date']} KST · 유지 {item['ha_hold']}일 · HA 중심선 대비 {item['ha_distance']:+.2f}%")
                        st.caption(f"최신 완성 일봉 종가: {item['last_daily_close']:,.8f}원 · 24시간 거래대금: {item['trade_value']:,.0f}원")
        if data["errors"]:
            with st.expander(f"조회 오류 {len(data['errors'])}개 보기"):
                st.dataframe(pd.DataFrame(data["errors"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
