# -*- coding: utf-8 -*-
"""업비트 4시간봉 볼린저밴드 중심선 최근 3일 돌파 검색기
- Upbit KRW market / public API only / no API key / no order execution
- BB middle line = 4-hour candle close SMA(20)
- Search window = latest 18 four-hour candles (about 3 days)
- Completed-candle crosses are confirmed; a current-candle cross is provisional.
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
MIN_INTERVAL = 0.12
_lock = threading.Lock()
_last_call = 0.0
_local = threading.local()


def session():
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"Accept": "application/json", "User-Agent": "UpbitBB4HScanner/1.0"})
        _local.session = s
    return s


def api_get(path, params=None, retries=4):
    global _last_call
    error = None
    for attempt in range(retries):
        try:
            with _lock:
                wait = MIN_INTERVAL - (time.monotonic() - _last_call)
                if wait > 0:
                    time.sleep(wait)
                _last_call = time.monotonic()
            response = session().get(BASE + path, params=params, timeout=TIMEOUT)
            if response.status_code == 429:
                error = RuntimeError("Upbit API 요청 제한(HTTP 429)")
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else min(2 ** attempt, 8)
                except (TypeError, ValueError):
                    delay = min(2 ** attempt, 8)
                time.sleep(max(1.0, min(delay, 15.0)))
                continue
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            error = exc
            time.sleep(min(attempt + 1, 4))
    raise RuntimeError(f"Upbit API 요청 실패: {error}")


def to_utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def sma20(values):
    out = [None] * len(values)
    for i in range(19, len(values)):
        out[i] = sum(values[i - 19:i + 1]) / 20
    return out


def analyze_one(market, korean_name, scan_time):
    # 50개면 SMA20 준비 구간과 최근 18개 검색 구간을 충분히 확보
    candles = api_get("/candles/minutes/240", {"market": market, "count": 50})
    if len(candles) < 22:
        raise ValueError(f"4시간봉 데이터 부족: {len(candles)}개")

    candles = sorted(candles, key=lambda x: x["candle_date_time_utc"])
    completed, forming = [], None
    for c in candles:
        start = to_utc(c["candle_date_time_utc"])
        if start + timedelta(hours=4) <= scan_time:
            completed.append(c)
        elif start <= scan_time < start + timedelta(hours=4):
            forming = c

    if len(completed) < 21:
        raise ValueError(f"완성 4시간봉 데이터 부족: {len(completed)}개")

    closes = [float(c["trade_price"]) for c in completed]
    mids = sma20(closes)
    # 최근 18개 완성봉 안에서 중심선을 아래/같은 위치에서 위로 통과한 경우
    start_i = max(20, len(completed) - 18)
    confirmed = []
    for i in range(start_i, len(completed)):
        if (mids[i - 1] is not None and mids[i] is not None
                and closes[i - 1] <= mids[i - 1] and closes[i] > mids[i]):
            confirmed.append(i)

    provisional = False
    provisional_time = ""
    if forming is not None:
        live_price = float(forming["trade_price"])
        live_mid = sum(closes[-19:] + [live_price]) / 20
        prior_mid = mids[-1]
        if prior_mid is not None and closes[-1] <= prior_mid and live_price > live_mid:
            provisional = True
            # 진행봉 신호는 조회 시점의 잠정 상태이므로 조회 기준 시각을 표시
            provisional_time = scan_time.astimezone(KST).strftime("%Y-%m-%d %H:%M:%S")

    if not confirmed and not provisional:
        return None

    latest_idx = confirmed[-1] if confirmed else None
    if provisional:
        signal_status = "진행봉 잠정"
        signal_time = provisional_time
        mid_value = sum(closes[-19:] + [float(forming["trade_price"])]) / 20
        signal_price = float(forming["trade_price"])
    else:
        signal_status = "완성봉 확정"
        # 완성봉 신호는 봉 시작이 아니라 4시간봉 마감 시각을 표시
        signal_close = to_utc(completed[latest_idx]["candle_date_time_utc"]) + timedelta(hours=4)
        signal_time = signal_close.astimezone(KST).strftime("%Y-%m-%d %H:%M:%S")
        mid_value = mids[latest_idx]
        signal_price = closes[latest_idx]

    return {
        "market": market,
        "name": korean_name,
        "signal_status": signal_status,
        "signal_time": signal_time,
        "signal_price": signal_price,
        "middle": mid_value,
        # 현재가는 별도 ticker 조회 성공 시에만 채운다.
        "price": None,
        "trade_value": 0,
        # 현재 진행 중인 4시간봉의 시가를 기준으로 상승률을 계산한다.
        # 진행봉이 없으면 계산 불가로 두고 정렬 시 맨 아래에 둔다.
        "current_4h_open": float(forming["opening_price"]) if forming is not None else None,
        "change_4h_pct": None,
    }


def main():
    st.set_page_config(page_title="업비트 4시간봉 볼린저 돌파 검색기", page_icon="🔎", layout="centered")
    st.title("업비트 4시간봉 볼린저 중심선 돌파 검색기")
    st.caption("최근 3일 이내 4시간봉 SMA20 상향돌파 한 가지 조건만 검색합니다.")
    st.caption("업비트 원화마켓 · 공개 API · API Key 불필요 · 자동주문 없음")

    top_n = st.radio("검색 종목 수", [5, 10, 15], horizontal=True, index=1)
    if st.button("실시간 검색 시작", type="primary", use_container_width=True):
        scan_time = datetime.now(UTC)
        scan_kst = scan_time.astimezone(KST)
        st.session_state.pop("bb_results", None)
        status = st.status("업비트 원화마켓과 4시간봉 데이터를 조회하고 있습니다...", expanded=True)
        try:
            markets = api_get("/market/all", {"isDetails": "false"})
            krw = [x for x in markets if x.get("market", "").startswith("KRW-")]
            names = {x["market"]: x.get("korean_name", x["market"]) for x in krw}
            results, errors = [], []
            progress = st.progress(0)
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures = {pool.submit(analyze_one, m, names[m], scan_time): m for m in names}
                for i, future in enumerate(as_completed(futures), 1):
                    try:
                        item = future.result()
                        if item:
                            results.append(item)
                    except Exception as exc:
                        errors.append({"마켓": futures[future], "오류": str(exc)[:160]})
                    progress.progress(i / max(len(futures), 1), text=f"검색 {i}/{len(futures)} · 오류 {len(errors)}")

            # 결과 표시 직전에 현재가와 거래대금을 다시 조회
            tickers = {}
            codes = list(names)
            for i in range(0, len(codes), 100):
                batch_codes = codes[i:i + 100]
                try:
                    batch = api_get("/ticker", {"markets": ",".join(batch_codes)})
                    tickers.update({x["market"]: x for x in batch})
                except Exception as exc:
                    errors.append({"마켓": f"ticker batch {i // 100 + 1}", "오류": str(exc)[:160]})
            price_time = datetime.now(UTC).astimezone(KST)
            for item in results:
                ticker = tickers.get(item["market"])
                if ticker:
                    item["price"] = float(ticker["trade_price"])
                    item["trade_value"] = float(ticker.get("acc_trade_price_24h", 0))
                    open_4h = item.get("current_4h_open")
                    if open_4h is not None and open_4h > 0:
                        item["change_4h_pct"] = (item["price"] / open_4h - 1.0) * 100.0
                else:
                    errors.append({"마켓": item["market"], "오류": "현재가 조회 결과 누락"})
            # 기본 정렬: 현재 진행 중인 4시간봉의 시가 대비 현재가 상승률 높은 순.
            # 계산할 수 없는 종목은 맨 아래로 보낸다.
            results.sort(
                key=lambda x: x["change_4h_pct"] if x["change_4h_pct"] is not None else float("-inf"),
                reverse=True,
            )
            status.update(label="검색 완료" if not errors else "검색 완료 · 일부 종목 오류", state="complete" if not errors else "error")
            st.session_state["bb_results"] = {
                "results": results, "errors": errors, "scan_time": scan_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
                "market_count": len(krw), "error_count": len(errors),
                "price_time": price_time.strftime("%Y-%m-%d %H:%M:%S KST"),
            }
        except Exception as exc:
            status.update(label="검색 실패", state="error")
            st.error(f"검색을 완료하지 못했습니다: {exc}")

    data = st.session_state.get("bb_results")
    if data:
        st.divider()
        st.subheader("검색 결과")
        st.write(f"**조회 시작 시각:** {data['scan_time']}")
        st.write(f"**현재가 조회 완료 시각:** {data['price_time']}")
        st.write(f"**원화마켓:** {data['market_count']}개 · **검색 신호:** {len(data['results'])}개 · **오류:** {data['error_count']}개")
        st.caption("확정 신호는 완성된 4시간봉 기준입니다. 진행봉 잠정 신호는 4시간봉 마감 전 취소될 수 있습니다.")
        st.caption("기본 정렬: 현재 진행 중인 4시간봉 시가 대비 현재가 상승률 높은 순 · 진행 4시간봉 기준 등락률이며 정확한 직전 4시간 롤링 수익률과는 다릅니다.")
        shown = data["results"][:top_n]
        if not shown:
            st.info("최근 3일 이내 조건을 충족한 종목이 없습니다.")
        for i, item in enumerate(shown, 1):
            with st.container(border=True):
                st.markdown(f"**{i}. {item['name']}**  ·  `{item['market']}`")
                if item["price"] is not None:
                    st.markdown(f"현재가 **{item['price']:,.8f}원**")
                else:
                    st.markdown("현재가 **조회 실패**")
                if item.get("change_4h_pct") is not None:
                    st.write(f"현재 4시간봉 상승률: {item['change_4h_pct']:+.2f}%")
                else:
                    st.write("현재 4시간봉 상승률: 계산 불가")
                st.write(f"돌파 상태: {item['signal_status']}")
                st.write(f"돌파 기준 시각: {item['signal_time']} KST")
                st.write(f"신호 당시 가격: {item['signal_price']:,.8f}원")
                st.write(f"볼린저 중심선(SMA20): {item['middle']:,.8f}원")
                st.caption(f"24시간 거래대금: {item['trade_value']:,.0f}원")
        if data["errors"]:
            with st.expander(f"조회 오류 {len(data['errors'])}개 보기"):
                st.dataframe(pd.DataFrame(data["errors"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
