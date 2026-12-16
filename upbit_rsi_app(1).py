# -*- coding: utf-8 -*-
"""업비트 RSI 스캐너 V4
- KRW 원화마켓 전체를 요청 시점의 최신 공개 API 데이터로 검색
- 4시간 RSI(14) 35 상향돌파: 진행봉 잠정 신호와 완성봉 확정 신호 분리
- 1시간 RSI(14) 38 / 50 상향돌파: 완성봉 기준
- 일봉 RSI(14) 40 상향돌파: 완성 일봉 기준
- 현재가/24시간 등락률 표시, API Key 및 자동주문 불필요
"""
from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
import streamlit as st

BASE = "https://api.upbit.com/v1"
KST = timezone(timedelta(hours=9))
UTC = timezone.utc
TIMEOUT = 18
MAX_WORKERS = 6
CANDLE_INTERVAL = 0.125  # candle 그룹 초당 약 8회 이하로 제한
TICKER_INTERVAL = 0.125
HEADERS = {
    "Accept": "application/json",
    "User-Agent": "Upbit-RSI-Scanner/4.0",
}


class RateLimiter:
    """여러 작업 스레드가 공유하는 그룹별 요청 간격 제한기."""
    def __init__(self, interval: float):
        self.interval = interval
        self.lock = threading.Lock()
        self.next_allowed = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = self.next_allowed - now
            if delay > 0:
                time.sleep(delay)
                now = time.monotonic()
            self.next_allowed = now + self.interval

    def cooldown(self, seconds: float) -> None:
        with self.lock:
            self.next_allowed = max(self.next_allowed, time.monotonic() + seconds)


_candle_limiter = RateLimiter(CANDLE_INTERVAL)
_ticker_limiter = RateLimiter(TICKER_INTERVAL)


def api_get(path: str, params: dict | None = None, group: str = "candle", retries: int = 5) -> Any:
    limiter = _ticker_limiter if group == "ticker" else _candle_limiter
    last_error: Exception | None = None
    for attempt in range(retries):
        limiter.wait()
        try:
            response = requests.get(
                BASE + path,
                params=params,
                headers=HEADERS,
                timeout=TIMEOUT,
            )
            if response.status_code == 429:
                # 해당 API 그룹의 다른 스레드 요청도 잠시 멈추게 합니다.
                pause = min(1.5 * (attempt + 1), 8.0)
                limiter.cooldown(pause)
                last_error = RuntimeError(f"HTTP 429 요청 제한: {path}")
                continue
            if response.status_code >= 500:
                last_error = RuntimeError(f"HTTP {response.status_code}: {path}")
                time.sleep(min(0.8 * (attempt + 1), 4.0))
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(min(0.5 * (attempt + 1), 3.0))
    raise RuntimeError(f"업비트 API 요청 실패 ({path}): {last_error}")


@st.cache_data(ttl=600, show_spinner=False)
def get_krw_markets() -> list[dict]:
    """마켓 코드/한글명만 캐시. 시세와 캔들 데이터는 캐시하지 않습니다."""
    data = api_get("/market/all", {"isDetails": "false"}, group="market")
    markets = [x for x in data if str(x.get("market", "")).startswith("KRW-")]
    if not markets:
        raise RuntimeError("업비트 원화마켓 목록이 비어 있습니다.")
    return markets


def fetch_candles(market: str, timeframe: str, count: int = 100) -> list[dict]:
    if timeframe == "1d":
        path = "/candles/days"
    else:
        unit = {"1h": 60, "4h": 240}[timeframe]
        path = f"/candles/minutes/{unit}"
    rows = api_get(path, {"market": market, "count": count}, group="candle")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"{timeframe} 캔들 데이터 없음")
    return sorted(rows, key=lambda x: x.get("candle_date_time_utc", ""))


def candle_start(row: dict) -> datetime:
    raw = row.get("candle_date_time_utc")
    if not raw:
        raise ValueError("캔들 시작 시각 누락")
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def split_candles(rows: list[dict], minutes: int, asof: datetime) -> tuple[list[dict], dict | None]:
    """조회 기준 시각까지 완성된 캔들과 현재 진행 중인 캔들을 분리."""
    completed: list[dict] = []
    forming: dict | None = None
    duration = timedelta(minutes=minutes)
    expected_start = datetime.fromtimestamp(
        (int(asof.timestamp()) // (minutes * 60)) * (minutes * 60), UTC
    )
    for row in rows:
        start = candle_start(row)
        end = start + duration
        if end <= asof:
            completed.append(row)
        elif start == expected_start and start <= asof < end:
            forming = row
    return completed, forming


def wilder_rsi(values: list[float], period: int = 14) -> list[float | None]:
    """Wilder 초기 평균 및 재귀 평활 방식 RSI(14)."""
    n = len(values)
    result: list[float | None] = [None] * n
    if n <= period:
        return result
    gains = [max(values[i] - values[i - 1], 0.0) for i in range(1, n)]
    losses = [max(values[i - 1] - values[i], 0.0) for i in range(1, n)]
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    def calc(gain: float, loss: float) -> float:
        if loss == 0:
            return 100.0 if gain > 0 else 50.0
        if gain == 0:
            return 0.0
        rs = gain / loss
        return 100.0 - (100.0 / (1.0 + rs))

    result[period] = calc(avg_gain, avg_loss)
    for idx in range(period + 1, n):
        change_index = idx - 1
        avg_gain = ((avg_gain * (period - 1)) + gains[change_index]) / period
        avg_loss = ((avg_loss * (period - 1)) + losses[change_index]) / period
        result[idx] = calc(avg_gain, avg_loss)
    return result


def make_signal(rows: list[dict], level: float, timeframe: str, asof: datetime, status: str) -> dict | None:
    if len(rows) < 16:
        return None
    closes = [float(x["trade_price"]) for x in rows]
    rsi_values = wilder_rsi(closes, 14)
    previous, current = rsi_values[-2], rsi_values[-1]
    if previous is None or current is None:
        return None
    row = rows[-1]
    start = candle_start(row)
    minutes = {"4h": 240, "1h": 60, "1d": 1440}[timeframe]
    return {
        "cross": previous < level <= current,
        "previous": float(previous),
        "current": float(current),
        "level": float(level),
        "candle_time": start.astimezone(KST).strftime("%Y-%m-%d %H:%M"),
        "candle_end": (start + timedelta(minutes=minutes)).astimezone(KST).strftime("%Y-%m-%d %H:%M"),
        "status": status,
        "close": float(row["trade_price"]),
        "open": float(row["opening_price"]),
        "high": float(row["high_price"]),
        "low": float(row["low_price"]),
        "volume": float(row.get("candle_acc_trade_volume", 0.0)),
    }


def analyze_market(market: dict, ticker: dict, asof: datetime) -> dict:
    code = market["market"]
    raw4 = fetch_candles(code, "4h", 100)
    raw1 = fetch_candles(code, "1h", 100)
    rawd = fetch_candles(code, "1d", 100)

    done4, live4 = split_candles(raw4, 240, asof)
    done1, _ = split_candles(raw1, 60, asof)
    doned, _ = split_candles(rawd, 1440, asof)

    if min(len(done4), len(done1), len(doned)) < 16:
        raise RuntimeError("RSI 계산에 필요한 완성 캔들 부족")

    signals: dict[str, dict | None] = {}
    # 4시간 진행봉은 잠정, 완성봉은 확정 신호로 별도 계산합니다.
    signals["4h_live"] = make_signal(done4 + ([live4] if live4 else []), 35, "4h", asof, "진행봉 잠정") if live4 else None
    signals["4h_closed"] = make_signal(done4, 35, "4h", asof, "완성봉 확정")
    signals["1h_38"] = make_signal(done1, 38, "1h", asof, "완성봉 확정")
    signals["1h_50"] = make_signal(done1, 50, "1h", asof, "완성봉 확정")
    signals["1d_40"] = make_signal(doned, 40, "1d", asof, "완성봉 확정")

    return {
        "market": code,
        "name": market.get("korean_name") or code,
        "price": float(ticker["trade_price"]),
        "change24": float(ticker.get("signed_change_rate", 0.0)) * 100.0,
        "trade_value24": float(ticker.get("acc_trade_price_24h", 0.0)),
        "ticker_time": datetime.fromtimestamp(
            float(ticker.get("timestamp", int(asof.timestamp() * 1000))) / 1000.0, UTC
        ).astimezone(KST).strftime("%Y-%m-%d %H:%M:%S"),
        "signals": signals,
    }


def money(value: float) -> str:
    if value >= 100_000_000:
        return f"{value / 100_000_000:,.1f}억원"
    if value >= 10_000:
        return f"{value / 10_000:,.0f}만원"
    return f"{value:,.0f}원"


def price_text(value: float) -> str:
    if value >= 1000:
        return f"{value:,.2f}원"
    if value >= 1:
        return f"{value:,.4f}원"
    return f"{value:,.8f}".rstrip("0").rstrip(".") + "원"


def render_coin(item: dict, signal: dict, title: str) -> None:
    with st.container(border=True):
        st.markdown(f"#### {item['name']}  ·  `{item['market']}`")
        change = item["change24"]
        change_label = f"24시간 {change:+.2f}%"
        st.markdown(f"**현재가 {price_text(item['price'])}**　|　{change_label}")
        a, b = st.columns(2)
        a.metric("RSI(14)", f"{signal['current']:.2f}", delta=f"{signal['current'] - signal['previous']:+.2f}")
        b.metric("24시간 거래대금", money(item["trade_value24"]))
        st.caption(f"{title} · {signal['status']} · 신호 캔들 {signal['candle_time']} KST")
        with st.expander("상세보기", expanded=False):
            st.write(f"**이전 RSI:** {signal['previous']:.2f}")
            st.write(f"**현재 RSI:** {signal['current']:.2f} (기준선 {signal['level']:.0f})")
            st.write(f"**캔들 시작:** {signal['candle_time']} KST")
            st.write(f"**캔들 종료:** {signal['candle_end']} KST")
            st.write(f"**캔들 종가:** {price_text(signal['close'])}")
            st.write(f"**시가 / 고가 / 저가:** {price_text(signal['open'])} / {price_text(signal['high'])} / {price_text(signal['low'])}")
            st.write(f"**거래량:** {signal['volume']:,.6f}")
            st.write(f"**현재가 조회 시각:** {item['ticker_time']} KST")
            if signal["status"] == "진행봉 잠정":
                st.warning("진행 중인 4시간봉의 잠정 신호입니다. 봉이 마감되기 전 RSI가 변해 신호가 사라질 수 있습니다.")
            else:
                st.success("완성된 캔들만 사용한 확정 신호입니다.")


def render_group(items: list[tuple[dict, dict]], title: str, key: str, scan_id: str, page_size: int) -> None:
    st.markdown(f"**{title} · {len(items)}개**")
    if not items:
        st.info("현재 조회 기준에 맞는 종목이 없습니다.")
        return
    items = sorted(items, key=lambda pair: pair[0]["trade_value24"], reverse=True)
    pages = max(1, math.ceil(len(items) / page_size))
    page = st.number_input(
        "페이지", min_value=1, max_value=pages, value=1, step=1,
        key=f"page_{key}_{scan_id}", label_visibility="collapsed"
    )
    start = (int(page) - 1) * page_size
    st.caption(f"{start + 1}–{min(start + page_size, len(items))} / {len(items)}개 · 24시간 거래대금순")
    for item, signal in items[start:start + page_size]:
        render_coin(item, signal, title)


def main() -> None:
    st.set_page_config(page_title="업비트 RSI 검색", page_icon="📈", layout="centered")
    st.markdown("""
    <style>
    .block-container {max-width: 900px; padding-top: 1.1rem; padding-bottom: 2.5rem;}
    div[data-testid="stMetric"] {padding: .35rem .45rem;}
    div[data-testid="stExpander"] {border-radius: 10px;}
    @media (max-width: 600px) {
      .block-container {padding-left: .8rem; padding-right: .8rem;}
      h1 {font-size: 1.55rem !important;}
      h4 {font-size: 1.05rem !important;}
    }
    </style>
    """, unsafe_allow_html=True)
    st.title("📈 업비트 RSI 검색")
    st.caption("원화마켓 전체 검색 · 실시간 공개 API · API Key 불필요 · 자동주문 없음")

    with st.expander("검색 조건 안내", expanded=False):
        st.markdown("""
        - **4시간봉 RSI(14) 35 상향돌파:** 진행봉 잠정 신호와 완성봉 확정 신호를 따로 표시합니다.
        - **1시간봉 RSI(14) 38 상향돌파:** 완성봉 기준입니다.
        - **1시간봉 RSI(14) 50 상향돌파:** 완성봉 기준입니다.
        - **일봉 RSI(14) 40 상향돌파:** 이전 완성 일봉이 40 미만이고 최신 완성 일봉이 40 이상일 때만 표시합니다.
        - RSI는 Wilder 방식으로 계산합니다. 조건별 검색은 서로 독립적이며 같은 종목이 여러 목록에 나올 수 있습니다.
        """)

    page_size = st.radio("한 화면에 표시", [5, 10], horizontal=True, index=0)
    if st.button("전체 원화마켓 실시간 검색", type="primary", use_container_width=True):
        # 이전 검색 결과를 먼저 지워 오래된 결과가 최신 결과처럼 남지 않게 합니다.
        st.session_state.pop("scan_data", None)
        asof = datetime.now(UTC)
        scan_kst = asof.astimezone(KST)
        status = st.status("업비트 최신 데이터를 조회하고 있습니다...", expanded=True)
        try:
            markets = get_krw_markets()
            codes = [x["market"] for x in markets]
            names = {x["market"]: x.get("korean_name", x["market"]) for x in markets}
            status.write(f"원화마켓 {len(codes)}개 목록 확인 · 현재가 조회 중")

            tickers: dict[str, dict] = {}
            for offset in range(0, len(codes), 100):
                batch = codes[offset:offset + 100]
                rows = api_get("/ticker", {"markets": ",".join(batch)}, group="ticker")
                tickers.update({x["market"]: x for x in rows if x.get("market")})

            missing_tickers = sorted(set(codes) - set(tickers))
            errors: list[dict] = [
                {"market": code, "name": names.get(code, code), "error": "현재가 응답 누락"}
                for code in missing_tickers
            ]
            valid_markets = [m for m in markets if m["market"] in tickers]
            results: list[dict] = []
            status.write(f"현재가 {len(tickers)}/{len(codes)}개 확보 · 4시간/1시간/일봉 캔들 분석 시작")
            progress = st.progress(0.0)
            progress_text = st.empty()
            completed = 0
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futures = {
                    pool.submit(analyze_market, market, tickers[market["market"]], asof): market
                    for market in valid_markets
                }
                for future in as_completed(futures):
                    market = futures[future]
                    completed += 1
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        errors.append({
                            "market": market["market"],
                            "name": market.get("korean_name", market["market"]),
                            "error": str(exc)[:220],
                        })
                    progress.progress(completed / max(1, len(valid_markets)))
                    progress_text.caption(
                        f"분석 진행 {completed}/{len(valid_markets)} · 성공 {len(results)} · 미검증 {len(errors)}"
                    )

            results.sort(key=lambda x: x["name"])
            scan_id = scan_kst.strftime("%Y%m%d%H%M%S")
            all_checked = len(results) == len(codes) and not errors
            st.session_state["scan_data"] = {
                "results": results,
                "errors": errors,
                "market_count": len(codes),
                "checked_count": len(results),
                "query_time": scan_kst.strftime("%Y-%m-%d %H:%M:%S"),
                "scan_id": scan_id,
                "all_checked": all_checked,
                "ticker_count": len(tickers),
            }
            status.update(
                label=("전체 원화마켓 검증 완료" if all_checked else "검색 종료 · 일부 종목 미검증"),
                state=("complete" if all_checked else "error"),
                expanded=False,
            )
        except Exception as exc:
            status.update(label="검색 중단 · API 오류", state="error", expanded=True)
            st.error(f"업비트 데이터 조회에 실패했습니다: {exc}")

    data = st.session_state.get("scan_data")
    if not data:
        st.info("검색 버튼을 누르면 조회 시점의 최신 원화마켓 데이터를 가져옵니다.")
        return

    st.divider()
    st.caption(f"조회 기준 시각: {data['query_time']} KST · 시세/캔들 캐시 사용 안 함")
    if data["all_checked"]:
        st.success(f"원화마켓 {data['checked_count']}/{data['market_count']}개 전체 분석 완료 · 미검증 0개")
    else:
        st.warning(
            f"전체 완료로 판정하지 않았습니다. 분석 성공 {data['checked_count']}/{data['market_count']}개 · "
            f"미검증 {len(data['errors'])}개. 아래 미검증 목록을 확인하세요."
        )

    results = data["results"]
    groups = [
        ("4시간 RSI 35 · 진행봉 잠정", "4h_live"),
        ("4시간 RSI 35 · 완성봉 확정", "4h_closed"),
        ("1시간 RSI 38 상향돌파", "1h_38"),
        ("1시간 RSI 50 상향돌파", "1h_50"),
        ("일봉 RSI 40 상향돌파", "1d_40"),
    ]
    tab_labels = []
    grouped: dict[str, list[tuple[dict, dict]]] = {}
    for title, key in groups:
        matched = [(item, item["signals"][key]) for item in results if item["signals"].get(key) and item["signals"][key]["cross"]]
        grouped[key] = matched
        tab_labels.append(f"{title} ({len(matched)})")

    tabs = st.tabs(tab_labels)
    for tab, (title, key) in zip(tabs, groups):
        with tab:
            if key == "4h_live":
                st.warning("진행 중인 4시간봉의 잠정 신호입니다. 봉 마감 전 취소될 수 있습니다.")
            render_group(grouped[key], title, key, data["scan_id"], page_size)

    if data["errors"]:
        with st.expander(f"미검증 종목 목록 · {len(data['errors'])}개", expanded=False):
            st.caption("데이터가 부족하거나 API 요청에 실패한 종목입니다. 신호가 없다고 판단한 것이 아닙니다.")
            for item in data["errors"]:
                st.write(f"- **{item['name']}** (`{item['market']}`): {item['error']}")

    with st.expander("검색 결과 요약", expanded=False):
        st.write(f"전체 원화마켓: {data['market_count']}개")
        st.write(f"분석 성공: {data['checked_count']}개")
        st.write(f"미검증: {len(data['errors'])}개")
        for title, key in groups:
            st.write(f"{title}: {len(grouped[key])}개")

    st.caption("업비트 공개 API 기반 조건 검색 · 투자 권유 및 자동 매매 기능이 아닙니다.")


if __name__ == "__main__":
    main()
