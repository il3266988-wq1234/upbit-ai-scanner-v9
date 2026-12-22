# -*- coding: utf-8 -*-
"""업비트 실시간 일봉 하단 횡보 전용 스캐너
- 기존 DNS/API/원본 OHLCV 검증 체계 보존
- KRW 전체 마켓 실시간 조회 (캐시 미사용)
- 완성 일봉 기준 RSI(14) + 하이킨아시 하단 횡보 검색
- 상세 차트에는 일반 캔들, 하이킨아시, 볼린저밴드, RSI 표시
- 일봉 데이터 부족·원본 품질 오류 종목은 검색에서 제외
- 저유동성 종목의 오래된 마지막 체결가는 별도 표시하되, 완성 일봉 기반 패턴 분석 자체는 차단하지 않음
- 자동주문 기능 없음
"""
from __future__ import annotations
import time
import socket
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

BASE = "https://api.upbit.com/v1"
KST = timezone(timedelta(hours=9))
TIMEOUT = 12
USER_AGENT = "UpbitDailyRealtimeScanner/2.1"


def now_kst() -> datetime:
    return datetime.now(KST)


def check_dns(host: str = "api.upbit.com") -> dict[str, Any]:
    """Check hostname resolution in the actual app runtime before making API calls."""
    checked = now_kst()
    try:
        records = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        addresses = sorted({row[4][0] for row in records})
        if not addresses:
            raise socket.gaierror("DNS 응답에 IP 주소가 없습니다.")
        return {"ok": True, "host": host, "addresses": addresses, "checked_at": checked}
    except socket.gaierror as exc:
        # Check a second unrelated hostname to distinguish an Upbit-only DNS issue
        # from a general DNS/network restriction in the hosting environment.
        try:
            socket.getaddrinfo("www.google.com", 443, type=socket.SOCK_STREAM)
            scope = "업비트 도메인(api.upbit.com) DNS 조회 실패"
        except socket.gaierror:
            scope = "실행 환경의 일반 DNS 조회 실패(업비트 외 도메인도 확인 불가)"
        raise RuntimeError(
            f"{scope}: {exc}. 이 상태에서는 API 요청을 보내도 연결할 수 없습니다. "
            "앱이 실행되는 서버의 DNS 설정/네트워크 정책을 먼저 복구해야 합니다. "
            "오래된 데이터로 대체하지 않고 분석을 중단합니다."
        ) from exc


def api_get(path: str, params: dict | None = None, retries: int = 5):
    """Retry transient errors and respect Upbit Retry-After on 429."""
    last_error = None
    for attempt in range(retries):
        try:
            r = requests.get(BASE + path, params=params, timeout=TIMEOUT,
                             headers={"Accept": "application/json", "User-Agent": USER_AGENT})
            if r.status_code == 429:
                last_error = RuntimeError("HTTP 429: 업비트 요청 한도 초과")
                wait = r.headers.get("Retry-After")
                try:
                    delay = max(float(wait), 0.5) if wait else min(1.5 * (attempt + 1), 8)
                except (TypeError, ValueError):
                    delay = min(1.5 * (attempt + 1), 8)
                time.sleep(delay)
                continue
            r.raise_for_status()
            return r.json(), r.headers.get("Remaining-Req", "")
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            # DNS/name-resolution failures are environmental and will not be fixed
            # by retrying the same request repeatedly. Fail fast with a clear cause.
            error_text = repr(exc)
            dns_markers = (
                "NameResolutionError",
                "Temporary failure in name resolution",
                "getaddrinfo failed",
                "Name or service not known",
            )
            if any(marker in error_text for marker in dns_markers):
                raise RuntimeError(
                    "DNS 이름 해석 실패: 실행 중인 앱 서버가 api.upbit.com 주소를 "
                    "IP로 변환하지 못했습니다. 반복 재시도를 중단했습니다. "
                    "앱 호스팅 서버의 DNS/아웃바운드 네트워크 상태를 확인해야 합니다."
                ) from exc
            if attempt < retries - 1:
                time.sleep(min(0.7 * (2 ** attempt), 6))
    raise RuntimeError(f"API 요청 실패: {last_error}")


def verify_api_connection() -> dict[str, Any]:
    """실제 실행 환경에서 업비트 공개 API 3종의 연결·신선도·응답 무결성을 확인한다."""
    started = now_kst()

    dns = check_dns()
    markets, market_remaining = api_get("/market/all", {"isDetails": "false"})
    if not isinstance(markets, list) or not markets:
        raise RuntimeError("마켓 목록 응답이 비어 있거나 형식이 올바르지 않습니다.")
    krw = [x for x in markets if isinstance(x, dict) and str(x.get("market", "")).startswith("KRW-")]
    if not krw or not any(x.get("market") == "KRW-BTC" for x in krw):
        raise RuntimeError("KRW 마켓 목록 또는 KRW-BTC 항목이 확인되지 않습니다.")

    tickers, ticker_remaining = api_get("/ticker", {"markets": "KRW-BTC"})
    if not isinstance(tickers, list) or not tickers or tickers[0].get("market") != "KRW-BTC":
        raise RuntimeError("현재가 응답에 KRW-BTC 데이터가 없습니다.")
    ticker = tickers[0]
    required_ticker = ("trade_price", "timestamp", "trade_timestamp", "high_price", "low_price")
    for field in required_ticker:
        if field not in ticker or ticker[field] is None:
            raise RuntimeError(f"현재가 응답 필드 누락: {field}")
    price_value = float(ticker["trade_price"])
    ticker_high, ticker_low = float(ticker["high_price"]), float(ticker["low_price"])
    if not all(pd.notna(v) and v > 0 for v in (price_value, ticker_high, ticker_low)):
        raise RuntimeError("현재가/24시간 고가·저가에 0 또는 비정상 값이 있습니다.")
    if ticker_low > min(price_value, ticker_high) or ticker_high < max(price_value, ticker_low):
        raise RuntimeError("현재가의 24시간 고가·저가 범위가 서로 모순됩니다.")
    checked_at = now_kst()
    # The REST endpoint returns a snapshot when requested. `timestamp` is not
    # documented as the server response time; `trade_timestamp` is explicitly
    # the most recent execution time. Do not reject a valid snapshot merely
    # because a low-liquidity market has not traded recently.
    ticker_timestamp = float(ticker["timestamp"])
    trade_timestamp = float(ticker["trade_timestamp"])
    if not math.isfinite(ticker_timestamp) or ticker_timestamp <= 0:
        raise RuntimeError("현재가 응답 timestamp 값이 비정상입니다.")
    if not math.isfinite(trade_timestamp) or trade_timestamp <= 0:
        raise RuntimeError("현재가 응답 trade_timestamp 값이 비정상입니다.")
    trade_age = checked_at.timestamp() - trade_timestamp / 1000
    if trade_age < -60:
        raise RuntimeError(f"최근 체결 시각이 서버 기준보다 {abs(trade_age):.1f}초 미래입니다.")
    trade_age = max(0.0, trade_age)

    candles, candle_remaining = api_get("/candles/days", {"market": "KRW-BTC", "count": 3})
    if not isinstance(candles, list) or len(candles) < 2:
        raise RuntimeError("일봉 응답이 없거나 2개 미만입니다.")
    latest = candles[0]
    if latest.get("market") != "KRW-BTC":
        raise RuntimeError("일봉 응답의 마켓 코드가 KRW-BTC와 일치하지 않습니다.")
    required_candle = ("candle_date_time_kst", "opening_price", "high_price", "low_price", "trade_price", "timestamp", "candle_acc_trade_volume")
    for field in required_candle:
        if field not in latest or latest[field] is None:
            raise RuntimeError(f"일봉 응답 필드 누락: {field}")
    o, h, l, c = (float(latest[k]) for k in ("opening_price", "high_price", "low_price", "trade_price"))
    volume = float(latest["candle_acc_trade_volume"])
    if not all(pd.notna(v) and v > 0 for v in (o, h, l, c)) or not pd.notna(volume) or volume < 0:
        raise RuntimeError("일봉 OHLCV에 0 또는 비정상 값이 있습니다.")
    if l > min(o, c) or h < max(o, c) or l > h:
        raise RuntimeError("일봉 고가·저가·시가·종가 범위가 서로 모순됩니다.")
    candle_start = datetime.fromisoformat(latest["candle_date_time_kst"]).replace(tzinfo=KST)
    candle_age_hours = (checked_at - candle_start).total_seconds() / 3600
    if candle_age_hours < -1 or candle_age_hours > 36:
        raise RuntimeError(f"최신 BTC 일봉 시작 시각이 비정상입니다(경과 {candle_age_hours:.1f}시간).")

    return {
        "checked_at": checked_at, "started_at": started, "dns": dns, "krw_markets": len(krw),
        "btc_price": price_value, "trade_age": trade_age,
        "latest_candle_kst": latest["candle_date_time_kst"], "candle_age_hours": candle_age_hours,
        "candle_count": len(candles),
        "remaining": {"market": market_remaining, "ticker": ticker_remaining, "candle": candle_remaining},
    }


def get_markets() -> list[dict[str, Any]]:
    rows, _ = api_get("/market/all", {"isDetails": "false"})
    markets = [x for x in rows if x.get("market", "").startswith("KRW-")]
    if not markets:
        raise RuntimeError("업비트 KRW 마켓 목록이 비어 있습니다.")
    return markets


def get_tickers(markets: list[str]) -> tuple[dict[str, dict], datetime]:
    """Ticker endpoint accepts up to 100 markets per request."""
    result: dict[str, dict] = {}
    request_started = now_kst()
    for i in range(0, len(markets), 100):
        chunk = markets[i:i+100]
        rows, _ = api_get("/ticker", {"markets": ",".join(chunk)})
        for row in rows:
            result[row["market"]] = row
        if i + 100 < len(markets):
            time.sleep(0.12)
    return result, request_started


def fetch_daily(market: str, count: int = 200) -> pd.DataFrame:
    rows, _ = api_get("/candles/days", {"market": market, "count": count})
    if not rows:
        raise ValueError("일봉 데이터 없음")
    if any(row.get("market") != market for row in rows):
        raise ValueError("일봉 응답의 마켓 코드가 요청 종목과 일치하지 않습니다.")
    df = pd.DataFrame(rows)
    raw_required = ["market", "candle_date_time_kst", "opening_price", "high_price",
                    "low_price", "trade_price", "candle_acc_trade_volume"]
    missing = [field for field in raw_required if field not in df.columns]
    if missing:
        raise ValueError(f"원본 OHLCV 필드 누락: {', '.join(missing)}")
    df["time"] = pd.to_datetime(df["candle_date_time_kst"], errors="coerce")
    df = df.rename(columns={"opening_price":"open", "high_price":"high", "low_price":"low",
                            "trade_price":"close", "candle_acc_trade_volume":"volume",
                            "candle_acc_trade_price":"trade_value"})
    for c in ["open", "high", "low", "close", "volume", "trade_value"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values("time").reset_index(drop=True)
    required = ["time", "open", "high", "low", "close", "volume"]
    if df[required].isna().any().any():
        raise ValueError("시간/OHLCV 결측")
    if df["time"].duplicated().any():
        raise ValueError("일봉 시간 중복 응답")
    if (df["volume"] < 0).any():
        raise ValueError("거래량 음수 값")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("0 이하 가격")
    bad = ((df.high < df[["open", "low", "close"]].max(axis=1)) |
           (df.low > df[["open", "high", "close"]].min(axis=1)))
    if bad.any():
        raise ValueError("고가·저가 범위 오류")
    if len(df) < 35:
        raise ValueError(f"지표 계산용 일봉 부족({len(df)}개)")
    if not df.time.is_monotonic_increasing:
        raise ValueError("일봉 시간 순서 오류")
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    close = out.close.astype(float)
    out["bb_mid"] = close.rolling(20, min_periods=20).mean()
    sd = close.rolling(20, min_periods=20).std(ddof=0)
    out["bb_upper"] = out.bb_mid + 2 * sd
    out["bb_lower"] = out.bb_mid - 2 * sd
    # Wilder RSI: 첫 14개 가격변화의 단순평균으로 시드 후 재귀 계산
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = pd.Series(float("nan"), index=out.index)
    avg_loss = pd.Series(float("nan"), index=out.index)
    if len(out) > 14:
        avg_gain.iloc[14] = gains.iloc[1:15].mean()
        avg_loss.iloc[14] = losses.iloc[1:15].mean()
        for i in range(15, len(out)):
            avg_gain.iloc[i] = (avg_gain.iloc[i-1] * 13 + gains.iloc[i]) / 14
            avg_loss.iloc[i] = (avg_loss.iloc[i-1] * 13 + losses.iloc[i]) / 14
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    out["rsi"] = 100 - 100 / (1 + rs)
    out.loc[(avg_loss == 0) & (avg_gain > 0), "rsi"] = 100
    out.loc[(avg_loss == 0) & (avg_gain == 0), "rsi"] = 50
    # Heikin-Ashi; calculate sequentially from oldest candle
    ha_open, ha_close = [], []
    for i, row in out.iterrows():
        hc = (float(row.open) + float(row.high) + float(row.low) + float(row.close)) / 4
        ho = (float(row.open) + float(row.close)) / 2 if i == 0 else (ha_open[-1] + ha_close[-1]) / 2
        ha_open.append(ho); ha_close.append(hc)
    out["ha_open"] = ha_open
    out["ha_close"] = ha_close
    out["ha_high"] = out[["high", "ha_open", "ha_close"]].max(axis=1)
    out["ha_low"] = out[["low", "ha_open", "ha_close"]].min(axis=1)
    out["ha_sma20"] = out.ha_close.rolling(20, min_periods=20).mean()
    return out


def candle_state(df: pd.DataFrame, now: datetime) -> tuple[str, pd.Timestamp, pd.Series, pd.Series | None]:
    # Upbit KST daily candles begin at 09:00 and finish next day at 09:00.
    start = now.replace(hour=9, minute=0, second=0, microsecond=0)
    if now.hour < 9:
        start -= timedelta(days=1)
    cutoff = pd.Timestamp(start.replace(tzinfo=None))
    latest = df.iloc[-1]
    latest_time = pd.Timestamp(latest.time)
    provisional = latest_time >= cutoff
    completed = df[df.time < cutoff]
    confirmed = completed.iloc[-1] if not completed.empty else None
    return ("진행 중·잠정" if provisional else "최신 수신 캔들·확정 여부 확인 필요", latest_time, latest, confirmed)


def rank_market(df: pd.DataFrame, ticker: dict, name: str, market: str, fetched_at: datetime) -> dict:
    now = fetched_at
    state, latest_time, last, confirmed = candle_state(df, now)
    prev = df.iloc[-2]
    # Rank uses current in-progress daily candle if present; mark provisional explicitly.
    rsi = float(last.rsi) if pd.notna(last.rsi) else float("nan")
    prev_rsi = float(prev.rsi) if pd.notna(prev.rsi) else float("nan")
    rsi_rising = pd.notna(rsi) and pd.notna(prev_rsi) and rsi > prev_rsi
    ha_bull = bool(last.ha_close > last.ha_open)
    ha_above_sma = pd.notna(last.ha_sma20) and last.ha_close > last.ha_sma20
    bb_above_mid = pd.notna(last.bb_mid) and last.close > last.bb_mid
    bb_cross_up = pd.notna(prev.bb_mid) and pd.notna(last.bb_mid) and prev.close <= prev.bb_mid and last.close > last.bb_mid
    # Explainable 100-point heuristic, not a guaranteed probability of profit.
    score = 0
    score += 25 if bb_above_mid else 0
    score += 10 if bb_cross_up else 0
    score += 20 if ha_bull else 0
    score += 15 if ha_above_sma else 0
    score += 15 if pd.notna(rsi) and rsi >= 50 else 0
    score += 10 if rsi_rising else 0
    score += 5 if pd.notna(rsi) and 40 <= rsi < 70 else 0
    # The ticker endpoint returns a request-time snapshot. Its `timestamp`
    # field is not documented as the HTTP response time. `trade_timestamp`
    # explicitly means the latest execution time, which may be old for an
    # illiquid market. Keep the candle-based signal eligible, but disclose
    # the age of the last execution beside the last-traded price.
    ticker_ts = ticker.get("timestamp")
    if ticker_ts is None or not math.isfinite(float(ticker_ts)) or float(ticker_ts) <= 0:
        raise ValueError("현재가 응답 timestamp 필드 누락 또는 비정상")
    trade_ts = ticker.get("trade_timestamp")
    if trade_ts is None or not math.isfinite(float(trade_ts)) or float(trade_ts) <= 0:
        raise ValueError("최근 체결 시각(trade_timestamp) 누락 또는 비정상")
    trade_age = now.timestamp() - float(trade_ts)/1000
    if trade_age < -60:
        raise ValueError(f"최근 체결 시각이 조회 시각보다 {abs(trade_age):.1f}초 미래입니다.")
    trade_age = max(0.0, trade_age)
    price_state = "최근 체결" if trade_age <= 180 else f"마지막 체결가 · {trade_age/60:.1f}분 전"
    candle_age_hours = max(0, (now.replace(tzinfo=None) - pd.Timestamp(latest_time).to_pydatetime()).total_seconds()/3600)
    if candle_age_hours > 48:
        raise ValueError(f"최신 일봉이 {candle_age_hours:.1f}시간 오래됨")
    return {"market":market, "name":name, "score":score, "price":float(ticker["trade_price"]),
            "change":float(ticker.get("signed_change_rate",0))*100,
            "turnover":float(ticker.get("acc_trade_price_24h",0)), "rsi":rsi,
            "rsi_rising":rsi_rising, "ha_bull":ha_bull, "ha_above_sma":ha_above_sma,
            "bb_above_mid":bb_above_mid, "bb_cross_up":bb_cross_up,
            "state":state, "candle_time":latest_time, "trade_age":trade_age,
            "price_state":price_state,
            "df":df, "confirmed":confirmed}


def lower_sideways_analysis(df: pd.DataFrame, now: datetime,
                            rsi_low: float = 25.0, rsi_high: float = 40.0,
                            sideways_days: int = 3) -> dict[str, Any]:
    """완성 일봉만으로 RSI·하이킨아시 하단 횡보를 판정한다.

    통과 조건:
    1) 최근 3개 완성 일봉 RSI(14)가 모두 25~40, 최고-최저 차이 8 이하
    2) 최근 3개 HA 캔들의 평균 몸통/전체 길이 비율 0.45 이하
    3) 최근 3개 완성 일봉 고저폭이 종가 대비 5% 이하
    4) 최신 완성 종가가 최근 20개 완성 일봉 고저 범위의 아래쪽 40% 안
    5) HA 캔들 색상이 상승·하락 혼합(한 방향으로만 이어지는 추세 제외)

    진행 중인 일봉은 이 함수의 검색 신호에 포함하지 않는다.
    """
    if df.empty:
        raise ValueError("하단 횡보 분석용 일봉 데이터가 없습니다.")
    start = now.astimezone(KST).replace(hour=9, minute=0, second=0, microsecond=0)
    if now.astimezone(KST).hour < 9:
        start -= timedelta(days=1)
    cutoff = pd.Timestamp(start.replace(tzinfo=None))
    completed = df[df.time < cutoff].copy().reset_index(drop=True)
    if len(completed) < max(35, 20 + sideways_days - 1):
        raise ValueError(f"완성 일봉 부족({len(completed)}개, 최소 35개 필요)")

    recent = completed.tail(sideways_days)
    # A "3일 이상" 횡보는 단순히 마지막 3개 수신 캔들이 아니라
    # 날짜가 실제로 연속된 3개의 완성 일봉이어야 한다.
    recent_dates = pd.to_datetime(recent["time"], errors="coerce").dt.normalize()
    if recent_dates.isna().any():
        raise ValueError("최근 완성 일봉 날짜를 확인할 수 없습니다.")
    consecutive_days = all(
        (recent_dates.iloc[i] - recent_dates.iloc[i-1]).days == 1
        for i in range(1, len(recent_dates))
    )
    recent_rsi = pd.to_numeric(recent["rsi"], errors="coerce")
    if recent_rsi.isna().any():
        raise ValueError("완성 일봉 RSI 계산값 부족")
    rsi_values = [float(v) for v in recent_rsi.tolist()]
    rsi_min, rsi_max = min(rsi_values), max(rsi_values)
    rsi_spread = rsi_max - rsi_min
    rsi_ok = all(rsi_low <= v <= rsi_high for v in rsi_values) and rsi_spread <= 8.0

    body_ratios = []
    ha_colors = []
    for _, row in recent.iterrows():
        full_range = max(float(row.ha_high) - float(row.ha_low), 1e-12)
        body_ratios.append(abs(float(row.ha_close) - float(row.ha_open)) / full_range)
        ha_colors.append(bool(float(row.ha_close) >= float(row.ha_open)))
    ha_body_ratio = sum(body_ratios) / len(body_ratios)
    ha_color_mixed = len(set(ha_colors)) >= 2

    recent_high = float(recent.high.max())
    recent_low = float(recent.low.min())
    latest_close = float(completed.iloc[-1].close)
    recent_range_pct = (recent_high - recent_low) / max(latest_close, 1e-12) * 100.0
    ha_ok = ha_body_ratio <= 0.45 and ha_color_mixed and recent_range_pct <= 5.0

    last20 = completed.tail(20)
    window_high = float(last20.high.max())
    window_low = float(last20.low.min())
    span = window_high - window_low
    lower_position = (latest_close - window_low) / span if span > 0 else 0.0
    lower_zone_ok = lower_position <= 0.40

    matched = bool(consecutive_days and rsi_ok and ha_ok and lower_zone_ok)
    rsi_avg = sum(rsi_values) / len(rsi_values)
    rsi_score = max(0.0, 30.0 - abs(rsi_avg - (rsi_low + rsi_high) / 2.0) * 2.0)
    stability_score = max(0.0, 20.0 - rsi_spread * 2.5)
    ha_score = max(0.0, 25.0 - ha_body_ratio * 25.0)
    range_score = max(0.0, 15.0 - recent_range_pct * 2.5)
    bottom_score = max(0.0, 10.0 * (1.0 - lower_position / 0.40)) if lower_position <= 0.40 else 0.0
    score = round(min(100.0, rsi_score + stability_score + ha_score + range_score + bottom_score), 1)
    return {
        "matched": matched, "score": score, "rsi_avg": rsi_avg,
        "rsi_min": rsi_min, "rsi_max": rsi_max, "rsi_spread": rsi_spread,
        "rsi_values": rsi_values, "rsi_ok": rsi_ok,
        "ha_body_ratio": ha_body_ratio, "ha_color_mixed": ha_color_mixed, "ha_ok": ha_ok,
        "recent_range_pct": recent_range_pct,
        "lower_position_pct": lower_position * 100.0,
        "lower_zone_ok": lower_zone_ok,
        "consecutive_days": consecutive_days,
        "last_completed_date": completed.iloc[-1].time,
        "completed_count": len(completed),
    }


def price(v: float) -> str:
    if v >= 1000: return f"{v:,.0f}원"
    if v >= 1: return f"{v:,.2f}원"
    return f"{v:,.8f}원"


def make_chart(df: pd.DataFrame, title: str) -> go.Figure:
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.035,
                        row_heights=[.40,.13,.27,.20],
                        subplot_titles=("일봉 캔들 · 볼린저밴드(20,2)", "거래량", "하이킨아시 · 20일 평균", "RSI(14)"))
    fig.add_trace(go.Candlestick(x=df.time, open=df.open, high=df.high, low=df.low, close=df.close,
        name="일반 일봉", increasing_line_color="#e5484d", decreasing_line_color="#2878d0"), row=1,col=1)
    for col,label,color in [("bb_upper","볼린저 상단","#c026d3"),("bb_mid","볼린저 중심선","#222222"),("bb_lower","볼린저 하단","#c026d3")]:
        fig.add_trace(go.Scatter(x=df.time,y=df[col],name=label,line=dict(color=color,width=1.5)),row=1,col=1)
    volume_colors = ["#e5484d" if c >= o else "#2878d0" for o, c in zip(df.open, df.close)]
    fig.add_trace(go.Bar(x=df.time, y=df.volume, name="거래량", marker_color=volume_colors), row=2,col=1)
    fig.add_trace(go.Candlestick(x=df.time,open=df.ha_open,high=df.ha_high,low=df.ha_low,close=df.ha_close,
        name="하이킨아시",increasing_line_color="#e5484d",decreasing_line_color="#2878d0"),row=3,col=1)
    fig.add_trace(go.Scatter(x=df.time,y=df.ha_sma20,name="하이킨아시 20일 평균",line=dict(color="#222",width=2)),row=3,col=1)
    fig.add_trace(go.Scatter(x=df.time,y=df.rsi,name="RSI(14)",line=dict(color="#b42318",width=2)),row=4,col=1)
    for level in [25,30,40,50,70]:
        fig.add_hline(y=level,line_dash="dot",line_width=1,line_color="#888",row=4,col=1,
                      annotation_text=str(level),annotation_position="right")
    fig.update_yaxes(title_text="가격(원)",row=1,col=1)
    fig.update_yaxes(title_text="거래량",row=2,col=1)
    fig.update_yaxes(title_text="하이킨아시",row=3,col=1)
    fig.update_yaxes(title_text="RSI",range=[0,100],row=4,col=1)
    fig.update_layout(title=title,height=1050,margin=dict(l=8,r=25,t=65,b=20),
        xaxis_rangeslider_visible=False,xaxis2_rangeslider_visible=False,
        xaxis3_rangeslider_visible=False,xaxis4_rangeslider_visible=False,
        legend=dict(orientation="h",yanchor="bottom",y=1.01,x=0),hovermode="x unified")
    return fig


def self_test():
    n=80
    sample=pd.DataFrame({"time":pd.date_range("2026-01-01",periods=n),
        "open":[100+i for i in range(n)],"high":[102+i for i in range(n)],
        "low":[99+i for i in range(n)],"close":[101+i for i in range(n)],
        "volume":[1.0]*n,"trade_value":[100.0]*n})
    out=add_indicators(sample)
    assert pd.isna(out.bb_mid.iloc[18]) and pd.notna(out.bb_mid.iloc[19])
    assert out.rsi.iloc[-1] == 100
    assert out.ha_close.iloc[0] == 100.5
    assert abs(out.ha_open.iloc[1]-(out.ha_open.iloc[0]+out.ha_close.iloc[0])/2)<1e-9
    # Constant series must yield neutral RSI after warm-up.
    flat=sample.copy(); flat["open"]=100; flat["high"]=100; flat["low"]=100; flat["close"]=100
    assert add_indicators(flat).rsi.iloc[-1] == 50

    # Deterministic lower-sideways fixture: completed bars qualify, live bar must be ignored.
    test_now=datetime(2026,3,10,12,0,tzinfo=KST)
    cutoff=test_now.replace(hour=9,minute=0,second=0,microsecond=0)
    fixture=[]
    for i in range(39):
        close=150.0 if i < 36 else 105.0
        fixture.append({"time":pd.Timestamp((cutoff-timedelta(days=39-i)).replace(tzinfo=None)),
            "open":close,"high":160.0 if i < 36 else 106.0,"low":100.0 if i < 36 else 104.0,
            "close":close,"rsi":50.0 if i < 36 else [30.0,32.0,31.0][i-36],
            "ha_open":105.1 if i%2==0 else 104.9,"ha_close":104.9 if i%2==0 else 105.1,
            "ha_high":106.0,"ha_low":104.0})
    fixture.append({"time":pd.Timestamp(cutoff.replace(tzinfo=None)),"open":105.0,"high":120.0,
        "low":90.0,"close":115.0,"rsi":99.0,"ha_open":100.0,"ha_close":115.0,
        "ha_high":120.0,"ha_low":90.0})
    pattern=lower_sideways_analysis(pd.DataFrame(fixture),test_now)
    assert pattern["matched"] and pattern["completed_count"]==39
    assert pattern["rsi_values"]==[30.0,32.0,31.0]
    assert pattern["consecutive_days"] is True
    # A missing calendar day must not be mistaken for three consecutive days of sideways action.
    gap_fixture = pd.DataFrame(fixture[:-1]).copy()
    gap_fixture = gap_fixture.drop(index=37).reset_index(drop=True)
    gap_pattern = lower_sideways_analysis(gap_fixture, test_now)
    assert gap_pattern["consecutive_days"] is False
    assert gap_pattern["matched"] is False
    # Chart must expose all four Korean panels, including volume.
    chart = make_chart(out.tail(40), "테스트 종목 · 업비트 KRW 일봉")
    assert len(chart.data) >= 8
    assert any(getattr(trace, "name", "") == "거래량" for trace in chart.data)
    return True


def run_scan(markets: list[dict], limit: int) -> tuple[list[dict], dict]:
    names={x["market"]:x["korean_name"] for x in markets}
    codes=list(names)
    started=now_kst()
    candle_data: dict[str,pd.DataFrame]={}
    errors=[]
    progress=st.progress(0, text="업비트 전체 KRW 종목 일봉 확인 중...")
    # Conservative serial candle requests to avoid shared candle-group rate limits.
    for idx,market in enumerate(codes,1):
        try:
            candle_data[market]=fetch_daily(market,200)
        except Exception as exc:
            errors.append({"종목":names.get(market,market),"사유":str(exc)})
        progress.progress(idx/len(codes),text=f"일봉 {idx}/{len(codes)}개 확인 · 수신 {len(candle_data)}개 · 제외 {len(errors)}개")
        time.sleep(0.13)
    candles_finished=now_kst()
    progress.progress(1.0,text="최신 현재가 스냅샷 수신 중...")
    # Tickers are fetched AFTER the candles, so current prices are not stale from scan start.
    tickers,_=get_tickers(codes)
    ticker_received=now_kst()
    results=[]
    current_start=ticker_received.replace(hour=9,minute=0,second=0,microsecond=0)
    if ticker_received.hour < 9:
        current_start -= timedelta(days=1)
    current_start_ts=pd.Timestamp(current_start.replace(tzinfo=None))
    for market,raw in candle_data.items():
        try:
            if market not in tickers:
                raise ValueError("현재가 응답 누락")
            # Require today's in-progress daily candle; do not substitute yesterday's close
            # or fabricate OHLC values for a market with no current-day candle.
            if pd.Timestamp(raw.iloc[-1].time) < current_start_ts:
                raise ValueError("오늘 진행 중인 일봉 미수신(당일 체결 데이터 확인 불가)")
            ticker=tickers[market]
            current_price=float(ticker["trade_price"])
            # Align the provisional candle's close/high/low to the later ticker snapshot.
            # Open and accumulated volume remain from the official candle endpoint.
            last_idx=raw.index[-1]
            raw=raw.copy()
            # Preserve exact candle-endpoint values for audit before aligning the live candle.
            raw["api_close"]=raw["close"]
            raw["api_high"]=raw["high"]
            raw["api_low"]=raw["low"]
            raw.loc[last_idx,"close"]=current_price
            raw.loc[last_idx,"high"]=max(float(raw.loc[last_idx,"high"]),current_price)
            raw.loc[last_idx,"low"]=min(float(raw.loc[last_idx,"low"]),current_price)
            calc=add_indicators(raw)
            item=rank_market(calc,ticker,names[market],market,ticker_received)
            # Search signal is confirmed on completed daily candles only; live candle remains on chart.
            item["lower_sideways"]=lower_sideways_analysis(calc,ticker_received)
            results.append(item)
        except Exception as exc:
            errors.append({"종목":names.get(market,market),"사유":str(exc)})
    progress.empty()
    matches=[x for x in results if x["lower_sideways"]["matched"]]
    matches.sort(key=lambda x:(x["lower_sideways"]["score"], x["turnover"]),reverse=True)
    meta={"started":started,"candles_finished":candles_finished,"ticker_received":ticker_received,"finished":now_kst(),
          "total":len(codes),"success":len(results),"failed":len(errors),"errors":errors,
          "matched_count":len(matches),"requested_limit":limit,
          "criteria":{"rsi":"25~40","rsi_spread_max":8,"ha_body_ratio_max":0.45,
                      "require_consecutive_completed_days":True,
                      "three_day_price_range_max_pct":5,"lower_20d_zone_max_pct":40,
                      "sideways_days":3}}
    return matches[:limit],meta


def main():
    st.set_page_config(page_title="업비트 일봉 하단 횡보 검색",page_icon="📉",layout="wide")
    st.title("업비트 일봉 하단 횡보 종목 검색")
    st.caption("업비트 KRW 전체 마켓 · 완성 일봉 RSI(14) · 하이킨아시 하단 횡보 · 한글 차트")
    with st.expander("하단 횡보 검색 조건 확인", expanded=False):
        st.markdown("""
- 최근 3개 **날짜가 연속된 완성 일봉** RSI(14)가 모두 25~40이고, 세 값의 최고-최저 차이는 8 이하
- 최근 3개 날짜가 연속된 하이킨아시 평균 몸통/전체 길이 비율 0.45 이하
- 최근 3개 하이킨아시 캔들에 상승·하락 방향이 모두 존재
- 최근 3개 완성 일봉의 고가~저가 폭은 최신 종가 대비 5% 이하
- 최신 완성 종가는 최근 20개 완성 일봉 고저 범위의 아래쪽 40% 안
- 모든 조건을 만족한 종목만 표시하며, 후보가 부족하면 5·10·15개를 임의로 채우지 않음
        """)
    with st.sidebar:
        st.subheader("검색 설정")
        count=st.radio("검색 종목 수",[5,10,15],horizontal=True)
        chart_days=st.select_slider("상세 차트 기간",options=[60,90,120,160,200],value=120)
        api_check=st.button("🔌 업비트 API 연결검증",use_container_width=True)
        scan=st.button("🔄 하단 횡보 종목 실시간 검색",type="primary",use_container_width=True)
        if st.button("지표 계산 자체검사",use_container_width=True):
            try: self_test(); st.success("RSI·볼린저밴드·하이킨아시·하단 횡보 자체검사 통과")
            except Exception as e: st.error(f"검사 실패: {e}")
    if api_check:
        try:
            with st.spinner("업비트 공개 API 연결 및 응답 데이터 검증 중..."):
                api_meta=verify_api_connection()
            st.success("업비트 공개 API 3종 연결 및 응답 검증 통과")
            st.write(f"검증 시각: {api_meta['checked_at'].strftime('%Y-%m-%d %H:%M:%S KST')}")
            st.write(f"DNS 확인: {api_meta['dns']['host']} → {', '.join(api_meta['dns']['addresses'])}")
            st.write(f"KRW 마켓 수: {api_meta['krw_markets']}개 · BTC 최근 체결가: {price(api_meta['btc_price'])} · BTC 마지막 체결 경과: {api_meta['trade_age']:.1f}초")
            st.write(f"최신 BTC 일봉 시작: {api_meta['latest_candle_kst']} KST · 시작 후 경과: {api_meta['candle_age_hours']:.1f}시간 · 일봉 응답: {api_meta['candle_count']}개")
            st.caption(f"Remaining-Req: market={api_meta['remaining']['market']} · ticker={api_meta['remaining']['ticker']} · candle={api_meta['remaining']['candle']}")
        except Exception as e:
            st.error(f"업비트 API 연결검증 실패: {e}")
            st.info("DNS 실패 시 앱이 실행되는 서버의 DNS/네트워크 정책부터 복구해야 합니다. 검증 실패 상태에서는 실시간 분석을 완료로 표시하지 않으며 과거 데이터로 대체하지 않습니다.")
    if scan:
        # Remove previous snapshot before a new attempt; failed scans must never leave stale results visible.
        for key in ("scan_results", "scan_meta", "scan_markets"):
            st.session_state.pop(key, None)
        try:
            # Run all three live API checks before the expensive full-market scan.
            # This prevents a partial/failed connection from being mistaken for a valid scan.
            with st.spinner("DNS·마켓 목록·BTC 현재가·BTC 일봉 사전 검증 중..."):
                api_meta = verify_api_connection()
            st.success(
                f"실시간 API 사전검증 통과 · {api_meta['checked_at'].strftime('%Y-%m-%d %H:%M:%S KST')} · "
                f"KRW 마켓 {api_meta['krw_markets']}개 · BTC 현재가 {price(api_meta['btc_price'])}"
            )
            st.caption(
                f"DNS: {api_meta['dns']['host']} → {', '.join(api_meta['dns']['addresses'])} · "
                f"BTC 마지막 체결 경과 {api_meta['trade_age']:.1f}초 · "
                f"최신 BTC 일봉 {api_meta['latest_candle_kst']} KST"
            )
            with st.spinner("업비트 최신 마켓 목록 조회 중..."):
                market_list=get_markets()
            with st.spinner(f"KRW 전체 {len(market_list)}개 종목의 실시간 데이터 검증 및 하단 횡보 판정 중... (호출 제한 준수)"):
                ranked,meta=run_scan(market_list,count)
            st.session_state["scan_results"]=ranked
            st.session_state["scan_meta"]=meta
            st.session_state["scan_markets"]=market_list
        except Exception as e:
            st.error(f"검색을 완료하지 못했습니다. 오래된 결과를 새 결과처럼 표시하지 않습니다. 원인: {e}")
            st.stop()
    if "scan_results" not in st.session_state:
        st.info("왼쪽에서 5개·10개·15개를 선택하고 '실시간 전체 종목 분석'을 눌러주세요. 검색 전에는 예시·과거 데이터를 표시하지 않습니다.")
        return
    results=st.session_state["scan_results"]; meta=st.session_state["scan_meta"]
    st.write(f"**검색 시작:** {meta['started'].strftime('%Y-%m-%d %H:%M:%S KST')}  |  **일봉 수집 완료:** {meta['candles_finished'].strftime('%H:%M:%S KST')}  |  **현재가 스냅샷:** {meta['ticker_received'].strftime('%H:%M:%S KST')}  |  **검색 완료:** {meta['finished'].strftime('%H:%M:%S KST')}")
    st.caption(f"전체 {meta['total']}종목 조회 · 정상 데이터 {meta['success']}종목 · 검증 제외 {meta['failed']}종목 · 하단 횡보 조건 충족 {meta['matched_count']}종목")
    st.info("검색 신호는 최근 3개 완성 일봉으로 확정합니다. 상세 차트에는 현재 진행 중인 일봉도 함께 표시하며, 진행봉은 장중 변동될 수 있습니다.")
    if meta["failed"]:
        st.warning("일부 종목은 API 오류·데이터 부족·시점 검증 실패로 제외했습니다. 전체 조회 종목 수와 정상 분석 수를 구분해 확인하세요.")
    if not results:
        st.warning("현재 설정한 하단 횡보 조건을 모두 충족한 종목이 없습니다. 조건 미충족 종목을 임의로 채워 넣지 않았습니다.")
        if meta["failed"]:
            with st.expander(f"데이터 검증 실패로 제외된 종목 {meta['failed']}개 확인"):
                st.dataframe(pd.DataFrame(meta["errors"]),use_container_width=True,hide_index=True)
        return
    table=[]
    for i,x in enumerate(results,1):
        p=x["lower_sideways"]
        table.append({"순위":i,"종목":x["name"],"최근 체결가":price(x["price"]),"가격 상태":x["price_state"],"RSI(14)":f"{p['rsi_avg']:.2f}",
            "최근 3일 RSI 범위":f"{p['rsi_min']:.1f}~{p['rsi_max']:.1f}",
            "HA 몸통비율":f"{p['ha_body_ratio']:.2f}","3일 가격폭":f"{p['recent_range_pct']:.2f}%",
            "20일 하단 위치":f"아래쪽 {p['lower_position_pct']:.1f}%", "횡보 점수":f"{p['score']:.1f}/100",
            "현재 일봉":"진행 중·참고" if x["state"]=="진행 중·잠정" else x["state"]})
    st.subheader(f"일봉 하단 횡보 검색 결과 · TOP {len(results)}")
    st.dataframe(pd.DataFrame(table),use_container_width=True,hide_index=True)
    by_market={x["market"]:x for x in results}
    selected=st.selectbox("상세 차트를 볼 종목 선택",list(by_market),format_func=lambda m:f"{by_market[m]['name']} ({m}) · {by_market[m]['lower_sideways']['score']:.1f}점")
    item=by_market[selected]; df=item["df"].tail(chart_days).copy()
    st.subheader(f"{item['name']} · 하단 횡보 상세 차트")
    pattern=item["lower_sideways"]
    st.write(f"- **검색 신호:** 최근 {len(pattern['rsi_values'])}개 완성 일봉 RSI(14) {pattern['rsi_min']:.1f}~{pattern['rsi_max']:.1f} · 평균 HA 몸통비율 {pattern['ha_body_ratio']:.2f} · 최근 3일 가격폭 {pattern['recent_range_pct']:.2f}%")
    st.write(f"- **하단 위치:** 최근 20개 완성 일봉 범위의 아래쪽 {pattern['lower_position_pct']:.1f}% · 마지막 신호 확정 일봉 {pattern['last_completed_date'].strftime('%Y-%m-%d')} · 패턴 점수 {pattern['score']:.1f}/100")
    a,b,c,d=st.columns(4)
    a.metric("최근 체결가",price(item["price"]),f"{item['change']:+.2f}%")
    b.metric("완성 일봉 RSI 평균",f"{pattern['rsi_avg']:.2f}")
    c.metric("하이킨아시 몸통비율",f"{pattern['ha_body_ratio']:.2f}")
    d.metric("하단 횡보 점수",f"{pattern['score']:.1f}/100")
    st.write(f"- **볼린저밴드:** 종가 기준 중심선 {'위' if item['bb_above_mid'] else '아래'} · 최근 중심선 상향 돌파 {'발생' if item['bb_cross_up'] else '아님'}")
    st.write(f"- **하이킨아시:** {'상승 양봉' if item['ha_bull'] else '하락 음봉'} · 20일 평균선 {'위' if item['ha_above_sma'] else '아래'}")
    trade_age_text = "확인 불가" if item["trade_age"] is None else (f"마지막 체결 {item['trade_age']/60:.1f}분 전" if item["trade_age"] < 86400 else f"마지막 체결 {(item['trade_age']/86400):.1f}일 전")
    st.write(f"- **데이터 상태:** {item['state']} · 최신 일봉 시작 {item['candle_time'].strftime('%Y-%m-%d %H:%M')} KST · 가격 상태 {item['price_state']} · {trade_age_text}")
    st.plotly_chart(make_chart(df,f"{item['name']} · 업비트 KRW 일봉"),use_container_width=True)
    st.subheader("최신 원본 데이터 및 지표 계산값")
    cols=["time","open","high","low","close","api_close","volume","bb_upper","bb_mid","bb_lower","ha_open","ha_high","ha_low","ha_close","ha_sma20","rsi"]
    view=item["df"].tail(12)[cols].copy().rename(columns={"time":"일자","open":"시가","high":"고가","low":"저가","close":"현재가 반영 종가","api_close":"API 원본 종가","volume":"거래량","bb_upper":"볼린저 상단","bb_mid":"볼린저 중심","bb_lower":"볼린저 하단","ha_open":"HA 시가","ha_high":"HA 고가","ha_low":"HA 저가","ha_close":"HA 종가","ha_sma20":"HA 20일 평균","rsi":"RSI(14)"})
    st.dataframe(view.sort_values("일자",ascending=False),use_container_width=True,hide_index=True)
    if meta["failed"]:
        with st.expander(f"데이터 검증 실패로 제외된 종목 {meta['failed']}개 확인"):
            st.dataframe(pd.DataFrame(meta["errors"]),use_container_width=True,hide_index=True)
    st.caption("검색 조건은 완성 일봉만 사용합니다. 차트는 현재 진행 일봉을 포함할 수 있으며, 진행봉의 지표는 장중 변동합니다. 실시간 검색은 버튼을 누를 때마다 새로 조회하며 캐시를 사용하지 않습니다. 가격은 업비트 티커의 최근 체결가이며, 마지막 체결이 오래된 종목은 가격 상태에 경과 시간을 표시합니다. 체결이 없던 시간 동안 실제 매수·매도 호가와 차이가 날 수 있습니다. 진행 일봉의 종가·고가·저가는 조회한 최근 체결가를 반영하고, 업비트 API 원본값은 별도 보존합니다.")

if __name__ == "__main__":
    main()
