# -*- coding: utf-8 -*-
"""
업비트 주봉 바닥 반등 검색기
- Upbit KRW 마켓 전체 검색
- 주봉 RSI(14): A형 23~25, B형 25 초과~35
- 최근 52주 고점 대비 20% 이상 하락
- 최근 8주/4주 저점 횡보(설정값으로 판정)
- RSI 상승
- 최근 완료 주봉 3개 중 하이킨아시 양봉 2개 이상
- 진행 중인 주봉은 신호 판정에서 제외
"""

import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st

BASE_URL = "https://api.upbit.com/v1"
KST = timezone(timedelta(hours=9))

# 사용자가 수치를 조정하지 않아도 되도록 기본값을 명시
MIN_DRAWDOWN = 20.0       # 52주 고점 대비 하락률(%)
MAX_4W_LOW_RANGE = 8.0    # 최근 4주 저점의 변동폭(%)
MAX_8W_LOW_RANGE = 15.0   # 최근 8주 저점의 변동폭(%)
REQUEST_GAP = 0.25
MAX_RETRIES = 6


def request_json(path, params=None):
    url = f"{BASE_URL}{path}"
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(
                url, params=params, timeout=15,
                headers={"Accept": "application/json",
                         "User-Agent": "Upbit-Weekly-Bottom-Scanner/1.0"}
            )
            if response.status_code == 429:
                time.sleep(min(2 ** attempt, 15))
                continue
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            last_error = exc
            time.sleep(min(1 + attempt, 8))
    raise RuntimeError(str(last_error) if last_error else "API 재시도 초과")


def get_krw_markets():
    data = request_json("/market/all", {"isDetails": "false"})
    return [x for x in data if x.get("market", "").startswith("KRW-")]


def get_weekly_candles(market):
    data = request_json("/candles/weeks", {"market": market, "count": 160})
    if not data or len(data) < 60:
        raise ValueError("주봉 데이터 부족(최소 60개 필요)")
    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["candle_date_time_kst"])
    df = df.sort_values("date").reset_index(drop=True)

    # Upbit 주봉 응답의 최신 캔들은 진행 중일 수 있으므로 제외
    if len(df) > 1:
        df = df.iloc[:-1].copy()

    for col in ["opening_price", "high_price", "low_price", "trade_price"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["opening_price", "high_price", "low_price", "trade_price"])


def rsi_wilder(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    out = out.mask((avg_loss == 0) & (avg_gain > 0), 100)
    out = out.mask((avg_loss == 0) & (avg_gain == 0), 50)
    return out


def heikin_ashi(df):
    ha_close = (df["opening_price"] + df["high_price"] +
                df["low_price"] + df["trade_price"]) / 4
    ha_open = pd.Series(index=df.index, dtype=float)
    ha_open.iloc[0] = (df["opening_price"].iloc[0] + df["trade_price"].iloc[0]) / 2
    for i in range(1, len(df)):
        ha_open.iloc[i] = (ha_open.iloc[i - 1] + ha_close.iloc[i - 1]) / 2
    return ha_close > ha_open


def low_range_pct(values):
    values = np.asarray(values, dtype=float)
    mean_value = float(np.mean(values))
    if mean_value <= 0:
        return np.inf
    return (float(np.max(values)) - float(np.min(values))) / mean_value * 100


def analyze_market(market):
    df = get_weekly_candles(market)
    close = df["trade_price"]
    df["rsi"] = rsi_wilder(close, 14)
    rsi_now = float(df["rsi"].iloc[-1])
    rsi_prev = float(df["rsi"].iloc[-2])

    if not np.isfinite(rsi_now) or not np.isfinite(rsi_prev):
        return None, "RSI 계산 데이터 부족"

    if 23 <= rsi_now <= 25:
        signal_type = "A형"
    elif 25 < rsi_now <= 35:
        signal_type = "B형"
    else:
        return None, "RSI 조건 불일치"

    rsi_rising = rsi_now > rsi_prev
    if not rsi_rising:
        return None, "RSI 상승 조건 불일치"

    recent = df.tail(8)
    low4 = low_range_pct(df["low_price"].tail(4))
    low8 = low_range_pct(recent["low_price"])
    if low4 > MAX_4W_LOW_RANGE or low8 > MAX_8W_LOW_RANGE:
        return None, "4주/8주 바닥 횡보 조건 불일치"

    peak_52w = float(df["high_price"].tail(52).max())
    current_close = float(close.iloc[-1])
    drawdown = (peak_52w - current_close) / peak_52w * 100 if peak_52w else 0
    if drawdown < MIN_DRAWDOWN:
        return None, "장기 하락폭 20% 미만"

    ha_bull = heikin_ashi(df)
    ha_count = int(ha_bull.tail(3).sum())
    if ha_count < 2:
        return None, "최근 3주 하이킨아시 양봉 2개 미만"

    result = {
        "마켓": market,
        "유형": signal_type,
        "현재가(완료 주봉)": current_close,
        "주봉 RSI(14)": round(rsi_now, 2),
        "RSI 전주": round(rsi_prev, 2),
        "52주 고점 대비 하락률(%)": round(drawdown, 2),
        "최근 4주 저점 변동폭(%)": round(low4, 2),
        "최근 8주 저점 변동폭(%)": round(low8, 2),
        "최근 3주 HA 양봉": f"{ha_count}/3",
        "기준 주봉": df["date"].iloc[-1].strftime("%Y-%m-%d"),
    }
    return result, None


def main():
    st.set_page_config(page_title="업비트 주봉 바닥 반등 검색기", layout="wide")
    st.title("업비트 주봉 바닥 반등 검색기")
    st.caption("완료된 주봉만으로 판정합니다. 진행 중인 주봉은 신호 계산에서 제외합니다.")

    with st.expander("검색 조건", expanded=True):
        st.write(
            f"- RSI A형: 23~25 / B형: 25 초과~35\n"
            f"- 52주 고점 대비 하락률: {MIN_DRAWDOWN:.0f}% 이상\n"
            f"- 최근 4주 저점 변동폭: {MAX_4W_LOW_RANGE:.0f}% 이하\n"
            f"- 최근 8주 저점 변동폭: {MAX_8W_LOW_RANGE:.0f}% 이하\n"
            f"- RSI 전주 대비 상승\n"
            f"- 최근 3주 하이킨아시 양봉 2개 이상"
        )

    col1, col2 = st.columns([1, 4])
    with col1:
        run = st.button("전체 종목 검색 시작", type="primary", use_container_width=True)
    with col2:
        st.info("API 호출 제한을 고려해 종목별 요청 간격을 두고 검색합니다. 검색 중에는 창을 닫지 마세요.")

    if run:
        started = datetime.now(KST)
        status = st.empty()
        progress = st.progress(0)
        results, errors, rejected = [], [], 0

        try:
            markets = get_krw_markets()
        except Exception as exc:
            st.error(f"마켓 목록 조회 실패: {exc}")
            return

        total = len(markets)
        for idx, item in enumerate(markets, start=1):
            market = item["market"]
            korean_name = item.get("korean_name", market)
            try:
                result, reason = analyze_market(market)
                if result:
                    result["한글명"] = korean_name
                    results.append(result)
                else:
                    rejected += 1
            except Exception as exc:
                errors.append({"마켓": market, "한글명": korean_name, "오류": str(exc)})
            status.write(f"검색 중: {idx}/{total} — {korean_name} ({market})")
            progress.progress(idx / total)
            time.sleep(REQUEST_GAP)

        st.session_state["weekly_results"] = results
        st.session_state["weekly_errors"] = errors
        st.session_state["weekly_meta"] = {
            "started": started.strftime("%Y-%m-%d %H:%M:%S KST"),
            "finished": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
            "total": total, "rejected": rejected
        }

    if "weekly_meta" in st.session_state:
        meta = st.session_state["weekly_meta"]
        st.caption(f"조회 시작: {meta['started']} | 완료: {meta['finished']}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("전체 KRW 종목", meta["total"])
        c2.metric("검색 조건 통과", len(st.session_state["weekly_results"]))
        c3.metric("조건 불일치", meta["rejected"])
        c4.metric("API/데이터 오류", len(st.session_state["weekly_errors"]))

        result_df = pd.DataFrame(st.session_state["weekly_results"])
        if not result_df.empty:
            order = {"A형": 0, "B형": 1}
            result_df["_order"] = result_df["유형"].map(order)
            result_df = result_df.sort_values(
                ["_order", "주봉 RSI(14)"], ascending=[True, True]
            ).drop(columns="_order")
            st.subheader("검색 결과")
            st.dataframe(result_df, use_container_width=True, hide_index=True)
            st.download_button(
                "검색 결과 CSV 다운로드",
                result_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="upbit_weekly_bottom_results.csv",
                mime="text/csv"
            )
        else:
            st.warning("현재 조건을 모두 만족하는 종목이 없습니다. 결과를 임의로 채우지 않았습니다.")

        error_df = pd.DataFrame(st.session_state["weekly_errors"])
        if not error_df.empty:
            with st.expander("API 오류 및 데이터 부족 종목 보기"):
                st.dataframe(error_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "오류 목록 CSV 다운로드",
                    error_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="upbit_weekly_bottom_errors.csv",
                    mime="text/csv"
                )


if __name__ == "__main__":
    main()
