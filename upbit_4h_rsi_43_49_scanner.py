# -*- coding: utf-8 -*-
"""업비트 4시간봉 RSI(14) 43~49 단일 조건 검색기."""

import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st

BASE_URL = "https://api.upbit.com/v1"
KST = timezone(timedelta(hours=9))
RSI_PERIOD = 14
RSI_MIN = 43.0
RSI_MAX = 49.0
CANDLE_COUNT = 200
REQUEST_GAP = 0.12
MAX_RETRIES = 5


def api_get(path, params=None):
    url = BASE_URL + path
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=15,
                headers={"Accept": "application/json",
                         "User-Agent": "Upbit-4H-RSI-Scanner/1.0"},
            )
            if response.status_code == 429:
                time.sleep(min(2 ** attempt, 12))
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(min(attempt + 1, 6))
    raise RuntimeError(f"API 요청 실패: {last_error}")


def get_markets():
    rows = api_get("/market/all", {"isDetails": "false"})
    return [
        {"market": row["market"], "korean_name": row.get("korean_name", row["market"])}
        for row in rows
        if row.get("market", "").startswith("KRW-")
    ]


def wilder_rsi(close, period=14):
    delta = close.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return rsi


def get_latest_completed_4h(market):
    candles = api_get(
        "/candles/minutes/240",
        {"market": market, "count": CANDLE_COUNT},
    )
    if not candles or len(candles) < RSI_PERIOD + 2:
        raise ValueError(f"4시간봉 데이터 부족: {len(candles) if candles else 0}개")

    df = pd.DataFrame(candles)
    df["candle_date_time_utc"] = pd.to_datetime(
        df["candle_date_time_utc"], utc=True, errors="coerce"
    )
    df["trade_price"] = pd.to_numeric(df["trade_price"], errors="coerce")
    df = df.dropna(subset=["candle_date_time_utc", "trade_price"])
    df = df.sort_values("candle_date_time_utc").reset_index(drop=True)

    if len(df) < RSI_PERIOD + 2:
        raise ValueError("유효한 4시간봉 데이터가 부족합니다.")

    # Upbit의 최신 캔들이 진행 중일 수 있으므로 현재 UTC 4시간 구간을 제외한다.
    now_utc = datetime.now(timezone.utc)
    latest = df.iloc[-1]["candle_date_time_utc"].to_pydatetime()
    latest_start_hour = (latest.hour // 4) * 4
    latest_start = latest.replace(hour=latest_start_hour, minute=0, second=0, microsecond=0)
    current_start = now_utc.replace(
        hour=(now_utc.hour // 4) * 4, minute=0, second=0, microsecond=0
    )

    if latest_start >= current_start:
        df = df.iloc[:-1].copy()

    if len(df) < RSI_PERIOD + 2:
        raise ValueError("완료된 4시간봉 데이터가 부족합니다.")

    df["rsi"] = wilder_rsi(df["trade_price"], RSI_PERIOD)
    latest_row = df.iloc[-1]
    rsi_value = float(latest_row["rsi"])
    if not np.isfinite(rsi_value):
        raise ValueError("RSI 계산값이 유효하지 않습니다.")

    return {
        "RSI": rsi_value,
        "현재가": float(latest_row["trade_price"]),
        "기준 4시간봉 시작(KST)": latest_row["candle_date_time_utc"]
            .tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M"),
        "최근 완료봉 시각": latest_row["candle_date_time_utc"].strftime("%Y-%m-%d %H:%M UTC"),
    }


def main():
    st.set_page_config(page_title="업비트 4시간봉 RSI 검색기", layout="wide")
    st.title("업비트 4시간봉 RSI(14) 검색기")
    st.write("업비트 KRW 마켓에서 **완료된 4시간봉 RSI가 43 이상 49 이하**인 종목만 검색합니다.")
    st.info("진행 중인 4시간봉은 제외합니다. RSI 43과 49는 검색 범위에 포함됩니다.")

    if st.button("전체 종목 검색 시작", type="primary", use_container_width=True):
        started = datetime.now(KST)
        status = st.empty()
        progress = st.progress(0)

        try:
            markets = get_markets()
        except Exception as exc:
            st.error(f"업비트 마켓 목록 조회 실패: {exc}")
            st.stop()

        matched, errors, outside = [], [], 0
        total = len(markets)

        for index, item in enumerate(markets, start=1):
            market = item["market"]
            name = item["korean_name"]
            try:
                data = get_latest_completed_4h(market)
                if RSI_MIN <= data["RSI"] <= RSI_MAX:
                    matched.append({
                        "한글명": name,
                        "마켓": market,
                        "4시간봉 RSI(14)": round(data["RSI"], 2),
                        "현재가": data["현재가"],
                        "기준 4시간봉": data["기준 4시간봉 시작(KST)"],
                    })
                else:
                    outside += 1
            except Exception as exc:
                errors.append({"한글명": name, "마켓": market, "오류": str(exc)})

            status.write(f"검색 중: {index}/{total} — {name} ({market})")
            progress.progress(index / total)
            time.sleep(REQUEST_GAP)

        result = pd.DataFrame(matched)
        if not result.empty:
            result = result.sort_values("4시간봉 RSI(14)", ascending=True).reset_index(drop=True)

        st.session_state["rsi4h_results"] = result
        st.session_state["rsi4h_errors"] = pd.DataFrame(errors)
        st.session_state["rsi4h_summary"] = {
            "started": started.strftime("%Y-%m-%d %H:%M:%S KST"),
            "finished": datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S KST"),
            "total": total,
            "outside": outside,
        }

    if "rsi4h_summary" in st.session_state:
        summary = st.session_state["rsi4h_summary"]
        results = st.session_state["rsi4h_results"]
        errors = st.session_state["rsi4h_errors"]

        st.caption(f"조회 시작: {summary['started']} | 완료: {summary['finished']}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("전체 KRW 종목", summary["total"])
        c2.metric("RSI 43~49 통과", len(results))
        c3.metric("RSI 범위 밖", summary["outside"])
        c4.metric("API/데이터 오류", len(errors))

        st.subheader("검색 결과 — RSI 낮은 순")
        if results.empty:
            st.warning("현재 완료된 4시간봉 기준 RSI 43~49 종목이 없습니다. 임의로 결과를 추가하지 않았습니다.")
        else:
            st.dataframe(results, use_container_width=True, hide_index=True)
            st.download_button(
                "검색 결과 CSV 다운로드",
                results.to_csv(index=False).encode("utf-8-sig"),
                file_name="upbit_4h_rsi_43_49.csv",
                mime="text/csv",
            )

        if not errors.empty:
            with st.expander("API 오류 및 데이터 부족 종목 보기"):
                st.dataframe(errors, use_container_width=True, hide_index=True)
                st.download_button(
                    "오류 목록 CSV 다운로드",
                    errors.to_csv(index=False).encode("utf-8-sig"),
                    file_name="upbit_4h_rsi_errors.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
