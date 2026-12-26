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
RSI_MIN = 40.0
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


def get_current_4h_rsi(market):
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

    # 현재 진행 중인 4시간봉도 포함한다.
    # Upbit 캔들의 trade_price는 해당 4시간 구간의 최신 체결가이므로
    # 검색 시점의 잠정 종가로 사용한다. 봉 마감 전 RSI는 계속 변동할 수 있다.
    if len(df) < RSI_PERIOD + 2:
        raise ValueError("RSI 계산에 필요한 4시간봉 데이터가 부족합니다.")

    df["rsi"] = wilder_rsi(df["trade_price"], RSI_PERIOD)
    # 최근 세 시점: 8시간 전 -> 4시간 전 -> 현재 진행 중인 4시간봉
    last3 = df.tail(3).copy()
    if len(last3) != 3 or last3["rsi"].isna().any():
        raise ValueError("최근 3개 시점 RSI 계산 데이터가 부족합니다.")

    rsi_8h = float(last3["rsi"].iloc[0])
    rsi_4h = float(last3["rsi"].iloc[1])
    rsi_now = float(last3["rsi"].iloc[2])
    latest_row = df.iloc[-1]

    return {
        "통과": rsi_now >= RSI_MIN and rsi_now > rsi_4h and rsi_now > rsi_8h,
        "RSI_8시간전": rsi_8h,
        "RSI_4시간전": rsi_4h,
        "RSI_현재": rsi_now,
        "8시간 전 대비 RSI 반등폭": rsi_now - rsi_8h,
        "현재가": float(latest_row["trade_price"]),
        "현재 4시간봉 시작(KST)": latest_row["candle_date_time_utc"]
            .tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M"),
    }


def main():
    st.set_page_config(page_title="업비트 4시간봉 RSI 검색기", layout="wide")
    st.title("업비트 4시간봉 RSI(14) 검색기")
    st.write("업비트 KRW 마켓에서 **현재 RSI(14) 40 이상**이면서 현재 RSI가 40 이상이며, 8시간 전과 4시간 전 RSI보다 모두 높은 반등 종목을 검색합니다.")
    st.info("현재 RSI > 8시간 전 RSI 및 현재 RSI > 4시간 전 RSI 조건을 적용합니다. 따라서 45 → 43 → 48 같은 하락 후 반등도 검색됩니다. 현재 진행 중인 4시간봉의 최신 체결가를 반영하므로 RSI는 봉 마감 전까지 변동할 수 있습니다.")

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
                data = get_current_4h_rsi(market)
                if data["통과"]:
                    matched.append({
                        "한글명": name,
                        "마켓": market,
                        "RSI 8시간 전": round(data["RSI_8시간전"], 2),
                        "RSI 4시간 전": round(data["RSI_4시간전"], 2),
                        "현재 RSI(14)": round(data["RSI_현재"], 2),
                        "8시간 전 대비 RSI 반등폭": round(data["8시간 전 대비 RSI 반등폭"], 2),
                        "현재가": data["현재가"],
                        "현재 4시간봉 시작(KST)": data["현재 4시간봉 시작(KST)"],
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
            result = result.sort_values("8시간 전 대비 RSI 반등폭", ascending=False).reset_index(drop=True)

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
        c2.metric("RSI 40 이상 통과", len(results))
        c3.metric("RSI 범위 밖", summary["outside"])
        c4.metric("API/데이터 오류", len(errors))

        st.subheader("검색 결과 — 최근 저점 대비 RSI 반등폭이 큰 순")
        if results.empty:
            st.warning("현재 검색 시점 기준 RSI 40 이상이면서 3개 시점 연속 상승하는 종목이 없습니다. 임의로 결과를 추가하지 않았습니다.")
        else:
            st.dataframe(results, use_container_width=True, hide_index=True)
            st.download_button(
                "검색 결과 CSV 다운로드",
                results.to_csv(index=False).encode("utf-8-sig"),
                file_name="upbit_4h_rsi_40_51.csv",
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
