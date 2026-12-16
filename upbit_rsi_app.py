# -*- coding: utf-8 -*-
"""심플 업비트 RSI 스캐너 V3: 조회 시각 기준 최신 공개 캔들"""
import time
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
import streamlit as st

BASE = "https://api.upbit.com/v1"
KST = timezone(timedelta(hours=9))
HEADERS = {"Accept": "application/json", "User-Agent": "Upbit-RSI-Scanner/3.0"}

st.set_page_config(page_title="업비트 RSI 검색", page_icon="📈", layout="centered")
st.title("업비트 RSI 검색")
st.caption("원화마켓 전체 검색 · 조회할 때마다 최신 데이터 수집")

@st.cache_data(ttl=600, show_spinner=False)
def get_markets():
    # 종목명 목록만 캐시하며 시세·캔들 데이터는 캐시하지 않습니다.
    r = requests.get(f"{BASE}/market/all", params={"isDetails": "false"},
                     headers=HEADERS, timeout=15)
    r.raise_for_status()
    return [x for x in r.json() if x["market"].startswith("KRW-")]

def fetch_candles(market, unit, count=100):
    url = f"{BASE}/candles/minutes/{unit}" if unit else f"{BASE}/candles/days"
    for attempt in range(4):
        try:
            r = requests.get(url, params={"market": market, "count": count},
                             headers=HEADERS, timeout=15)
            if r.status_code == 429:
                time.sleep(0.8 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            if not data:
                return pd.DataFrame()
            df = pd.DataFrame(data).sort_values("candle_date_time_utc").reset_index(drop=True)
            df["time"] = pd.to_datetime(df["candle_date_time_utc"], utc=True).dt.tz_convert(KST)
            for col in ("trade_price", "opening_price", "high_price", "low_price", "candle_acc_trade_volume"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["close"] = df["trade_price"]
            return df
        except Exception:
            if attempt == 3:
                return pd.DataFrame()
            time.sleep(0.4 * (attempt + 1))
    return pd.DataFrame()

def rsi(series, period=14):
    delta = series.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-12)
    return 100 - 100 / (1 + rs)

def completed_asof(df, minutes, asof):
    if df.empty:
        return df
    last_start = df.iloc[-1]["time"].to_pydatetime()
    return df.iloc[:-1].copy() if asof < last_start + timedelta(minutes=minutes) else df.copy()

def signal_data(df, level):
    if len(df) < 20:
        return None
    values = rsi(df["close"])
    valid = values.dropna()
    if len(valid) < 2:
        return None
    prev, curr = float(valid.iloc[-2]), float(valid.iloc[-1])
    return {
        "previous": prev, "current": curr, "cross": prev < level <= curr,
        "candle_time": df.iloc[-1]["time"].strftime("%Y-%m-%d %H:%M:%S"),
        "close": float(df.iloc[-1]["close"]),
        "open": float(df.iloc[-1]["opening_price"]),
        "high": float(df.iloc[-1]["high_price"]),
        "low": float(df.iloc[-1]["low_price"]),
        "volume": float(df.iloc[-1]["candle_acc_trade_volume"]),
    }

def analyze_one(m, asof):
    market = m["market"]
    raw4 = fetch_candles(market, 240, 100)
    raw1 = fetch_candles(market, 60, 100)
    rawd = fetch_candles(market, None, 100)

    # 4시간봉은 조회 시점의 진행봉을 포함해 잠정 신호로 검색합니다.
    d4 = raw4
    # 1시간봉·일봉은 조회 시점까지 완성된 봉만 사용합니다.
    d1 = completed_asof(raw1, 60, asof)
    dd = completed_asof(rawd, 1440, asof)

    row = {
        "코인": m.get("korean_name") or market,
        "마켓": market,
        "조회기준시각": asof.strftime("%Y-%m-%d %H:%M:%S"),
        "상세": {},
    }
    for label, df, level, duration, live in (
        ("4시간 RSI 35", d4, 35, 240, True),
        ("1시간 RSI 38", d1, 38, 60, False),
        ("1시간 RSI 50", d1, 50, 60, False),
        ("일봉 RSI 40", dd, 40, 1440, False),
    ):
        s = signal_data(df, level)
        if s:
            row["상세"][label] = s
            flag = {
                "4시간 RSI 35": "4시간 35 돌파",
                "1시간 RSI 38": "1시간 38 돌파",
                "1시간 RSI 50": "1시간 50 돌파",
                "일봉 RSI 40": "일봉 40 돌파",
            }[label]
            row[flag] = s["cross"]
            if label == "4시간 RSI 35":
                last_start = df.iloc[-1]["time"].to_pydatetime()
                row["4시간 상태"] = "진행봉 잠정" if asof < last_start + timedelta(hours=4) else "완성봉"
    if not row["상세"]:
        return None
    return row

with st.expander("검색 기준", expanded=False):
    st.markdown("""
    - **4시간봉:** RSI(14)가 35 아래에서 35 이상으로 상향돌파. 조회 시점 진행봉 포함, 잠정 신호로 표시
    - **1시간봉:** 완성봉 RSI(14)의 38 및 50 상향돌파를 각각 검색
    - **일봉:** 완성 일봉 RSI(14)가 이전 완성봉 40 미만에서 최신 완성봉 40 이상으로 상향돌파
    - RSI는 Wilder 방식(14기간)으로 계산합니다.
    """)

if st.button("전체 종목 검색", type="primary", use_container_width=True):
    asof = datetime.now(KST)
    st.session_state["query_time"] = asof.strftime("%Y-%m-%d %H:%M:%S")
    # 새 검색 시작 시 이전 결과는 즉시 폐기합니다.
    for key in ("rows", "selected_coin", "page_state"):
        st.session_state.pop(key, None)
    try:
        markets = get_markets()
        rows, failed = [], 0
        progress = st.progress(0)
        status = st.empty()
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(analyze_one, m, asof) for m in markets]
            for i, future in enumerate(as_completed(futures), 1):
                try:
                    item = future.result()
                    if item:
                        rows.append(item)
                except Exception:
                    failed += 1
                progress.progress(i / max(1, len(futures)))
                status.caption(f"검색 중 {i}/{len(futures)} · 신호 종목 {len(rows)}개")
        rows.sort(key=lambda x: x["코인"])
        st.session_state["rows"] = rows
        st.session_state["failed"] = failed
        st.session_state["market_count"] = len(markets)
        st.session_state["data_complete"] = failed == 0
    except Exception as e:
        st.error(f"업비트 데이터 조회 실패: {e}")

if "rows" in st.session_state:
    st.divider()
    st.caption(f"조회 기준 시각: {st.session_state['query_time']} KST")
    if not st.session_state.get("data_complete", False):
        st.warning(f"일부 종목 데이터 수집 실패 {st.session_state.get('failed', 0)}건 — 전체 검색 결과로 단정하지 마세요.")

    conditions = [
        ("4시간 RSI 35", "4시간 35 돌파"),
        ("1시간 RSI 38", "1시간 38 돌파"),
        ("1시간 RSI 50", "1시간 50 돌파"),
        ("일봉 RSI 40", "일봉 40 돌파"),
    ]
    tabs = st.tabs([x[0] for x in conditions])
    for tab, (label, flag) in zip(tabs, conditions):
        with tab:
            matches = [x for x in st.session_state["rows"] if x.get(flag) is True]
            st.metric("조건 일치 종목", f"{len(matches)}개")
            page_size = st.radio(
                "한 화면에 표시", [5, 10], horizontal=True,
                key=f"page_size_{label}", label_visibility="collapsed"
            )
            if matches:
                pages = max(1, (len(matches) + page_size - 1) // page_size)
                page = st.number_input(
                    "페이지", min_value=1, max_value=pages, value=1, step=1,
                    key=f"page_{label}"
                )
                start = (page - 1) * page_size
                visible = matches[start:start + page_size]
                st.caption(f"{start + 1}–{start + len(visible)} / {len(matches)}개")
                for coin in visible:
                    sig = coin["상세"][label]
                    c1, c2 = st.columns([3, 1])
                    with c1:
                        st.write(f"**{coin['코인']}**")
                        st.caption(f"{coin['마켓']} · RSI {sig['current']:.2f}")
                    with c2:
                        if st.button("상세보기", key=f"detail_{label}_{coin['마켓']}", use_container_width=True):
                            st.session_state["selected_coin"] = (label, coin["마켓"])
                    st.divider()
            else:
                st.info("현재 조회 기준에 맞는 종목이 없습니다.")

    selected = st.session_state.get("selected_coin")
    if selected:
        selected_label, selected_market = selected
        found = next((x for x in st.session_state["rows"] if x["마켓"] == selected_market), None)
        if found and selected_label in found["상세"]:
            sig = found["상세"][selected_label]
            st.subheader(f"🔎 {found['코인']} 상세 데이터")
            st.caption(f"{selected_label} · {found['마켓']}")
            st.metric("현재 RSI(14)", f"{sig['current']:.2f}", delta=f"{sig['current'] - sig['previous']:+.2f}")
            st.write(f"**이전 RSI:** {sig['previous']:.2f}")
            st.write(f"**신호 판정 캔들 시각:** {sig['candle_time']} KST")
            st.write(f"**캔들 종가:** {sig['close']:,.8f} 원")
            st.write(f"**시가 / 고가 / 저가:** {sig['open']:,.8f} / {sig['high']:,.8f} / {sig['low']:,.8f}")
            st.write(f"**거래량:** {sig['volume']:,.4f}")
            if selected_label == "4시간 RSI 35":
                st.warning("4시간 진행봉 신호는 봉 마감 전 RSI가 변해 취소될 수 있습니다.")
            else:
                st.success("완성봉 기준으로 확정된 RSI 신호입니다.")

    st.caption(f"검색 대상 {st.session_state.get('market_count', 0)}개 원화마켓 · 데이터 수집 실패 {st.session_state.get('failed', 0)}건")

st.caption("업비트 공개 API · 시세/캔들 캐시 미사용 · 매매 추천이 아닌 조건 검색")
