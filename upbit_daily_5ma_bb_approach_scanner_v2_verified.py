# -*- coding: utf-8 -*-
"""업비트 일봉 5일선 추종 + 볼린저밴드 중심선 접근 검색기

- 업비트 KRW 마켓 공개 API만 사용 (API Key / 주문 기능 없음)
- 신호 판정은 완성된 일봉만 사용하고, 현재가는 별도 ticker로 표시
- 종가가 5일 이동평균선을 따라가며 20일 SMA(볼린저 중심선) 아래에서 접근하는 종목 검색
- A/B/C는 중심선까지 남은 거리로 구분하며, 점수 순으로 정렬
"""
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import streamlit as st

BASE = "https://api.upbit.com/v1"
KST = timezone(timedelta(hours=9))
UTC = timezone.utc
TIMEOUT = 15
MIN_INTERVAL = 0.12
MAX_WORKERS = 5
DAILY_CANDLES = 80

# 초기 검색 기준: 이후 실데이터 검증 결과에 따라 조정할 수 있도록 상수로 분리
MA5_CURRENT_DISTANCE_MAX = 2.5       # 최신 완성 종가와 5일선 간격 절댓값(%)
MA5_AVG_DISTANCE_MAX = 2.5           # 최근 5일 평균 5일선 이격도(절댓값, %)
MA5_SLOPE_MIN_3D = -0.5              # 3일간 5일선 변화율 하한(%): 급격한 하락 제외
BB_GAP_MAX = 10.0                    # 중심선 아래 남은 거리 상한(%)
BB_GAP_SHRINK_MIN_3D = 0.30           # 3일 전보다 중심선까지 거리 축소 최소폭(%p)
MIN_DAILY_ROWS = 25

_lock = threading.Lock()
_last_call = 0.0
_local = threading.local()


def session():
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"Accept": "application/json", "User-Agent": "UpbitDaily5MA-BBApproach/1.0"})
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
                last_error = RuntimeError("업비트 API 요청 제한(HTTP 429)")
                retry_after = response.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else min(2 ** attempt, 12)
                except (TypeError, ValueError):
                    delay = min(2 ** attempt, 12)
                time.sleep(max(1.0, min(delay, 15.0)))
                continue
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, list):
                raise ValueError("API 응답 형식이 목록이 아닙니다")
            return data
        except Exception as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(min(attempt + 1, 6))
    raise RuntimeError(f"업비트 API 요청 실패({path}): {last_error}")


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


def has_consecutive_daily_candles(rows, count=4):
    """최근 count개 일봉이 날짜 기준으로 하루 간격인지 확인."""
    if len(rows) < count:
        return False
    starts = [to_utc(x["candle_date_time_utc"]) for x in rows[-count:]]
    return all((starts[j] - starts[j - 1]) == timedelta(days=1)
               for j in range(1, len(starts)))


def sma(values, period):
    out = [None] * len(values)
    for i in range(period - 1, len(values)):
        window = values[i - period + 1:i + 1]
        if all(v is not None and math.isfinite(v) for v in window):
            out[i] = sum(window) / period
    return out


def rsi(values, period=14):
    """Wilder RSI. Output aligns with input; first valid value is at index period."""
    out = [None] * len(values)
    if len(values) <= period:
        return out
    gains, losses = [], []
    for i in range(1, len(values)):
        change = values[i] - values[i - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    out[period] = 100.0 if avg_loss == 0 and avg_gain > 0 else (50.0 if avg_loss == 0 else 100 - 100 / (1 + avg_gain / avg_loss))
    for i in range(period + 1, len(values)):
        g, l = gains[i - 1], losses[i - 1]
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
        out[i] = 100.0 if avg_loss == 0 and avg_gain > 0 else (50.0 if avg_loss == 0 else 100 - 100 / (1 + avg_gain / avg_loss))
    return out


def linear_slope(values):
    """Least-squares slope per bar; values must be finite."""
    n = len(values)
    if n < 2 or any(v is None or not math.isfinite(v) for v in values):
        return None
    x_mean = (n - 1) / 2
    y_mean = sum(values) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    return sum((i - x_mean) * (values[i] - y_mean) for i in range(n)) / denom


def analyze_values(closes, volumes):
    """Pure function: return metrics when all scan conditions pass, else None."""
    if len(closes) < MIN_DAILY_ROWS or len(volumes) != len(closes):
        return None
    ma5 = sma(closes, 5)
    mid20 = sma(closes, 20)  # 표준 종가 SMA20 = 볼린저밴드 중심선
    rsi14 = rsi(closes, 14)
    i = len(closes) - 1
    if any(ma5[j] is None or mid20[j] is None for j in range(i - 4, i + 1)):
        return None

    close = closes[i]
    ma5_now = ma5[i]
    mid_now = mid20[i]
    if close <= 0 or ma5_now <= 0 or mid_now <= 0:
        return None

    ma5_distance = (close / ma5_now - 1.0) * 100.0
    recent_ma5_distances = [(closes[j] / ma5[j] - 1.0) * 100.0 for j in range(i - 4, i + 1)]
    avg_abs_ma5_distance = sum(abs(x) for x in recent_ma5_distances) / 5.0
    ma5_slope_3d = (ma5[i] / ma5[i - 3] - 1.0) * 100.0 if ma5[i - 3] else None

    # 검색 대상은 중심선 아래에 있는 종목. 중심선 돌파 후 추격 매수형은 제외.
    bb_gap = (mid_now / close - 1.0) * 100.0
    gaps = []
    for j in range(i - 3, i + 1):
        if mid20[j] is None or closes[j] <= 0:
            return None
        gaps.append((mid20[j] / closes[j] - 1.0) * 100.0)
    gap_shrink_3d = gaps[0] - gaps[-1]  # 양수일수록 중심선에 접근
    gap_slope = linear_slope(gaps)

    if abs(ma5_distance) > MA5_CURRENT_DISTANCE_MAX:
        return None
    if avg_abs_ma5_distance > MA5_AVG_DISTANCE_MAX:
        return None
    if ma5_slope_3d is None or ma5_slope_3d < MA5_SLOPE_MIN_3D:
        return None
    if not (0.0 < bb_gap <= BB_GAP_MAX):
        return None
    if gap_shrink_3d < BB_GAP_SHRINK_MIN_3D or gap_slope is None or gap_slope >= 0:
        return None

    # A/B/C는 중심선까지 남은 거리로 분류: 가까울수록 C.
    if bb_gap <= 1.5:
        grade = "C · 돌파 근접"
    elif bb_gap <= 4.0:
        grade = "B · 접근 진행"
    else:
        grade = "A · 접근 초기"

    # 점수는 5일선 추종(40), 중심선 접근(40), 5일선 방향(20)으로 구성.
    follow_score = max(0.0, 1.0 - avg_abs_ma5_distance / MA5_AVG_DISTANCE_MAX) * 40.0
    approach_score = max(0.0, min(1.0, gap_shrink_3d / 2.0)) * 25.0
    proximity_score = max(0.0, 1.0 - bb_gap / BB_GAP_MAX) * 15.0
    slope_score = max(0.0, min(1.0, (ma5_slope_3d + 0.5) / 1.5)) * 20.0
    score = round(follow_score + approach_score + proximity_score + slope_score, 1)

    vol_avg20 = sum(volumes[max(0, i - 19):i + 1]) / len(volumes[max(0, i - 19):i + 1])
    volume_ratio = volumes[i] / vol_avg20 if vol_avg20 > 0 else None
    return {
        "grade": grade, "score": score, "close": close, "ma5": ma5_now,
        "ma5_distance": ma5_distance, "ma5_avg_distance": avg_abs_ma5_distance,
        "ma5_slope_3d": ma5_slope_3d, "bb_mid": mid_now, "bb_gap": bb_gap,
        "bb_gap_shrink_3d": gap_shrink_3d, "rsi14": rsi14[i],
        "volume_ratio": volume_ratio,
    }


def analyze_one(market, korean_name, scan_time):
    rows = fetch_completed_daily(market, scan_time)
    if len(rows) < MIN_DAILY_ROWS:
        raise ValueError(f"완성 일봉 데이터 부족: {len(rows)}개")

    # 최근 3일 접근폭을 달력 기준 3일로 해석하려면 최신 4개 완성 일봉이
    # 실제로 연속된 날짜여야 합니다. 거래가 없어 캔들이 생성되지 않은 날이
    # 있으면 '3일간 접근'으로 잘못 계산하지 않고 해당 종목을 검증 제외합니다.
    if not has_consecutive_daily_candles(rows, count=4):
        raise ValueError("최근 3일 일봉 데이터 공백: 연속된 4개 완성 일봉을 확인할 수 없어 제외")

    closes = [float(x["trade_price"]) for x in rows]
    volumes = [float(x.get("candle_acc_trade_volume", 0.0)) for x in rows]
    metrics = analyze_values(closes, volumes)
    if metrics is None:
        return None
    last = rows[-1]
    candle_start = to_utc(last["candle_date_time_utc"])
    metrics.update({
        "market": market, "name": korean_name,
        "last_candle_close_time": (candle_start + timedelta(days=1)).astimezone(KST).strftime("%Y-%m-%d %H:%M KST"),
        "price": None, "change_24h_pct": None, "trade_value": 0.0,
    })
    return metrics


def self_test():
    # 지표 계산의 기본 성질
    assert len(sma([1.0] * 30, 5)) == 30
    assert rsi(list(range(30)), 14)[-1] == 100.0
    assert rsi(list(range(30, 0, -1)), 14)[-1] == 0.0
    assert rsi([10.0] * 30, 14)[-1] == 50.0
    assert linear_slope([1.0, 2.0, 3.0, 4.0]) > 0
    assert linear_slope([4.0, 3.0, 2.0, 1.0]) < 0

    # 최근 4개 일봉이 연속된 날짜인지 확인 (하루 누락 시 거부)
    continuous = [
        {"candle_date_time_utc": f"2026-12-{day:02d}T00:00:00"}
        for day in (20, 21, 22, 23)
    ]
    with_gap = [
        {"candle_date_time_utc": f"2026-12-{day:02d}T00:00:00"}
        for day in (19, 21, 22, 23)
    ]
    assert has_consecutive_daily_candles(continuous, 4)
    assert not has_consecutive_daily_candles(with_gap, 4)

    # 양성 fixture: 최근 8일 완만한 반등, 5일선 추종, 20일선 아래 간격 축소
    qualifying = [130.0] * 18 + [float(x) for x in range(120, 128)]
    found = analyze_values(qualifying, [1000.0] * len(qualifying))
    assert found is not None, "정상 접근 패턴이 검색되지 않았습니다"
    assert found["bb_gap_shrink_3d"] >= BB_GAP_SHRINK_MIN_3D
    assert 0 < found["bb_gap"] <= BB_GAP_MAX

    # 음성 fixture: 중심선을 이미 돌파한 종목은 제외
    above_middle = [130.0] * 18 + [float(x) for x in range(122, 130)]
    assert analyze_values(above_middle, [1000.0] * len(above_middle)) is None

    # 데이터 부족/비정상 입력은 통과시키지 않음
    assert analyze_values([1.0] * 24, [1.0] * 24) is None
    assert analyze_values([0.0] * 30, [1.0] * 30) is None
    return True


def main():
    st.set_page_config(page_title="업비트 일봉 5일선·볼린저 접근 검색기", page_icon="🔎", layout="wide")
    st.title("업비트 일봉 5일선 추종 · 볼린저 중심선 접근 검색기")
    st.caption("완성 일봉 기준 · 5일선 부근에서 움직이며 볼린저 중심선(SMA20)에 가까워지는 종목")
    st.caption("업비트 원화마켓 · 공개 API · API Key 불필요 · 자동주문 없음")
    st.info("신호는 최신 완성 일봉으로 판정하고, 현재가는 별도 실시간 시세로 표시합니다. 당일 진행 중인 일봉은 신호 계산에서 제외합니다.")
    try:
        self_test()
        st.caption("내부 지표·패턴 자체검사: 통과")
    except Exception as exc:
        st.error(f"내부 자체검사 실패로 검색을 중단합니다: {exc}")
        st.stop()

    top_n = st.radio("표시 종목 수", [5, 10, 15, 20], horizontal=True, index=1)
    if st.button("실시간 검색 시작", type="primary", use_container_width=True):
        scan_time = datetime.now(UTC)
        scan_kst = scan_time.astimezone(KST)
        st.session_state.pop("approach_results", None)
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
                    item["change_24h_pct"] = float(ticker.get("signed_change_rate", 0.0)) * 100.0
                    item["trade_value"] = float(ticker.get("acc_trade_price_24h", 0.0))
                else:
                    errors.append({"마켓": item["market"], "오류": "현재가 조회 결과 누락"})

            results.sort(key=lambda x: (x["score"], x["trade_value"]), reverse=True)
            by_grade = {g: [x for x in results if x["grade"].startswith(g)] for g in ("A", "B", "C")}
            status.update(label="검색 완료" if not errors else "검색 완료 · 일부 조회 오류", state="complete" if not errors else "error")
            st.session_state["approach_results"] = {
                "results": results, "by_grade": by_grade,
                "scan_time": scan_kst.strftime("%Y-%m-%d %H:%M:%S KST"),
                "price_time": price_time.strftime("%Y-%m-%d %H:%M:%S KST"),
                "market_count": len(krw), "errors": errors,
            }
        except Exception as exc:
            status.update(label="검색 실패", state="error")
            st.error(f"검색을 완료하지 못했습니다: {exc}")

    data = st.session_state.get("approach_results")
    if data:
        st.divider()
        st.write(f"**조회 기준 시각:** {data['scan_time']}")
        st.write(f"**현재가 조회 시각:** {data['price_time']}")
        st.write(f"**원화마켓:** {data['market_count']}개 · **조건 충족:** {len(data['results'])}개 · **조회 오류/데이터 검증 제외:** {len(data['errors'])}개")
        tabs = st.tabs([
            f"전체 TOP {min(top_n, len(data['results']))} ({len(data['results'])})",
            f"A 접근 초기 ({len(data['by_grade']['A'])})",
            f"B 접근 진행 ({len(data['by_grade']['B'])})",
            f"C 돌파 근접 ({len(data['by_grade']['C'])})",
        ])
        sets = [data["results"], data["by_grade"]["A"], data["by_grade"]["B"], data["by_grade"]["C"]]
        for tab, subset in zip(tabs, sets):
            with tab:
                if not subset:
                    st.info("현재 조건을 충족하는 종목이 없습니다.")
                for rank, item in enumerate(subset[:top_n], 1):
                    with st.container(border=True):
                        st.markdown(f"**{rank}. {item['name']}** · `{item['market']}` · 점수 **{item['score']:.1f}/100** · {item['grade']}")
                        price_text = "현재가 조회 실패" if item["price"] is None else f"현재가 {item['price']:,.8f}원 · 24시간 {item['change_24h_pct']:+.2f}%"
                        st.write(price_text)
                        st.write(f"완성 일봉 종가 {item['close']:,.8f}원 · 5일선 {item['ma5']:,.8f}원 · 5일선 이격 {item['ma5_distance']:+.2f}%")
                        st.write(f"볼린저 중심선 {item['bb_mid']:,.8f}원 · 중심선까지 {item['bb_gap']:.2f}% · 최근 3일 접근폭 {item['bb_gap_shrink_3d']:.2f}%p")
                        rsi_text = "-" if item["rsi14"] is None else f"{item['rsi14']:.1f}"
                        vol_text = "-" if item["volume_ratio"] is None else f"{item['volume_ratio']:.2f}배"
                        st.caption(f"5일선 3일 변화 {item['ma5_slope_3d']:+.2f}% · RSI(14) {rsi_text} · 거래량/20일 평균 {vol_text} · 기준 일봉 {item['last_candle_close_time']}")
        if data["errors"]:
            with st.expander(f"조회 오류 {len(data['errors'])}개 보기"):
                st.dataframe(pd.DataFrame(data["errors"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
