# -*- coding: utf-8 -*-
"""Upbit Weekly Bottom & RSI Reversal Scanner (standalone)
Uses Upbit public KRW market data only. No API key and no order execution.
"""
from __future__ import annotations
import math, time, threading
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import pandas as pd
import streamlit as st

BASE = 'https://api.upbit.com/v1'
KST = timezone(timedelta(hours=9))
UTC = timezone.utc
TIMEOUT = 20
MIN_INTERVAL = 0.12
_lock = threading.Lock()
_last_call = 0.0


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
            response = requests.get(BASE + path, params=params, timeout=TIMEOUT,
                                    headers={'Accept': 'application/json', 'User-Agent': 'UpbitWeeklyBottomScanner/1.0'})
            if response.status_code == 429:
                last_error = RuntimeError('HTTP 429 요청 제한')
                time.sleep(min(2 ** attempt, 12))
                continue
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, list) and path != '/market/all':
                raise RuntimeError(f'예상하지 못한 API 응답: {str(data)[:160]}')
            return data
        except Exception as exc:
            last_error = exc
            time.sleep(min(1 + attempt, 6))
    raise RuntimeError(f'업비트 API 오류 {path}: {last_error}')


def fetch_weekly(market, count=100):
    rows, cursor = [], None
    while len(rows) < count:
        params = {'market': market, 'count': min(200, count-len(rows))}
        if cursor:
            params['to'] = cursor
        page = api_get('/candles/weeks', params)
        if not page:
            break
        rows.extend(page)
        oldest = page[-1].get('candle_date_time_utc')
        if not oldest or len(page) < 2:
            break
        cursor = oldest
    unique = {x['candle_date_time_utc']: x for x in rows if x.get('candle_date_time_utc')}
    return sorted(unique.values(), key=lambda x: x['candle_date_time_utc'])


def parse_utc(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(UTC)


def sma(values, period):
    out = [None] * len(values)
    for i in range(period-1, len(values)):
        w = values[i-period+1:i+1]
        out[i] = sum(w)/period if all(v is not None for v in w) else None
    return out


def rsi(values, period=14):
    out = [None] * len(values)
    if len(values) <= period:
        return out
    gains = [max(values[i]-values[i-1], 0.0) for i in range(1, len(values))]
    losses = [max(values[i-1]-values[i], 0.0) for i in range(1, len(values))]
    ag, al = sum(gains[:period])/period, sum(losses[:period])/period
    def calc(g, l):
        if g == 0 and l == 0: return 50.0
        if l == 0: return 100.0
        if g == 0: return 0.0
        return 100 - 100/(1+g/l)
    out[period] = calc(ag, al)
    for i in range(period+1, len(values)):
        j = i-1
        ag = (ag*(period-1)+gains[j])/period
        al = (al*(period-1)+losses[j])/period
        out[i] = calc(ag, al)
    return out


def heikin_ashi(rows):
    result, po, pc = [], None, None
    for x in rows:
        o,h,l,c = [float(x[k]) for k in ('opening_price','high_price','low_price','trade_price')]
        hc = (o+h+l+c)/4
        ho = (o+c)/2 if po is None else (po+pc)/2
        result.append({'open':ho,'high':max(h,ho,hc),'low':min(l,ho,hc),'close':hc,'green':hc>ho})
        po,pc=ho,hc
    return result


def analyze_weekly(rows, current_price=None):
    """A provisional current-week candle is allowed; caller labels all live signals provisional."""
    if len(rows) < 55:
        return {'eligible':False,'reason':f'주봉 데이터 부족({len(rows)}개/최소 55개)','score':0}
    closes=[float(x['trade_price']) for x in rows]
    highs=[float(x['high_price']) for x in rows]
    lows=[float(x['low_price']) for x in rows]
    r=rsi(closes,14); sig=sma(r,10)
    ma20=sma(closes,20); ma50=sma(closes,50)
    # 26-week context: compare prior long-term high with recent 12-week low.
    prior_high=max(highs[-38:-12]) if len(highs)>=38 else max(highs[:-12])
    recent_low=min(lows[-12:])
    decline_pct=(recent_low/prior_high-1)*100 if prior_high else 0
    base8_hi=max(highs[-8:]); base8_lo=min(lows[-8:])
    base8_range=(base8_hi/base8_lo-1)*100 if base8_lo else 999
    base4_hi=max(highs[-4:]); base4_lo=min(lows[-4:])
    base4_range=(base4_hi/base4_lo-1)*100 if base4_lo else 999
    # Floor integrity: latest 4-week low must not materially break the preceding 8-week floor.
    prior_floor=min(lows[-12:-4]) if len(lows)>=12 else min(lows[:-4])
    floor_hold=(base4_lo >= prior_floor*0.97) if prior_floor else False
    # RSI rise measured over three weekly points; require at least two positive steps.
    rv=[v for v in r[-4:] if v is not None]
    rising_steps=sum(rv[i]>rv[i-1] for i in range(1,len(rv))) if len(rv)>=3 else 0
    rsi_rising=(len(rv)>=3 and rv[-1]>rv[-2] and rising_steps>=2)
    latest_r=rv[-1] if rv else None
    rsi_cross_signal=(len(r)>=2 and r[-1] is not None and sig[-1] is not None and r[-2] is not None and sig[-2] is not None and r[-2] <= sig[-2] and r[-1] > sig[-1])
    ma20_slope=((ma20[-1]/ma20[-5])-1)*100 if len(ma20)>=5 and ma20[-1] and ma20[-5] else None
    ha=heikin_ashi(rows)
    ha_green=sum(1 for x in ha[-3:] if x['green'])
    volume=[float(x.get('candle_acc_trade_price',0) or 0) for x in rows]
    vol_ratio=(volume[-1]/(sum(volume[-5:-1])/4)) if len(volume)>=5 and sum(volume[-5:-1])>0 else None

    # Transparent 100-point score; no single indicator can create a pass by itself.
    decline_pts=min(max((-decline_pct-15)/35,0),1)*25
    range_pts=max(0,1-base8_range/35)*20
    floor_pts=15 if floor_hold else 0
    rsi_zone_pts=15 if latest_r is not None and 30<=latest_r<=55 else (8 if latest_r is not None and 25<=latest_r<30 else 0)
    rsi_slope_pts=15 if rsi_rising else 0
    signal_pts=5 if rsi_cross_signal else 0
    ha_pts=5 if ha_green>=2 else 0
    score=round(decline_pts+range_pts+floor_pts+rsi_zone_pts+rsi_slope_pts+signal_pts+ha_pts)
    base_match=(decline_pct<=-20 and base8_range<=30 and base4_range<=20 and floor_hold)
    type_a=bool(base_match and latest_r is not None and 30<=latest_r<=45 and rsi_rising)
    type_b=bool(base_match and latest_r is not None and latest_r>=40 and rsi_rising and (rsi_cross_signal or (sig[-1] is not None and latest_r>sig[-1])))
    return {'eligible':True,'score':score,'decline_pct':decline_pct,'base8_range':base8_range,
        'base4_range':base4_range,'floor_hold':floor_hold,'rsi':latest_r,'rsi_signal':sig[-1],
        'rsi_rising':rsi_rising,'rsi_cross_signal':rsi_cross_signal,'ma20':ma20[-1],
        'ma20_slope_pct':ma20_slope,'ma50':ma50[-1],'ha_green_3':ha_green,
        'volume_ratio':vol_ratio,'type_a':type_a,'type_b':type_b,'current_price':current_price or closes[-1],
        'base_match':base_match,'reason':'조건 평가 완료'}


def get_market_universe():
    markets=api_get('/market/all',{'isDetails':'false'})
    krw=[x for x in markets if x.get('market','').startswith('KRW-')]
    return {x['market']:x.get('korean_name',x['market']) for x in krw}


def scan_one(market, name, ticker, scan_time):
    rows=fetch_weekly(market,160)
    if len(rows)<55:
        raise ValueError(f'주봉 데이터 부족: {len(rows)}개')
    if not ticker:
        raise ValueError('초기 현재가 응답 누락')
    t=ticker; price=float(t['trade_price'])
    # API's newest weekly candle is the current partial week when present.
    last=rows[-1]
    start=parse_utc(last['candle_date_time_utc'])
    if start+timedelta(days=7)>scan_time:
        last['trade_price']=price
        last['high_price']=max(float(last['high_price']),price)
        last['low_price']=min(float(last['low_price']),price)
    result=analyze_weekly(rows,price)
    result.update({'market':market,'name':name,'price':price,
                   'change24':float(t.get('signed_change_rate',0))*100,
                   'trade_value':float(t.get('acc_trade_price_24h',0)),
                   'rows':rows})
    return result


def price_text(v):
    return f'{v:,.8f}'.rstrip('0').rstrip('.') if v<1 else f'{v:,.4f}'.rstrip('0').rstrip('.')


def render_weekly_chart(item):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    rows=item['rows']; dates=[parse_utc(x['candle_date_time_utc']).astimezone(KST) for x in rows]
    o=[float(x['opening_price']) for x in rows]; h=[float(x['high_price']) for x in rows]
    l=[float(x['low_price']) for x in rows]; c=[float(x['trade_price']) for x in rows]
    ha=heikin_ashi(rows); hc=[x['close'] for x in ha]
    ma5,ma15,ma20,ma50,ma120=[sma(c,n) for n in (5,15,20,50,120)]
    mid=sma(c,20); upper=[None]*len(c); lower=[None]*len(c)
    for i in range(19,len(c)):
        w=c[i-19:i+1]; sd=math.sqrt(sum((v-sum(w)/20)**2 for v in w)/20)
        upper[i]=mid[i]+2*sd; lower[i]=mid[i]-2*sd
    rv=rsi(c,14); rs=sma(rv,10)
    fig=make_subplots(rows=4,cols=1,shared_xaxes=True,vertical_spacing=.035,
        row_heights=[.42,.20,.19,.19],subplot_titles=('주봉 캔들 · MA · 볼린저밴드','하이킨아시 #1 · MA25','주봉 RSI(14) · 신호선(10)','하이킨아시 #2 · MA50'))
    fig.add_trace(go.Candlestick(x=dates,open=o,high=h,low=l,close=c,name='주봉',increasing_line_color='#d94b4b',decreasing_line_color='#2878c8'),row=1,col=1)
    for y,nm,col in [(ma5,'MA5','#e74c3c'),(ma15,'MA15','#27ae60'),(ma50,'MA50','#34495e'),(ma120,'MA120','#8e44ad'),(upper,'BB 상단','#d336c2'),(mid,'BB 중심','#222222'),(lower,'BB 하단','#d336c2')]:
        fig.add_trace(go.Scatter(x=dates,y=y,mode='lines',name=nm,line={'color':col,'width':1.2}),row=1,col=1)
    ho=[x['open'] for x in ha]; hh=[x['high'] for x in ha]; hl=[x['low'] for x in ha]
    fig.add_trace(go.Candlestick(x=dates,open=ho,high=hh,low=hl,close=hc,name='HA',increasing_line_color='#d94b4b',decreasing_line_color='#2878c8'),row=2,col=1)
    fig.add_trace(go.Scatter(x=dates,y=sma(hc,25),name='HA MA25',line={'color':'#222','width':1.5}),row=2,col=1)
    fig.add_trace(go.Scatter(x=dates,y=rv,name='RSI14',line={'color':'#d64541','width':1.5}),row=3,col=1)
    fig.add_trace(go.Scatter(x=dates,y=rs,name='RSI 신호선10',line={'color':'#222','width':1.5}),row=3,col=1)
    for level in (30,40,50,70): fig.add_hline(y=level,line_dash='dot',line_color='#999',opacity=.65,row=3,col=1)
    fig.add_trace(go.Candlestick(x=dates,open=ho,high=hh,low=hl,close=hc,name='HA',increasing_line_color='#d94b4b',decreasing_line_color='#2878c8'),row=4,col=1)
    fig.add_trace(go.Scatter(x=dates,y=sma(hc,50),name='HA MA50',line={'color':'#222','width':1.5}),row=4,col=1)
    fig.update_layout(height=1050,template='plotly_white',margin={'l':8,'r':8,'t':55,'b':15},
        xaxis_rangeslider_visible=False,xaxis2_rangeslider_visible=False,xaxis3_rangeslider_visible=False,xaxis4_rangeslider_visible=False,
        legend={'orientation':'h','y':1.02,'x':0},hovermode='x unified')
    fig.update_yaxes(title_text='가격',row=1,col=1); fig.update_yaxes(title_text='HA',row=2,col=1)
    fig.update_yaxes(title_text='RSI',range=[0,100],row=3,col=1); fig.update_yaxes(title_text='HA',row=4,col=1)
    st.plotly_chart(fig,use_container_width=True,config={'scrollZoom':False,'displaylogo':False})


def main():
    st.set_page_config(page_title='업비트 주봉 바닥·RSI 분석',page_icon='📈',layout='wide')
    st.title('업비트 주봉 바닥 횡보 · RSI 상승 검색기')
    st.caption('독립 실행 파일 · 업비트 공개 API · 자동매매 없음 · 검색 실행 시점 데이터')
    st.info('A형: 장기 하락 후 바닥 횡보 + 주봉 RSI 30~45 상승 / B형: 바닥 형성 후 RSI 40 이상 상승 및 신호선 상회')
    top_n=st.radio('유형별 표시 종목 수',[5,10,15],horizontal=True,index=1)
    if st.button('전체 KRW 마켓 주봉 실시간 검색',type='primary',use_container_width=True):
        st.session_state.pop('weekly_scan',None)
        scan_time=datetime.now(UTC); scan_kst=scan_time.astimezone(KST)
        status=st.status('업비트 원화마켓을 확인하고 있습니다...',expanded=True)
        try:
            names=get_market_universe(); codes=list(names)
            initial_tickers={}
            for i in range(0,len(codes),100):
                batch=api_get('/ticker',{'markets':','.join(codes[i:i+100])})
                initial_tickers.update({x['market']:x for x in batch})
            status.write(f'원화마켓 {len(codes)}개 · 주봉 최대 160개 조회 · 현재가 수신 {len(initial_tickers)}개')
            results=[]; errors=[]; progress=st.progress(0)
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures={pool.submit(scan_one,m,n,initial_tickers.get(m),scan_time):m for m,n in names.items()}
                for i,f in enumerate(as_completed(futures),1):
                    m=futures[f]
                    try: results.append(f.result())
                    except Exception as exc: errors.append({'마켓':m,'오류':str(exc)[:180]})
                    progress.progress(i/max(len(futures),1),text=f'검색 {i}/{len(futures)} · 오류 {len(errors)}')
            # Search-time price is refreshed for all successfully analyzed markets before reporting.
            final_tickers={}
            for i in range(0,len(codes),100):
                batch=api_get('/ticker',{'markets':','.join(codes[i:i+100])})
                final_tickers.update({x['market']:x for x in batch})
            for x in results:
                t=final_tickers.get(x['market'])
                if t:
                    x['price']=float(t['trade_price']); x['change24']=float(t.get('signed_change_rate',0))*100
                    x['trade_value']=float(t.get('acc_trade_price_24h',0))
                    last=x['rows'][-1]
                    last_start=parse_utc(last['candle_date_time_utc'])
                    if last_start+timedelta(days=7)>datetime.now(UTC):
                        last['trade_price']=x['price']
                        last['high_price']=max(float(last['high_price']),x['price'])
                        last['low_price']=min(float(last['low_price']),x['price'])
                    refreshed=analyze_weekly(x['rows'],x['price'])
                    for key,value in refreshed.items(): x[key]=value
            missing=sorted(set(codes)-set(final_tickers))
            complete=(len(results)==len(codes) and not errors and not missing)
            status.update(label='전체 검색 완료' if complete else '부분 검색 · 누락/오류 확인 필요',state='complete' if complete else 'error',expanded=not complete)
            st.session_state['weekly_scan']={'results':results,'errors':errors,'missing':missing,'market_count':len(codes),
                'requested_at':scan_kst.strftime('%Y-%m-%d %H:%M:%S KST'),
                'price_at':datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S KST'),'complete':complete}
        except Exception as exc:
            status.update(label='검색 실패',state='error'); st.error(f'검색 실패: {exc}')
    data=st.session_state.get('weekly_scan')
    if not data: return
    st.subheader('조회 기준 및 데이터 검증')
    st.write(f"검색 시작: **{data['requested_at']}** · 현재가 최종 조회: **{data['price_at']}**")
    st.write(f"KRW 마켓 {data['market_count']}개 · 분석 성공 {len(data['results'])}개 · 오류 {len(data['errors'])}개 · 최종 현재가 누락 {len(data['missing'])}개")
    if not data['complete']: st.error('전체 종목 검색이 완전하지 않습니다. 누락/오류가 있는 상태이므로 전체 검색 완료로 간주하지 않습니다.')
    a=[x for x in data['results'] if x.get('type_a')]; b=[x for x in data['results'] if x.get('type_b')]
    for title,items in [('A형 · 바닥 상승 초기형',a),('B형 · 바닥 탈출 진행형',b)]:
        items.sort(key=lambda x:(x['score'],x['trade_value']),reverse=True)
        st.subheader(f'{title} · {len(items)}개')
        if not items: st.info('현재 조건을 충족하는 종목이 없습니다.')
        for x in items[:top_n]:
            with st.expander(f"{x['name']} ({x['market']}) · {price_text(x['price'])}원 · 점수 {x['score']}/100",expanded=False):
                c1,c2,c3,c4=st.columns(4)
                c1.metric('주봉 RSI(14)',f"{x['rsi']:.2f}" if x['rsi'] is not None else '-')
                c2.metric('장기 하락폭',f"{x['decline_pct']:.1f}%")
                c3.metric('최근 8주 변동폭',f"{x['base8_range']:.1f}%")
                c4.metric('RSI 상태','상승 중' if x['rsi_rising'] else '상승 미확인')
                st.caption(f"바닥 지지: {'유지' if x['floor_hold'] else '미확인'} · RSI 신호선 상향: {'예' if x['rsi_cross_signal'] else '아니오'} · 최근 3주 HA 양봉 {x['ha_green_3']}개 · MA20 기울기 {x['ma20_slope_pct']:.2f}%" if x['ma20_slope_pct'] is not None else 'MA 기울기 계산 데이터 부족')
                st.caption('차트의 최신 주봉은 진행 중일 수 있으며 RSI·가격·고저가는 주중 변동 가능한 잠정값입니다.')
                render_weekly_chart(x)
    with st.expander('전체 분석 결과표'):
        table=[]
        for x in data['results']:
            table.append({'종목':x['name'],'마켓':x['market'],'현재가':x['price'],'점수':x['score'],
                'A형':'O' if x['type_a'] else '-','B형':'O' if x['type_b'] else '-',
                '주봉 RSI':round(x['rsi'],2) if x['rsi'] is not None else None,
                'RSI 상승':'O' if x['rsi_rising'] else '-','장기 하락폭(%)':round(x['decline_pct'],2),
                '최근 8주 변동폭(%)':round(x['base8_range'],2),'바닥 지지':'O' if x['floor_hold'] else '-'})
        st.dataframe(pd.DataFrame(table).sort_values('점수',ascending=False),use_container_width=True,hide_index=True)
    if data['errors']:
        with st.expander('API 오류·분석 누락 종목'):
            st.dataframe(pd.DataFrame(data['errors']),use_container_width=True,hide_index=True)
    if data['missing']: st.warning('최종 현재가 누락: '+', '.join(data['missing']))

if __name__=='__main__':
    main()
