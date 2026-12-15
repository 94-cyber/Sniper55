#!/usr/bin/env python3
"""Hoa's updown_signal_v2 compute() adapted to REST polling (Dec 14).
Same 15 weighted indicators, trap flip, graded combine. Difference:
no websocket/order-book (book_imbalance=0), prediction locked at candle
open from REST klines instead of ~5s after open via stream.
Combine v2 bucket adjustment + tracker warnings applied on COMBINE score.
Logs files/backlog-v2-script.csv, one_pick per mark. Judges candle
close vs open (script's own scoring)."""
import csv, json, os, sys, urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
CST=ZoneInfo('America/Chicago')
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from combine_v2 import combine_v2
BASE=os.path.dirname(os.path.abspath(__file__))
OUT=os.path.join(BASE,"backlog.csv")
REST="https://api.binance.us/api/v3"
TRAP_SCORE,TRAP_AGREE=70.0,0.90
def fetch(sym,tf):
    import time as _time
    url=f"{REST}/klines?symbol={sym}&interval={tf}&limit=150"
    for _try in range(4):
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"sniper55"})
            with urllib.request.urlopen(req,timeout=20) as r:
                return json.loads(r.read())
        except Exception:
            if _try==3: raise
            _time.sleep(2)
def clamp(x,lo=-1.0,hi=1.0): return max(lo,min(hi,x))
def sgn(x): return 1.0 if x>0 else -1.0 if x<0 else 0.0
def ema(s,n): return s.ewm(span=n,adjust=False).mean()
def true_range(df):
    pc=df["c"].shift()
    return pd.concat([df["h"]-df["l"],(df["h"]-pc).abs(),(df["l"]-pc).abs()],axis=1).max(axis=1)
def supertrend_dir(df,n=10,mult=3.0):
    atr=true_range(df).ewm(alpha=1/n,adjust=False).mean(); hl2=(df["h"]+df["l"])/2
    ub,lb=(hl2+mult*atr).values,(hl2-mult*atr).values; c=df["c"].values
    fub,flb,d=ub.copy(),lb.copy(),1
    for i in range(1,len(c)):
        fub[i]=ub[i] if (ub[i]<fub[i-1] or c[i-1]>fub[i-1]) else fub[i-1]
        flb[i]=lb[i] if (lb[i]>flb[i-1] or c[i-1]<flb[i-1]) else flb[i-1]
        if d==1 and c[i]<flb[i]: d=-1
        elif d==-1 and c[i]>fub[i]: d=1
    return d
def adx_di(df,n=14):
    up,dn=df["h"].diff(),-df["l"].diff()
    pdm=pd.Series(np.where((up>dn)&(up>0),up,0.0),index=df.index)
    mdm=pd.Series(np.where((dn>up)&(dn>0),dn,0.0),index=df.index)
    atr=true_range(df).ewm(alpha=1/n,adjust=False).mean()
    pdi=100*pdm.ewm(alpha=1/n,adjust=False).mean()/atr; mdi=100*mdm.ewm(alpha=1/n,adjust=False).mean()/atr
    dx=100*(pdi-mdi).abs()/(pdi+mdi)
    return pdi.iloc[-1],mdi.iloc[-1],dx.ewm(alpha=1/n,adjust=False).mean().iloc[-1]
def compute(hist,row,el=0.02):
    df=pd.concat([hist,pd.DataFrame([row])],ignore_index=True)
    o,h,l,c,v=row["o"],row["h"],row["l"],row["c"],row["v"]; cs=df["c"]; tw=0.5+1.5*el
    rng=h-l; delta=2*row["tb"]-v; typical=(df["h"]+df["l"]+df["c"])/3
    vwap=(typical*df["v"]).tail(50).sum()/df["v"].tail(50).sum()
    rsi_d=cs.diff(); rs=rsi_d.clip(lower=0).ewm(alpha=1/14,adjust=False).mean()/((-rsi_d.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean())
    rsi=(100-100/(1+rs)).iloc[-1]; macd=ema(cs,12)-ema(cs,26); hist_m=macd-ema(macd,9)
    sma20,sd20=cs.rolling(20).mean(),cs.rolling(20).std()
    lo_b,up_b=(sma20-2*sd20).iloc[-1],(sma20+2*sd20).iloc[-1]
    pctb=(c-lo_b)/(up_b-lo_b) if up_b!=lo_b else 0.5
    ll,hh=df["l"].rolling(14).min(),df["h"].rolling(14).max()
    stk=(100*(cs-ll)/(hh-ll)).rolling(3).mean(); std=stk.rolling(3).mean()
    pdi,mdi,adx=adx_di(df); obv=(np.sign(cs.diff()).fillna(0)*df["v"]).cumsum(); roc=cs.iloc[-1]/cs.iloc[-6]-1
    sig=[("price_vs_open",sgn(c-o),3.0*tw),("range_position",(c-l)/rng*2-1 if rng>0 else 0.0,2.0*tw),
     ("vwap",sgn(c-vwap),1.5),("ema9_21",sgn(ema(cs,9).iloc[-1]-ema(cs,21).iloc[-1]),1.5),
     ("ema50",sgn(c-ema(cs,50).iloc[-1]),1.0),("rsi",clamp((rsi-50)/25),1.0),
     ("macd_hist",(0.5 if hist_m.iloc[-1]>0 else -0.5)+(0.5 if hist_m.iloc[-1]>hist_m.iloc[-2] else -0.5),1.5),
     ("bollinger",clamp((pctb-0.5)*2),1.0),("stochastic",sgn(stk.iloc[-1]-std.iloc[-1]),1.0),
     ("adx_di",sgn(pdi-mdi) if adx>20 else 0.0,1.5),("volume_delta",sgn(delta),2.0*tw),
     ("obv",sgn(obv.iloc[-1]-ema(obv,10).iloc[-1]),1.0),("supertrend",float(supertrend_dir(df)),1.5),
     ("roc5",sgn(roc),1.0),("book_imbalance",0.0,1.5*tw)]
    raw=100*sum(v_*w for _,v_,w in sig)/sum(w for _,_,w in sig); d=sgn(raw)
    voters=[sgn(v_) for _,v_,_ in sig if v_!=0]
    agree=sum(1 for x in voters if x==d)/len(voters) if voters else 0.0
    atr=true_range(df).ewm(alpha=1/14,adjust=False).mean().iloc[-1]
    stretch=abs(c-ema(cs,21).iloc[-1])/atr if atr else 0.0
    exhaustion=sum([(rsi>80) if d>0 else (rsi<20),(pctb>1) if d>0 else (pctb<0),stretch>2.5])
    trap=d!=0 and abs(raw)>=TRAP_SCORE and agree>=TRAP_AGREE and exhaustion>=2
    final=-raw*0.5 if trap else raw
    risk=clamp((abs(raw)-40)/40,0,1)*clamp((agree-0.75)/0.20,0,1)*(exhaustion/3)
    combo=raw*(1-2*risk)
    return raw,final,combo,bool(trap)
FIELDS=["candle_start","symbol","timeframe","price","raw","psych","combine","trap","v2_call","bucket","action","expected_close","judge_at","result_close","result","one_pick","fair_prob","fair_odds","ud_base_est","ud_over_odds","ud_under_odds","backlog_t1","backlog_t1_dir","backlog_t1_odds","backlog_t1_stake","backlog_t1_result","backlog_t1_pnl","backlog_t2","backlog_t2_dir","backlog_t2_odds","backlog_t2_stake","backlog_t2_result","backlog_t2_pnl"]
rows=list(csv.DictReader(open(OUT))) if os.path.exists(OUT) else []
now=datetime.now(CST)
cur={}
for sym in ("BTCUSDT","ETHUSDT"):
    for tf in ("5m","15m"):
        ks=fetch(sym,tf); forming=ks[-1]; closed=ks[:-1]
        hist=pd.DataFrame([[float(k[1]),float(k[2]),float(k[3]),float(k[4]),float(k[5]),float(k[9])] for k in closed],columns=["o","h","l","c","v","tb"])
        row={"o":float(forming[1]),"h":float(forming[2]),"l":float(forming[3]),"c":float(forming[4]),"v":float(forming[5]),"tb":float(forming[9])}
        raw,fin,com,trap=compute(hist,row)
        start=datetime.fromtimestamp(forming[0]/1000,CST)
        cur[(sym,tf)]={"start":start,"price":row["c"],"open":row["o"],"raw":raw,"psych":fin,"combine":com,"trap":trap,"closed":closed,"hist":hist}
        # judge pending rows for this stream from closed candles (close vs open)
        by_start={datetime.fromtimestamp(k[0]/1000,CST).strftime("%Y-%m-%d %H:%M"):(float(k[1]),float(k[4])) for k in closed}
        for r in rows:
            if r["symbol"]==sym and r["timeframe"]==tf and not r["result"] and r["candle_start"] in by_start:
                op,cl=by_start[r["candle_start"]]; r["result_close"]=f"{cl:.2f}"
                actual="UP" if cl>op else "DOWN" if cl<op else "FLAT"
                r["result"]="WIN" if r["v2_call"]==actual else "LOSS"
                if r.get("backlog_t1_dir") and not r.get("backlog_t1_result"):
                    _win=r["backlog_t1_dir"]==actual
                    r["backlog_t1_result"]="WIN" if _win else "LOSS"
                    _stake=float(r.get("backlog_t1_stake") or 0); _odds=float(r.get("backlog_t1_odds") or 0)
                    r["backlog_t1_pnl"]=f"{_stake*(_odds-1) if _win else -_stake:.2f}"
                if r.get("backlog_t2_dir") and not r.get("backlog_t2_result"):
                    _win=r["backlog_t2_dir"]==actual
                    r["backlog_t2_result"]="WIN" if _win else "LOSS"
                    _stake=float(r.get("backlog_t2_stake") or 0); _odds=float(r.get("backlog_t2_odds") or 0)
                    r["backlog_t2_pnl"]=f"{_stake*(_odds-1) if _win else -_stake:.2f}"

# fair odds (Hoa Dec 14 3:50 PM): prob close beats open from live distance, time left, recent 5m volatility
import math as _math
def _sigma5(sym):
    cs=cur[(sym,"5m")]["hist"]["c"].tail(61).values
    rets=[_math.log(cs[i]/cs[i-1]) for i in range(1,len(cs))]
    m=sum(rets)/len(rets)
    return max((_math.sqrt(sum((x-m)**2 for x in rets)/len(rets))),1e-5)
def _fair_p_over(sym,tf):
    d=cur[(sym,tf)]; mins=5 if tf=="5m" else 15
    left=max(0.2,min(mins,(d["start"]+timedelta(minutes=mins)-now).total_seconds()/60))
    z=_math.log(d["price"]/d["open"])/(_sigma5(sym)*_math.sqrt(left/5))
    return 0.5*(1+_math.erf(z/_math.sqrt(2)))
def _fair_call_prob(r):
    po=_fair_p_over(r["symbol"],r["timeframe"])
    return po if r["v2_call"]=="UP" else 1-po
# Underdog conversion (Hoa Dec 14 3:52 PM screenshot): their base sits below Binance open; offsets calibrated from that screenshot, ~5% vig on offered odds
UD_OFFSET={("BTCUSDT","5m"):-0.0011,("BTCUSDT","15m"):-0.0011,("ETHUSDT","5m"):-0.0011,("ETHUSDT","15m"):-0.0011}  # recalibrated Dec 14 8:46 PM: base = open -0.11% both tf
def _ud_est(sym,tf):
    d=cur[(sym,tf)]; base=d["open"]*(1+UD_OFFSET.get((sym,tf),0))
    mins=5 if tf=="5m" else 15
    left=max(0.2,min(mins,(d["start"]+timedelta(minutes=mins)-now).total_seconds()/60))
    z=_math.log(d["price"]/base)/(_sigma5(sym)*_math.sqrt(left/5))
    po=0.5*(1+_math.erf(z/_math.sqrt(2)))
    return base,po,min(12.0,1/(max(po,0.001)*1.05)),min(12.0,1/(max(1-po,0.001)*1.05))  # cap at Underdog-like max ~12x
seen={(r["candle_start"],r["symbol"],r["timeframe"]) for r in rows}
new=[]
for (sym,tf),d in cur.items():
    key=(d["start"].strftime("%Y-%m-%d %H:%M"),sym,tf)
    if key in seen: continue
    call,action,bucket=combine_v2(round(d["combine"]),tf)
    judge=d["start"]+timedelta(minutes=5 if tf=="5m" else 15)
    new.append({"candle_start":key[0],"symbol":sym,"timeframe":tf,"price":f"{d['price']:.2f}",
      "raw":f"{d['raw']:.0f}","psych":f"{d['psych']:.0f}","combine":f"{d['combine']:.0f}","trap":str(d["trap"]),
      "v2_call":call,"bucket":bucket,"action":action,
      "expected_close":f"{d['open']*(1.0005 if call=='UP' else 0.9995):.2f}",
      "judge_at":judge.strftime("%Y-%m-%d %H:%M"),"result_close":"","result":"","one_pick":""})
if new:
    rank={"70-82":5,"10-24":4,"<10":3,"25-49":2}
    # one-pick: bucket rank + script strength (Hoa Dec 14 6:59 PM)
    def _pick_key(x):
        c=abs(int(x["combine"])); raw=int(x["raw"]); psy=int(x["psych"])
        agree=1 if (raw>=0)==(psy>=0) else 0
        return (rank.get(x["bucket"],1), agree, c, x["timeframe"]=="15m")
    max(new,key=_pick_key)["one_pick"]="1"
    for _nr in new:
        _fp=_fair_call_prob(_nr); _nr["fair_prob"]=f"{_fp:.3f}"; _nr["fair_odds"]=f"{1/max(_fp,0.001):.2f}"
        _ub,_upo,_uoo,_uuo=_ud_est(_nr["symbol"],_nr["timeframe"]); _nr["ud_base_est"]=f"{_ub:.2f}"; _nr["ud_over_odds"]=f"{_uoo:.2f}"; _nr["ud_under_odds"]=f"{_uuo:.2f}"
    rows.extend(new)
with open(OUT,"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
TRACKER={("BTCUSDT","5m"):{"extreme":(1,1),"le10":(0,0),"10-25":(2,1),"40-65":(8,3),"pair85":(1,1),"down40":(1,1)},
 ("ETHUSDT","5m"):{"extreme":(1,1),"le10":(1,1),"10-25":(2,1),"40-65":(8,3),"pair85":(1,1),"down40":(0,0)},
 ("BTCUSDT","15m"):{"extreme":(0,0),"le10":(0,0),"10-25":(3,2),"40-65":(1,1),"pair85":(0,0),"down40":(1,0)},
 ("ETHUSDT","15m"):{"extreme":(1,1),"le10":(0,0),"10-25":(2,2),"40-65":(2,1),"pair85":(0,0),"down40":(0,0)}}
judged=[r for r in rows if r["result"] and not r["bucket"].startswith("hidden")]; picks=[r for r in judged if r["one_pick"]=="1"]
pair85=all(cur[(s,"5m")]["combine"]>=85 for s in ("BTCUSDT","ETHUSDT"))
import io as _io; _buf=_io.StringIO(); _real=sys.stdout; sys.stdout=_buf
# combo streaks on top (Hoa Dec 14 10:42 PM)
import collections as _col
_by=_col.defaultdict(list)
for _r in rows: _by[_r["candle_start"]].append(_r)
def _vis(_r): return not _r["bucket"].startswith("hidden")
def _act(_r):
    if _r["result"] not in("WIN","LOSS"): return None
    return _r["v2_call"] if _r["result"]=="WIN" else ("DOWN" if _r["v2_call"]=="UP" else "UP")
_s5=[];_s15=[]
for _t in sorted(_by):
    _cur2=_by[_t]; _v=[_r for _r in _cur2 if _r["timeframe"]=="5m" and _vis(_r)]
    _up=[_r for _r in _v if _r["v2_call"]=="UP"]; _pick=None
    if _up: _pick=(max(_up,key=lambda x:abs(int(x["combine"]))),"UP")
    else:
        _d=[_r for _r in _v if _r["bucket"].startswith("25-49") and _r["v2_call"]=="DOWN"]
        if _d: _pick=(max(_d,key=lambda x:abs(int(x["combine"]))),"UP")
    if _pick and _act(_pick[0]): _s5.append("W" if _act(_pick[0])==_pick[1] else "L")
    elif not _pick: _s5.append("0")
    if int(_t[-2:])%15==0:
        _v=[_r for _r in _cur2 if _r["timeframe"]=="15m" and _vis(_r)]
        _st=[_r for _r in _v if _r["bucket"].startswith(("83-85","93+"))]; _pick=None
        if _st: _r=max(_st,key=lambda x:abs(int(x["combine"]))); _pick=(_r,_r["v2_call"])
        else:
            _d=[_r for _r in _v if _r["v2_call"]=="DOWN"]
            if _d: _pick=(max(_d,key=lambda x:abs(int(x["combine"]))),"DOWN")
        if _pick and _act(_pick[0]): _s15.append("W" if _act(_pick[0])==_pick[1] else "L")
        elif not _pick: _s15.append("0")
for _nm,_sq in (("55+ Sniper 5m streak",_s5),("55+ Sniper 15m streak",_s15)):
    _w=_sq.count("W");_l=_sq.count("L")
    print(f"🥇 **{_nm}:** {' '.join(_sq[-10:])} — {_w}W-{_l}L ({_w/(_w+_l)*100:.0f}%)" if _w+_l else f"🥇 **{_nm}:** —")
print(f"Combine v3 (your script) — {now.strftime('%Y-%m-%d %H:%M')} CST (till 9:00 CST)")
print(f"Backlog mock one-pick: {sum(r['result']=='WIN' for r in picks)}W-{sum(r['result']=='LOSS' for r in picks)}L | all streams {sum(r['result']=='WIN' for r in judged)}W-{sum(r['result']=='LOSS' for r in judged)}L")
for tf in ("5m","15m"):
    st=cur[("BTCUSDT",tf)]["start"]; en=st+timedelta(minutes=5 if tf=="5m" else 15)
    print(f"\n**{tf} ({st.strftime('%H:%M')} CST - {en.strftime('%H:%M')} CST):**")
    for sym in ("BTCUSDT","ETHUSDT"):
        d=cur[(sym,tf)]; name=sym.replace("USDT","")
        _locked=[r for r in rows if r["candle_start"]==d["start"].strftime("%Y-%m-%d %H:%M") and r["symbol"]==sym and r["timeframe"]==tf]
        if _locked:
            _r=_locked[0]; d=dict(d,raw=float(_r["raw"]),psych=float(_r["psych"]),combine=float(_r["combine"]))
        conf=round(d["combine"])
        call,action,bucket=combine_v2(conf,tf)
        if _locked: call,action,bucket=_locked[0]["v2_call"],_locked[0]["action"],_locked[0]["bucket"]
        if bucket.startswith("hidden"): continue  # hide 50-69/10-24 calls (Hoa Dec 14 6:50 PM)
        dot="🔴" if abs(conf)>90 else "🟠" if action=="flip" else "🟢" if bucket in ("70-82","10-24","<10") else "🟡"
        arrow="🔺" if call=="UP" else "🔻"
        print(f"\n{dot} {arrow} **{name} {tf}: {call} ({'OVER' if call=='UP' else 'UNDER'})**")
        print(f"open ${d['open']:,.2f} · live ${d['price']:,.2f} · combine {conf:+d}% {action} ({bucket}) · trend {d['raw']:+.0f}% · psych {d['psych']:+.0f}%")
        warns=[]
        o=cur[(sym,"15m" if tf=="5m" else "5m")]
        if (o["combine"]>=0)!=(d["combine"]>=0): warns.append("TIMEFRAME CONFLICT")
        o2=cur[("ETHUSDT" if sym=="BTCUSDT" else "BTCUSDT",tf)]
        if (o2["combine"]>=0)!=(d["combine"]>=0): warns.append("ASSET DIVERGENCE")
        if conf>90: warns.append("POSSIBLE BULL TRAP — extreme UP, flipped DOWN")
        if conf<-90: warns.append("POSSIBLE BEAR TRAP — extreme DOWN, flipped UP")
        if d["trap"]: warns.append("TRAP WARNING — script trap flip active")
        if 40<=abs(conf)<=65: warns.append("CAUTION zone 40-65%")
        if (d["price"]>d["open"])!=(call=="UP"): warns.append("REVERSAL WATCH — call against candle so far")
        if tf=="5m":
            _q=d["start"].replace(minute=(d["start"].minute//15)*15)
            _seq=[]
            for _i in range(3):
                _t=_q+timedelta(minutes=5*_i)
                _r=[r for r in rows if r["symbol"]==sym and r["timeframe"]=="5m" and r["candle_start"]==_t.strftime("%Y-%m-%d %H:%M")]
                if _r and _r[0]["result"]:
                    _seq.append("UP" if (_r[0]["v2_call"]=="UP")==(_r[0]["result"]=="WIN") else "DOWN")
                elif _t==d["start"]: _seq.append(call+"?")
                else: _seq.append("…")
            _pos=(d["start"].minute%15)//5+1
            _note=f"15M SEQUENCE {_pos}/3: "+" · ".join(f"{i+1}/3 {x}" for i,x in enumerate(_seq))
            if _pos==3 and _seq[0]==_seq[1] and _seq[0] in ("UP","DOWN"):
                _note+=f" → 3/3 SHOULD BE {_seq[0]} (unconfirmed)"
            if _pos==3:
                _two=d["hist"].tail(2)
                if len(_two)==2:
                    _h2,_l1,_l2=_two["h"].iloc[1],_two["l"].iloc[0],_two["l"].iloc[1]
                    _live=d["price"]
                    if _live>_h2: _phase="ABOVE 2ND HIGH — BULLISH MOMENTUM"
                    elif _live<min(_l1,_l2): _phase="BELOW BOTH TRAP LOWS — BREAKDOWN REAL"
                    elif _live>_l2 and _l2>=_l1: _phase="HIGHER LOW, PUSHING UP — REVERSAL GAINING"
                    else: _phase="INSIDE RANGE — UNDECIDED"
                    _note+=f" · 3RD CANDLE: {_phase}"
                _flips=[r for r in rows if r["symbol"]==sym and r["timeframe"]=="5m" and r["action"]=="flip" and r["candle_start"] in ((_q).strftime("%Y-%m-%d %H:%M"),(_q+timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M"))]
                if len(_flips)==2:
                    _dir=_flips[0]["v2_call"]
                    print(f"🪤🪤 **DOUBLE TRAP {sym[:3]}: 1/3 + 2/3 flip {_dir} — 3rd candle decides: above 2nd high/higher low = {_dir} confirmed, below trap lows = breakdown, inside = skip**")
            _qrows=[r for r in rows if r["symbol"]==sym and r["timeframe"]=="5m" and _q.strftime("%Y-%m-%d %H:%M")<=r["candle_start"]<(_q+timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M")]
            _trap_present=d["trap"] or action=="flip" or abs(conf)>90 or any(r["action"]=="flip" or r["trap"]=="True" or abs(int(r["combine"]))>90 for r in _qrows)
            if _trap_present: warns.append(_note)
        print(f"🚨 **WARNING: {'; '.join(warns).upper()}**" if warns else "⚠ warning: none")
        if action=="flip":
            _h=d["hist"]; _last=_h.iloc[-1]; _prior=_h.iloc[:-1]
            _sup=_prior["l"].tail(20).min(); _res=_prior["h"].tail(20).max()
            _lh=_prior["h"].tail(5).max(); _ll=_prior["l"].tail(5).min()
            _vol=_last["v"]>_prior["v"].tail(20).mean()
            if conf<0:
                _checks=[("sweep",_last["l"]<_sup),("reclaim support",_last["c"]>_sup),("break lower high",_last["c"]>_lh),("volume up",bool(_vol))]
            else:
                _checks=[("sweep",_last["h"]>_res),("lose resistance",_last["c"]<_res),("break higher low",_last["c"]<_ll),("volume up",bool(_vol))]
            _score=sum(v for _,v in _checks)
            _verdict="REAL TRAP likely" if _score>=3 else "unconfirmed — wait 15m" if _score==2 else "likely continuation, not trap"
            print(f"🪤 trap check (last closed {tf}) {_score}/4: "+" · ".join(("✅ " if v else "❌ ")+k for k,v in _checks)+f" → **{_verdict}**")
        _same=[r for r in rows if r["result"] and r["bucket"]==bucket and r["v2_call"]==call]
        _w=sum(r["result"]=="WIN" for r in _same)
        _rate=f"{_w}/{len(_same)} ({100*_w/len(_same):.0f}%)" if _same else "no sample"
        _raw="UP" if conf>=0 else "DOWN"
        print(f"📊 tracker: {_raw} {bucket.split()[0]} → {call} — win rate {_rate}")

# --- Tracker v2 (Hoa Dec 14 3:26 AM): no scoring change, tracking only ---
def _color(r):
    c=abs(int(r["combine"]))
    if c>90: return "🔴"
    if r["action"]=="flip": return "🟠"
    if r["bucket"] in ("<10","10-24","70-82"): return "🟢"
    return "🟡"
_judged=[r for r in rows if r["result"]]
pass # tracker block removed Dec 14, stats in backlog
for col in ("🟢","🟡","🟠","🔴"):
    v=[r for r in _judged if _color(r)==col]; roll=v[-20:]
    if v:
        w=sum(r["result"]=="WIN" for r in v); rw=sum(r["result"]=="WIN" for r in roll)
        warn=" ⚠ small sample" if len(v)<10 else " (provisional)" if len(v)<30 else ""
        pass
    else: print(f"{col} no judged calls ⚠")
# four-signal combos at quarter marks, judged when 15m closed
import collections as _c
_marks=_c.defaultdict(list)
for r in rows: _marks[r["candle_start"]].append(r)
_combos=_c.defaultdict(list)
for t,v in _marks.items():
    if len(v)==4 and all(r["result"] for r in v):
        _combos["".join(sorted(_color(r) for r in v))].extend(v)
if _combos:
    ranked=sorted(_combos.items(),key=lambda kv:-(sum(r["result"]=="WIN" for r in kv[1])/len(kv[1])))
    for label,(p,v) in [("best combo",ranked[0]),("avoid",ranked[-1])]:
        w=sum(r["result"]=="WIN" for r in v)
        pass
# yellow-yellow 5m pair, per asset
_yy={"BTCUSDT":[],"ETHUSDT":[]}; _mixed={"BTCUSDT":[],"ETHUSDT":[]}
for t,v in _marks.items():
    five=[r for r in v if r["timeframe"]=="5m" and r["result"]]
    if len(five)==2:
        tgt=_yy if all(_color(r)=="🟡" for r in five) else _mixed
        for r in five: tgt[r["symbol"]].append(r)
for sym in ("BTCUSDT","ETHUSDT"):
    a,b=_yy[sym],_mixed[sym]
    fa=f"{sum(r['result']=='WIN' for r in a)}/{len(a)}" if a else "0/0"
    fb=f"{sum(r['result']=='WIN' for r in b)}/{len(b)}" if b else "0/0"
    pass
# sequence tracker (Hoa Dec 14 4:46 AM): 1/3,2/3 closed directions -> 3/3 outcome
from collections import Counter as _C
_q={}
for r in rows:
    if r["timeframe"]!="5m" or not r["result"]: continue
    _act=r["v2_call"] if r["result"]=="WIN" else ("DOWN" if r["v2_call"]=="UP" else "UP")
    _t=r["candle_start"]; _m=int(_t[14:16])
    _q.setdefault((r["symbol"],_t[:14]+f"{_m//15*15:02d}"),{})[(_m%15)//5]=_act
_pat=_C(); _third=_C()
for _v in _q.values():
    if len(_v)==3:
        _pat[(_v[0],_v[1])]+=1; _third[((_v[0],_v[1]),_v[2])]+=1
for _a,_b in []:  # seq tracker removed from report Dec 14, still in backlog CSV
    _n=_pat.get((_a,_b),0)
    if _a==_b:
        _w=_third.get(((_a,_b),_a),0)
        print(f"🔁 seq 1/3 {_a} · 2/3 {_b} → 3/3 {_a}: {_w}/{_n} ({round(100*_w/_n) if _n else 0}%)"+(" ⚠ small sample" if _n<10 else ""))
    else:
        _u=_third.get(((_a,_b),"UP"),0); _d=_third.get(((_a,_b),"DOWN"),0)
        print(f"🔁 seq 1/3 {_a} · 2/3 {_b} → 3/3 UP {_u}/{_n} · DOWN {_d}/{_n}"+(" ⚠ small sample" if _n<10 else ""))
# recommended play (Hoa Dec 14 4:48 AM): best tracker bucket among current calls, direction agreement
_cur=[r for r in rows if not r["result"]]
# current = latest 5m mark + its 15m quarter
if _cur:
    _latest=max(r["candle_start"] for r in _cur if r["timeframe"]=="5m")
    _q=_latest[:14]+f"{int(_latest[14:16])//15*15:02d}"
    _cur=[r for r in _cur if (r["timeframe"]=="5m" and r["candle_start"]==_latest) or (r["timeframe"]=="15m" and r["candle_start"]==_q)]
    def _rate(r):
        same=[x for x in rows if x["result"] and x["bucket"]==r["bucket"] and x["v2_call"]==r["v2_call"] and not x["bucket"].startswith("hidden")]  # dont log W/L for 50-69/10-24
        return (sum(x["result"]=="WIN" for x in same),len(same))
    _ranked=sorted(_cur,key=lambda r:(-(_rate(r)[0]/_rate(r)[1] if _rate(r)[1]>=3 else 0),-_rate(r)[1]))
    print("\n**Current:** "+" · ".join(f"{_color(r)} {r['symbol'][:3]} {r['timeframe']} {r['v2_call']} {_rate(r)[0]}/{_rate(r)[1]}" for r in sorted([r for r in _cur if not r["bucket"].startswith("hidden")],key=lambda r:(r["timeframe"]!="5m",r["symbol"]))))
    _dirs=[r["v2_call"] for r in _cur]; _maj=max(set(_dirs),key=_dirs.count)
    _best=_ranked[0] if _dirs.count(_maj)==2 else next((r for r in _ranked if r["v2_call"]==_maj),_ranked[0])
    _w,_n=_rate(_best)
    _cols=[_color(r) for r in _cur]
    _rev=sum(1 for r in _cur if ((cur[(r["symbol"],r["timeframe"])]["price"]<cur[(r["symbol"],r["timeframe"])]["open"]) if _maj=="UP" else (cur[(r["symbol"],r["timeframe"])]["price"]>cur[(r["symbol"],r["timeframe"])]["open"])))
    _against=_rev>=2
    _rev_maj=sum(1 for r in _cur if r["v2_call"]==_maj and ((cur[(r["symbol"],r["timeframe"])]["price"]<cur[(r["symbol"],r["timeframe"])]["open"]) if _maj=="UP" else (cur[(r["symbol"],r["timeframe"])]["price"]>cur[(r["symbol"],r["timeframe"])]["open"])))
    _minority=[r for r in _ranked if r["v2_call"]!=_maj]
    _rec=None; _rec_dir=None; _rec_fade=False; _trk=None; _rev_dir=None; _rev_row=None; _rev_rate=0
    if _dirs.count(_maj)>=3 and _rev_maj>=2 and _minority:
        _best=_minority[0]; _w,_n=_rate(_best); _rec=_best; _rec_dir=_best["v2_call"]
        pass  # recommended removed from report (Hoa Dec 14 6:41 PM)
    elif _dirs.count(_maj)==4 and _against and int(_latest[14:16])%15!=10:
        _fade="DOWN" if _maj=="UP" else "UP"; _rec_dir=_fade; _rec_fade=True
        pass  # recommended removed from report (Hoa Dec 14 6:41 PM)
    elif _dirs.count(_maj)==4 and _against and int(_latest[14:16])%15==10:
        pass  # recommended removed from report (Hoa Dec 14 6:41 PM)
    else:
        _rec=_best if _n>=3 and _w/_n>0.5 else None; _rec_dir=_best["v2_call"] if _rec else None
        pass  # recommended removed from report (Hoa Dec 14 6:41 PM)
    _tcands=[(_rate(r)[0]/_rate(r)[1],_rate(r)[1],r) for r in _cur if _rate(r)[1]>=3]
    if _tcands:
        _tr,_tn,_tbest=max(_tcands,key=lambda x:(x[0],x[1])); _tw=_rate(_tbest)[0]
        _excl=_tbest["bucket"].startswith("hidden")
        _trk=_tbest if _tr>0.5 and not _excl else None
        if _excl:
            print(f"📊 **tracker play: SKIP** — bucket {_tbest['bucket'].split()[0]} not played")
        else:
            print(f"📊 **tracker play: {_color(_tbest)} {_tbest['symbol'][:3]} {_tbest['timeframe']} {_tbest['v2_call']}** — tracker {_tw}/{_tn} ({round(100*_tr)}%)" if _tr>0.5 else f"📊 **tracker play: SKIP** — best tracker {_tw}/{_tn} ({round(100*_tr)}%) too weak")
    else:
        print("📊 **tracker play: SKIP** — no bucket with n>=3")
    _rev_cands=[]
    for r in _cur:
        _w2,_n2=_rate(r)
        if _n2>=3 and (_n2-_w2)/_n2>0.5: _rev_cands.append(((_n2-_w2)/_n2,_n2,r,_n2-_w2))
    if _rev_cands:
        _rr,_rn,_rbest,_rw=max(_rev_cands,key=lambda x:(x[0],x[1]))
        _rdir="DOWN" if _rbest["v2_call"]=="UP" else "UP"; _rev_dir=_rdir; _rev_row=_rbest; _rev_rate=_rr
        _trap_note="\n⚠ be careful: bear trap — still likely to go UP" if _rbest["v2_call"]=="UP" and "exhaustion" in _rbest["bucket"] else "\n⚠ be careful: bull trap — still likely to go DOWN" if _rbest["v2_call"]=="DOWN" and "exhaustion" in _rbest["bucket"] else ""
        print(f"🔄 **reverse suggestion: {_color(_rbest)} {_rbest['symbol'][:3]} {_rbest['timeframe']} {_rdir}** — reverse tracker {_rw}/{_rn} ({round(100*_rr)}%)"+_trap_note)

    # recommended v2 (Hoa Dec 14 6:55 PM): combine of one-pick + reverse + tracker,
    # majority vote (2 of 3), not all three. 50-69/10-24 votes ignored.
    _ops=[r for r in rows if r["one_pick"]=="1"]
    _op=[max(_ops,key=lambda r:r["candle_start"])] if _ops else []
    _o=_op[0] if _op else None
    _o_excl=_o is not None and _o["bucket"].startswith("hidden")
    _votes=[]
    if _o is not None and not _o_excl: _votes.append(("one-pick",_o,_o["v2_call"]))
    if _trk is not None: _votes.append(("tracker",_trk,_trk["v2_call"]))
    if _rev_dir and _rev_row is not None and not _rev_row["bucket"].startswith("hidden"): _votes.append(("reverse",_rev_row,_rev_dir))
    _dirs=[v[2] for v in _votes]
    _maj_dir=max(set(_dirs),key=_dirs.count) if _dirs else None
    _maj_n=_dirs.count(_maj_dir) if _maj_dir else 0
    _star=None; _star_dir=None
    if _maj_n>=2:
        _win=[v for v in _votes if v[2]==_maj_dir]
        _star=_win[0][1]; _star_dir=_maj_dir
        _who="+".join(v[0] for v in _win)
        pass  # recommended v2 removed (Hoa Dec 14 7:04 PM)
    else:
        pass  # recommended v2 removed
    _same=_star is not None and _o is not None and _star["symbol"]==_o["symbol"] and _star["timeframe"]==_o["timeframe"] and _star_dir==_o["v2_call"]
    if _op:
        if _o_excl:
            print(f"🎲 **backlog one-pick: SKIP** — bucket {_o['bucket'].split()[0]} not played · backlog {sum(r['result']=='WIN' for r in picks)}W-{sum(r['result']=='LOSS' for r in picks)}L")
        else:
            print(f"🎲 **backlog one-pick: {_color(_o)} {_o['symbol'][:3]} {_o['timeframe']} {_o['v2_call']}** — bucket {_o['bucket']} · backlog {sum(r['result']=='WIN' for r in picks)}W-{sum(r['result']=='LOSS' for r in picks)}L")

    # best combos per timeframe (Hoa Dec 14 7:03 PM)
    _vis=[r for r in _cur if not r["bucket"].startswith("hidden")]
    _c5=[r for r in _vis if r["timeframe"]=="5m" and r["v2_call"]=="UP"]
    if _c5:
        _r=max(_c5,key=lambda r:abs(int(r["combine"])))
        print(f"🥇 **55+ Sniper 5m: {_color(_r)} {_r['symbol'][:3]} 5m UP ({int(_r['combine']):+d}%)** — UP-only 5m (60% today)")
    else:
        _f5=[r for r in _vis if r["timeframe"]=="5m" and r["bucket"].startswith("25-49")]
        if _f5:
            _r=max(_f5,key=lambda r:abs(int(r["combine"])))
            print(f"🥇 **55+ Sniper 5m: {_color(_r)} {_r['symbol'][:3]} 5m UP ({int(_r['combine']):+d}%)** — fade 25-49 DOWN (55% today)")
        else:
            print("🥇 **55+ Sniper 5m: SKIP** — no UP call, no 25-49 to fade")
    _combo15=None; _combo15_dir=None
    _c15=[r for r in _vis if r["timeframe"]=="15m" and r["bucket"].startswith("hidden")]
    if _c15:
        _r=max(_c15,key=lambda r:abs(int(r["combine"]))); _combo15=_r; _combo15_dir=_r["v2_call"]
        print(f"🥇 **55+ Sniper 15m: {_color(_r)} {_r['symbol'][:3]} 15m {_r['v2_call']} ({int(_r['combine']):+d}%)** — 83-85 follow / 93+ flip")
    else:
        _d15=[r for r in _vis if r["timeframe"]=="15m" and r["v2_call"]=="DOWN"]
        if _d15:
            _r=max(_d15,key=lambda r:abs(int(r["combine"]))); _combo15=_r; _combo15_dir="DOWN"
            print(f"🥇 **55+ Sniper 15m: {_color(_r)} {_r['symbol'][:3]} 15m DOWN ({int(_r['combine']):+d}%)** — DOWN-only 15m (61% today)")
        else:
            print("🥇 **55+ Sniper 15m: SKIP** — no 83-85/93+, no DOWN call")

    # 💎 best reversal chance (Hoa Dec 14 9:49 PM): reverse direction, fair prob vs implied edge
    _ho=None
    for _r in _cur:
        _ub,_upo,_uoo,_uuo=_ud_est(_r["symbol"],_r["timeframe"])
        _rev="DOWN" if _r["v2_call"]=="UP" else "UP"
        _odds=_uoo if _rev=="UP" else _uuo
        _fair=(1-_upo) if _rev=="DOWN" else _upo
        _edge=_fair-1/_odds
        if _fair>=0.35 and 2<=_odds<=5 and ( _ho is None or _edge>_ho[4]): _ho=(_r,_rev,_odds,_fair,_edge)
    _h2=None
    for _r in _cur:
        _ub,_upo,_uoo,_uuo=_ud_est(_r["symbol"],_r["timeframe"])
        _rev="DOWN" if _r["v2_call"]=="UP" else "UP"
        _odds=_uoo if _rev=="UP" else _uuo
        _fair=(1-_upo) if _rev=="DOWN" else _upo
    # Hoa Dec 14 9:02 PM: wait 20s into candle before betting, use odds at that moment
    if now.minute%5==0 and now.second<20:
        import time as _time; _time.sleep(20-now.second)
        for (_sym,_tf),_d in cur.items():
            try:
                _k=fetch(_sym,_tf)[-1]; _d["price"]=float(_k[4])
            except Exception: pass
    # backlog_t1 mock bet (Hoa Dec 14 3:58 PM): odds stay in backlog, no odds text in report.
    # Strategy: $10 on ⭐ play / $5 on 🎯-only when est Underdog odds are not a secure trap and tracker rate beats implied; else $2 reversal only at est odds >=5x with tracker edge; else SKIP.
    _t1_existing=[r for r in rows if r.get("backlog_t1") and r["backlog_t1"]!="SKIP" and not r.get("backlog_t1_result")]
    _t1_new=False
    if _t1_existing and _t1_existing[-1]["candle_start"]>=_q:
        _t1r=_t1_existing[-1]
    else:
        _bet=None
        if _combo15 is not None:
            _ub,_upo,_uoo,_uuo=_ud_est(_combo15["symbol"],_combo15["timeframe"])
            _odds=_uoo if _combo15_dir=="UP" else _uuo
            if _odds>=1.25:
                _bet=(_combo15,_combo15_dir,_odds,10)
        if _bet is None and _rev_row is not None:
            _ub,_upo,_uoo,_uuo=_ud_est(_rev_row["symbol"],_rev_row["timeframe"])
            _odds=_uoo if _rev_dir=="UP" else _uuo
            if _odds>=5 and _rev_rate>=1/_odds+0.03:
                _bet=(_rev_row,_rev_dir,_odds,2)
        if _bet is not None:
            _brow,_bdir,_bodds,_bstake=_bet
            _brow["backlog_t1"]=f"{_brow['symbol'][:3]} {_brow['timeframe']} {_bdir} ${_bstake}"
            _brow["backlog_t1_dir"]=_bdir; _brow["backlog_t1_odds"]=f"{_bodds:.2f}"; _brow["backlog_t1_stake"]=str(_bstake)
            _t1r=_brow; _t1_new=True
        else:
            _t1r=_op[0] if _op else _cur[0]
            _t1r["backlog_t1"]="SKIP"
        with open(OUT,"w",newline="") as _f:
            _w=csv.DictWriter(_f,fieldnames=FIELDS,extrasaction="ignore"); _w.writeheader()
            for _r in rows: _w.writerow({k:_r.get(k,"") for k in FIELDS})
    _pnl=sum(float(r["backlog_t1_pnl"]) for r in rows if r.get("backlog_t1_pnl"))
    _t1w=sum(1 for r in rows if r.get("backlog_t1_result")=="WIN"); _t1l=sum(1 for r in rows if r.get("backlog_t1_result")=="LOSS")
    # backlog_t2 (Hoa Dec 14 7:48 PM): majority-4 fade on 15m, $5
    _t2_existing=[r for r in rows if r.get("backlog_t2") and r["backlog_t2"]!="SKIP" and not r.get("backlog_t2_result")]
    if _t2_existing and _t2_existing[-1]["candle_start"]>=_q:
        _t2r=_t2_existing[-1]
    else:
        _dirs4=[r["v2_call"] for r in _cur]; _maj4=max(set(_dirs4),key=_dirs4.count) if _dirs4 else None
        _vis15=[r for r in _cur if r["timeframe"]=="15m" and not r["bucket"].startswith("hidden")]
        _t2r=None
        if _maj4 and _dirs4.count(_maj4)>=3 and _vis15:
            _r=_vis15[0]; _dir="DOWN" if _maj4=="UP" else "UP"
            _ub,_upo,_uoo,_uuo=_ud_est(_r["symbol"],_r["timeframe"])
            _odds=_uoo if _dir=="UP" else _uuo
            if _odds>=1.25:
                _r["backlog_t2"]=f"{_r['symbol'][:3]} 15m {_dir} $5"; _r["backlog_t2_dir"]=_dir
                _r["backlog_t2_odds"]=f"{_odds:.2f}"; _r["backlog_t2_stake"]="5"; _t2r=_r
        if _t2r is None:
            _t2r=_op[0] if _op else _cur[0]; _t2r["backlog_t2"]="SKIP"
        with open(OUT,"w",newline="") as _f:
            _w=csv.DictWriter(_f,fieldnames=FIELDS,extrasaction="ignore"); _w.writeheader()
            for _r in rows: _w.writerow({k:_r.get(k,"") for k in FIELDS})
    _pnl2=sum(float(r["backlog_t2_pnl"]) for r in rows if r.get("backlog_t2_pnl"))
    if _t1_new:
        _at_start = now.minute%5==0
        _icon = "🚨"  # Hoa Dec 14 11:07 PM: report first, new bet separate after
        print(f"{_icon} **NEW BET PLACED: {_t1r['backlog_t1']} @ {_t1r['backlog_t1_odds']}x** — {now:%I:%M}:20 CST")

sys.stdout=_real
_lines=_buf.getvalue().splitlines()
_plays=[l for l in _lines if l.startswith("hidden")]
_order={"⭐":0,"🎯":1,"🔥":1.5,"💰":1.6,"💎":1.7,"📊":2,"🔄":3,"⚠":4,"🎲":5,"🧾":6}
_plays.sort(key=lambda l:-1 if "NEW BET" in l else _order.get(l[:1],9))
_rest=[l for l in _lines if l not in _plays]
_newbet=[l for l in _rest if l.startswith("🚨 **NEW BET")]
_rest=[l for l in _rest if l not in _newbet]
print("\n".join(_rest+[""]+_plays+_newbet))
