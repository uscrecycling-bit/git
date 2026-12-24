import sys; sys.path[:0]=['.']
from pathlib import Path
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from quant_lab import darkpool_board as db, live_monitor as lm, sip_sessions as ss, alpaca_data as ad
D='2026-12-22'; b=next(iter(ss.session_schedule(D,D).values()))
def one(s):
    ses=lm.session(); out=[]
    for p in db.big_prints(s,b,ses):
        q=db.prior_quote(s,p['time'],ses) or {}
        out.append(dict(代码=s,时间=p['time'].strftime('%H:%M:%S.%f'),价=p['price'],股=p['size'],额=p['notional'],码=''.join(p['conditions']),作废=p['void'],前价=p['prev_price'],bid=q.get('bp'),ask=q.get('ap'),方向=db.ref_side(p['price'],q,p['prev_price'])))
    return out
S=['SPY','QQQ','NVDA','BIL','MU','AMZN','META','IWM','AVGO','PANW','GLD','SGOV','IVE','MSFT','SPCX','GOOGL']
with ThreadPoolExecutor(5) as ex: r=[x for p in ex.map(one,S) for x in p]
o=Path('private/darkpool/核对'); o.mkdir(parents=True,exist_ok=True); pd.DataFrame(r).to_csv(o/f'{D}.csv',index=False); print('行数',len(r))
