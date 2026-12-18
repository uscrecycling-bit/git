import numpy as np
import pandas as pd
from quant_lab.bcm_research import features, backtest

def sample():
    c=100+np.sin(np.arange(150)/4)*10+np.arange(150)*.1
    return pd.DataFrame(dict(Open=c,High=c+1,Low=c-1,Close=c,Volume=1000+np.arange(150)))

def test_prefix_invariance():
    x=sample()
    pd.testing.assert_frame_equal(features(x).iloc[:100],features(x.iloc[:100]))

def test_next_open():
    x=sample()
    s=pd.Series(False,index=x.index); s.iloc[70]=True
    t=backtest(x,s)
    assert len(t)==1
    assert t.iloc[0].entry_date=="71"
    assert np.isclose(t.iloc[0].net_return,x.Close.iloc[90]*.999/(x.Open.iloc[71]*1.001)-1)
