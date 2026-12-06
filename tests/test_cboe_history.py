import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("ch", Path(__file__).resolve().parents[1] / "scripts" / "cboe_history.py")
ch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ch)


def test_parse_archive_skips_disclaimer():
    txt = "CBOE data disclaimer\nProducts: all\n\nDATE,CALL,PUT,TOTAL,P/C Ratio\n11/1/2006,100,90,190,0.90\n11/2/2006,100,110,210,1.10\n"
    s = ch.parse_archive(txt)
    assert list(s.round(2)) == [0.9, 1.1]
    assert str(s.index[0].date()) == "2006-11-01"


def test_parse_daily():
    html = "<td>TOTAL PUT/CALL RATIO</td><td>0.91</td><td>EQUITY PUT/CALL RATIO</td> <td>.64</td>"
    rec = ch.parse_daily(html)
    assert rec["总P/C"] == 0.91 and rec["股票P/C"] == 0.64
