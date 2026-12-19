"""美联储 Data Download Program 整包：FRED 序列的备用源（免费、不需要密钥，SDMX XML）。

WALCL    = 美联储总资产（扣除合并抵销），周三值，百万美元   ← H.4.1 整包，序列 RESPPA_N.WW
DTWEXBGS = 名义广义美元指数（2006-01=100），日频            ← H.10 整包，序列 JRXWTFB_N.B
"""
from __future__ import annotations

import io
import os
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd

URL = "https://www.federalreserve.gov/datadownload/Output.aspx?rel={rel}&filetype=zip"
CODES = {"WALCL": ("H41", "RESPPA_N.WW"), "DTWEXBGS": ("H10", "JRXWTFB_N.B")}
SERIES = set(CODES)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_xml(data: bytes, code: str) -> pd.Series:
    """从 H41_data.xml 取一条序列（Series 的 SERIES_NAME 属性 = code）。"""
    vals: dict[pd.Timestamp, float] = {}
    inside = False
    for event, el in ET.iterparse(io.BytesIO(data), events=("start", "end")):
        name = _local(el.tag)
        if name == "Series":
            if event == "start":
                inside = el.attrib.get("SERIES_NAME") == code
            else:
                if inside:
                    break
                el.clear()
            continue
        if inside and event == "end" and name == "Obs":
            v = pd.to_numeric(el.attrib.get("OBS_VALUE"), errors="coerce")
            if pd.notna(v) and el.attrib.get("OBS_STATUS", "A") != "NA":
                vals[pd.Timestamp(el.attrib["TIME_PERIOD"])] = float(v)
    return pd.Series(vals, dtype=float).sort_index()


def load(series_id: str = "WALCL", start: str | None = None) -> pd.Series:
    if series_id not in SERIES:
        raise KeyError(f"{series_id} 不在美联储备用表里")
    import requests

    ua = os.environ.get("SEC_USER_AGENT") or "Mozilla/5.0 (research; quant_lab)"
    rel, code = CODES[series_id]
    r = requests.get(URL.format(rel=rel), headers={"User-Agent": ua}, timeout=120)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    name = next(n for n in z.namelist() if n.endswith("_data.xml"))
    s = parse_xml(z.read(name), code).rename(series_id)
    if s.empty:
        raise ValueError(f"{rel} 整包里没有 {code}")
    return s.loc[start:] if start else s
