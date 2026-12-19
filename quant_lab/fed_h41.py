"""美联储 H.4.1 整包（Data Download Program）：FRED WALCL 的备用源。

WALCL = 美联储总资产（扣除合并抵销），周三值，百万美元；H.4.1 序列代码 RESPPA_N.WW。
整包是 SDMX XML（约 9 MB），免费、不需要密钥。
"""
from __future__ import annotations

import io
import os
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd

URL = "https://www.federalreserve.gov/datadownload/Output.aspx?rel=H41&filetype=zip"
CODES = {"WALCL": "RESPPA_N.WW"}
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
        raise KeyError(f"{series_id} 不在 H.4.1 备用表里")
    import requests

    ua = os.environ.get("SEC_USER_AGENT") or "Mozilla/5.0 (research; quant_lab)"
    r = requests.get(URL, headers={"User-Agent": ua}, timeout=120)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    name = next(n for n in z.namelist() if n.endswith("_data.xml"))
    s = parse_xml(z.read(name), CODES[series_id]).rename(series_id)
    if s.empty:
        raise ValueError(f"H.4.1 整包里没有 {CODES[series_id]}")
    return s.loc[start:] if start else s
