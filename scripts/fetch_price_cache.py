"""下载「行情数据中心」生成的日线面板，给没有密钥的环境离线训练、回测用。

数据由 .github/workflows/price-data.yml 每个交易日收盘后用 Alpaca 密钥生成，
发布在仓库 Release「data-prices」，不需要任何密钥就能下载。

用法：
    python scripts/fetch_price_cache.py            # 下载两份到 data_cache/
    python scripts/fetch_price_cache.py alpaca     # 只下 Alpaca 单源（2016 起）
    python scripts/fetch_price_cache.py spliced    # 只下 Alpaca+雅虎衔接（2005 起）
    python scripts/fetch_price_cache.py features   # 全部股票派生特征（恐惧贪婪、短/中/长趋势、OBV、CMF…，近 3 年）
    python scripts/fetch_price_cache.py finra      # 全部股票 FINRA 暗池卖空量（近约 400 个交易日）
    python scripts/fetch_price_cache.py fundamentals  # 全部股票 PIT 基本面（SEC，按申报日）
    python scripts/fetch_price_cache.py options_unified  # 四路期权派生摘要合一（仅 Release 资产）

下载后按提示设置环境变量，例如：
    export PRICE_CACHE=data_cache/prices_alpaca.pkl PRICE_SOURCE=alpaca
    python examples/35_buffett_fear.py

两份的区别：需要 Alpaca 单源的检验（35、37 等）用 alpaca；需要 2016 年以前历史的
（39 等，用 alpaca_spliced）用 spliced。缓存里有来源标记，用错会直接报错，不会混用。

另有内部用法 --manifest <目录> <清单路径>：由工作流调用，生成 data/prices_manifest.json。
"""
import gzip
import hashlib
import json
import os
import shutil
import sys
import urllib.request

REPO = os.getenv("PRICE_REPO", "uscrecycling-bit/git")
TAG = "data-prices"
FILES = {"alpaca": "prices_alpaca.pkl", "spliced": "prices_spliced.pkl"}
SOURCE = {"alpaca": "alpaca", "spliced": "alpaca_spliced"}
# 全部股票的派生数据（scripts/build_stock_data.py 生成；parquet，不压缩包装）
PARQUET = {"features": "stock_features.parquet", "finra": "finra_short.parquet", "ats": "darkpool_ats.parquet",
           "options": "options_daily.parquet", "options_feat": "options_feat.parquet", "options_unified": "options_unified.parquet",
           "flow": "flow_daily.parquet", "dp_levels": "darkpool_levels.parquet", "occ": "occ_oi.parquet", "fundamentals": "fundamentals_pit.parquet"}
OUT_DIR = "data_cache"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _parquet_entry(path: str, name: str) -> dict:
    import pandas as pd
    import pyarrow.parquet as pq

    cols = pq.read_schema(path).names
    dcol = next(c for c in ("date", "filed", "week") if c in cols)
    x = pd.read_parquet(path, columns=[dcol, "ticker"])
    return {"file": name, "first_session": str(pd.Timestamp(x[dcol].min()).date()),
            "last_session": str(pd.Timestamp(x[dcol].max()).date()), "tickers": int(x["ticker"].nunique()),
            "rows": int(len(x)), "sha256_unzipped": _sha256(path)}


def add_to_manifest(folder: str, manifest_path: str) -> None:
    """只更新 folder 里有的 parquet 条目，保留清单里其他条目（基本面等单独工作流用）。"""
    m = json.load(open(manifest_path, encoding="utf-8")) if os.path.exists(manifest_path) else {"files": {}}
    for key, name in PARQUET.items():
        path = os.path.join(folder, name)
        if os.path.exists(path):
            m.setdefault("files", {})[key] = _parquet_entry(path, name)
    m.setdefault("release", f"https://github.com/{REPO}/releases/tag/{TAG}")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(m["files"], ensure_ascii=False, indent=2)[:2000])


def write_manifest(folder: str, manifest_path: str) -> None:
    import pandas as pd

    entries = {}
    for key, name in FILES.items():
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            continue
        cached = pd.read_pickle(path)
        meta = cached.get("metadata", {})
        close = cached["prices"]["Close"]
        entries[key] = {
            "file": name + ".gz",
            "source": meta.get("source"),
            "first_session": str(close.index.min().date()),
            "last_session": str(close.index.max().date()),
            "tickers": int(close.shape[1]),
            "sessions": int(close.shape[0]),
            "sha256_unzipped": _sha256(path),
        }
    for key, name in PARQUET.items():
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            continue
        entries[key] = _parquet_entry(path, name)
    if os.path.exists(manifest_path):  # 保留别的工作流写的条目（如基本面）
        for k, v in json.load(open(manifest_path, encoding="utf-8")).get("files", {}).items():
            entries.setdefault(k, v)
    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"release": f"https://github.com/{REPO}/releases/tag/{TAG}", "files": entries},
                  f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(entries, ensure_ascii=False, indent=2))


def download_parquet(key: str) -> str:
    name = PARQUET[key]
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, name)
    print(f"[下载] {url}")
    with urllib.request.urlopen(url) as resp, open(out_path, "wb") as f:
        shutil.copyfileobj(resp, f)
    return out_path


def download(key: str) -> str:
    if key in PARQUET:
        return download_parquet(key)
    name = FILES[key]
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}.gz"
    os.makedirs(OUT_DIR, exist_ok=True)
    gz_path = os.path.join(OUT_DIR, name + ".gz")
    out_path = os.path.join(OUT_DIR, name)
    print(f"[下载] {url}")
    with urllib.request.urlopen(url) as resp, open(gz_path, "wb") as f:
        shutil.copyfileobj(resp, f)
    with gzip.open(gz_path, "rb") as src, open(out_path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    os.remove(gz_path)

    manifest = "data/prices_manifest.json"
    if os.path.exists(manifest):
        expected = json.load(open(manifest, encoding="utf-8")).get("files", {}).get(key, {})
        want = expected.get("sha256_unzipped")
        if want and _sha256(out_path) != want:
            print(f"[提示] {name} 的校验和与仓库清单不同：清单可能还没拉到最新（git pull），或附件刚更新。")
        elif want:
            print(f"[校验] 一致，数据到 {expected.get('last_session')}，{expected.get('tickers')} 只")
    return out_path


def main(argv: list[str]) -> None:
    if argv[:1] == ["--manifest"]:
        write_manifest(argv[1], argv[2])
        return
    if argv[:1] == ["--manifest-add"]:
        add_to_manifest(argv[1], argv[2])
        return
    keys = argv or list(FILES)
    for key in keys:
        if key not in FILES and key not in PARQUET:
            raise SystemExit(f"未知选项 {key}，可选：{', '.join(list(FILES) + list(PARQUET))}")
        path = download(key)
        if key in FILES:
            print(f"  export PRICE_CACHE={path} PRICE_SOURCE={SOURCE[key]}")
        else:
            print(f"  pd.read_parquet('{path}')")


if __name__ == "__main__":
    main(sys.argv[1:])
