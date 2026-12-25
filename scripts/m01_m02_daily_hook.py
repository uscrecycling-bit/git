"""接入现有每日报告流程：由 scripts/daily_full_report.py 同级调用，不新建调度。
用法：python -m scripts.m01_m02_daily_hook [kline_dir flow_dir out_dir]"""
import sys
from quant_lab.m01_m02_report import automation_entry, _clean
import json
if __name__ == "__main__":
    r = automation_entry(*(sys.argv[1:4] or ["data/kline","data/flow","reports/m01-m02"]))
    print(json.dumps(_clean({"algo":r["meta"]["algo_version"],
        "freshness":r["meta"].get("freshness"),
        "breadth_date":r.get("m01_breadth_date")}),ensure_ascii=False))
