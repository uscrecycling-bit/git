"""#53 的加长版：起点从 2013 提前到 2010（SEC XBRL 能覆盖的最早时期），其余规则与 32_long_horizon 完全相同。"""
import os
import runpy
from pathlib import Path

os.environ["LH_START"] = "2010-01-01"
runpy.run_path(str(Path(__file__).with_name("32_long_horizon.py")), run_name="__main__")
