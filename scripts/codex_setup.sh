#!/usr/bin/env bash
# Codex 云环境的 setup script：这一阶段有网络、能读到 Secrets。
# 在 Codex → Environments → Setup script 里填：bash scripts/codex_setup.sh
set -e
pip install -q -r requirements.txt
pip install -q pytest
# APCA_API_KEY_ID / APCA_API_SECRET_KEY 由用户在 Codex 环境的 Secrets 里填写；没有就自动用雅虎
python scripts/prefetch_prices.py data_cache/prices.pkl 2005-01-01 || echo "[setup] 预取失败，agent 阶段需开网络或改用小样本"
