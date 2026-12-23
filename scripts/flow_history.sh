#!/usr/bin/env bash
# 主力资金长历史的一份（由 flow-history.yml 调用）：补数据 → 每小时推到私库（推得太勤，私库会变大）。日志只写天数，不写行情。
set -uo pipefail
if [ "$(python scripts/alpaca_plan.py)" != plus ]; then echo "不是付费档，本轮不跑"; exit 0; fi
export FLOW_DEST="$PWD/private/flow_history"
mkdir -p "$FLOW_DEST"
if [ -n "${ONLY:-}" ]; then read -r -a list <<< "$ONLY"; else mapfile -t list < <(tail -n +2 data/flow_history_universe.csv | cut -d, -f1); fi
mine=(); for i in "${!list[@]}"; do [ $(( i % 6 )) -eq "$SHARD" ] && mine+=("${list[$i]}"); done
if [ ${#mine[@]} -eq 0 ]; then echo "这一份没有股票"; exit 0; fi
git -C private config user.name "github-actions[bot]"
git -C private config user.email "41898341+github-actions[bot]@users.noreply.github.com"
save() {
  git -C private add --sparse flow_history
  git -C private diff --cached --quiet && return 0
  git -C private commit -qm "主力资金长历史（第 $SHARD 份）"
  for i in 1 2 3 4 5 6 7 8; do
    git -C private pull -q --rebase && git -C private push -q && { echo "已存进私库"; return 0; }
    git -C private rebase --abort 2>/dev/null; sleep $(( i * 4 + SHARD * 2 ))
  done
  echo "::error::没有存进私库"; return 1
}
end=$(( SECONDS + ${HISTORY_MINUTES:-320} * 60 )); bad=0
while [ $SECONDS -lt $end ]; do
  left=$(( (end - SECONDS) / 60 )); export FLOW_BUDGET_MIN=$(( left < 60 ? left : 60 ))
  [ "$FLOW_BUDGET_MIN" -lt 1 ] && break
  python scripts/flow_backfill.py "${mine[@]}" > run.log 2>&1; code=$?
  grep -E "^新增" run.log || tail -5 run.log
  save || exit 1
  [ $code -ne 0 ] && { bad=$(( bad + 1 )); [ $bad -ge 3 ] && exit 1; }
  grep -qE "预算内未运行 0 个" run.log && { echo "这一份补完了"; break; }
done
exit 0
