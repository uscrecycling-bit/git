"""Apply a state-machine-approved scoring-weight transition; no trading actions."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simons_evolution.weight_registry import apply_pending_transition  # noqa: E402


def main() -> int:
    action = apply_pending_transition(
        state_path=ROOT / "data/simons/upgrade_state.json",
        policy_path=ROOT / "data/simons/auto_upgrade.json",
        weights_path=ROOT / "data/simons/weights.json",
        registry_path=ROOT / "data/simons/weights_registry.json",
        history_dir=ROOT / "data/simons/weights_history",
    )
    print(f"SEE weight action: {action}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
