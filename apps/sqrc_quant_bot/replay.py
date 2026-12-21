"""Historical Turtle state replay for research; never generates or submits orders."""
from __future__ import annotations

from typing import Any

import pandas as pd


def replay_turtle_states(history: pd.DataFrame, system: str = "S1", min_history: int = 60) -> list[dict[str, Any]]:
    from quant_lab.turtle import replay

    system = system.upper()
    if system not in {"S1", "S2"}:
        raise ValueError("system must be S1 or S2")
    rows: list[dict[str, Any]] = []
    prior = None
    # Expanding-window calls preserve the original Turtle implementation and avoid future bars.
    for end in range(min_history, len(history) + 1):
        state = replay(history.iloc[:end], system=system)
        event = state.get("event")
        date = str(state.get("date", history.index[end - 1]))
        fingerprint = (date, event, state.get("units"), state.get("stop"))
        if event and fingerprint != prior:
            rows.append({"date": date, "system": system, "event": event,
                         "close": state.get("close"), "units": state.get("units"),
                         "stop": state.get("stop"), "entry_high": state.get("entry_high"),
                         "exit_low": state.get("exit_low"), "mode": "offline historical state replay; no fills/orders"})
        prior = fingerprint
    return rows

