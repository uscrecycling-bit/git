"""Explicit read-only data provider selection; Schwab never selected by default."""
from __future__ import annotations
from typing import Any

def select_market_data_provider(*, schwab=None, fallback=None, prefer_schwab=False) -> dict[str, Any]:
    """Return provider and status without hiding which source supplied a snapshot."""
    if prefer_schwab and schwab is not None:
        state=schwab.status
        if state.get("authorized") and state.get("license_verified"):
            return {"provider":"schwab","fallback_used":False,"status":state}
        reason="schwab_not_authorized_or_license_unverified"
    else:
        reason="schwab_not_selected"
    if fallback is None:
        return {"provider":None,"fallback_used":False,"status":"unavailable","reason":reason}
    return {"provider":"existing_fallback","fallback_used":True,"fallback_name":getattr(fallback,"name","alpaca_or_yahoo"),"status":"selected","reason":reason,"source_attribution_required":True}
