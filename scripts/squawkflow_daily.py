"""Personal-only daily market analytics from the documented SquawkFlow API.

No intraday flow, individual option prints, or dark-pool data. No signal weight.
Cache locally outside the repository; never publish or use commercially.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = "https://api.squawkflow.com/api/v1/"
ENDPOINTS = {
    "spx_gex": "gex/spx",
    "vix_term": "vix/term-structure",
    **{f"max_pain_{s.lower()}": f"options/max-pain/{s}" for s in ("SPX", "SPY", "QQQ", "IWM")},
}
ATTRIBUTION = "Data: SquawkFlow (https://squawkflow.com). Personal, non-commercial use."
PRODUCTION_WEIGHT = 0.0
DEFAULT_CACHE = Path.home() / ".cache" / "sqrc" / "squawkflow"


def utcnow():
    return datetime.now(timezone.utc)


def is_fresh(payload, now):
    try:
        next_update = datetime.fromisoformat(payload["meta"]["next_update"].replace("Z", "+00:00"))
        return payload.get("success") is True and isinstance(payload.get("data"), dict) and next_update > now
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def fetch(name: str, cache: Path = DEFAULT_CACHE, *, personal_use: bool = False):
    if not personal_use:
        raise PermissionError("SquawkFlow API is restricted to personal, non-commercial use.")
    if name not in ENDPOINTS:
        raise ValueError("Unsupported daily endpoint")
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    file = cache / (name + ".json")
    if file.exists():
        try:
            old = json.loads(file.read_text(encoding="utf-8"))
            if is_fresh(old, utcnow()):
                return old
        except (OSError, ValueError):
            pass
    # No retry on an error: respect the provider's daily quota and access rules.
    request = Request(BASE + ENDPOINTS[name], headers={"Accept": "application/json", "User-Agent":"SQRC-personal-daily-verification/1.0"})
    with urlopen(request, timeout=15) as response:
        payload = json.load(response)
    if not is_fresh(payload, utcnow()):
        raise ValueError("Invalid or expired API envelope")
    if not payload["meta"].get("source_url") or not payload["meta"].get("attribution"):
        raise ValueError("Missing provenance")
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temp.chmod(0o600)
    temp.replace(file)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--personal-use", action="store_true", help="Confirm non-commercial personal use only")
    parser.add_argument("endpoint", choices=sorted(ENDPOINTS))
    args = parser.parse_args()
    if not args.personal_use:
        parser.error("--personal-use is required")
    try:
        result = fetch(args.endpoint, personal_use=True)
    except HTTPError as e:
        print(f"SquawkFlow HTTP {e.code}; not retrying", file=sys.stderr)
        return 1
    except (OSError, ValueError) as e:
        print(f"SquawkFlow unavailable: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"source": ATTRIBUTION, "production_weight": PRODUCTION_WEIGHT,
                      "api_response": result}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
