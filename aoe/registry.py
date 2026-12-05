"""Load the shared Research Lab registry and AOE capability extension."""
from __future__ import annotations

import json
from pathlib import Path


def load_agents(root: str | Path = ".", *, validator=None) -> tuple[dict, dict]:
    root = Path(root)
    registry = json.loads((root / "shared/research_lab/agents.json").read_text(encoding="utf-8"))
    capabilities = json.loads((root / "shared/aoe/agent_capabilities.json").read_text(encoding="utf-8"))
    if validator is None:
        try:
            from quant_lab.research_lab import validate_agent_registry
        except ImportError as exc:
            raise RuntimeError("AOE requires the Research Lab contract from PR #47") from exc
        validator = validate_agent_registry
    validator(registry)
    ids = {a["agent_id"] for a in registry["agents"]}
    mapped = capabilities.get("agents", {})
    if set(mapped) != ids:
        raise ValueError("AOE capabilities must cover exactly the registered agents")
    for agent_id, item in mapped.items():
        if item.get("adapter") != "repository_pr" or item.get("external_api_enabled") is not False:
            raise ValueError(f"{agent_id}: AOE may only use repository_pr; external API must remain disabled")
        if not isinstance(item.get("capabilities"), list) or not item["capabilities"]:
            raise ValueError(f"{agent_id}: capabilities must be a non-empty list")
    return registry, capabilities

