"""Per-run API budget. External model-provider calls remain disabled at $0."""
from dataclasses import dataclass


@dataclass
class BudgetManager:
    max_github_requests: int = 20
    external_api_usd: float = 0.0
    github_requests: int = 0

    def consume_github_request(self) -> None:
        if self.github_requests >= self.max_github_requests:
            raise RuntimeError("AOE GitHub API request budget exceeded")
        self.github_requests += 1

    def authorize_external_call(self, estimated_usd: float) -> None:
        if estimated_usd < 0:
            raise ValueError("estimated cost cannot be negative")
        if self.external_api_usd <= 0 or estimated_usd > self.external_api_usd:
            raise PermissionError("external AI calls are disabled: no provider budget is authorized")

    def snapshot(self) -> dict:
        return {"github_requests": self.github_requests, "max_github_requests": self.max_github_requests,
                "external_api_usd": self.external_api_usd, "external_calls_enabled": False}

