"""MATH03: causal exponential-weight probability pooling, research only."""
import math

def online_pool(rows, eta=0.5, half_life=None):
    """Rows: (prediction_time, outcome_available_time, probabilities, outcome).
    Times are comparable numeric timestamps. Outcomes become usable only at
    later prediction times strictly greater than their availability time.
    All experts must be present; no implicit imputation or live trading.
    """
    if not math.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be finite and positive")
    if half_life is not None and (not math.isfinite(half_life) or half_life <= 0):
        raise ValueError('half_life must be finite and positive')
    decay = 1.0 if half_life is None else math.exp(-math.log(2)/half_life)
    rows = list(rows)
    if not rows:
        return []
    n = len(rows[0][2])
    if n == 0:
        raise ValueError("no experts")
    previous = -math.inf
    for t, a, ps, y in rows:
        if not (math.isfinite(t) and math.isfinite(a) and previous < t <= a):
            raise ValueError("invalid time order")
        if len(ps) != n or any(not math.isfinite(p) or not 0 <= p <= 1 for p in ps):
            raise ValueError("invalid probabilities")
        if y not in (0, 1):
            raise ValueError("binary outcomes required")
        previous = t
    pending = []
    logw = [0.0] * n
    output = []
    for t, a, ps, y in rows:
        remaining = []
        # Apply newly available labels in availability order, stable on ties.
        for available, old_ps, old_y in sorted(pending, key=lambda row: row[0]):
            if available < t:
                logw = [decay * w - eta * (p-old_y)**2 for w,p in zip(logw,old_ps)]
                m = max(logw)
                logw = [w-m for w in logw]
            else:
                remaining.append((available, old_ps, old_y))
        pending = remaining
        weights = [math.exp(w) for w in logw]
        total = sum(weights)
        weights = [w/total for w in weights]
        output.append({"time": t, "probability": sum(w*p for w,p in zip(weights,ps)),
                       "weights": weights, "formal_weight": 0})
        pending.append((a, tuple(ps), y))
    return output
