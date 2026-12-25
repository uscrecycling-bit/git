"""AME/SKB citation discovery only; no abstracts, full text, or model updates."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request

TOPICS = ("conditional mutual information", "Bayesian model averaging",
          "hidden Markov model finance", "Hawkes process finance",
          "realized volatility", "random matrix covariance",
          "conformal prediction time series", "financial extreme value theory")

def normalize(item, topic):
    doi = str(item.get("DOI", "")).strip().lower()
    if not re.fullmatch(r"10\.\d{4,9}/[^\s]+", doi):
        return None
    titles = item.get("title") or []
    if not titles or not isinstance(titles[0], str):
        return None
    return {"doi": doi, "url": "https://doi.org/" + doi,
            "title": titles[0], "topic": topic,
            "source": "Crossref", "review_status": "needs_human_review",
            "formal_weight": 0}

def collect(path, today, fetch):
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    seen = {r["doi"] for r in old}
    topic = TOPICS[today.toordinal() % len(TOPICS)]
    new = []
    for item in fetch(topic):
        row = normalize(item, topic)
        if row and row["doi"] not in seen:
            seen.add(row["doi"])
            new.append(row)
            if len(new) == 5:
                break
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(old + new, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    return len(new)

def fetch(topic):
    query = urllib.parse.urlencode({"query.bibliographic": topic, "rows": 30,
                                    "select": "DOI,title"})
    req = urllib.request.Request("https://api.crossref.org/works?" + query,
                                 headers={"User-Agent": "SQRC-math-citation-research/1.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)["message"]["items"]

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print("new citation candidates:", collect(args.output, dt.date.today(), fetch))
