"""Free citation discovery. No full text, abstracts, or paid APIs."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from .math_store import CATEGORIES

def collect(path, category, fetch, limit=5):
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    seen = {r["doi"] for r in old}
    new = []
    for item in fetch(category):
        doi = str(item.get("DOI","")).strip().lower()
        titles = item.get("title") or []
        if not re.fullmatch(r"10\.\d{4,9}/[^\s]+",doi) or doi in seen or not titles or not isinstance(titles[0],str) or not titles[0].strip():
            continue
        new.append({"doi":doi,"title":titles[0].strip(),"category":category})
        seen.add(doi)
        if len(new)>=limit:
            break
    if new:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(old+new,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        tmp.replace(path)
    return len(new)

TOPIC_QUERIES = {
    "probability": "Bayesian inference probability calibration",
    "statistics": "high dimensional statistics multiple testing",
    "linear_algebra": "covariance matrix factor models",
    "calculus": "numerical derivatives financial sensitivity",
    "time_series": "state space change point financial time series",
    "stochastic_processes": "Hawkes order flow market microstructure",
    "stochastic_calculus": "stochastic differential equations asset pricing",
    "financial_math": "stochastic volatility option pricing",
    "optimization": "robust portfolio optimization",
    "information_theory": "conditional mutual information financial factors",
    "random_matrix": "random matrix covariance estimation",
    "extreme_value": "extreme value copula financial risk",
    "signal_processing": "wavelet Kalman financial time series",
    "statistical_learning": "conformal prediction probability calibration",
    "numerical_analysis": "Monte Carlo option pricing numerical methods",
    "nonlinear_dynamics": "nonlinear financial time series",
    "graph_game": "financial networks market microstructure game theory",
    "optimal_transport": "Wasserstein distributionally robust optimization"
}

def fetch_page(category, cursor="*", recent=False):
    params={"query.bibliographic":TOPIC_QUERIES[category],"rows":100,"select":"DOI,title","filter":"type:journal-article","cursor":cursor}
    if recent:
        params["filter"]+=",from-index-date:"+str(dt.date.today()-dt.timedelta(days=7))
    req=urllib.request.Request("https://api.crossref.org/works?"+urllib.parse.urlencode(params),headers={"User-Agent":"SQRC-math-research/2.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req,timeout=30) as response:
                msg=json.load(response)["message"]
                return msg["items"],msg.get("next-cursor")
        except urllib.error.HTTPError as e:
            if e.code not in (429,500,502,503,504) or attempt==3: raise
            delay=e.headers.get("Retry-After","")
            time.sleep(max(2**attempt, int(delay)) if delay.isdigit() and int(delay)<=120 else 120 if delay else 2**attempt)
        except (urllib.error.URLError,TimeoutError):
            if attempt==3: raise
            time.sleep(2**attempt)

def batch(path, state_path, target=10000, budget=1800, fetcher=fetch_page, pause=time.sleep):
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    count=len(json.loads(path.read_text())) if path.exists() else 0
    recent=count>=target
    remaining=25 if recent else min(budget,target-count)
    added=0
    # One page per category per run, round-robin starting position.
    start=state.get("start",0)%len(CATEGORIES)
    for i in range(len(CATEGORIES)):
        if remaining<=0: break
        category=CATEGORIES[(start+i)%len(CATEGORIES)]
        cursor="*" if recent else state.get(category,"*")
        if cursor is None: continue
        items,next_cursor=fetcher(category,cursor,recent)
        limit=min(remaining,max(1,remaining//(len(CATEGORIES)-i))) if recent else min(remaining,100)
        n=collect(path,category,lambda _:items,limit)
        added+=n
        remaining-=n
        if not recent:
            state[category]=next_cursor if items and next_cursor!=cursor else None
        state["start"]=(start+i+1)%len(CATEGORIES)
        state_path.parent.mkdir(parents=True,exist_ok=True)
        tmp=state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state,indent=2)+"\n")
        tmp.replace(state_path)
        pause(1)
    return added

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--store",type=Path)
    a=p.parse_args()
    print("new citations:",batch(a.output,a.output.with_name("math_collection_state.json")))
    if a.store and a.output.exists():
        from .store import KnowledgeStore
        from .math_store import import_citations
        with KnowledgeStore(a.store) as store:
            print("imported:",import_citations(store.db,json.loads(a.output.read_text(encoding="utf-8"))))
if __name__=="__main__":
    main()
