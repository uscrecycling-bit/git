"""Free citation discovery. No full text, abstracts, or paid APIs."""
import argparse
import datetime as dt
import json
from pathlib import Path
import re
import urllib.parse
import urllib.request
from .math_store import CATEGORIES

def collect(path, category, fetch):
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
        if len(new)==5:
            break
    if new:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(old+new,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        tmp.replace(path)
    return len(new)

def fetch(category):
    query=urllib.parse.urlencode({"query.bibliographic":category.replace("_"," ")+" mathematics quantitative finance","rows":40,"select":"DOI,title"})
    req=urllib.request.Request("https://api.crossref.org/works?"+query,headers={"User-Agent":"SQRC-math-research/1.0"})
    with urllib.request.urlopen(req,timeout=30) as response:
        return json.load(response)["message"]["items"]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--store",type=Path)
    a=p.parse_args()
    print("new citations:",collect(a.output,CATEGORIES[dt.date.today().toordinal()%len(CATEGORIES)],fetch))
    if a.store and a.output.exists():
        from .store import KnowledgeStore
        from .math_store import import_citations
        with KnowledgeStore(a.store) as store:
            print("imported:",import_citations(store.db,json.loads(a.output.read_text(encoding="utf-8"))))
if __name__=="__main__":
    main()
