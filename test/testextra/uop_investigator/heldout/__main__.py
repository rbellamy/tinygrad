"""Freeze both subjects' inputs before comparing them. Neither campaign gets fault definitions or feedback."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import render_uir
from .faults import suite
from .verify import LIMIT, assess, controls, read

HERE = Path(__file__).resolve().parent
LOCK = HERE/"v2.json"
CORE = "91bb7ed2e3902aceb4439c9d14071fa813d76699"
CONTROL = "7899bf1445d3f0cced73cd7e2561c728225105be"
ENV = dict(DEV="CPU:LLVM",SPEC="1",CHECK_OOB="0",UPAT_COMPILE="1",PYTHONHASHSEED="0",PYTHONDONTWRITEBYTECODE="1",PYTHONPATH="",VIZ="0")
FAMILIES = ("MAX","ADD-MUL","CMPEQ-CMPNE","WHERE","CMPLT-DIV-MOD")
TYPES = ("weakint","int8")
SETTINGS:dict[str,Any] = dict(seeds=[401,809],budget=128,oracle_limit=LIMIT,keep=32,solutions=4,relations=True,transfer=False,
                bundled=False,mutate_replay=False,vocabulary="live-patterns")
Row = dict[str,Any]

def git(root:Path, *args:str) -> str: return subprocess.check_output(["git",*args],cwd=root,text=True).strip()
def sha(data:bytes) -> str: return hashlib.sha256(data).hexdigest()
def encode(data:Row) -> bytes: return json.dumps(data,sort_keys=True,separators=(",",":")).encode()
def save(path:Path, data:Row) -> None:
  with path.open("x") as f: print(json.dumps(data,sort_keys=True,indent=2),file=f)

def protocol() -> Row:
  return dict(version=2,compiler=CORE,control_tree=CONTROL,environment=ENV,python="3.11",settings=SETTINGS,
              families=list(FAMILIES),types=list(TYPES),controls=controls(),files={p.name:sha(p.read_bytes()) for p in HERE.glob("*.py")})

def verify() -> None:
  if sys.version_info[:2]!=(3,11) or any(os.getenv(k)!=v for k,v in ENV.items()): raise ValueError("use the frozen v2 environment")
  if git(HERE,"rev-parse","HEAD:tinygrad")!=CORE or git(HERE,"status","--porcelain","--",":/tinygrad"): raise ValueError("compiler drift")
  if json.loads(LOCK.read_text())!=protocol(): raise ValueError("v2 changed")

def identity(root:Path) -> Row:
  if git(root,"status","--porcelain") or git(root,"rev-parse","HEAD:tinygrad")!=CORE: raise ValueError("need clean subject and pinned compiler")
  return dict(tree=git(root,"rev-parse","HEAD^{tree}"),tool=git(root,"rev-parse","HEAD:extra/uop_investigator"),lock=sha(LOCK.read_bytes()))

def inputs(report:Row, family:str) -> Row:
  if (report["settings"]!=SETTINGS or report["stage"]!="symbolic" or not report["upat_compile"] or
      report["input_corpus_sha256"]!=sha(b"{}") or report["corpus"]["path"] is not None): raise ValueError("unexpected campaign")
  expected = {f"{i}/{o.name}/{d}" for i,(p,_) in enumerate(sym.patterns) for o in p.op or () if o.name in family.split("-") for d in TYPES}
  groups:Row = {}
  for group in report["groups"].values():
    t = group["target"]
    key = f"{t['index']}/{t['op']}/{t['dtype']}"
    if key in groups or t["stage"]!="symbolic": raise ValueError("duplicate or wrong target")
    runs = group["runs"]
    if set(runs)!=(set() if "unsupported" in group else set(map(str,SETTINGS["seeds"]))): raise ValueError("incomplete runs")
    groups[key] = {}
    for seed,r in runs.items():
      if not len(r["probes"])==len(r["sources"])==len(r["evidence"])<=SETTINGS["budget"] or "replay" in r["sources"]:
        raise ValueError("invalid budget or replay")
      groups[key][seed] = [ev["uir"] for ev in r["evidence"]]
  if groups.keys()!=expected: raise ValueError("incomplete targets")
  return groups

def capture(root:Path, out:Path) -> None:
  source = identity(root)
  out.mkdir()
  hashes = {}
  for family in FAMILIES:
    dst = out/(family+".json")
    args = [sys.executable,"-m","extra.uop_investigator","fuzz","--ops",*family.split("-"),"--dtype",*TYPES,
            *(x for seed in SETTINGS["seeds"] for x in ("--seed",str(seed))),"--budget",str(SETTINGS["budget"]),
            "--oracle-limit",str(LIMIT),"--solutions",str(SETTINGS["solutions"]),"--report",str(dst)]
    with dst.with_suffix(".log").open("x") as log:
      rc = subprocess.run(args,cwd=root,env={**os.environ,**ENV},stdout=log,stderr=subprocess.STDOUT).returncode
    if rc not in (0,1): raise ValueError(f"{family} failed")
    report = json.loads(dst.read_text())
    if report["revision"]!=git(root,"rev-parse","HEAD"): raise ValueError("subject changed")
    hashes[family] = sha(encode(inputs(report,family)))
  if identity(root)!=source: raise ValueError("subject changed")
  save(out/"capture.json",dict(source=source,hashes=hashes))

def load(out:Path) -> tuple[Row,Row]:
  manifest = json.loads((out/"capture.json").read_text())
  if manifest["source"]["lock"]!=sha(LOCK.read_bytes()): raise ValueError("wrong protocol")
  data = {}
  for family in FAMILIES:
    groups = inputs(json.loads((out/(family+".json")).read_text()),family)
    if sha(encode(groups))!=manifest["hashes"][family]: raise ValueError("input drift")
    data.update(groups)
  return manifest,data

def score(data:Row) -> Row:
  faults = suite()
  @lru_cache(4096)
  def replay(text:str) -> tuple:
    u = read(text)
    return u,[(f.name,*assess(f,u)) for f in faults if u.op in (sym.patterns[f.index][0].op or ())]
  counts:dict[str,Counter[str]] = {f.name:Counter() for f in faults}
  witnesses:Row = {}
  for key,runs in sorted(data.items()):
    i,op,_ = key.split("/")
    for seed,texts in sorted(runs.items()):
      for j,text in enumerate(texts):
        u,results = replay(text)
        if u.op.name!=op or not sym.patterns[int(i)][0].match(u,{}): raise ValueError("wrong input")
        for name,status,values,bad in results:
          counts[name][status] += 1
          if status=="killed":
            witnesses.setdefault(name,{}).setdefault(seed,dict(target=key,probe=j,input=text,output=render_uir(bad,False),assignment=values))
  return dict(counts=counts,witnesses=witnesses,survivors=sorted(counts.keys()-witnesses.keys()))

def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  sub = p.add_subparsers(dest="command",required=True)
  sub.add_parser("verify")
  cap = sub.add_parser("capture")
  cap.add_argument("subject",type=Path)
  cap.add_argument("out",type=Path)
  pair = sub.add_parser("pair")
  for name in ("control","candidate","out"): pair.add_argument(name,type=Path)
  a = p.parse_args()
  verify()
  if a.command=="capture": capture(a.subject.resolve(),a.out.resolve())
  if a.command=="pair":
    before,x = load(a.control)
    after,y = load(a.candidate)
    if (before["source"]["tree"]!=CONTROL or before!=json.loads((HERE/"control.json").read_text())
        or before["source"]["tool"]==after["source"]["tool"]): raise ValueError("expected frozen control and a distinct candidate")
    b,c = score(x),score(y)
    save(a.out,dict(inputs=[before,after],control=b,candidate=c,lost=sorted(b["witnesses"].keys()-c["witnesses"].keys()),
                    gained=sorted(c["witnesses"].keys()-b["witnesses"].keys())))

if __name__=="__main__": main()
