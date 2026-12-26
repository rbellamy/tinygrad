"""Capture in a clean subject checkout. Score with this checkout's frozen benchmark."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .faults import suite
from .replay import controls
from .score import BUDGET, FAMILIES, LIMIT, PREFS, SEEDS, SETTINGS, Row, aggregate, groups, inventory, score

HERE = Path(__file__).resolve().parent
LOCK = HERE/"v1.json"
ENV = dict(DEV="CPU:LLVM",SPEC="1",CHECK_OOB="0",UPAT_COMPILE="1",PYTHONHASHSEED="0",PYTHONDONTWRITEBYTECODE="1",PYTHONPATH="",VIZ="0")
CORE = "91bb7ed2e3902aceb4439c9d14071fa813d76699"

def git(root:Path, *args:str) -> str: return subprocess.check_output(["git",*args],cwd=root,text=True).strip()
def digest(file:Path) -> str: return hashlib.sha256(file.read_bytes()).hexdigest()
def save(path:Path, obj:Row) -> None:
  with path.open("x") as f: print(json.dumps(obj,sort_keys=True,indent=2),file=f)

def protocol() -> Row:
  return dict(version=1,core=CORE,files={p.name:digest(p) for p in HERE.glob("*.py")},environment=ENV,settings=SETTINGS,
              targets={f:inventory(f) for f in FAMILIES},preferences=list(PREFS),mutants=[f.name for f in suite()])

def verify() -> None:
  if json.loads(LOCK.read_text())!=protocol(): raise ValueError("frozen benchmark changed")
  if git(HERE,"rev-parse","HEAD:tinygrad")!=CORE or git(HERE,"status","--porcelain","--",":/tinygrad"):
    raise ValueError("compiler drift in evaluator")
  if any(os.getenv(k)!=ENV[k] for k in ("SPEC","CHECK_OOB","UPAT_COMPILE","PYTHONHASHSEED","DEV")):
    raise ValueError("use the pinned environment in v1.json")
  controls()

def identity(root:Path) -> Row:
  if git(root,"status","--porcelain") or git(root,"rev-parse","HEAD:tinygrad")!=CORE:
    raise ValueError("use a clean subject checkout with the frozen compiler")
  return dict(revision=git(root,"rev-parse","HEAD"),tree=git(root,"rev-parse","HEAD^{tree}"),
              tool=git(root,"rev-parse","HEAD:extra/uop_investigator"),benchmark=digest(LOCK),python=sys.version)

def capture(arg:tuple[Path,Path,str]) -> Row:
  root,out,family = arg
  dst = out/(family+".json")
  args = [sys.executable,"-m","extra.uop_investigator","fuzz","--ops",*family.split("-"),"--dtype",*PREFS,
          *(x for seed in SEEDS for x in ("--seed",str(seed))),"--budget",str(BUDGET),"--oracle-limit",str(LIMIT),
          "--solutions",str(SETTINGS["solutions"]),"--report",str(dst)]
  with dst.with_suffix(".log").open("x") as log:
    proc = subprocess.run(args,cwd=root,env={**os.environ,**ENV},stdout=log,stderr=subprocess.STDOUT,check=False)
  if proc.returncode not in (0,1) or not dst.exists(): raise RuntimeError(f"capture failed, see {family}.log")
  data = json.loads(dst.read_text())
  groups(data,family)
  if data["revision"]!=git(root,"rev-parse","HEAD"): raise ValueError("unidentified subject")
  if proc.returncode and not any(data["summary"]["counts"][k] for k in ("dispatch_errors","discrepancies")):
    raise ValueError("unexpected campaign exit")
  print(f"captured {family} in {out}",flush=True)
  return dict(sha256=digest(dst),exit=proc.returncode)

def evaluate(arg:tuple[Path,str,str]) -> Row:
  out,family,expected = arg
  src = out/(family+".json")
  if digest(src)!=expected: raise ValueError("report changed")
  part = score(json.loads(src.read_text()),family)
  print(f"scored {family} in {out}",flush=True)
  return part

# Never imported into the evaluator or generator. Check the independently found witnesses against the subject's own checker afterwards.
CONFIRM = """
import json,sys
from extra.uop_investigator.oracle import compare
from extra.uop_investigator.rules import Trace
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import parse_uir
labels=json.load(sys.stdin)
results={}
for k,w in labels.items():
 u=parse_uir(w["uir"])
 if k.startswith("order/"):
  ids=list(range(len(sym.patterns)))
  a,b=w["before"],w["after"]
  ids[a],ids[b]=ids[b],ids[a]
  results[k]=Trace(sym,range(len(ids))).dispatch(u)["winner"]==a and Trace(sym,ids).dispatch(u)["winner"]==b
 else:
  results[k]=compare(u,parse_uir(w["output"]),int(sys.argv[1]))["status"]=="mismatch"
print(json.dumps(results))
"""

def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode",choices=("capture","score"))
  parser.add_argument("subject",type=Path)
  parser.add_argument("output",type=Path)
  parser.add_argument("--jobs",type=int,default=2)
  args = parser.parse_args()
  verify()
  root,out = args.subject.resolve(),args.output.resolve()
  source = identity(root)
  manifest = out/"capture.json"
  with ProcessPoolExecutor(args.jobs) as pool:
    if args.mode=="capture":
      out.mkdir(parents=True,exist_ok=False)
      files = dict(zip(FAMILIES,pool.map(capture,((root,out,f) for f in FAMILIES)),strict=True))
      if source!=identity(root): raise ValueError("source changed during generation")
      save(manifest,dict(source=source,reports=files))
      return
    recorded = json.loads(manifest.read_text())
    if source!=recorded["source"]: raise ValueError("wrong subject or protocol")
    reports = recorded["reports"]
    parts = list(pool.map(evaluate,((out,f,reports[f]["sha256"]) for f in FAMILIES)))
  result = aggregate(parts)
  result["subject_confirmed"] = json.loads(subprocess.check_output([sys.executable,"-c",CONFIRM,str(LIMIT)],text=True,cwd=root,
                                          env={**os.environ,**ENV},input=json.dumps(result["kills"])))
  result["cohorts"] = {f:p["counts"] for f,p in zip(FAMILIES,parts)}
  result["source"] = source
  save(out/"result.json",result)

if __name__=="__main__": main()
