"""Replay the original 64 + 4 capture jobs against the frozen scheduling candidate. Run from its checkout."""
from __future__ import annotations
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CANDIDATE = "868cfaa83cdc5f3edbe757e8481adbb1095cb27d"
STUDY = "b6af6abb6f21b30cbe0fa78688bd86cf60953a58159acf1062254d9d67a6c7ee"

def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("out",type=Path)
  p.add_argument("-j",type=int,default=6)
  a = p.parse_args()
  root = Path.cwd()
  sys.path.insert(0,str(root))
  from test.testextra.uop_investigator.attribution import capture, crosscheck, design
  from test.testextra.uop_investigator.bench.__main__ import ENV, digest, identity, save, verify
  from extra.uop_investigator.vocabulary import Corpus
  verify()
  subject = identity(root)
  if subject["tree"]!=CANDIDATE or subject["benchmark"]!=design.V1: raise ValueError("wrong candidate or benchmark")
  if digest(design.PLAN)!=STUDY or json.loads(design.PLAN.read_text())!=design.design(): raise ValueError("study drift")
  if sys.version_info[:2]!=(3,11) or any(os.getenv(k)!=v for k,v in ENV.items()): raise ValueError("use the pinned environment")
  a.out.mkdir()
  for name,worker in (("attribution",capture.measure),("crosscheck",crosscheck.measure)):
    expected = json.loads((design.HERE.parent/f"coverage-{name}.json").read_text())["manifest"]
    out = a.out/name
    out.mkdir()
    prior = Corpus(out/"prior.json")
    if name=="attribution":
      for family in design.FAMILIES: prior.data.update(capture.run(family,"111110",{},(design.TRAIN,))[1])
      prior.save()
      if digest(prior.file)!=expected["prior"]: raise ValueError("seed 19 corpus drift")
      order = expected["order"]
    else:
      if digest(Path(crosscheck.__file__))!=expected["script"]: raise ValueError("crosscheck drift")
      save(prior.file,dict(version=1,targets={}))
      order = list(crosscheck.ARMS)
    jobs = [(out,c,digest(prior.file)) for c in order]
    cells = {}
    with ProcessPoolExecutor(a.j,max_tasks_per_child=1) as pool:
      for c,row in pool.map(worker,jobs):
        if identity(root)!=subject: raise ValueError("checkout changed during capture")
        cells[c] = row
        print(name,len(cells),c,row["sha256"]==expected["cells"][c]["sha256"],flush=True)
    if identity(root)!=subject: raise ValueError("checkout changed during capture")
    save(out/"manifest.json",dict(study=STUDY,subject=subject,python=sys.version,workers=a.j,prior=digest(prior.file),order=order,cells=cells))
    if {c:r["sha256"] for c,r in cells.items()}!={c:r["sha256"] for c,r in expected["cells"].items()}:
      raise ValueError(f"{name} inputs changed, compare outcomes independently")

if __name__=="__main__": main()
