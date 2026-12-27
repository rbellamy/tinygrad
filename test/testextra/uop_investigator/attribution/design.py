"""Precommitted design. Each bit varies one mechanism on the same scalar investigator."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
from ..bench.__main__ import CORE, ENV, LOCK, digest, git, protocol
from ..bench.score import FAMILIES, PREFS, Row, inventory

HERE = Path(__file__).resolve().parent
CONTROL = "3b61c8ca77d0942385f558a74ca596a7bdbff0c4"
TOOL = "106d8586c79f2fe3aa629eddd5250134d798b82e"
V1 = "e890e297edb63c34fc162d4c60aa222a6e48a75bc42fbc336ede1ec284c1f8da"
FACTORS = dict(S="4 structural solutions vs 1",V="live out-of-family vocabulary",C="correlated projection",
               B="machine-width literal expansion",G="guided vs uniform local search",R="replay retained seed 19 vs discard")
TRAIN,SEEDS,BUDGET = 19,(137,251),32
CELLS = tuple(f"{i:06b}" for i in range(64))
METRICS = "called replace equal decline checked_unit kills failures".split()
COUNTS = "probes attempts projected replay mutation topologies unique_uir cpu".split()
PLAN = HERE/"study.json"

def design() -> Row:
  return dict(control=CONTROL,tool=TOOL,compiler=CORE,v1=V1,environment=ENV,python="3.11",
              order="".join(FACTORS),factors=FACTORS,cells=len(CELLS),seeds=list(SEEDS),budget=BUDGET,limit=256,keep=32,
              train=dict(seed=TRAIN,arm="111110",budget=BUDGET),preferences=list(PREFS),inventory={f:sorted(inventory(f)) for f in FAMILIES},
              outcomes=METRICS,counts=COUNTS,primary="checked_unit",effects="mean paired on minus off, pairwise difference of differences",
              pooling="union across seeds after same-run adjacency, also report seeds separately",
              files={name:digest(HERE/name) for name in ("design.py","capture.py","score.py","effects.py")})

def verify() -> None:
  if json.loads(PLAN.read_text())!=design(): raise ValueError("study changed")
  if digest(LOCK)!=V1 or json.loads(LOCK.read_text())!=protocol(): raise ValueError("v1 drift")
  if sys.version_info[:2]!=(3,11) or any(os.getenv(k)!=v for k,v in ENV.items()): raise ValueError("use the study environment")
  for path,tree in [("tinygrad",CORE),("extra/uop_investigator",TOOL)]:
    if git(HERE,"rev-parse","HEAD:"+path)!=tree or git(HERE,"status","--porcelain","--",":/"+path): raise ValueError(path+" drift")
