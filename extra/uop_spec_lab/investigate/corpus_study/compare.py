"""Fixed inputs for all three seeds. Use a fresh output directory and a separate process for --restart."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from ..corpus import Corpus
from .run import run
from .seed import TIERS, seed

# A later campaign cannot teach an earlier one. Only the explicit restart consumes learned cases.
ARMS = {"cold":("empty",False),"raw":("raw",False),"bounded":("bounded",False),"census":("census",False),
        "bounded_shared":("bounded",True),"full":("census",True),"restart":("learned",True)}


def measure(folder: Path, restart: bool) -> None:
    folder.mkdir(exist_ok=True,parents=True)
    if not restart:
        if any(folder.iterdir()): raise ValueError("use a fresh output folder")
        counts = {}
        for tier in TIERS:
            corpus = Corpus(folder/f"{tier}.json")
            counts[tier] = seed(corpus,tier)
            corpus.save()
        (folder/"imports.json").write_text(json.dumps(counts,indent=2)+"\n")
    for arm,(initial,shared) in ARMS.items():
        if (arm=="restart")!=restart: continue
        src = folder/f"{initial}.json"
        dst = folder/("learned.json" if arm=="full" else f"{arm}.next")
        if initial!="empty": dst.write_bytes(src.read_bytes())
        corpus = Corpus(dst)
        data = run(corpus,shared)
        if any(r["errors"] for g in data["groups"].values() for r in g["runs"].values()): raise RuntimeError(arm)
        if arm not in ("full","restart"): dst.unlink()
        if arm=="restart": dst.rename(folder/"continued.json")
        out = folder/f"{arm}-runs.json"
        out.write_text(json.dumps(data,separators=(",",":"))+"\n")
        print(arm,hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--restart",action="store_true")
    opts = cli.parse_args()
    measure(opts.folder,opts.restart)
