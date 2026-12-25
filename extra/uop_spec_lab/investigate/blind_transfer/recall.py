"""Re-curate the frozen WHERE training observations without dispatch, then replay in a fresh process."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from ..corpus import Corpus, Curator, contrast_cover, unique
from .repeat import collect, extended
from .run import BUDGET, HERE, TRAIN


def retain(root: Path, expanded: bool) -> None:
    method = "expanded" if expanded else "related"
    db = Corpus(root/f"{method}-corpus.json")
    if db.original is not None: raise FileExistsError(db.file)
    old = json.loads((HERE/f"followup/{method}-train.json").read_text())
    assert old["training"] and old["budget"]==BUDGET
    for key,g in old["groups"].items():
        assert list(g["runs"])==[str(TRAIN)]
        s,_ = extended(int(key.split("/")[0]),expanded)
        assert g["axes"]==[len(a.values) for a in s.axes]
        result = g["runs"][str(TRAIN)]
        curator = Curator()
        origin = f"relations/{TRAIN}/{method}"
        curator.observe(s,result,origin)
        prior = contrast_cover(s,result,origin)
        assert len(unique(prior))<=BUDGET//4
        db.data[key] = curator.select(prior,limit=BUDGET//4,importing=True)
    db.save()


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("retain","replay"))
    cli.add_argument("folder",type=Path)
    args = cli.parse_args()
    for expand in (False,True):
        if args.phase=="retain":
            retain(args.folder,expand)
        else:
            report = collect("learned_expanded" if expand else "learned",args.folder,False)
            report["arm"] = "covered_expanded" if expand else "covered"
            with (args.folder/(report["arm"]+".json")).open("x") as f: f.write(json.dumps(report,separators=(",",":"))+"\n")
