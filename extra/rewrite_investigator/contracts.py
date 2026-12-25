"""Score specification recipes separately from the external oracle and the executed programs."""
from __future__ import annotations
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import ROOT

# A deliberately small transcription. Require the exact recipes before attributing results to tinyspec.
# The reference comes from the adapter. Nothing here executes tinygrad or interprets arbitrary LaTeX.
RECIPES: dict[str,tuple[str,Callable[[float,float],bool]]] = {
    "gt": (r"\op{CmpLt}($B$, $A$)", lambda a,b: b<a),
    "ge": (r"\op{CmpEq}(\op{CmpLt}($A$, $B$),\, $0$)", lambda a,b: (a<b)==0),
    "le": (r"\op{CmpEq}(\op{CmpLt}($B$, $A$),\, $0$)", lambda a,b: (b<a)==0),
    "ne": (r"\op{CmpEq}(\op{CmpEq}($A$, $B$),\, $0$)", lambda a,b: (a==b)==0),
}


def classify(reference: object, specification: object, observed: object) -> str:
    if specification==reference: return "agree" if observed==reference else "implementation_only"
    if observed==specification: return "shared_discrepancy"
    return "specification_only" if observed==reference else "three_way_disagreement"


def audit(cases: list[dict[str,Any]], reverse: dict[str,str], document: Path = ROOT/"spec/tinyspec.tex") -> dict[str,Any]:
    if not document.is_file(): return dict(status="unavailable",reason="Missing tinyspec.tex")
    lines = [s.strip() for s in document.read_text().splitlines()]
    anchors = {}
    for op,(expression,_) in RECIPES.items():
        label = r"\op{Cmp"+op.title()+"}"
        rows = [(n,row.split("&")) for n,row in enumerate(lines,1) if row.split("&")[0].strip()==label]
        if len(rows)!=1 or len(rows[0][1])!=3 or rows[0][1][1].strip()!=expression:
            return dict(status="unavailable",reason=f"Review changed or missing {label} decomposition")
        anchors[op] = rows[0][0]
    primitive = (r"& & \op{CmpLt}, \op{CmpEq}",r"& $[a < b]$, $[a = b]$ \\")
    if list(zip(lines,lines[1:])).count(primitive)!=1:
        return dict(status="unavailable",reason="Review comparison primitive definitions")
    primitives: dict[str,Callable[[float,float],bool]] = {"lt":lambda a,b:a<b, "eq":lambda a,b:a==b}
    evaluate = {**primitives,**{k:f for k,(_,f) in RECIPES.items()}}
    counts: Counter[str] = Counter()
    by_op: dict[str,Counter[str]] = {name:Counter() for name in evaluate}
    comparisons = dict(lanes=0,recipe_vs_reference=0,mask_vs_recipe=0,mask_vs_reference=0,selection_vs_mask=0)
    examples: dict[str,Any] = {}
    for case in cases:
        op = case["op"]
        cast = float if case["source"].startswith("f") else int
        for i,(left,right) in enumerate(case["values"]):
            x,y = cast(left),cast(right)
            for path in ("mask","fused","swapped"):
                answer = evaluate[reverse[op]](y,x) if path=="swapped" else evaluate[op](x,y)
                ref,recipe,actual = case["expected"][i],7 if answer else -3,case[path][i]
                outcome = classify(ref,recipe,actual)
                counts[outcome] += 1
                if path=="mask":
                    by_op[op][outcome] += 1
                    comparisons["lanes"] += 1
                    comparisons["recipe_vs_reference"] += int(recipe!=ref)
                    comparisons["mask_vs_recipe"] += int(actual!=recipe)
                    comparisons["mask_vs_reference"] += int(actual!=ref)
                    comparisons["selection_vs_mask"] += int(case["fused"][i]!=actual)
                if outcome!="agree":
                    examples.setdefault(f"{op}/{path}/{outcome}",dict(case=case["case"],lane=i,operands=[left,right],
                                                                        reference=ref,recipe=recipe,observed=actual))
    return dict(status="scored",recipe_lines=anchors,comparisons=comparisons,all_paths=dict(counts),mask_by_relation=by_op,examples=examples)
