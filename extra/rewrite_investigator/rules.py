"""Generate bounded scalar witnesses from live UPats, then score a saved plan at one root dispatch."""
from __future__ import annotations
import argparse, inspect, json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tinygrad import UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import AxisType, GroupOp, Ops, PatternMatcher, UPat, graph_rewrite
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.uir import render_uir
from . import SELECTABLE, read_uir, source
from .domains import arity

BITWISE = {Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR}
# Values for unconstrained constants, including small boundaries and priority collisions. Also try constant wildcard leaves.
PROFILES = ((0,1), (1,1), (2,1), (3,1), (3,0), (7,3), (15,2), (1,0))
Row = dict[str, Any]
Address = tuple[int, ...]
Action = Literal["replace","decline","identity","skipped","error"]


def action(trace: Row, index: int) -> Action:
    statuses = {status for i,status in trace["calls"] if i==index}
    return "replace" if "replace" in statuses else "identity" if "identity" in statuses else "decline" if "decline" in statuses else "skipped"


def select(pm: PatternMatcher, ops: set[Ops]) -> list[int]:
    return [i for i,(p,_) in enumerate(pm.patterns) if p.op and set(p.op)<=ops]


def hint(p: UPat) -> DType | None:
    if p.match_dtype: return p.match_dtype[0]
    if p.op and p.op[0] in GroupOp.Comparison: return dtypes.bool
    if p.strict_length and p.op != (Ops.CAST,):
        children = p.src[0][1:] if p.op==(Ops.WHERE,) else p.src[0]
        return next((t for child in children if (t:=hint(child)) is not None),None)
    return None


def param(i: int, dtype: DType) -> UOp:
    return UOp.variable(f"v{i}",0,15) if dtype == dtypes.weakint else UOp.param(i,dtype,())


def at(root: UOp, path: Address) -> UOp:
    for j in path: root = root.src[j]
    return root


def replace_at(node: UOp, path: Address, new: UOp) -> UOp:
    if not path: return new
    return node.replace(src=tuple(replace_at(c,path[1:],new) if j==path[0] else c for j,c in enumerate(node.src)))


@dataclass(frozen=True)
class Candidate:
    root: UOp
    expect: bool
    reason: str


def construct(pattern: UPat, op: Ops, dtype: DType, profile: int, reverse: bool, *, prefer: DType | None=None) -> Iterator[Candidate]:
    """Choose one derivation. Repeated pattern names share a UOp, but mutations edit a single occurrence."""
    names: dict[str,UOp] = {}
    edits: list[tuple[Address,str,UOp]] = []
    values = iter(PROFILES[profile])
    slots = iter(range(100))
    def build(p: UPat, dt: DType, path: Address) -> UOp:
        # Use one extent for a RANGE whose pattern accepts a repeated source.
        if p.op==(Ops.RANGE,) and p.src and not p.strict_length and not p.is_any and not p.required_len:
            end = build(next(iter(p.src[0])),dtypes.weakint,path+(0,))
            r = UOp.range(end,next(slots),AxisType.LOOP)
            if p.name: names[p.name] = r
            return r
        if p.is_any or (p.src is not None and not p.strict_length): raise ValueError("unsupported alternative or variable arity")
        if p.match_dtype: dt = prefer if prefer is not None and prefer in p.match_dtype else p.match_dtype[0]
        if p.name and p.name in names:
            edits.append((path,"unbind",param(100,dt)))
            return names[p.name]
        kind = op if not path else p.op[0] if p.op else None
        if kind is None:
            if p.arg is not None or p.src is not None: raise ValueError("constrained wildcard")
            node = UOp.const(1,dt) if profile==len(PROFILES)-1 else param(next(slots),dt)
        elif kind is Ops.CONST:
            # Strong integers are represented by CAST(CONST). A bare literal can share a strong operand's operation.
            value = p.arg if p.arg is not None else next(values,1)
            node = UOp.const(dt.const(value))
            edits.append((path,"nonconstant",param(100,dt)))
            if dt != node.dtype: edits.append((path,"cast",UOp.const(value,dt)))
            if isinstance(p.arg,(int,bool)): edits.append((path,"literal",UOp.const(dt.const(int(p.arg)^1))))
        else:
            if kind is not Ops.CAST and kind not in GroupOp.ALU: raise ValueError(f"unsupported {kind.name}")
            if p.arg is not None: raise ValueError("unsupported operator argument")
            if p.src is None:
                n = 1 if kind is Ops.CAST else arity(kind)
                src = tuple(param(i,dt) for i in range(n))
                if profile==1: src = (src[0],)*n
                if profile in (2,3): src = (*src[:-1],UOp.const(profile-2,dt))
                if profile==4 and n==2: src = (UOp(kind,src),src[0])
            else:
                children = p.src[-1 if reverse else 0]
                child_dt = dt
                if kind in GroupOp.Comparison:
                    child_dt = next((t for c in children if (t:=hint(c)) is not None),dtype)
                    if prefer is not None and any(prefer in (c.match_dtype or ()) for c in children): child_dt = prefer
                src = tuple(build(child,dtypes.bool if kind is Ops.WHERE and j==0 else child_dt,path+(j,)) for j,child in enumerate(children))
            node = UOp(kind,src,arg=dt if kind is Ops.CAST else None)
            if path: edits.append((path,"subtree",param(100,node.dtype)))
        if p.name: names[p.name] = node
        return node

    root = build(pattern,dtype,())
    yield Candidate(root,True,"permutation" if reverse else "construct")
    if profile != 0: return
    for path,reason,replacement in edits:
        yield Candidate(replace_at(root,path,replacement),False,reason+"@"+".".join(map(str,path)))
    if pattern.src is None and pattern.match_dtype and dtypes.int32 not in pattern.match_dtype:
        yield Candidate(UOp(op,tuple(param(i,dtypes.int32) for i in range(len(root.src)))),False,"dtype")
    if not reverse:
        other = next((o for o in (Ops.ADD,Ops.MUL,Ops.OR) if o not in (pattern.op or ()) and len(root.src)==2),None)
        if other: yield Candidate(UOp(other,root.src),False,"root")


def validated(root: UOp) -> str:
    type_verify(root,spec_tensor)
    if root.shape != (): raise ValueError("non-scalar")
    text = render_uir(root,False)
    if read_uir(text) is not root: raise ValueError("lossy UIR")
    return text


def generate(p: UPat) -> Row:
    """Only syntax and input admissibility are visible here. Keep the first label, flag conflicting derivations."""
    accepted: dict[str,Row] = {}
    counts: Counter[str] = Counter()
    def reject(exc: Exception) -> None:
        message = str(exc).partition("\n")[0][:100]
        counts[f"{type(exc).__name__} {message}"] += 1
    for op in sorted(p.op or (),key=lambda o:o.name):
        seeds = (dtypes.int32,dtypes.uint64,dtypes.weakint) + ((dtypes.bool,) if op in (Ops.AND,Ops.OR,Ops.XOR) else ())
        for dt in ((t,) if (t:=hint(p)) else seeds):
            for reverse in (False,True):
                for k in range(len(PROFILES)):
                    try:
                        for c in construct(p,op,dt,k,reverse):
                            try: uir = validated(c.root)
                            except Exception as exc:
                                reject(exc)
                                continue
                            if uir in accepted:
                                counts["duplicate" if accepted[uir]["expect"]==c.expect else "conflict"] += 1
                            else: accepted[uir] = dict(expect=c.expect,reason=c.reason,uir=uir)
                    except Exception as exc: reject(exc)
    return dict(source=source(p),counts=dict(counts),cases=list(accepted.values()))


def plan(pm: PatternMatcher, ids: Iterable[int]) -> dict[str,Row]:
    return {str(i):generate(pm.patterns[i][0]) for i in ids}


class Trace:
    """Collect callback returns without mutating the original matcher. Check each result against stock dispatch."""
    def __init__(self, pm: PatternMatcher, indices: Iterable[int], ctx: Any=None):
        self.ctx = ctx
        self.calls: list[tuple[int,UOp | None]] = []
        self.last_result: UOp | None = None
        ids = list(indices)
        self.stock = pm if ids==list(range(len(pm.patterns))) else PatternMatcher([pm.patterns[i] for i in ids])
        def wrap(i: int, fn: Callable) -> Callable:
            # tinygrad recompiles closure-free functions. Defaults survive deconstruct_function in both modes.
            def counted(ctx=None, _fn=fn, _i=i, _calls=self.calls, _ctx="ctx" in inspect.signature(fn).parameters, **kw):
                ret = _fn(ctx=ctx,**kw) if _ctx else _fn(**kw)
                _calls.append((_i,ret))
                return ret
            return counted
        self.traced = PatternMatcher([(pm.patterns[i][0],wrap(i,pm.patterns[i][1])) for i in ids])

    def dispatch(self, root: UOp) -> Row:
        self.calls.clear()
        self.last_result = None
        try: ret = self.traced.rewrite(root,self.ctx)
        except Exception as traced:
            try: self.stock.rewrite(root,self.ctx)
            except Exception as stock:
                if type(stock) is type(traced) and str(stock)==str(traced): raise traced
                raise RuntimeError("instrumentation changed exception") from traced
            raise RuntimeError("instrumentation raised on successful stock dispatch") from traced
        if ret is not self.stock.rewrite(root,self.ctx): raise ValueError("instrumentation changed result")
        self.last_result = ret
        calls = [(i,"decline" if r is None else "identity" if r is root else "replace") for i,r in self.calls]
        return dict(calls=calls,winner=self.calls[-1][0] if ret is not None else None)


def dispatch_pair(root: UOp, index: int, alone: Trace, full: Trace) -> tuple[dict[str,Row],dict[str,str]]:
    results: dict[str,Row] = {}
    errors: dict[str,str] = {}
    for phase,trace in (("isolated",alone),("ordered",full)):
        try:
            raw = trace.dispatch(root)
            results[phase] = dict(action=action(raw,index),**raw)
        except Exception as exc:
            errors[phase] = f"{type(exc).__name__}: {str(exc)[:160]}"
            results[phase] = dict(action="error",winner=None)
    return results,errors


def score(pm: PatternMatcher, inputs: dict[str,Row]) -> dict[str,list[Row]]:
    ordered = Trace(pm,range(len(pm.patterns)))
    results: dict[str,list[Row]] = {}
    for key,group in inputs.items():
        i = int(key)
        p = pm.patterns[i][0]
        if source(p)!=group["source"]: raise ValueError(f"rule {key} moved, regenerate the plan")
        isolated = Trace(pm,[i])
        results[key] = []
        for c in group["cases"]:
            row: Row = {}
            try:
                root = read_uir(c["uir"])
                if validated(root)!=c["uir"]: raise ValueError("noncanonical input")
                row["bindings"] = len(p.match(root,{}))
                row["isolated"] = isolated.dispatch(root)
                row["ordered"] = ordered.dispatch(root)
            except Exception as exc: row["error"] = f"{type(exc).__name__} {str(exc)[:180]}"
            results[key].append(row)
    return results


def summarize(inputs: dict[str,Row], results: dict[str,list[Row]]) -> Row:
    metrics: dict[str,Counter[str]] = {name:Counter() for name in ("structure","isolated","ordered")}
    by_rule: dict[str,Row] = {}
    for key,group in inputs.items():
        i = int(key)
        stats: Counter[str] = Counter()
        for case,row in zip(group["cases"],results[key],strict=True):
            if "error" in row:
                stats["errors"] += 1
                continue
            actual = bool(row["bindings"]),row["isolated"]["winner"]==i,row["ordered"]["winner"]==i
            for (name,totals),hit in zip(metrics.items(),actual,strict=True):
                totals[("T" if hit==case["expect"] else "F")+("P" if case["expect"] else "N")] += 1
                if hit: stats[name] += 1
            if not case["expect"] and case["reason"]!="root" and not actual[0]: stats["near_miss"] += 1
            if actual[1] and not actual[2]: stats["preempted"] += 1
            if any(v=="decline" for _,v in row["isolated"]["calls"]): stats["declined"] += 1
            if any(v=="identity" for _,v in row["isolated"]["calls"]): stats["identity"] += 1
        by_rule[key] = dict(cases=len(group["cases"]),**stats)
    return dict(metrics=metrics,rules=by_rule)


def literal_paths(root: UOp, path: Address=()) -> Iterator[tuple[Address,int]]:
    """Change data literals in integer ALU subtrees. Leave shift counts and denominators alone."""
    if root.op not in GroupOp.ALU: return
    for j,child in enumerate(root.src):
        if j and root.op in (Ops.SHL,Ops.SHR,Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD): continue
        if child.op is Ops.CONST and type(child.arg) is int: yield path+(j,),child.arg
        else: yield from literal_paths(child,path+(j,))


def explore(pm: PatternMatcher, inputs: dict[str,Row], results: dict[str,list[Row]], budget: int=64) -> Row:
    """Feedback phase. Look for pairs with opposite callback decisions along one literal axis, in normal dispatch."""
    ordered = Trace(pm,range(len(pm.patterns)))
    output: Row = {}
    for key,group in inputs.items():
        i = int(key)
        p = pm.patterns[i][0]
        counts: Counter[str] = Counter()
        cache: dict[str,str] = {}
        status: str
        seeds = []
        for n,(c,r) in enumerate(zip(group["cases"],results[key],strict=True)):
            if "error" in r or not r["bindings"]: continue
            cache[c["uir"]] = status = action(r["ordered"],i)
            if status in ("decline","replace"): seeds.append((n,c["uir"]))
        report: Row = dict(counts=counts)
        output[key] = report
        for n,uir in seeds:
            u = read_uir(uir)
            for path,old in literal_paths(u):
                width = u.dtype.bitsize
                # Neighbors of zero, powers of two and the signed boundary, independent of rule index.
                powers = [1,2,4,8,16] + ([1<<(width-1)] if 1<width<=64 else [])
                values = dict.fromkeys([old,old-1,old+1]+[s*b+d for b in powers for s in (-1,1) for d in (-1,0,1)])
                sides: dict[str,list[int]] = {"replace":[],"decline":[]}
                for v in values:
                    if counts["attempts"]>=budget: break
                    if v==old: status = cache[uir]
                    else:
                        counts["attempts"] += 1
                        try:
                            new = replace_at(u,path,UOp.const(v))
                            text = validated(new)
                            if text not in cache:
                                cache[text] = action(ordered.dispatch(new),i) if p.match(new,{}) else "miss"
                                counts[cache[text]] += 1
                            else: counts["cached"] += 1
                            status = cache[text]
                        except Exception as exc:
                            counts["errors"] += 1
                            report.setdefault("error",f"{type(exc).__name__} {str(exc)[:120]}")
                            continue
                    if status in sides: sides[status].append(v)
                if all(sides.values()):
                    _,yes,no = min((abs(y-x),y,x) for y in sides["replace"] for x in sides["decline"])
                    report.update(seed=n,path=path,replace=yes,decline=no,
                                  pair=[validated(replace_at(u,path,UOp.const(v))) for v in (yes,no)])
                    break
            if "pair" in report or counts["attempts"]>=budget: break
    return output


def coverage(inputs: dict[str,Row], results: dict[str,list[Row]]) -> Row:
    """Separate callback calls from examples. A pattern can bind several times on one graph."""
    totals: Counter[str] = Counter()
    missing: dict[str,list[str]] = {}
    for key,group in inputs.items():
        i = int(key)
        seen = set()
        for c,r in zip(group["cases"],results[key],strict=True):
            totals["cases"] += 1
            if "error" in r:
                totals["errors"] += 1
                continue
            stage = r["ordered"]
            calls = [action for rule,action in stage["calls"] if rule==i]
            totals["bindings"] += r["bindings"]
            totals["isolated_calls"] += len(r["isolated"]["calls"])
            totals["ordered_calls"] += len(calls)
            if calls: totals["ordered_called_cases"] += 1
            if stage["winner"]==i and c["expect"]: seen.add("predicted hit")
            if not c["expect"]:
                if stage["winner"] is not None and stage["winner"]!=i: totals["negative_other_won"] += 1
                if not r["bindings"] and c["reason"]!="root": seen.add("same-root miss")
        missing[key] = sorted({"predicted hit","same-root miss"}-seen)
    return dict(totals=totals,missing={k:m for k,m in missing.items() if m},
                generation={k:g["counts"] for k,g in inputs.items() if set(g["counts"])-{"duplicate"}})


def traversals(pm: PatternMatcher, inputs: dict[str,Row]) -> Row:
    """Replay the corpus at fixed point. A firing on a descendant does not establish a firing on the original node."""
    trace = Trace(pm,range(len(pm.patterns)))
    wins: list[tuple[int,UOp]] = []
    class Watch(PatternMatcher):
        def rewrite(self, uop: UOp, ctx=None):
            trace.calls.clear()
            ret = trace.traced.rewrite(uop,ctx)
            if ret is not None: wins.append((trace.calls[-1][0],uop))
            return ret
    watch = Watch([])
    output: Row = {}
    for early in (False,True):
        by_rule: Row = {}
        for key,group in inputs.items():
            stats: Row = dict(original=[],anywhere=[],errors={})
            for n,c in enumerate(group["cases"]):
                wins.clear()
                try:
                    root = read_uir(c["uir"])
                    out = graph_rewrite(root,watch,bottom_up=early)
                    if out is not graph_rewrite(root,pm,bottom_up=early): raise ValueError("instrumentation changed graph")
                    if any(i==int(key) and u is root for i,u in wins): stats["original"].append(n)
                    if any(i==int(key) for i,_ in wins): stats["anywhere"].append(n)
                except Exception as exc: stats["errors"][n] = f"{type(exc).__name__} {str(exc)[:160]}"
            by_rule[key] = stats
        output["root_first" if early else "children_first"] = by_rule
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=SELECTABLE,default="symbolic")
    choose = parser.add_mutually_exclusive_group()
    choose.add_argument("--rule",type=int,action="append",help="zero-based registration, repeatable")
    choose.add_argument("--ops",nargs="+",choices=Ops.__members__,help="root opcode subset (default bitwise and shifts)")
    choose.add_argument("--replay",type=Path,help="read frozen cases instead of generating")
    parser.add_argument("--plan",type=Path,help="save predictions and stop before dispatch")
    parser.add_argument("--save",type=Path,help="save full trace")
    parser.add_argument("--explore",type=Path,help="after scoring, search for opposing callback decisions and save pairs separately")
    parser.add_argument("--graphs",type=Path,help="also trace both native fixed-point traversal orders")
    args = parser.parse_args()
    if args.plan and (args.replay or args.save or args.explore or args.graphs): parser.error("--plan only generates inputs")
    if args.replay:
        payload = json.loads(args.replay.read_text())
        pm = SELECTABLE[payload["stage"]]
    else:
        pm = SELECTABLE[args.stage]
        ids = args.rule or select(pm,{Ops[name] for name in args.ops} if args.ops else BITWISE)
        if not ids or any(i<0 or i>=len(pm.patterns) for i in ids): parser.error("no matching rules or invalid index")
        payload = dict(stage=args.stage,inputs=plan(pm,ids))
    if args.plan:
        args.plan.write_text(json.dumps(payload,indent=2)+"\n")
        return
    data = score(pm,payload["inputs"])
    summary = summarize(payload["inputs"],data)
    if args.save: args.save.write_text(json.dumps(dict(results=data,summary=summary),separators=(",",":"))+"\n")
    if args.explore: args.explore.write_text(json.dumps(explore(pm,payload["inputs"],data),indent=2)+"\n")
    graph_errors = 0
    if args.graphs:
        graphs = traversals(pm,payload["inputs"])
        args.graphs.write_text(json.dumps(graphs,separators=(",",":"))+"\n")
        graph_errors = sum(len(s["errors"]) for per_rule in graphs.values() for s in per_rule.values())
    print(json.dumps({**summary,**coverage(payload["inputs"],data)},indent=2))
    if graph_errors or any(r.get("errors") for r in summary["rules"].values()): raise SystemExit(1)


if __name__=="__main__": main()
