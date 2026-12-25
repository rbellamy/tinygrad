"""Investigate native tinygrad rules on small graphs without installing generated code."""
from __future__ import annotations
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
import re, traceback
from typing import Any, Callable

from tinygrad import UOp
from tinygrad.codegen import pm_implicit_barriers
from tinygrad.codegen.multi import multi_pm
from tinygrad.codegen.prepare import pm_inline_calls
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import CHECK_OOB, SPEC
from tinygrad.uop.movement import mop_cleanup
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UPat, exec_alu, graph_rewrite, python_alu
from tinygrad.uop.spec import spec_program, spec_tensor, type_verify
from tinygrad.uop.symbolic import pm_data_invalid, sym, sym_simple
from tinygrad.uop.uir import render_uir

from .probes import Case, examples

PASSES = {"movement": mop_cleanup, "simple": sym_simple, "symbolic": sym, "invalid": pm_data_invalid,
          "inline": pm_inline_calls, "barriers": pm_implicit_barriers}
# The multi-device pass requires a prepared input. Keep it opt-in for arbitrary UIR.
SELECTABLE = {**PASSES, "multi":multi_pm}
Subject = Ops | UPat | UOp | str
ROOT = Path(__file__).resolve().parents[2]


def pattern(subject: Subject) -> UPat:
    if isinstance(subject, str): subject = Ops[subject.upper()]
    if isinstance(subject, UPat): return subject
    return UPat(subject.op if isinstance(subject, UOp) else subject)


def read_uir(text: str) -> UOp:
    from tinygrad.uop.uir import parse_uir
    # Stock UIR permits Python reprs between backticks. Never evaluate supplied Python.
    if "`" in text: raise ValueError("Python object literals are disabled. Pass a native UOp from Python instead.")
    return parse_uir(text)


def roundtrip(root: UOp) -> str:
    text = render_uir(root,False)
    if read_uir(text) is not root: raise ValueError("lossy UIR")
    return text


def source(p: UPat) -> str:
    path, line = p.location
    return f"tinygrad/{path.split('/tinygrad/')[-1]}:{line}" if "/tinygrad/" in path else f"{Path(path).name}:{line}"


def describe(op: Ops) -> dict[str, Any]:
    doc = ROOT / "spec/tinyspec.tex"
    term = re.compile(r"\\op\{"+re.escape(op.name)+r"\}", re.I)
    lines = [i for i, line in enumerate(doc.read_text().splitlines(), 1) if term.search(line)] if doc.is_file() else []
    return dict(groups=sorted(n for n, group in vars(GroupOp).items() if isinstance(group, (set, frozenset, tuple)) and op in group),
                tex=lines,
                rules={name: {i:source(p) for i,(p,_) in enumerate(pm.patterns) if p.op and op in p.op}
                       for name, pm in {**SELECTABLE, "tensor":spec_tensor, "program":spec_program}.items() if op in pm.pdict})


def scalar(root: UOp) -> str | None:
    """Evaluate a closed scalar fragment with explicit conversion at every step, without invoking a simplifier."""
    vals: dict[UOp, Any] = {}
    for u in root.toposort():
        if u.op is Ops.CONST and isinstance(u.arg, (int, float)): v = u.arg
        elif u.op is Ops.CAST: v = vals[u.src[0]]
        elif u.op is Ops.STACK:
            vals[u] = tuple(u.dtype.const(vals[x]) for x in u.src)
            continue
        elif u.op is Ops.INDEX and len(u.src) == 2 and u.src[0].op is Ops.STACK:
            i = vals[u.src[1]]
            if type(i) is not int or not 0 <= i < len(u.src[0].src): return None
            v = vals[u.src[0]][i]
        elif u.op in GroupOp.ALU and u.op in python_alu:
            v = exec_alu(u.op,u.dtype,[vals[x] for x in u.src])
        else: return None
        vals[u] = u.dtype.const(v)
    value = vals[root]
    if isinstance(value, float): return repr(float(value))
    return repr(value) if not isinstance(value, tuple) else None


def check(f: Callable[[], Any]) -> str | None:
    try: f()
    except Exception as exc: return f"{type(exc).__name__} {str(exc)[:180]}"
    return None


@dataclass
class Observation:
    op: str
    dtype: str | None
    shape: str | None
    shape_error: str | None
    tensor_error: str | None
    program_error: str | None
    scalar: str | None
    oracle: str | None
    accesses: dict[str, int]
    barriers: list[str]
    uir: str
    errors: dict[str, str]


def observe(root: UOp, oracle: Callable[[UOp],str] | None = None) -> Observation:
    nodes = root.toposort()
    errors: dict[str, str] = {}
    def get(name: str, f: Callable[[], Any]) -> Any:
        try: return f()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__} {str(exc)[:150]}"
            return None
    def access(u: UOp) -> str | None:
        buf = u.src[0].buf_uop
        if buf.op not in (Ops.PARAM, Ops.REFPARAM, Ops.EXTERN, Ops.BUFFER, Ops.ALLOC): return None
        prefix = "volatile " if getattr(buf.arg, "volatile", False) else ""
        return f"{prefix}{u.op.name} {buf.op.name}[{buf.arg.slot}]"
    accesses = Counter(k for u in nodes if u.op in (Ops.LOAD, Ops.STORE) and (k:=get("access", lambda: access(u))))
    barriers = [str(u.arg) if u.arg is not None else "workgroup" for u in nodes if u.op is Ops.BARRIER]
    return Observation(root.op.name, get("dtype", lambda: str(root.dtype)), get("shape", lambda: str(root._shape)),
                       errors.pop("shape", None), check(lambda: type_verify(root, spec_tensor)),
                       check(lambda: type_verify(root, spec_program)),
                       get("scalar", lambda: scalar(root)), get("oracle", lambda: oracle(root)) if oracle else None,
                       dict(accesses), barriers,
                       get("uir", lambda: render_uir(root, color=False)) or "", errors)


def differences(before: Observation, after: Observation, root: UOp, stage: str) -> list[str]:
    flags = []
    if before.shape_error and not after.shape_error: flags.append("invalid-shape-erased")
    if after.shape_error and not before.shape_error: flags.append("shape-error-introduced")
    if before.tensor_error is None and after.tensor_error: flags.append("tensor-check-lost")
    if before.oracle is not None and after.oracle is not None and before.oracle != after.oracle: flags.append("oracle-changed")
    if after.op != "NOOP":
        for key in ("dtype", "shape", "scalar"):
            x, y = getattr(before,key), getattr(after,key)
            if x is not None and y is not None and x != y: flags.append(key+"-changed")
    lost = Counter(before.accesses) - Counter(after.accesses)
    if any(k.startswith("volatile ") for k in lost): flags.append("volatile-access-lost")
    if any("STORE " in k for k in lost) and before.op != "STORE": flags.append("write-count-decreased")
    if stage == "barriers":
        # A local load following a local store without an intervening workgroup barrier deserves review.
        # This is reachability, not an alias analysis or a race proof.
        for u in root.toposort():
            if u.op is not Ops.LOAD or u.src[0].addrspace != AddrSpace.LOCAL: continue
            deps = u.toposort(gate=lambda x: x.op is not Ops.BARRIER or x.arg is not None)
            if any(x.op is Ops.STORE and x.src[0].addrspace == AddrSpace.LOCAL for x in deps):
                flags.append("unprotected-local-path")
                break
    return flags


@dataclass
class Trial:
    case: str
    stage: str
    bottom_up: bool
    before: Observation
    after: Observation | None
    fired: list[str]
    focused: int
    failure_at: list[str]
    changed: bool
    flags: list[str]
    error: str | None


def watch_graph(pm: PatternMatcher, event: Callable[[int,UPat,UOp,UOp | None],None]) -> PatternMatcher:
    """Observe native per-registration dispatch, including failures, without recompiling callbacks."""
    def watch(entry: list, index: int) -> Callable:
        def call(u: UOp, ctx: Any) -> Any:
            try: result = entry[1](u,ctx)
            except Exception:
                event(index,entry[0],u,None)
                raise
            if isinstance(result,UOp) and result is not u: event(index,entry[0],u,result)
            return result
        return call
    copy = PatternMatcher([])
    copy.pdict = {op:[[e[0],watch(e,i),e[2]] for e,i in zip(entries,(i for i,(p,_) in enumerate(pm.patterns) if op in (p.op or ())),strict=True)]
                  for op,entries in pm.pdict.items()}
    return copy


def replay(case: Case, stage: str, pm: PatternMatcher, bottom_up: bool, before: Observation, focus: UPat) -> Trial:
    fired: list[str] = []
    focused = 0
    failure_at: list[str] = []
    def event(index: int, p: UPat, u: UOp, result: UOp | None) -> None:
        nonlocal focused
        if result is None: failure_at.append(f"{u.op.name} rule at {source(p)}")
        else:
            focused += bool(focus.match(u,{}))
            fired.append(f"{u.op.name} -> {result.op.name} at {source(p)}")
    copy = watch_graph(pm,event)
    try:
        out = graph_rewrite(case.root, copy, bottom_up=bottom_up)
        after = observe(out, case.oracle) if out is not case.root else before
        flags = differences(before, after, out, stage)
        return Trial(case.name,stage,bottom_up,before,after,fired,focused,[],out is not case.root,flags,None)
    except Exception as exc:
        for frame in traceback.extract_tb(exc.__traceback__):
            if "/tinygrad/" in frame.filename and frame.name not in ("rewrite","unified_rewrite","graph_rewrite","__wrapper","lazy_compile"):
                failure_at.append(f"{frame.name} at tinygrad/{frame.filename.split('/tinygrad/')[-1]}:{frame.lineno}")
        return Trial(case.name,stage,bottom_up,before,None,fired,focused,failure_at,False,[],f"{type(exc).__name__} {str(exc)[:200]}")


@dataclass
class Report:
    operations: dict[str, dict[str, Any]]
    settings: dict[str, Any]
    matches: dict[str, list[dict[str, Any]]]
    trials: list[Trial]

    def coverage(self, pipeline: dict[str,Any] | None = None) -> dict[str,Any]:
        """Count evidence for the selection. An end-to-end workload check cannot validate a particular rewrite."""
        boundaries = len(pipeline["boundaries"]) if pipeline is not None else None
        completed = [t for t in self.trials if t.after is not None and not t.before.errors and not t.after.errors]
        focused = [t for t in completed if t.focused]
        compared = sum(t.after is not None and any(a is not None and b is not None for a,b in
                       ((t.before.oracle,t.after.oracle),(t.before.scalar,t.after.scalar))) for t in focused)
        status = ("value-compared" if compared else "rewrite-observed" if focused else "trial-only" if completed else
                  "incomplete" if self.trials else "observed-only" if boundaries else "unexercised")
        return dict(status=status, fixtures=len(self.matches), trials=len(self.trials), incomplete=len(self.trials)-len(completed),
                    focused_trials=len(focused), value_comparisons=compared, matched_boundaries=boundaries,
                    workload_checked=pipeline["numpy_checked"] if pipeline is not None else None)


def investigate(subject: Subject, *, cases: Iterable[Case] | None = None, passes: Mapping[str, PatternMatcher] | None = None,
                only: str | None = None) -> Report:
    """A native UOp supplies its own graph. A UPat selects matching subgraphs, retaining the enclosing consumers."""
    focus = pattern(subject)
    if isinstance(subject,UOp):
        if cases is not None: raise ValueError("Provide either a concrete graph or a pattern with cases")
        cases = [Case("input",subject,tuple(PASSES))]
    matches: dict[str, list[dict[str, Any]]] = {}
    trials: list[Trial] = []
    ops: set[Ops] = set(focus.op or ())
    if passes is not None and not passes: raise ValueError("Empty pass selection")
    for case in examples() if cases is None else cases:
        if only and case.name != only: continue
        if case.name in matches: raise ValueError(f"Duplicate case {case.name}")
        nodes = list(case.root.toposort())
        positions = {u:i for i,u in enumerate(nodes)}
        edges: dict[UOp, list[tuple[int,str,int]]] = {}
        for idx, parent in enumerate(nodes):
            for slot, src in enumerate(parent.src):
                edges.setdefault(src, []).append((idx,parent.op.name,slot))
        found = []
        for i,u in enumerate(nodes):
            if isinstance(subject,UOp) and u is not subject: continue
            if not (bindings:=focus.match(u, {})): continue
            ops.add(u.op)
            uses = edges.get(u, [])
            found.append(dict(node=i, op=u.op.name, consumers=len({idx for idx,_,_ in uses}), uses=uses,
                              bindings=[{k:positions[v] for k,v in b.items()} for b in bindings]))
        if not found: continue
        matches[case.name] = found
        before = observe(case.root, case.oracle)
        for name, pm in (passes if passes is not None else {s:SELECTABLE[s] for s in case.passes}).items():
            for order in (False, True): trials.append(replay(case, name, pm, order, before, focus))
    if only and not matches: raise ValueError(f"No matching graph for {only}")
    return Report({o.name:describe(o) for o in sorted(ops)}, dict(SPEC=SPEC.value,CHECK_OOB=CHECK_OOB.value), matches, trials)
