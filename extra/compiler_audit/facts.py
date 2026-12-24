"""Separate counting pass. No wall time collected under the profiler."""
from __future__ import annotations
from collections import Counter, defaultdict
import json, sys, weakref
from types import FrameType
from typing import Any
import tinygrad.uop.spec as spec
from cases import CASES, example, execute, validate
from tinygrad import Tensor, UOp
from tinygrad.codegen import to_program_cache

STAGES = {"compile_linear", "prepare_rangeify", "get_kernel_graph", "create_schedule", "memory_plan_rewrite",
          "lower_linear", "full_rewrite_to_sink", "apply_opts", "memory_coalescing", "add_control_flow", "linearize",
          "do_to_program", "do_render", "do_compile", "lower_and_compile"}
PROPS = {"dtype","_shape","_ranges","_min_max"}
OPS = {"const_factor","divides","get_valid","op_in_backward_slice_with_self","toposort","ended_ranges"}
SCHED = {"rngs","full_shape","reduceops","bufs","reduce_ranges","axis_types"}
SYM = {"parse_valid","simplify_valid","uop_given_valid","no_overflow"}
WATCH = STAGES | OPS | PROPS | SCHED | SYM | {"graph_rewrite","type_verify","rewrite","validate_index","resolve"}

class Trace:
    def __init__(self) -> None:
        self.stack: list[tuple[int,str]] = []
        self.last: dict[tuple, str] = {}
        self.events: dict[str,Counter[str]] = defaultdict(Counter)
        self.calls: Counter[str] = Counter()
        self.order: list[tuple] = []
        self.pairs: list[dict] = []
        self.verifiers: Counter[str] = Counter()
        self.kernel = 0

    def count(self, name: str, *args: Any) -> None:
        # A weak reference keeps the identity distinct after collection without
        # extending the life of a node. Never equate matching text or recycled ids.
        key = (name, *(weakref.ref(x) if isinstance(x,UOp) else x for x in args))
        phase = self.stack[-1][1] if self.stack else "entry"
        row = self.events[name]
        row["calls"] += 1
        if (old := self.last.get(key)) is not None:
            row["repeat"] += 1
            if old != phase:
                row["cross"] += 1
                row[old+" -> "+phase] += 1
        self.last[key] = phase

    def observe(self, f: FrameType, event: str, result: Any) -> None:
        if event == "return":
            if self.stack and self.stack[-1][0] == id(f):
                _, label = self.stack.pop()
                if label == "linearize" and result:
                    # Compare estimates and emission line orders, excluding the sink.
                    order = tuple(weakref.ref(u) for u in result)
                    if self.order:
                        prev = self.order.pop()
                        self.pairs.append(dict(nodes=len(order), same_prefix=prev[:-1] == order[:-1],
                                               same_sink=prev[-1] == order[-1], kernel=self.kernel))
                    else: self.order.append(order)
            return
        if event != "call" or (name:=f.f_code.co_name) not in WATCH: return
        file = f.f_code.co_filename
        if "/tinygrad/" not in file: return
        if name == "rewrite":
            if f.f_back is not None and f.f_back.f_code is spec.type_verify.__code__:
                v = f.f_locals
                self.count("verify."+self.verifier(v["self"]), v["uop"])
                self.count("verify.any", v["uop"])
            return
        v = f.f_locals
        if name == "graph_rewrite":
            label = v["name"] or "unnamed"
            if label == "simplify":
                self.count("simplify.graph", v["sink"])
                return
            if label in ("unnamed", "substitute"): return
        elif name == "type_verify":
            label = "verify."+self.verifier(v["check_spec"])
            self.verifiers[label] += 1
            if label == "verify.tensor": label += ".kernel" if self.in_kernel() else ".schedule"
        elif name in STAGES:
            label = name
            if label == "do_to_program":
                self.kernel += 1
                self.order.clear()
        elif name in SCHED and file.endswith("/opt/postrange.py"):
            self.count("scheduler."+name, v["self"].ast)
            return
        elif name in SYM and file.endswith("/uop/symbolic.py"):
            self.count(name, *(v[k] for k in f.f_code.co_varnames[:f.f_code.co_argcount]))
            return
        elif name == "validate_index" and file.endswith("/uop/spec.py"):
            self.count("index.guard", v["uidx"], v["gate"])
            return
        elif name == "resolve" and file.endswith("/uop/ops.py") and isinstance(v["x"], UOp):
            self.count("resolve.symbolic", v["x"], v["default"])
            return
        elif name in PROPS | OPS and file.endswith("/uop/ops.py") and isinstance(v.get("self"), UOp):
            if name == "toposort" and v["gate"] is not None: return
            args = {"divides": "v", "op_in_backward_slice_with_self": "ops", "toposort": "enter_calls"}
            self.count(name, v["self"], v[args[name]] if name in args else None)
            return
        else: return
        self.stack.append((id(f), label))
        self.calls[label] += 1

    def in_kernel(self) -> bool:
        return any(label == "full_rewrite_to_sink" for _,label in self.stack)

    @staticmethod
    def verifier(pm: Any) -> str:
        if pm is spec.spec_tensor: return "tensor"
        if pm is spec.spec_program: return "program"
        assert pm is spec.spec_kernel_graph
        return "kernel_graph"

def trace(case: str) -> dict:
    out, expected = example(case, 0)
    fn, ext = out.export()
    Tensor.compile(fn)  # force lazy UPat compilation before counting
    to_program_cache.clear()
    t = Trace()
    sys.setprofile(t.observe)
    try: linear = Tensor.compile(fn)
    finally: sys.setprofile(None)
    assert not t.stack and t.kernel == len(to_program_cache) > 0
    execute(Tensor.link(linear, ext), ext)
    validate(case, out, expected)
    return dict(queries=t.events, passes=t.calls, linearizations=t.pairs, verifiers=t.verifiers, kernels=t.kernel)

if __name__ == "__main__":
    print(json.dumps({name:trace(name) for name in CASES}, indent=2))
