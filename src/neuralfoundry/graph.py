"""Restricted neural graph compiler with shape and parameter accounting (capability C09).

A model graph is declarative JSON: a list of nodes from a fixed whitelist, each naming its inputs. The
compiler validates the DAG, propagates shapes, counts parameters *before* allocating any tensor, builds a
PyTorch module, then runs a deterministic dry run and checks that the runtime shapes and parameter count
match the prediction. Anything unknown is refused; there is no expression evaluation.

Example:
    {"nodes": [
        {"id": "x",   "op": "Input"},
        {"id": "h1",  "op": "Linear", "in": ["x"],  "out_features": 32},
        {"id": "a1",  "op": "ReLU",   "in": ["h1"]},
        {"id": "out", "op": "Linear", "in": ["a1"], "out_features": 1}
     ],
     "output": "out", "head": "binary"}
"""

from __future__ import annotations

from typing import Any

from .errors import GraphCompileError
from .util import sha256_json

MAX_NODES = 32
MAX_PARAMS = 1_000_000
OPS = {"Input", "Linear", "ReLU", "GELU", "Dropout", "BatchNorm", "Add", "Concat",
       "Conv2d", "MaxPool2d", "Flatten", "GRU"}
HEADS = {"binary": 1, "regression": 1, "multiclass": None}  # multiclass width comes from graph["classes"]
MAX_CLASSES = 32


def _need(node: dict, key: str, kind: type = int, minimum: int | float = 1) -> Any:
    if key not in node:
        raise GraphCompileError(f"node {node.get('id')!r} ({node['op']}) needs {key!r}")
    val = node[key]
    if kind is int and (not isinstance(val, int) or isinstance(val, bool)):
        raise GraphCompileError(f"node {node['id']!r}: {key} must be an integer")
    if kind is float and not isinstance(val, (int, float)):
        raise GraphCompileError(f"node {node['id']!r}: {key} must be a number")
    if val < minimum:
        raise GraphCompileError(f"node {node['id']!r}: {key} must be >= {minimum}")
    return val


def conv_out(size: int, k: int, s: int, p: int, d: int = 1) -> int:
    return (size + 2 * p - d * (k - 1) - 1) // s + 1


def topo_order(nodes: list[dict]) -> list[str]:
    ids = [n["id"] for n in nodes]
    by_id = {n["id"]: n for n in nodes}
    indeg = {i: 0 for i in ids}
    children: dict[str, list[str]] = {i: [] for i in ids}
    for n in nodes:
        for src in n.get("in", []):
            if src not in by_id:
                raise GraphCompileError(f"node {n['id']!r} reads unknown node {src!r}")
            indeg[n["id"]] += 1
            children[src].append(n["id"])
    ready = [i for i in ids if indeg[i] == 0]
    order = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for c in children[cur]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
    if len(order) != len(ids):
        cyc = sorted(i for i in ids if indeg[i] > 0)
        raise GraphCompileError(f"graph has a cycle through {cyc}")
    return order


def analyze(graph: dict, input_shape: list[int]) -> dict:
    """Validate and propagate shapes without allocating tensors. input_shape excludes the batch dim."""
    nodes = graph.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise GraphCompileError("graph needs a non-empty 'nodes' list")
    if len(nodes) > MAX_NODES:
        raise GraphCompileError(f"graph has {len(nodes)} nodes; the limit is {MAX_NODES}")
    seen = set()
    for n in nodes:
        if not isinstance(n, dict) or "id" not in n or "op" not in n:
            raise GraphCompileError("every node needs 'id' and 'op'")
        if n["op"] not in OPS:
            raise GraphCompileError(f"unsupported op {n['op']!r} at node {n['id']!r}; allowed: {sorted(OPS)}")
        if n["id"] in seen:
            raise GraphCompileError(f"duplicate node id {n['id']!r}")
        seen.add(n["id"])
    inputs = [n for n in nodes if n["op"] == "Input"]
    if len(inputs) != 1:
        raise GraphCompileError("graph needs exactly one Input node")
    head = graph.get("head")
    if head not in HEADS:
        raise GraphCompileError(f"head {head!r} not supported (supported: {sorted(HEADS)})")
    width = HEADS[head]
    if head == "multiclass":
        width = graph.get("classes")
        if not isinstance(width, int) or isinstance(width, bool) or not (3 <= width <= MAX_CLASSES):
            raise GraphCompileError(f"a multiclass head needs 'classes' as an integer in 3..{MAX_CLASSES}")
    output = graph.get("output")
    if output not in seen:
        raise GraphCompileError(f"output {output!r} is not a node")

    order = topo_order(nodes)
    by_id = {n["id"]: n for n in nodes}
    shapes: dict[str, list[int]] = {}
    layers = []
    total = 0
    for nid in order:
        n = by_id[nid]
        op = n["op"]
        ins = [shapes[s] for s in n.get("in", [])]
        arity = {"Input": 0, "Add": None, "Concat": None}.get(op, 1)
        if arity is not None and len(ins) != arity:
            raise GraphCompileError(f"node {nid!r} ({op}) takes {arity} input(s), got {len(ins)}")
        if arity is None and len(ins) < 2:
            raise GraphCompileError(f"node {nid!r} ({op}) needs at least two inputs")
        params = 0
        if op == "Input":
            shape = list(input_shape)
        elif op == "Linear":
            d = ins[0][-1]
            out = _need(n, "out_features")
            bias = n.get("bias", True)
            params = d * out + (out if bias else 0)
            shape = ins[0][:-1] + [out]
        elif op in ("ReLU", "GELU"):
            shape = ins[0]
        elif op == "Dropout":
            p = n.get("p", 0.1)
            if not (0 <= p < 1):
                raise GraphCompileError(f"node {nid!r}: dropout p must be in [0, 1)")
            shape = ins[0]
        elif op == "BatchNorm":
            if len(ins[0]) not in (1, 3):
                raise GraphCompileError(f"node {nid!r}: BatchNorm expects rank N,D or N,C,H,W")
            params = 2 * ins[0][0]
            shape = ins[0]
        elif op == "Add":
            if any(s != ins[0] for s in ins):
                raise GraphCompileError(f"node {nid!r}: Add needs equal shapes, got {ins}")
            shape = ins[0]
        elif op == "Concat":
            if any(len(s) != len(ins[0]) or s[1:] != ins[0][1:] for s in ins):
                raise GraphCompileError(f"node {nid!r}: Concat needs equal non-concat dims, got {ins}")
            shape = [sum(s[0] for s in ins)] + ins[0][1:]
        elif op == "Conv2d":
            if len(ins[0]) != 3:
                raise GraphCompileError(f"node {nid!r}: Conv2d expects rank N,C,H,W")
            c, h, w = ins[0]
            cout = _need(n, "out_channels")
            k = _need(n, "kernel_size")
            s = n.get("stride", 1)
            p = n.get("padding", 0)
            groups = n.get("groups", 1)
            if c % groups or cout % groups:
                raise GraphCompileError(f"node {nid!r}: channels must divide groups")
            ho, wo = conv_out(h, k, s, p), conv_out(w, k, s, p)
            if ho < 1 or wo < 1:
                raise GraphCompileError(f"node {nid!r}: output would be {ho}x{wo}")
            params = cout * (c // groups) * k * k + (cout if n.get("bias", True) else 0)
            shape = [cout, ho, wo]
        elif op == "MaxPool2d":
            if len(ins[0]) != 3:
                raise GraphCompileError(f"node {nid!r}: MaxPool2d expects rank N,C,H,W")
            c, h, w = ins[0]
            k = _need(n, "kernel_size")
            s = n.get("stride", k)
            shape = [c, conv_out(h, k, s, 0), conv_out(w, k, s, 0)]
        elif op == "GRU":
            if len(ins[0]) != 2:
                raise GraphCompileError(f"node {nid!r}: GRU expects rank N,T,F (a window of time steps)")
            f_in = ins[0][1]
            hidden = _need(n, "hidden_size")
            if hidden > 512:
                raise GraphCompileError(f"node {nid!r}: hidden_size is capped at 512")
            params = 3 * (f_in * hidden + hidden * hidden + 2 * hidden)
            shape = [hidden]  # last time step only
        elif op == "Flatten":
            prod = 1
            for d in ins[0]:
                prod *= d
            shape = [prod]
        else:  # pragma: no cover - guarded by OPS
            raise GraphCompileError(f"unhandled op {op}")
        shapes[nid] = shape
        total += params
        layers.append({"id": nid, "op": op, "in": n.get("in", []), "shape": ["N"] + shape, "params": params})
        if total > MAX_PARAMS:
            raise GraphCompileError(f"graph exceeds the {MAX_PARAMS:,} parameter budget at node {nid!r}")
    out_shape = shapes[output]
    if out_shape != [width]:
        raise GraphCompileError(f"head {head!r} needs output shape [N, {width}], got {['N'] + out_shape}")
    return {"order": order, "layers": layers, "params": total, "output_shape": ["N"] + out_shape,
            "graph_hash": sha256_json(graph)}


def build_module(graph: dict, input_shape: list[int], seed: int):
    """Instantiate the analysed graph as a torch module, then dry-run it and compare with the analysis."""
    import torch
    from torch import nn

    report = analyze(graph, input_shape)
    by_id = {n["id"]: n for n in graph["nodes"]}
    shapes = {layer["id"]: layer["shape"][1:] for layer in report["layers"]}

    class GRULast(nn.Module):
        """Single-layer batch-first GRU that returns the hidden state of the last time step."""

        def __init__(self, f_in: int, hidden: int):
            super().__init__()
            self.gru = nn.GRU(f_in, hidden, batch_first=True)

        def forward(self, x):
            out, _ = self.gru(x)
            return out[:, -1, :]

    class GraphModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.order = report["order"]
            self.output = graph["output"]
            self.inputs = {nid: list(by_id[nid].get("in", [])) for nid in self.order}
            self.ops = {nid: by_id[nid]["op"] for nid in self.order}
            self.mods = nn.ModuleDict()
            for nid in self.order:
                n = by_id[nid]
                ins = [shapes[s] for s in n.get("in", [])]
                op = n["op"]
                if op == "Linear":
                    self.mods[nid] = nn.Linear(ins[0][-1], n["out_features"], bias=n.get("bias", True))
                elif op == "ReLU":
                    self.mods[nid] = nn.ReLU()
                elif op == "GELU":
                    self.mods[nid] = nn.GELU()
                elif op == "Dropout":
                    self.mods[nid] = nn.Dropout(n.get("p", 0.1))
                elif op == "BatchNorm":
                    bn = nn.BatchNorm1d if len(ins[0]) == 1 else nn.BatchNorm2d
                    self.mods[nid] = bn(ins[0][0])
                elif op == "Conv2d":
                    self.mods[nid] = nn.Conv2d(ins[0][0], n["out_channels"], n["kernel_size"],
                                               stride=n.get("stride", 1), padding=n.get("padding", 0),
                                               groups=n.get("groups", 1), bias=n.get("bias", True))
                elif op == "MaxPool2d":
                    self.mods[nid] = nn.MaxPool2d(n["kernel_size"], stride=n.get("stride", n["kernel_size"]))
                elif op == "Flatten":
                    self.mods[nid] = nn.Flatten()
                elif op == "GRU":
                    self.mods[nid] = GRULast(ins[0][1], n["hidden_size"])

        def forward(self, x):
            vals = {}
            for nid in self.order:
                op = self.ops[nid]
                if op == "Input":
                    vals[nid] = x
                elif op == "Add":
                    out = vals[self.inputs[nid][0]]
                    for s in self.inputs[nid][1:]:
                        out = out + vals[s]
                    vals[nid] = out
                elif op == "Concat":
                    vals[nid] = torch.cat([vals[s] for s in self.inputs[nid]], dim=1)
                else:
                    vals[nid] = self.mods[nid](vals[self.inputs[nid][0]])
            return vals[self.output]

    torch.manual_seed(seed)
    module = GraphModule()
    actual_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    if actual_params != report["params"]:
        raise GraphCompileError(f"parameter estimate {report['params']} != runtime {actual_params}")
    # deterministic dry run: compare every runtime shape to the prediction
    module.eval()
    gen = torch.Generator().manual_seed(0)
    dummy = torch.randn([2] + list(input_shape), generator=gen)
    traced: dict[str, list[int]] = {}
    hooks = []
    for nid, mod in module.mods.items():
        hooks.append(mod.register_forward_hook(
            lambda _m, _i, out, nid=nid: traced.__setitem__(nid, list(out.shape[1:]))))
    with torch.no_grad():
        out = module(dummy)
    for h in hooks:
        h.remove()
    for nid, shp in traced.items():
        if shp != shapes[nid]:
            raise GraphCompileError(f"dry run: node {nid!r} produced {shp}, compiler predicted {shapes[nid]}")
    if list(out.shape[1:]) != shapes[graph["output"]]:
        raise GraphCompileError("dry run output shape mismatch")
    module.train()
    report["dry_run"] = "shapes and parameter count match the runtime"
    return module, report


def mlp_graph(hidden: list[int], dropout: float = 0.1) -> dict:
    """Convenience builder for the default tabular MLP."""
    nodes: list[dict] = [{"id": "x", "op": "Input"}]
    prev = "x"
    for i, width in enumerate(hidden, start=1):
        nodes.append({"id": f"dense{i}", "op": "Linear", "in": [prev], "out_features": width})
        nodes.append({"id": f"relu{i}", "op": "ReLU", "in": [f"dense{i}"]})
        prev = f"relu{i}"
        if dropout:
            nodes.append({"id": f"drop{i}", "op": "Dropout", "in": [prev], "p": dropout})
            prev = f"drop{i}"
    nodes.append({"id": "logit", "op": "Linear", "in": [prev], "out_features": 1})
    return {"nodes": nodes, "output": "logit", "head": "binary"}
