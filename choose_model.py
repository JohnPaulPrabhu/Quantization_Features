#!/usr/bin/env python3
"""
Select 6 ONNX models for PR coverage: exactly 2 INT8, 2 INT16, 2 FP16.

Primary objective:
  Maximize the number of distinct standard ONNX operators covered by the 6 models.

Category source:
  YAML key named "precision" (case-insensitive, searched recursively).

Outputs:
  - all_models.csv
  - selected_6.csv
  - op_coverage.csv
  - uncovered_ops.csv
  - selection_report.md

Install:
  pip install onnx pyyaml scipy

SciPy is optional. If scipy.optimize.milp is available, the selection is solved as an
exact mixed-integer maximum-coverage problem. Otherwise a greedy + local-swap fallback
is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:
    import yaml
except ImportError as e:
    raise SystemExit("PyYAML is required. Install with: pip install pyyaml") from e

try:
    import onnx
except ImportError as e:
    raise SystemExit("onnx is required. Install with: pip install onnx") from e


STANDARD_DOMAINS = {"", "ai.onnx.ml"}
CATEGORY_ORDER = ("int8", "int16", "fp16")


@dataclass
class ModelInfo:
    name: str
    folder: Path
    yaml_path: Path | None = None
    onnx_path: Path | None = None
    precision_raw: str = ""
    category: str = "unknown"
    status: str = "ok"
    error: str = ""
    checker_ok: bool | None = None
    checker_error: str = ""
    ir_version: int | None = None
    opset_imports: dict[str, int] = field(default_factory=dict)
    standard_ops: set[str] = field(default_factory=set)
    custom_ops: set[str] = field(default_factory=set)
    unresolved_standard_ops: set[str] = field(default_factory=set)
    node_count: int = 0
    nested_graph_count: int = 0
    function_body_ops: set[str] = field(default_factory=set)
    coverage_units: set[str] = field(default_factory=set)


def canonical_domain(domain: str | None) -> str:
    if not domain or domain == "ai.onnx":
        return ""
    return domain


def display_domain(domain: str) -> str:
    return "ai.onnx" if domain == "" else domain


def normalize_precision(value: Any) -> str:
    """Normalize YAML precision values into int8/int16/fp16 where possible."""
    if value is None:
        return "unknown"
    if isinstance(value, (dict, list, tuple)):
        text = json.dumps(value, sort_keys=True).lower()
    else:
        text = str(value).strip().lower()

    compact = text.replace("_", "").replace("-", "").replace(" ", "")

    # Test 16-bit before 8-bit to avoid accidental substring matches.
    if any(token in compact for token in ("int16", "uint16", "qint16", "quint16", "16bit")):
        return "int16"
    if compact in {"16", "i16", "u16"}:
        return "int16"

    if any(token in compact for token in ("float16", "fp16", "f16", "half")):
        return "fp16"

    if any(token in compact for token in ("int8", "uint8", "qint8", "quint8", "w8a8", "8bit")):
        return "int8"
    if compact in {"8", "i8", "u8"}:
        return "int8"

    return "unknown"


def find_key_values(obj: Any, wanted_key: str) -> list[Any]:
    out: list[Any] = []
    wanted = wanted_key.lower()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() == wanted:
                out.append(v)
            out.extend(find_key_values(v, wanted_key))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(find_key_values(item, wanted_key))
    return out


def find_onnx_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(find_onnx_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(find_onnx_strings(v))
    elif isinstance(obj, str) and obj.lower().endswith(".onnx"):
        out.append(obj)
    return out


def load_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def choose_yaml(model_folder: Path, precision_key: str) -> tuple[Path | None, Any, str]:
    yamls = sorted(list(model_folder.rglob("*.yaml")) + list(model_folder.rglob("*.yml")))
    if not yamls:
        return None, None, "no YAML file found"

    matches: list[tuple[Path, Any]] = []
    parse_errors: list[str] = []
    for yp in yamls:
        try:
            data = load_yaml(yp)
            if find_key_values(data, precision_key):
                matches.append((yp, data))
        except Exception as e:
            parse_errors.append(f"{yp.name}: {e}")

    if len(matches) == 1:
        return matches[0][0], matches[0][1], ""
    if len(matches) > 1:
        # Prefer a YAML at the model-folder root if exactly one exists there.
        roots = [m for m in matches if m[0].parent == model_folder]
        if len(roots) == 1:
            return roots[0][0], roots[0][1], ""
        return None, None, f"multiple YAML files contain key '{precision_key}': " + ", ".join(str(x[0]) for x in matches)

    detail = "; ".join(parse_errors)
    return None, None, f"YAML found but key '{precision_key}' was not found" + (f"; parse errors: {detail}" if detail else "")


def choose_onnx(model_folder: Path, yaml_path: Path | None, yaml_data: Any, multi_mode: str) -> tuple[Path | None, str]:
    # First prefer explicit ONNX paths referenced inside YAML.
    referenced: list[Path] = []
    if yaml_path is not None and yaml_data is not None:
        for s in find_onnx_strings(yaml_data):
            raw = Path(s)
            candidates = []
            if raw.is_absolute():
                candidates.append(raw)
            else:
                candidates.extend([yaml_path.parent / raw, model_folder / raw])
            for c in candidates:
                try:
                    c2 = c.resolve()
                except Exception:
                    c2 = c
                if c2.exists() and c2.suffix.lower() == ".onnx":
                    referenced.append(c2)
    referenced = list(dict.fromkeys(referenced))
    if len(referenced) == 1:
        return referenced[0], ""
    if len(referenced) > 1:
        return None, "multiple existing ONNX paths are referenced by YAML: " + ", ".join(map(str, referenced))

    models = sorted(model_folder.rglob("*.onnx"))
    if not models:
        return None, "no ONNX file found"
    if len(models) == 1:
        return models[0], ""

    named_model = [p for p in models if p.name.lower() == "model.onnx"]
    if len(named_model) == 1:
        return named_model[0], ""

    if multi_mode == "largest":
        return max(models, key=lambda p: p.stat().st_size), ""

    return None, "multiple ONNX files found; use --multi-onnx largest or reference the intended .onnx path in YAML: " + ", ".join(map(str, models))


def make_op_id(domain: str, op_type: str) -> str:
    return f"{display_domain(domain)}::{op_type}"


def iter_nodes_recursive(graph: Any, scope: str = "main") -> Iterable[tuple[Any, str]]:
    """Yield nodes from graph and nested GRAPH/GRAPHS attributes."""
    for idx, node in enumerate(graph.node):
        node_scope = f"{scope}/{node.name or node.op_type}[{idx}]"
        yield node, node_scope
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from iter_nodes_recursive(attr.g, f"{node_scope}:{attr.name}")
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for gi, g in enumerate(attr.graphs):
                    yield from iter_nodes_recursive(g, f"{node_scope}:{attr.name}[{gi}]")


def effective_schema_version(domain: str, op_type: str, imported_version: int | None) -> tuple[int | None, bool]:
    if domain not in STANDARD_DOMAINS or imported_version is None:
        return None, False
    try:
        schema = onnx.defs.get_schema(op_type, max_inclusive_version=imported_version, domain=domain)
        return int(schema.since_version), True
    except Exception:
        return None, False


def analyze_onnx(path: Path, coverage_unit: str, check_model: bool) -> dict[str, Any]:
    # External tensor bytes are unnecessary for operator inventory and can be huge.
    model = onnx.load(str(path), load_external_data=False)

    opset_imports = {canonical_domain(x.domain): int(x.version) for x in model.opset_import}
    standard_ops: set[str] = set()
    custom_ops: set[str] = set()
    unresolved: set[str] = set()
    coverage_units: set[str] = set()
    function_body_ops: set[str] = set()
    nested_graph_count = 0
    node_count = 0

    def consume(node: Any, target: set[str] | None = None) -> None:
        nonlocal node_count
        domain = canonical_domain(node.domain)
        op_id = make_op_id(domain, node.op_type)
        if target is not None:
            target.add(op_id)
            return

        node_count += 1
        if domain in STANDARD_DOMAINS:
            standard_ops.add(op_id)
            imported = opset_imports.get(domain)
            schema_ver, recognized = effective_schema_version(domain, node.op_type, imported)
            if not recognized:
                unresolved.add(op_id)
            if coverage_unit == "op-version":
                version_text = f"schema{schema_ver}" if schema_ver is not None else f"opset{imported if imported is not None else 'unknown'}"
                coverage_units.add(f"{op_id}@{version_text}")
            else:
                coverage_units.add(op_id)
        else:
            custom_ops.add(op_id)

    # Main graph + nested subgraphs.
    for node, scope in iter_nodes_recursive(model.graph):
        if scope != "main" and ":" in scope:
            # approximate nested-graph presence; exact number isn't used in optimization
            pass
        consume(node)

    # Count nested graph attributes exactly.
    for node, _ in iter_nodes_recursive(model.graph):
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                nested_graph_count += 1
            elif attr.type == onnx.AttributeProto.GRAPHS:
                nested_graph_count += len(attr.graphs)

    # Report model-local function bodies separately. They are not added to default
    # selection coverage because a function call is a distinct model construct and
    # different quantizers may inline/process functions differently.
    for fn in model.functions:
        for node in fn.node:
            consume(node, target=function_body_ops)

    checker_ok: bool | None = None
    checker_error = ""
    if check_model:
        try:
            # Path-based checker is preferred and supports very large protobufs better
            # than serializing an in-memory ModelProto again.
            onnx.checker.check_model(str(path), full_check=False, check_custom_domain=False)
            checker_ok = True
        except Exception as e:
            checker_ok = False
            checker_error = str(e)

    return {
        "ir_version": int(model.ir_version),
        "opset_imports": opset_imports,
        "standard_ops": standard_ops,
        "custom_ops": custom_ops,
        "unresolved_standard_ops": unresolved,
        "coverage_units": coverage_units,
        "function_body_ops": function_body_ops,
        "node_count": node_count,
        "nested_graph_count": nested_graph_count,
        "checker_ok": checker_ok,
        "checker_error": checker_error,
    }


def scan_models(root: Path, args: argparse.Namespace) -> list[ModelInfo]:
    infos: list[ModelInfo] = []
    model_folders = sorted([p for p in root.iterdir() if p.is_dir()])

    for folder in model_folders:
        info = ModelInfo(name=folder.name, folder=folder)
        try:
            yp, ydata, yerr = choose_yaml(folder, args.precision_key)
            if yerr:
                info.status = "skipped"
                info.error = yerr
                infos.append(info)
                continue
            info.yaml_path = yp

            pvals = find_key_values(ydata, args.precision_key)
            normalized = [(v, normalize_precision(v)) for v in pvals]
            recognized = [(v, c) for v, c in normalized if c in CATEGORY_ORDER]
            recognized_categories = {c for _, c in recognized}
            if len(recognized_categories) != 1:
                info.status = "skipped"
                info.precision_raw = " | ".join(map(str, pvals))
                info.error = f"could not resolve a single category from {args.precision_key}={pvals}; normalized={normalized}"
                infos.append(info)
                continue
            info.category = next(iter(recognized_categories))
            info.precision_raw = " | ".join(map(str, pvals))

            op, oerr = choose_onnx(folder, yp, ydata, args.multi_onnx)
            if oerr:
                info.status = "skipped"
                info.error = oerr
                infos.append(info)
                continue
            info.onnx_path = op

            result = analyze_onnx(op, args.coverage_unit, args.check_model)
            for k, v in result.items():
                setattr(info, k, v)

            if args.include_custom_in_selection:
                info.coverage_units |= info.custom_ops

        except Exception as e:
            info.status = "error"
            info.error = f"{type(e).__name__}: {e}"
        infos.append(info)
    return infos


def score_union(selected: list[ModelInfo], freq: Counter[str]) -> tuple[int, float]:
    union = set().union(*(m.coverage_units for m in selected)) if selected else set()
    rarity = sum(1.0 / max(1, freq[o]) for o in union)
    return len(union), rarity


def exact_milp_select(candidates: list[ModelInfo]) -> tuple[list[ModelInfo], str]:
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import lil_matrix
    except Exception as e:
        raise RuntimeError(f"SciPy MILP unavailable: {e}")

    ops = sorted(set().union(*(m.coverage_units for m in candidates)))
    op_index = {op: j for j, op in enumerate(ops)}
    M, O = len(candidates), len(ops)
    nvar = M + O

    freq = Counter()
    for m in candidates:
        freq.update(m.coverage_units)

    # Minimize c^T x. y-op variables receive a very large negative primary reward
    # for each distinct covered operator, plus a tiny rarity tie-breaker.
    BIG = 1_000_000.0
    c = np.zeros(nvar, dtype=float)
    for j, op in enumerate(ops):
        c[M + j] = -(BIG + 1.0 / max(1, freq[op]))

    rows = O + len(CATEGORY_ORDER)
    A = lil_matrix((rows, nvar), dtype=float)
    lb = np.full(rows, -np.inf, dtype=float)
    ub = np.zeros(rows, dtype=float)

    # y_op <= sum selected models containing op
    for j, op in enumerate(ops):
        A[j, M + j] = 1.0
        for i, m in enumerate(candidates):
            if op in m.coverage_units:
                A[j, i] = -1.0
        ub[j] = 0.0

    # Exactly 2 models from each category.
    for ci, cat in enumerate(CATEGORY_ORDER):
        r = O + ci
        for i, m in enumerate(candidates):
            if m.category == cat:
                A[r, i] = 1.0
        lb[r] = 2.0
        ub[r] = 2.0

    bounds = Bounds(np.zeros(nvar), np.ones(nvar))
    integrality = np.ones(nvar, dtype=int)
    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A.tocsr(), lb, ub), options={"presolve": True})
    if not res.success or res.x is None:
        raise RuntimeError(f"MILP failed: {res.message}")

    selected = [m for i, m in enumerate(candidates) if res.x[i] > 0.5]
    if len(selected) != 6:
        raise RuntimeError(f"MILP returned {len(selected)} selected models, expected 6")
    return selected, "exact MILP"


def greedy_select(candidates: list[ModelInfo]) -> tuple[list[ModelInfo], str]:
    freq = Counter()
    for m in candidates:
        freq.update(m.coverage_units)

    selected: list[ModelInfo] = []
    counts = Counter()
    covered: set[str] = set()

    while len(selected) < 6:
        best: ModelInfo | None = None
        best_key = (-1, -1.0, -1, "")
        for m in candidates:
            if m in selected or counts[m.category] >= 2:
                continue
            new = m.coverage_units - covered
            key = (
                len(new),
                sum(1.0 / max(1, freq[o]) for o in new),
                len(m.coverage_units),
                m.name,
            )
            if key > best_key:
                best_key = key
                best = m
        if best is None:
            raise RuntimeError("Unable to satisfy exactly 2 models per category")
        selected.append(best)
        counts[best.category] += 1
        covered |= best.coverage_units

    # Local single-swap optimization within the same category.
    improved = True
    while improved:
        improved = False
        current_score = score_union(selected, freq)
        for si, old in enumerate(list(selected)):
            for new in candidates:
                if new in selected or new.category != old.category:
                    continue
                trial = list(selected)
                trial[si] = new
                trial_score = score_union(trial, freq)
                if trial_score > current_score:
                    selected = trial
                    current_score = trial_score
                    improved = True
                    break
            if improved:
                break

    return selected, "greedy + local swap"


def select_models(infos: list[ModelInfo], args: argparse.Namespace) -> tuple[list[ModelInfo], str]:
    candidates = [m for m in infos if m.status == "ok" and m.category in CATEGORY_ORDER]
    by_cat = Counter(m.category for m in candidates)
    missing = [f"{cat}={by_cat[cat]}" for cat in CATEGORY_ORDER if by_cat[cat] < 2]
    if missing:
        raise RuntimeError("Need at least 2 valid models in each category; found " + ", ".join(missing))

    if args.optimizer in {"auto", "milp"}:
        try:
            return exact_milp_select(candidates)
        except Exception as e:
            if args.optimizer == "milp":
                raise
            print(f"[WARN] Exact MILP unavailable/failed; falling back to greedy: {e}", file=sys.stderr)

    return greedy_select(candidates)


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def export_reports(root: Path, out_dir: Path, infos: list[ModelInfo], selected: list[ModelInfo], method: str, args: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    valid = [m for m in infos if m.status == "ok" and m.category in CATEGORY_ORDER]
    universe = set().union(*(m.coverage_units for m in valid)) if valid else set()
    selected_union = set().union(*(m.coverage_units for m in selected)) if selected else set()

    model_rows = []
    for m in infos:
        model_rows.append({
            "model": m.name,
            "category": m.category,
            "precision_raw": m.precision_raw,
            "status": m.status,
            "error": m.error,
            "yaml": str(m.yaml_path or ""),
            "onnx": str(m.onnx_path or ""),
            "checker_ok": "" if m.checker_ok is None else m.checker_ok,
            "checker_error": m.checker_error,
            "ir_version": m.ir_version or "",
            "opset_imports": json.dumps({display_domain(k): v for k, v in m.opset_imports.items()}, sort_keys=True),
            "node_count": m.node_count,
            "standard_op_count": len(m.standard_ops),
            "custom_op_count": len(m.custom_ops),
            "coverage_unit_count": len(m.coverage_units),
            "standard_ops": ";".join(sorted(m.standard_ops)),
            "custom_ops": ";".join(sorted(m.custom_ops)),
            "unresolved_standard_ops": ";".join(sorted(m.unresolved_standard_ops)),
            "function_body_ops": ";".join(sorted(m.function_body_ops)),
        })
    write_csv(out_dir / "all_models.csv", list(model_rows[0].keys()) if model_rows else ["model"], model_rows)

    selected_set = set(m.name for m in selected)
    selected_rows = []
    for cat in CATEGORY_ORDER:
        cat_models = sorted([m for m in selected if m.category == cat], key=lambda x: (-len(x.coverage_units), x.name))
        for rank, m in enumerate(cat_models, start=1):
            others = [x for x in selected if x is not m]
            other_union = set().union(*(x.coverage_units for x in others)) if others else set()
            exclusive = m.coverage_units - other_union
            selected_rows.append({
                "category": cat,
                "rank_in_category": rank,
                "model": m.name,
                "onnx": str(m.onnx_path),
                "yaml": str(m.yaml_path),
                "model_coverage_units": len(m.coverage_units),
                "exclusive_contribution": len(exclusive),
                "exclusive_ops": ";".join(sorted(exclusive)),
                "all_model_ops": ";".join(sorted(m.coverage_units)),
                "checker_ok": "" if m.checker_ok is None else m.checker_ok,
            })
    write_csv(out_dir / "selected_6.csv", list(selected_rows[0].keys()), selected_rows)

    op_to_models: dict[str, list[ModelInfo]] = defaultdict(list)
    for m in valid:
        for op in m.coverage_units:
            op_to_models[op].append(m)

    op_rows = []
    for op in sorted(universe):
        carriers = op_to_models[op]
        op_rows.append({
            "op": op,
            "model_count": len(carriers),
            "categories": ";".join(sorted({m.category for m in carriers})),
            "selected": op in selected_union,
            "models": ";".join(sorted(m.name for m in carriers)),
            "selected_models": ";".join(sorted(m.name for m in carriers if m.name in selected_set)),
        })
    write_csv(out_dir / "op_coverage.csv", list(op_rows[0].keys()) if op_rows else ["op"], op_rows)

    uncovered_rows = []
    for op in sorted(universe - selected_union):
        carriers = op_to_models[op]
        uncovered_rows.append({
            "op": op,
            "model_count": len(carriers),
            "categories": ";".join(sorted({m.category for m in carriers})),
            "candidate_models": ";".join(sorted(m.name for m in carriers)),
        })
    write_csv(out_dir / "uncovered_ops.csv", list(uncovered_rows[0].keys()) if uncovered_rows else ["op", "model_count", "categories", "candidate_models"], uncovered_rows)

    coverage_pct = (100.0 * len(selected_union) / len(universe)) if universe else 0.0
    lines = [
        "# ONNX PR Model Selection Report",
        "",
        f"- Root: `{root}`",
        f"- Selection method: **{method}**",
        f"- Coverage unit: **{args.coverage_unit}**",
        f"- Custom domains included in optimization: **{args.include_custom_in_selection}**",
        f"- Valid candidate models: **{len(valid)}**",
        f"- Corpus coverage universe: **{len(universe)}** unique units",
        f"- Selected-six coverage: **{len(selected_union)} / {len(universe)} ({coverage_pct:.2f}%)**",
        f"- Uncovered units: **{len(universe - selected_union)}**",
        "",
        "## Selected six",
        "",
        "| Precision | Model | Ops/units | Exclusive contribution | ONNX checker |",
        "|---|---|---:|---:|---|",
    ]
    for row in selected_rows:
        lines.append(f"| {row['category'].upper()} | {row['model']} | {row['model_coverage_units']} | {row['exclusive_contribution']} | {row['checker_ok']} |")

    lines.extend(["", "## Uncovered operators/units", ""])
    if uncovered_rows:
        for row in uncovered_rows:
            lines.append(f"- `{row['op']}` — candidates: {row['candidate_models']}")
    else:
        lines.append("All operator coverage units present in the valid corpus are covered by the selected six.")

    skipped = [m for m in infos if m.status != "ok"]
    lines.extend(["", "## Skipped / failed model folders", ""])
    if skipped:
        for m in skipped:
            lines.append(f"- **{m.name}**: {m.status} — {m.error}")
    else:
        lines.append("None.")

    lines.extend([
        "",
        "## Notes",
        "",
        "- YAML `precision` is authoritative for INT8/INT16/FP16 categorization.",
        "- Standard ONNX domains are optimized for coverage; custom-domain ops are reported separately unless explicitly included.",
        "- Nested subgraph operators (for example in If/Loop/Scan attributes) are included.",
        "- Model-local function body operators are reported but not included in default selection coverage.",
        "- Use `--coverage-unit op-version` when different operator schema versions should count as distinct PR coverage targets.",
    ])
    (out_dir / "selection_report.md").write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Select 2 INT8 + 2 INT16 + 2 FP16 ONNX models maximizing operator coverage")
    p.add_argument("root", type=Path, help="Main folder whose immediate child folders are individual models")
    p.add_argument("--output-dir", type=Path, default=Path("pr_model_selection"), help="Output report directory")
    p.add_argument("--precision-key", default="precision", help="YAML key used for precision category (default: precision)")
    p.add_argument("--coverage-unit", choices=["op", "op-version"], default="op", help="Count op names or effective ONNX schema versions separately")
    p.add_argument("--optimizer", choices=["auto", "milp", "greedy"], default="auto", help="Selection optimizer")
    p.add_argument("--multi-onnx", choices=["skip", "largest"], default="skip", help="Behavior when a folder has multiple ONNX files and YAML does not identify one")
    p.add_argument("--include-custom-in-selection", action="store_true", help="Include custom-domain operators in the maximum-coverage objective")
    p.add_argument("--no-check-model", dest="check_model", action="store_false", help="Skip onnx.checker.check_model for speed")
    p.set_defaults(check_model=True)
    return p


def main() -> int:
    args = build_parser().parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        print(f"ERROR: root folder does not exist or is not a directory: {root}", file=sys.stderr)
        return 2

    infos = scan_models(root, args)
    try:
        selected, method = select_models(infos, args)
    except Exception as e:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        # Still export scan diagnostics if selection fails.
        print(f"ERROR during selection: {e}", file=sys.stderr)
        valid = [m for m in infos if m.status == "ok"]
        # Minimal diagnostics CSV.
        rows = [{"model": m.name, "category": m.category, "status": m.status, "error": m.error, "onnx": str(m.onnx_path or ""), "yaml": str(m.yaml_path or "")} for m in infos]
        write_csv(args.output_dir / "scan_diagnostics.csv", list(rows[0].keys()) if rows else ["model"], rows)
        return 1

    export_reports(root, args.output_dir, infos, selected, method, args)

    valid = [m for m in infos if m.status == "ok" and m.category in CATEGORY_ORDER]
    universe = set().union(*(m.coverage_units for m in valid)) if valid else set()
    selected_union = set().union(*(m.coverage_units for m in selected)) if selected else set()
    pct = (100.0 * len(selected_union) / len(universe)) if universe else 0.0

    print(f"Selection method: {method}")
    print(f"Coverage: {len(selected_union)}/{len(universe)} = {pct:.2f}%")
    for cat in CATEGORY_ORDER:
        print(f"\n{cat.upper()}:")
        for m in sorted([x for x in selected if x.category == cat], key=lambda x: x.name):
            print(f"  - {m.name} ({len(m.coverage_units)} coverage units) -> {m.onnx_path}")
    print(f"\nReports written to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
