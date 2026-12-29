#!/usr/bin/env python3
"""Repo-owned minfer / llama.cpp measurement fixture.

This is a thin orchestration layer around the two measurement authorities:
`minfer bench` and `llama-bench`.  It owns the things that kept being rewritten as
one-off scripts during the #1010 / #1022 campaigns:

* a config-driven cell matrix with strict alternating rounds, per-round JSONL,
  medians/ranges/ratios, distribution separation and pre-registered bars;
* binary/model/prompt provenance (hashes, build commit vs source HEAD, GPU UUID,
  CUDA environment and idle state);
* greedy-identity comparison across binaries / env switches;
* the nsys `cuda_gpu_kern_sum` census and optional expected launch counts.

It is deliberately stdlib-only and offline-testable (`--selftest`) so CI can
protect the parsers without a GPU.  It is not a benchmark engine, a suite runner,
an ncu counter wrapper, or a record author: the records remain human-reviewed.

Usage:
    python3 scripts/bench_matrix.py --selftest
    python3 scripts/bench_matrix.py preflight --config scripts/bench_cells/1010-nuc11.toml --out /tmp/bench
    python3 scripts/bench_matrix.py run --config scripts/bench_cells/1010-nuc11.toml --out /tmp/bench \
        --gpu GPU-... --binary llama=/path/to/llama-bench --binary minfer_pre1005=/path/to/minfer
    python3 scripts/bench_matrix.py report --out /tmp/bench
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any, Iterable

SCHEMA = 1
SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent

# Default engine flags used by the campaign protocol.  They are recorded in every
# run record and can be overridden through the optional `args` list on an arm.
LLAMA_FIXED_ARGS = ["-ngl", "99", "-t", "20", "-ub", "2048", "-fa", "on"]

# Kernel families the nsys census reports.  A config may add/override entries via
# `families = { name = "regex" }` on an nsys case; expected keys must be known.
FAMILY_PATTERNS: dict[str, str] = {
    "quantize_q8_0_a_swz": r"^quantize_q8_0_a_swz\b",
    "quantize_q8_0_a": r"^quantize_q8_0_a\b",
    "quantize_q8_0_pad40": r"^quantize_q8_0_pad40\b",
    "quantize_q8_0": r"^quantize_q8_0\b",
    "rms_norm_quant_swz": r"^rms_norm_quant_swz",
    "rms_norm_quant_swz_nw": r"^rms_norm_quant_swz_nw\b",
    "rms_norm_quant_swz_mode1": r"^rms_norm_quant_swz(?!_nw)",
    "swiglu_quant_swz": r"^swiglu_quant_swz",
    "swiglu_quant_swz_nw": r"^swiglu_quant_swz_nw\b",
    "swiglu_quant_swz_mode1": r"^swiglu_quant_swz(?!_nw)",
    "fa_prefill_kv": r"^fa_prefill_kv",
    "mmq_raw_wide_nt": r"^mmq_raw_wide_nt",
    "mmq_raw_nb_bt": r"^mmq_raw_nb_bt",
    "mmq_nt": r"^mmq_nt",
    "gemm_f16_nt": r"^gemm_f16_nt",
    "gqa_attn_f32_f16kv": r"^gqa_attn_f32_f16kv",
}

FAMILY_NAMES = tuple(FAMILY_PATTERNS)


class BenchError(RuntimeError):
    """A configuration, provenance or measurement-harness error."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def expand_path(raw: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(raw))))


def commit_matches(expected: str | None, actual: str | None) -> bool:
    if not expected or not actual:
        return False
    e, a = expected.strip().lower(), actual.strip().lower()
    if not e or not a:
        return False
    return a.startswith(e) or e.startswith(a)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")


def print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=False))


def parse_kv_list(items: Iterable[str], what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise BenchError(f"{what}: expected KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = value
    return out


# ---------------------------------------------------------------------------
# Config loading and validation
# ---------------------------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    path = path.resolve()
    try:
        cfg = tomllib.loads(path.read_text())
    except FileNotFoundError as exc:
        raise BenchError(f"config not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise BenchError(f"config {path} is not valid TOML: {exc}") from exc
    cfg["_path"] = str(path)
    cfg["_sha256"] = sha256_file(path)
    validate_config(cfg)
    return cfg


def _as_str_map(value: Any, where: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise BenchError(f"{where} must be a table of string values")
    out: dict[str, str] = {}
    for k, v in value.items():
        if isinstance(v, (dict, list)):
            raise BenchError(f"{where}.{k} must be a scalar string")
        out[str(k)] = str(v)
    return out


def validate_config(cfg: dict[str, Any]) -> None:
    run = cfg.get("run")
    if not isinstance(run, dict):
        raise BenchError("config needs a [run] table")
    if not str(run.get("name", "")).strip():
        raise BenchError("config [run].name is required")
    if "require_zero_plane_skips" in run and not isinstance(run["require_zero_plane_skips"], bool):
        raise BenchError("[run].require_zero_plane_skips must be true or false")
    binaries = cfg.get("binaries", {})
    if not isinstance(binaries, dict):
        raise BenchError("[binaries] must be a table of label = path")
    models = cfg.get("models", {})
    if not isinstance(models, dict) or not models:
        raise BenchError("config needs at least one model under [models]")
    for key, spec in models.items():
        _model_parts_spec(spec, f"models.{key}")
    cells = cfg.get("cell", [])
    identities = cfg.get("identity", [])
    nsys_cases = cfg.get("nsys", [])
    if not isinstance(cells, list) or not isinstance(identities, list) or not isinstance(nsys_cases, list):
        raise BenchError("cell, identity and nsys sections must be arrays of tables")
    seen_cells: set[str] = set()
    for i, cell in enumerate(cells):
        where = f"cell[{i}]"
        if not isinstance(cell, dict):
            raise BenchError(f"{where} must be a table")
        name = str(cell.get("name", "")).strip()
        if not name:
            raise BenchError(f"{where}.name is required")
        if name in seen_cells:
            raise BenchError(f"duplicate cell name: {name}")
        seen_cells.add(name)
        model = str(cell.get("model", ""))
        if model not in models:
            raise BenchError(f"{where} ({name}): unknown model {model!r}")
        mode = cell.get("mode", "prefill")
        if mode not in ("prefill", "decode"):
            raise BenchError(f"{where} ({name}): mode must be prefill or decode")
        order = cell.get("order", "alternate")
        if order not in ("alternate", "fixed"):
            raise BenchError(f"{where} ({name}): order must be alternate or fixed")
        if mode == "prefill":
            if not isinstance(cell.get("pp"), int) or cell["pp"] <= 0:
                raise BenchError(f"{where} ({name}): prefill cell needs a positive integer pp")
        # #851: a decode cell may carry `pp` > 0 to measure decode at depth:
        # minfer runs `-p pp -n n` (prefill then decode); llama-bench runs
        # `-p 0 -n n -d pp`. pp = 0 (or absent) is the existing empty-KV cell.
        if mode == "decode" and "pp" in cell:
            if not isinstance(cell["pp"], int) or cell["pp"] < 0:
                raise BenchError(
                    f"{where} ({name}): decode pp must be a non-negative integer (prefill depth)")
        if cell.get("minfer_n") is not None and not isinstance(cell["minfer_n"], int):
            raise BenchError(f"{where} ({name}): minfer_n must be an integer")
        if cell.get("reps") is not None and (not isinstance(cell["reps"], int) or cell["reps"] <= 0):
            raise BenchError(f"{where} ({name}): reps must be a positive integer")
        if cell.get("rounds") is not None and (not isinstance(cell["rounds"], int) or cell["rounds"] <= 0):
            raise BenchError(f"{where} ({name}): rounds must be a positive integer")
        if "peak_vram" in cell and not isinstance(cell["peak_vram"], bool):
            raise BenchError(f"{where} ({name}): peak_vram must be true or false")
        arms = cell.get("arm", [])
        if not isinstance(arms, list) or not arms:
            raise BenchError(f"{where} ({name}) needs at least one [[cell.arm]]")
        labels: set[str] = set()
        for j, arm in enumerate(arms):
            aw = f"{where} ({name}) arm[{j}]"
            if not isinstance(arm, dict):
                raise BenchError(f"{aw} must be a table")
            label = str(arm.get("label", "")).strip()
            if not label or label in labels:
                raise BenchError(f"{aw}: missing or duplicate label {label!r}")
            labels.add(label)
            kind = arm.get("kind")
            if kind not in ("minfer", "llama"):
                raise BenchError(f"{aw}: kind must be minfer or llama")
            if not arm.get("binary"):
                raise BenchError(f"{aw}: binary label is required")
            _as_str_map(arm.get("env"), f"{aw}.env")
            if "args" in arm and not isinstance(arm["args"], list):
                raise BenchError(f"{aw}.args must be an array")
        bars = cell.get("bars", [])
        if not isinstance(bars, list):
            raise BenchError(f"{where} ({name}): bars must be an array of tables")
        for bi, bar in enumerate(bars):
            bw = f"{where} ({name}) bars[{bi}]"
            if not isinstance(bar, dict):
                raise BenchError(f"{bw} must be a table")
            for key in ("arm", "base"):
                if bar.get(key) not in labels:
                    raise BenchError(f"{bw}: {key}={bar.get(key)!r} is not an arm label")
            if ("min_pct" in bar) == ("min_ratio" in bar):
                raise BenchError(f"{bw}: set exactly one of min_pct or min_ratio")
            if "min_pct" in bar and not isinstance(bar["min_pct"], (int, float)):
                raise BenchError(f"{bw}: min_pct must be a number")
            if "min_ratio" in bar and not isinstance(bar["min_ratio"], (int, float)):
                raise BenchError(f"{bw}: min_ratio must be a number")
    seen_ids: set[str] = set()
    for i, case in enumerate(identities):
        where = f"identity[{i}]"
        if not isinstance(case, dict):
            raise BenchError(f"{where} must be a table")
        name = str(case.get("name", "")).strip()
        if not name or name in seen_ids:
            raise BenchError(f"{where}: missing or duplicate name {name!r}")
        seen_ids.add(name)
        if str(case.get("model", "")) not in models:
            raise BenchError(f"{where} ({name}): unknown model {case.get('model')!r}")
        if not case.get("prompt"):
            raise BenchError(f"{where} ({name}): prompt is required")
        if not isinstance(case.get("tokens", 40), int):
            raise BenchError(f"{where} ({name}): tokens must be an integer")
        if case.get("expected_prompt_tokens") is not None and not isinstance(case["expected_prompt_tokens"], int):
            raise BenchError(f"{where} ({name}): expected_prompt_tokens must be an integer")
        arms = case.get("arm", [])
        if not isinstance(arms, list) or not arms:
            raise BenchError(f"{where} ({name}) needs at least one [[identity.arm]]")
        labels: set[str] = set()
        for j, arm in enumerate(arms):
            aw = f"{where} ({name}) arm[{j}]"
            if not isinstance(arm, dict):
                raise BenchError(f"{aw} must be a table")
            label = str(arm.get("label", "")).strip()
            if not label or label in labels:
                raise BenchError(f"{aw}: missing or duplicate label {label!r}")
            labels.add(label)
            if arm.get("kind", "minfer") != "minfer":
                raise BenchError(f"{aw}: identity arms must be kind=minfer")
            if not arm.get("binary"):
                raise BenchError(f"{aw}: binary label is required")
            _as_str_map(arm.get("env"), f"{aw}.env")
    seen_nsys: set[str] = set()
    for i, case in enumerate(nsys_cases):
        where = f"nsys[{i}]"
        if not isinstance(case, dict):
            raise BenchError(f"{where} must be a table")
        name = str(case.get("name", "")).strip()
        if not name or name in seen_nsys:
            raise BenchError(f"{where}: missing or duplicate name {name!r}")
        seen_nsys.add(name)
        if str(case.get("model", "")) not in models:
            raise BenchError(f"{where} ({name}): unknown model {case.get('model')!r}")
        if not case.get("binary"):
            raise BenchError(f"{where} ({name}): binary label is required")
        mode = str(case.get("mode", "prefill"))
        if mode not in ("prefill", "decode"):
            raise BenchError(f"{where} ({name}): mode must be prefill or decode")
        if mode == "prefill":
            if case.get("pp") is not None and (not isinstance(case["pp"], int) or case["pp"] <= 0):
                raise BenchError(f"{where} ({name}): pp must be a positive integer")
        else:
            # A decode census profiles `bench -p 0 -n N -r 1`; a context prefill
            # in the same invocation would mix prefill and decode launches into
            # one count, so it is refused rather than silently ignored.
            if case.get("pp") not in (None, 0):
                raise BenchError(
                    f"{where} ({name}): a decode nsys case profiles `bench -p 0 -n N`; "
                    "pp must be 0 or omitted"
                )
            n = case.get("n")
            if not isinstance(n, int) or n <= 0:
                raise BenchError(f"{where} ({name}): decode nsys case needs a positive integer n")
        graph_trace = str(case.get("graph_trace", "graph"))
        if graph_trace not in ("graph", "node"):
            raise BenchError(f"{where} ({name}): graph_trace must be graph or node")
        _as_str_map(case.get("env"), f"{where}.env")
        custom = _as_str_map(case.get("families"), f"{where}.families")
        for fname, rx in custom.items():
            try:
                re.compile(rx)
            except re.error as exc:
                raise BenchError(f"{where}.families.{fname}: bad regex: {exc}") from exc
            if fname in FAMILY_PATTERNS:
                raise BenchError(f"{where}.families.{fname}: already a built-in family")
        expect = case.get("expect", {})
        if not isinstance(expect, dict):
            raise BenchError(f"{where}.expect must be a table")
        known = set(FAMILY_NAMES) | set(custom) | {"total_kernel_launches"}
        for key, val in expect.items():
            if key not in known:
                raise BenchError(f"{where}.expect.{key}: unknown family (known: {', '.join(sorted(known))})")
            if not isinstance(val, int) or val < 0:
                raise BenchError(f"{where}.expect.{key} must be a non-negative integer")


def _model_parts_spec(spec: Any, where: str) -> list[dict[str, Any]]:
    if isinstance(spec, str):
        return [{"file": spec}]
    if not isinstance(spec, dict):
        raise BenchError(f"{where} must be a path string or table")
    if "parts" in spec:
        parts = spec["parts"]
        if not isinstance(parts, list) or not parts:
            raise BenchError(f"{where}.parts must be a non-empty array")
        out = []
        for idx, item in enumerate(parts):
            if isinstance(item, str):
                out.append({"file": item})
            elif isinstance(item, dict) and item.get("file"):
                out.append(dict(item))
            else:
                raise BenchError(f"{where}.parts[{idx}] needs a file")
        return out
    if not spec.get("path"):
        raise BenchError(f"{where} needs path or parts")
    return [{"file": spec["path"], "sha256": spec.get("sha256")}]


# ---------------------------------------------------------------------------
# Parsers (pure, selftested)
# ---------------------------------------------------------------------------


def _json_arrays(text: str):
    dec = json.JSONDecoder()
    pos = 0
    while True:
        idx = text.find("[", pos)
        if idx < 0:
            return
        try:
            obj, end = dec.raw_decode(text[idx:])
        except Exception:
            pos = idx + 1
            continue
        if isinstance(obj, list):
            yield obj
        pos = idx + max(1, end)


def _find_test_item(text: str, test: str):
    for arr in _json_arrays(text):
        for item in arr:
            if isinstance(item, dict) and item.get("test") == test:
                return item, arr
    return None, None


def parse_minfer_output(text: str, test: str) -> dict[str, Any] | None:
    item, _ = _find_test_item(text, test)
    if item is None:
        m = re.search(rf"\b{re.escape(test)}\s*\|\s*([0-9]+(?:\.[0-9]+)?)", text)
        if not m:
            return None
        return {"value": float(m.group(1)), "samples": [], "source": "table",
                "build_commit": None, "optional_planes": None}
    value = None
    for key in ("ts_mean", "mean", "value", "avg_ts"):
        if isinstance(item.get(key), (int, float)):
            value = float(item[key])
            break
    if value is None:
        return None
    samples = [float(x) for x in item.get("samples_ts", []) if isinstance(x, (int, float))]
    # #1133: the optional-plane report is optional/purely-additive; older
    # binaries (and the table fallback) have none, so it normalizes to None.
    planes = item.get("optional_planes")
    return {"value": value, "samples": samples, "source": "json", "build_commit": None,
            "optional_planes": planes if isinstance(planes, dict) else None}


def _plane_totals(report: Any) -> tuple[int | None, int | None, list[str]]:
    """`(admitted, skipped, skipped_family_names)` from a bench optional_planes report.

    `None` for both counts when the report is absent (a non-CUDA arm or an
    older binary); `_plane_totals(None) == (None, None, [])`.
    """
    if not isinstance(report, dict):
        return None, None, []
    admitted = report.get("admitted")
    skipped = report.get("skipped")
    families: list[str] = []
    for item in report.get("skipped_families") or []:
        if isinstance(item, dict) and isinstance(item.get("family"), str):
            families.append(item["family"])
    return (
        admitted if isinstance(admitted, int) else None,
        skipped if isinstance(skipped, int) else None,
        families,
    )


def _find_llama_item(text: str, test: str):
    item, arr = _find_test_item(text, test)
    if item is not None:
        return item, arr
    m = re.fullmatch(r"(pp|tg)(\d+)", test)
    if not m:
        return None, None
    kind, n = m.group(1), int(m.group(2))
    for arr in _json_arrays(text):
        for item in arr:
            if not isinstance(item, dict) or not isinstance(item.get("avg_ts"), (int, float)):
                continue
            if kind == "pp" and item.get("n_prompt") == n and item.get("n_gen") == 0:
                return item, arr
            if kind == "tg" and item.get("n_gen") == n and item.get("n_prompt") == 0:
                return item, arr
        # A single older-format row with no test/n_prompt/n_gen is still unambiguous.
        if len(arr) == 1 and isinstance(arr[0], dict) and "avg_ts" in arr[0] \
                and "test" not in arr[0] and "n_prompt" not in arr[0] and "n_gen" not in arr[0]:
            return arr[0], arr
    return None, None


def parse_llama_output(text: str, test: str) -> dict[str, Any] | None:
    item, arr = _find_llama_item(text, test)
    if item is None:
        m = re.search(rf"\b{re.escape(test)}\s*\|\s*([0-9]+(?:\.[0-9]+)?)", text)
        if not m:
            return None
        return {"value": float(m.group(1)), "samples": [], "source": "table", "build_commit": None}
    value = None
    for key in ("avg_ts", "ts_mean", "mean", "value"):
        if isinstance(item.get(key), (int, float)):
            value = float(item[key])
            break
    if value is None:
        return None
    samples = [float(x) for x in item.get("samples_ts", []) if isinstance(x, (int, float))]
    build = item.get("build_commit")
    if not build and arr:
        for other in arr:
            if isinstance(other, dict) and other.get("build_commit"):
                build = other["build_commit"]
                break
    return {"value": value, "samples": samples, "source": "json", "build_commit": str(build) if build else None}


def parse_identity_output(text: str) -> dict[str, Any]:
    lines = text.splitlines()
    prompt_tokens = None
    for line in lines:
        m = re.match(r"^Prompt:\s*(\d+)\s+tokens\b", line.strip())
        if m:
            prompt_tokens = int(m.group(1))
            break
    start = None
    end = None
    for i, line in enumerate(lines):
        if line.startswith("Prefill:") and start is None:
            start = i + 1
        elif line.startswith("Generated:") and start is not None:
            end = i
            break
    if start is None:
        return {"prompt_tokens": prompt_tokens, "text": None, "sha256": None, "error": "no Prefill line"}
    seg = "\n".join(lines[start:end] if end is not None else lines[start:]).strip("\n")
    if not seg:
        return {"prompt_tokens": prompt_tokens, "text": None, "sha256": None, "error": "empty generated output"}
    return {"prompt_tokens": prompt_tokens, "text": seg, "sha256": sha256_text(seg), "error": None}


def normalize_kernel(name: str) -> str:
    n = name.strip()
    if n.startswith("void "):
        n = n[5:].lstrip()
    return n


def parse_nsys_csv(text: str) -> list[dict[str, Any]]:
    """Parse `nsys stats --report cuda_gpu_kern_sum --format csv` output."""
    rows: list[dict[str, Any]] = []
    reader = csv.reader(text.splitlines())
    header: list[str] | None = None
    for row in reader:
        cells = [c.strip() for c in row]
        if header is None:
            if "Name" in cells and "Instances" in cells:
                header = cells
            continue
        if not row or len(row) < len(header):
            continue
        d = {header[i]: row[i].strip() for i in range(len(header))}
        name = d.get("Name", "")
        if not name:
            continue
        try:
            count = int(float(d.get("Instances", "0").replace(",", "")))
        except ValueError:
            count = 0
        try:
            total_ns = float(d.get("Total Time (ns)", "0").replace(",", ""))
        except ValueError:
            total_ns = 0.0
        rows.append({"name": normalize_kernel(name), "count": count, "total_ns": total_ns})
    return rows


def nsys_families(rows: list[dict[str, Any]], custom: dict[str, str] | None = None) -> dict[str, int]:
    patterns = dict(FAMILY_PATTERNS)
    patterns.update(custom or {})
    out = {name: 0 for name in patterns}
    for row in rows:
        for name, rx in patterns.items():
            if re.search(rx, row["name"]):
                out[name] += row["count"]
    return out


def aggregate_nsys(rows: list[dict[str, Any]], custom: dict[str, str] | None = None) -> dict[str, Any]:
    families = nsys_families(rows, custom)
    top_by_name: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = top_by_name.setdefault(row["name"], {"name": row["name"], "count": 0, "total_ns": 0.0})
        entry["count"] += row["count"]
        entry["total_ns"] += row["total_ns"]
    top = sorted(top_by_name.values(), key=lambda x: (-x["count"], x["name"]))[:30]
    return {
        "total_kernel_launches": sum(r["count"] for r in rows),
        "families": families,
        "top": top,
    }


def nsys_expected_check(summary: dict[str, Any], expect: dict[str, int]) -> tuple[list[dict[str, Any]], bool]:
    checks: list[dict[str, Any]] = []
    ok = True
    for key, want in expect.items():
        if key == "total_kernel_launches":
            got = summary["total_kernel_launches"]
        else:
            got = summary["families"].get(key)
        passed = got == want
        ok = ok and passed
        checks.append({"key": key, "expected": want, "actual": got, "pass": passed})
    return checks, ok


# ---------------------------------------------------------------------------
# Path / binary / model / prompt resolution
# ---------------------------------------------------------------------------


def resolve_binary_path(label: str, configured: str | None) -> Path:
    if not configured:
        raise BenchError(
            f"binary label {label!r} has no path: set [binaries].{label} or pass --binary {label}=PATH"
        )
    p = expand_path(configured)
    if p.is_absolute():
        if not p.is_file():
            raise BenchError(f"binary {label!r} not found at {p}")
        return p.resolve()
    if os.sep in str(configured) or configured.startswith("."):
        cand = p.resolve()
        if cand.is_file():
            return cand
        raise BenchError(f"binary {label!r} not found at {cand}")
    found = shutil.which(str(configured))
    if not found:
        raise BenchError(f"binary {label!r} ({configured!r}) is not on PATH; pass --binary {label}=PATH")
    return Path(found).resolve()


def binary_kinds(cfg: dict[str, Any], selected_cells, selected_identity, selected_nsys) -> dict[str, str]:
    kinds: dict[str, str] = {}
    for cell in selected_cells:
        for arm in cell.get("arm", []):
            label, kind = str(arm["binary"]), str(arm["kind"])
            if label in kinds and kinds[label] != kind:
                raise BenchError(f"binary label {label!r} is used as both {kinds[label]} and {kind}")
            kinds[label] = kind
    for case in selected_identity:
        for arm in case.get("arm", []):
            label, kind = str(arm["binary"]), "minfer"
            if label in kinds and kinds[label] != kind:
                raise BenchError(f"binary label {label!r} is used as both {kinds[label]} and {kind}")
            kinds[label] = kind
    for case in selected_nsys:
        label, kind = str(case["binary"]), "minfer"
        if label in kinds and kinds[label] != kind:
            raise BenchError(f"binary label {label!r} is used as both {kinds[label]} and {kind}")
        kinds[label] = kind
    return kinds


def model_parts(spec: Any, models_root: Path) -> list[dict[str, Any]]:
    parts = []
    for item in _model_parts_spec(spec, "model"):
        file = str(item["file"])
        path = expand_path(file)
        if not path.is_absolute():
            path = (models_root / path)
        parts.append({
            "file": file,
            "path": str(path.resolve()),
            "expected_sha256": item.get("sha256"),
        })
    return parts


def resolve_models(cfg: dict[str, Any], names: Iterable[str], models_root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(set(names)):
        if name not in cfg["models"]:
            raise BenchError(f"unknown model {name!r}")
        parts = model_parts(cfg["models"][name], models_root)
        for part in parts:
            p = Path(part["path"])
            if not p.is_file():
                raise BenchError(f"model {name!r}: file not found: {p}")
        out[name] = {"first_part": parts[0]["path"], "parts": parts}
    return out


def resolve_prompt(raw: str, config_path: Path) -> Path:
    p = expand_path(raw)
    candidates = [p] if p.is_absolute() else [REPO_ROOT / p, Path.cwd() / p, config_path.parent / p]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise BenchError(f"prompt not found: {raw} (looked in {', '.join(str(c) for c in candidates)})")


def resolve_prompts(cfg: dict[str, Any], cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    cfg_path = Path(cfg["_path"])
    out: dict[str, dict[str, Any]] = {}
    for case in cases:
        path = resolve_prompt(str(case["prompt"]), cfg_path)
        sha = sha256_file(path)
        expected = case.get("prompt_sha256")
        if expected and not sha.startswith(str(expected)):
            raise BenchError(
                f"identity {case['name']}: prompt sha256 {sha} does not match expected {expected}"
            )
        out[case["name"]] = {"path": str(path), "sha256": sha, "expected_sha256": expected}
    return out


def build_runtime_env(gpu: str | None, cuda_home: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if cuda_home:
        ch = expand_path(cuda_home).resolve()
        env["CUDA_HOME"] = str(ch)
        env["PATH"] = str(ch / "bin") + os.pathsep + env.get("PATH", "")
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    env.update(extra or {})
    return env


# ---------------------------------------------------------------------------
# Preflight / provenance
# ---------------------------------------------------------------------------


def _run_capture(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 30) -> dict[str, Any]:
    try:
        p = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=timeout)
        return {
            "cmd": cmd,
            "rc": p.returncode,
            "stdout": p.stdout,
            "stderr": p.stderr,
        }
    except FileNotFoundError:
        return {"cmd": cmd, "rc": 127, "stdout": "", "stderr": "not found"}
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "rc": 124, "stdout": "", "stderr": "timeout"}


def probe_gpu(allow_busy: bool) -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "error": "nvidia-smi not found", "gpus": [], "apps": []}
    q = _run_capture(
        [
            smi,
            "--query-gpu=index,uuid,name,compute_cap,driver_version,memory.total,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        timeout=30,
    )
    if q["rc"] != 0:
        return {"available": False, "error": (q["stderr"] or q["stdout"]).strip(), "gpus": [], "apps": []}
    gpus = []
    for row in csv.reader(q["stdout"].splitlines()):
        if not row:
            continue
        cells = [c.strip() for c in row]
        if len(cells) < 8:
            continue
        try:
            total = float(cells[5])
            util = float(cells[6])
            used = float(cells[7])
        except ValueError:
            total = util = used = 0.0
        idle = util == 0 and used <= max(512.0, total * 0.05)
        gpus.append({
            "index": int(cells[0]) if cells[0].isdigit() else cells[0],
            "uuid": cells[1],
            "name": cells[2],
            "compute_cap": cells[3],
            "driver_version": cells[4],
            "memory_total_mib": total,
            "utilization_gpu_pct": util,
            "memory_used_mib": used,
            "idle_by_usage": idle,
        })
    app_query = _run_capture(
        [smi, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        timeout=30,
    )
    apps = []
    if app_query["rc"] == 0:
        for row in csv.reader(app_query["stdout"].splitlines()):
            if not row:
                continue
            cells = [c.strip() for c in row]
            apps.append({"pid": cells[0], "process": cells[1] if len(cells) > 1 else "", "used_memory_mib": cells[2] if len(cells) > 2 else ""})
    for g in gpus:
        g["idle"] = bool(g["idle_by_usage"] and not apps)
    return {"available": True, "gpus": gpus, "apps": apps, "nvidia_smi": smi}


def probe_cuda(cuda_home: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {"cuda_home": None, "nvcc": None, "version": None}
    ch = expand_path(cuda_home) if cuda_home else None
    if ch:
        out["cuda_home"] = str(ch.resolve())
        cand = ch / "bin" / "nvcc"
        if cand.is_file():
            out["nvcc"] = str(cand.resolve())
    if not out["nvcc"]:
        found = shutil.which("nvcc")
        if found:
            out["nvcc"] = str(Path(found).resolve())
    if out["nvcc"]:
        r = _run_capture([out["nvcc"], "--version"], timeout=20)
        text = (r["stdout"] + r["stderr"]).strip().splitlines()
        # The version line is usually the last non-empty line ("Build cuda_.../...").
        for line in reversed(text):
            if "release" in line or line.lower().startswith("build "):
                out["version"] = line.strip()
                break
        if out["version"] is None and text:
            out["version"] = text[-1].strip()
    return out


def probe_binary(label: str, path: Path, kind: str, version_env: dict[str, str] | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "label": label,
        "kind": kind,
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "version": None,
    }
    if kind == "minfer":
        r = _run_capture([str(path), "--version"], env=version_env, timeout=15)
        text = (r["stdout"] + r["stderr"]).strip()
        info["version"] = text.splitlines()[0] if text else None
        info["version_rc"] = r["rc"]
    return info


def preflight(
    cfg: dict[str, Any],
    *,
    outdir: Path,
    gpu: str | None,
    models_root: Path,
    binary_overrides: dict[str, str],
    cuda_home: str | None,
    llama_commit: str | None,
    allow_busy: bool,
    no_gpu_probe: bool,
    selected_cells: list[dict[str, Any]],
    selected_identity: list[dict[str, Any]],
    selected_nsys: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg_path = Path(cfg["_path"])
    kinds = binary_kinds(cfg, selected_cells, selected_identity, selected_nsys)
    configured = _as_str_map(cfg.get("binaries", {}), "binaries")
    configured.update(binary_overrides)
    binaries: dict[str, dict[str, Any]] = {}
    for label in sorted(kinds):
        path = resolve_binary_path(label, configured.get(label))
        binaries[label] = probe_binary(label, path, kinds[label])

    model_names: set[str] = set()
    for cell in selected_cells:
        model_names.add(str(cell["model"]))
    for case in selected_identity:
        model_names.add(str(case["model"]))
    for case in selected_nsys:
        model_names.add(str(case["model"]))
    models = resolve_models(cfg, model_names, models_root)
    for name, spec in models.items():
        for part in spec["parts"]:
            p = Path(part["path"])
            sha = sha256_file(p)
            part["sha256"] = sha
            if part["expected_sha256"] and not sha.startswith(str(part["expected_sha256"])):
                raise BenchError(
                    f"model {name!r}: {p} sha256 {sha} does not match expected {part['expected_sha256']}"
                )
            part["sha256_match"] = None if not part["expected_sha256"] else True

    prompts = resolve_prompts(cfg, selected_identity)

    host = {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "system": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
        "cwd": str(Path.cwd()),
    }
    cuda = probe_cuda(cuda_home or cfg.get("run", {}).get("cuda_home") or os.environ.get("CUDA_HOME"))
    gpu_probe = {"skipped": True, "gpus": [], "apps": []} if no_gpu_probe else probe_gpu(allow_busy)
    gpu_idle = None
    if gpu:
        if gpu_probe.get("available"):
            match = next((g for g in gpu_probe["gpus"] if g["uuid"] == gpu), None)
            if match is None:
                raise BenchError(f"GPU UUID {gpu!r} not found (available: {[g['uuid'] for g in gpu_probe['gpus']]})")
            gpu_idle = bool(match.get("idle"))
            if not gpu_idle and not allow_busy:
                raise BenchError(
                    f"GPU {gpu} is not idle (util={match.get('utilization_gpu_pct')}%, "
                    f"used={match.get('memory_used_mib')} MiB, apps={gpu_probe.get('apps')}); "
                    "pass --allow-busy to record a co-tenanted run"
                )
        else:
            gpu_idle = None

    expected_commit = llama_commit or cfg.get("run", {}).get("llama_build_commit")
    env = {
        "schema": SCHEMA,
        "generated_at": now_iso(),
        "run": str(cfg["run"]["name"]),
        "config": {"path": str(cfg_path), "sha256": cfg["_sha256"]},
        "host": host,
        "gpu_selection": gpu,
        "gpu_idle": gpu_idle,
        "gpu_probe": gpu_probe,
        "cuda": cuda,
        "llama_build_commit_expected": expected_commit,
        "binaries": binaries,
        "models": models,
        "prompts": prompts,
    }
    write_json(outdir / "env.json", env)
    return env, {"binaries": binaries, "models": models, "prompts": prompts, "expected_llama_commit": expected_commit}


# ---------------------------------------------------------------------------
# Cell runner
# ---------------------------------------------------------------------------


def _cell_settings(cfg: dict[str, Any], cell: dict[str, Any]) -> dict[str, Any]:
    run = cfg.get("run", {})
    mode = cell.get("mode", "prefill")
    pp = int(cell.get("pp", 0))
    n = int(cell.get("minfer_n", 8 if mode == "prefill" else 128))
    reps = int(cell.get("reps", run.get("minfer_reps", 3)))
    n_ctx = int(cell.get("n_ctx", run.get("n_ctx", 4096)))
    rounds = int(cell.get("rounds", run.get("rounds", 5)))
    order = cell.get("order", "alternate")
    timeout = int(cell.get("timeout", run.get("timeout", 1800)))
    test = f"pp{pp}" if mode == "prefill" else f"tg{n}"
    return {"mode": mode, "pp": pp, "n": n, "reps": reps, "n_ctx": n_ctx,
            "rounds": rounds, "order": order, "timeout": timeout, "test": test}


def build_arm_command(arm: dict[str, Any], cell: dict[str, Any], settings: dict[str, Any],
                      binaries: dict[str, dict[str, Any]], model_path: str) -> list[str]:
    kind = arm["kind"]
    extra = [str(x) for x in arm.get("args", [])]
    if kind == "minfer":
        bin_path = binaries[arm["binary"]]["path"]
        cmd = [bin_path, "bench"]
        if settings["mode"] == "prefill":
            cmd += ["-p", str(settings["pp"]), "-n", str(settings["n"])]
        else:
            # #851: `pp` on a decode cell is the prefill depth for the decode
            # measurement (minfer's tg test always prefills first); 0 keeps the
            # empty-KV protocol.
            cmd += ["-p", str(settings["pp"]), "-n", str(settings["n"])]
        cmd += ["-r", str(settings["reps"]), "--n-ctx", str(settings["n_ctx"]), "-o", "json"]
        cmd += extra + [model_path]
        return cmd
    bin_path = binaries[arm["binary"]]["path"]
    if settings["mode"] == "prefill":
        p_arg, n_arg = str(settings["pp"]), "0"
    else:
        p_arg, n_arg = "0", str(settings["n"])
    depth_args = ["-d", str(settings["pp"])] if settings["mode"] == "decode" and settings["pp"] > 0 else []
    cmd = [bin_path, "-p", p_arg, "-n", n_arg, "-r", str(settings["reps"])] + depth_args + LLAMA_FIXED_ARGS
    if not any(a in extra for a in ("-o", "--output")):
        cmd += ["-o", "json"]
    cmd += extra + ["-m", model_path]
    return cmd


def probe_vram_used_mib(gpu: str | None) -> float | None:
    """One `nvidia-smi` memory-used sample (MiB) for the selected GPU UUID, or None."""
    smi = shutil.which("nvidia-smi")
    if not smi or not gpu:
        return None
    q = _run_capture(
        [smi, "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        timeout=5,
    )
    if q["rc"] != 0:
        return None
    try:
        return float(q["stdout"].strip().splitlines()[0])
    except (ValueError, IndexError):
        return None


def _run_sampled(
    cmd: list[str], *, env: dict[str, str], timeout: int, gpu: str | None, log_path: Path
) -> tuple[int, str, float | None, int, float]:
    """Run a command while sampling GPU memory, writing stdout+stderr to `log_path`.

    #1038 needed a load/run peak VRAM that the contract parser cannot report; the
    sampler is opt-in per cell (`peak_vram = true`) so ordinary timing cells pay
    nothing. It returns (exit, log text, peak MiB, sample count, wall seconds).
    """
    t0 = time.time()
    peak: float | None = None
    samples = 0
    rc = 124
    with log_path.open("w") as f:
        p = subprocess.Popen(cmd, env=env, text=True, stdout=f, stderr=subprocess.STDOUT)
        try:
            while True:
                used = probe_vram_used_mib(gpu)
                if used is not None:
                    peak = used if peak is None else max(peak, used)
                    samples += 1
                code = p.poll()
                if code is not None:
                    rc = code
                    break
                if time.time() - t0 > timeout:
                    p.kill()
                    try:
                        p.wait(timeout=5)
                    except Exception:
                        pass
                    with log_path.open("a") as af:
                        af.write("\nTIMEOUT\n")
                    rc = 124
                    break
                time.sleep(0.1)
        finally:
            if p.poll() is None:
                p.kill()
                try:
                    p.wait(timeout=5)
                except Exception:
                    pass
    return rc, log_path.read_text(), peak, samples, time.time() - t0


def run_cells(
    cfg: dict[str, Any],
    *,
    outdir: Path,
    env: dict[str, Any],
    ctx: dict[str, Any],
    cells: list[dict[str, Any]],
    gpu: str,
    resume: bool,
    cuda_home: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    rounds_path = outdir / "rounds.jsonl"
    logs_dir = outdir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    existing: dict[tuple[str, int, str], dict[str, Any]] = {}
    if resume and rounds_path.exists():
        for line in rounds_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                existing[(rec.get("cell"), rec.get("round"), rec.get("arm"))] = rec
            except Exception:
                errors.append(f"could not parse existing rounds.jsonl line: {line[:80]}")
    new_records: list[dict[str, Any]] = []
    with rounds_path.open("a" if existing else "w") as handle:
        for cell in cells:
            settings = _cell_settings(cfg, cell)
            model_path = ctx["models"][cell["model"]]["first_part"]
            arms = list(cell["arm"])
            for rnd in range(1, settings["rounds"] + 1):
                order = [a["label"] for a in arms]
                if settings["order"] == "alternate" and rnd % 2 == 0:
                    order = list(reversed(order))
                by_label = {a["label"]: a for a in arms}
                for label in order:
                    arm = by_label[label]
                    key = (cell["name"], rnd, label)
                    prior = existing.get(key)
                    if prior and prior.get("exit") == 0 and prior.get("value") is not None:
                        print(f"[skip] {cell['name']} round {rnd} {label} (resume)")
                        continue
                    cmd = build_arm_command(arm, cell, settings, ctx["binaries"], model_path)
                    arm_env = _as_str_map(arm.get("env"), f"cell {cell['name']}.{label}.env")
                    run_env = build_runtime_env(gpu, cuda_home, arm_env)
                    log_name = f"{safe_name(cell['name'])}-r{rnd}-{safe_name(label)}.log"
                    log_path = logs_dir / log_name
                    peak_vram_mib: float | None = None
                    vram_samples = 0
                    if cell.get("peak_vram", False):
                        rc, text, peak, vram_samples, elapsed = _run_sampled(
                            cmd, env=run_env, timeout=settings["timeout"], gpu=gpu,
                            log_path=log_path,
                        )
                        peak_vram_mib = round(peak, 1) if peak is not None else None
                        seconds = round(elapsed, 3)
                    else:
                        t0 = time.time()
                        try:
                            p = subprocess.run(cmd, env=run_env, text=True, capture_output=True,
                                               timeout=settings["timeout"])
                            text = p.stdout + p.stderr
                            rc = p.returncode
                        except subprocess.TimeoutExpired as exc:
                            text = (exc.stdout or "") + (exc.stderr or "") + "\nTIMEOUT\n"
                            rc = 124
                        seconds = round(time.time() - t0, 3)
                        log_path.write_text(text)
                    parser = parse_minfer_output if arm["kind"] == "minfer" else parse_llama_output
                    parsed = parser(text, settings["test"])
                    value = parsed["value"] if parsed else None
                    rec = {
                        "cell": cell["name"],
                        "round": rnd,
                        "arm": label,
                        "kind": arm["kind"],
                        "binary": arm["binary"],
                        "value": value,
                        "samples": parsed["samples"] if parsed else [],
                        "test": settings["test"],
                        "mode": settings["mode"],
                        "pp": settings["pp"],
                        "n": settings["n"],
                        "reps": settings["reps"],
                        "n_ctx": settings["n_ctx"],
                        "exit": rc,
                        "seconds": seconds,
                        "peak_vram_mib": peak_vram_mib,
                        "vram_samples": vram_samples,
                        "optional_planes": parsed.get("optional_planes") if parsed else None,
                        "log": str(log_path.relative_to(outdir)),
                        "cmd": cmd,
                        "env": arm_env,
                        "gpu": gpu,
                        "timestamp": now_iso(),
                    }
                    if parsed and parsed.get("build_commit"):
                        rec["build_commit"] = parsed["build_commit"]
                    expected_commit = ctx.get("expected_llama_commit")
                    if arm["kind"] == "llama" and expected_commit and parsed is not None:
                        actual_commit = parsed.get("build_commit")
                        if not actual_commit:
                            errors.append(
                                f"{cell['name']} round {rnd} {label}: llama JSON has no build_commit "
                                f"(expected {expected_commit})"
                            )
                        elif not commit_matches(expected_commit, actual_commit):
                            errors.append(
                                f"{cell['name']} round {rnd} {label}: llama build_commit "
                                f"{actual_commit} does not match expected {expected_commit}"
                            )
                    handle.write(json.dumps(rec) + "\n")
                    handle.flush()
                    new_records.append(rec)
                    print(f"[{cell['name']}] round {rnd} {label}: {value} (rc={rc}, {seconds}s)")
                    if rc != 0:
                        errors.append(f"{cell['name']} round {rnd} {label}: exit {rc}")
                    elif value is None:
                        errors.append(f"{cell['name']} round {rnd} {label}: no value parsed (rc=0)")
    # Read the complete rounds file so resume + new records are identical.
    all_records: list[dict[str, Any]] = []
    for line in rounds_path.read_text().splitlines():
        if line.strip():
            try:
                all_records.append(json.loads(line))
            except Exception:
                pass
    # A resumed run may contain records for cells not selected now; keep only selected.
    selected_names = {c["name"] for c in cells}
    return [r for r in all_records if r.get("cell") in selected_names], errors


# ---------------------------------------------------------------------------
# Identity runner
# ---------------------------------------------------------------------------


def run_identities(
    cfg: dict[str, Any],
    *,
    outdir: Path,
    ctx: dict[str, Any],
    cases: list[dict[str, Any]],
    gpu: str,
    cuda_home: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    id_dir = outdir / "identity"
    id_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        name = str(case["name"])
        prompt_info = ctx["prompts"][name]
        prompt_path = Path(prompt_info["path"])
        prompt_text = prompt_path.read_text()
        model_path = ctx["models"][case["model"]]["first_part"]
        expected_tokens = case.get("expected_prompt_tokens")
        tokens = int(case.get("tokens", 40))
        n_ctx = int(case.get("n_ctx", cfg.get("run", {}).get("n_ctx", 4096)))
        seed = int(case.get("seed", 42))
        arms_out = []
        for arm in case["arm"]:
            label = str(arm["label"])
            bin_path = ctx["binaries"][arm["binary"]]["path"]
            arm_env = _as_str_map(arm.get("env"), f"identity {name}.{label}.env")
            run_env = build_runtime_env(gpu, cuda_home, arm_env)
            cmd = [bin_path, "--greedy", "--seed", str(seed), "-n", str(tokens),
                   "--n-ctx", str(n_ctx)] + [str(x) for x in arm.get("args", [])] + [model_path, prompt_text]
            log_path = id_dir / f"{safe_name(name)}-{safe_name(label)}.log"
            t0 = time.time()
            try:
                p = subprocess.run(cmd, env=run_env, text=True, capture_output=True, timeout=600)
                text = p.stdout + p.stderr
                rc = p.returncode
            except subprocess.TimeoutExpired as exc:
                text = (exc.stdout or "") + (exc.stderr or "") + "\nTIMEOUT\n"
                rc = 124
            seconds = round(time.time() - t0, 3)
            log_path.write_text(text)
            parsed = parse_identity_output(text)
            arm_res = {
                "label": label,
                "binary": arm["binary"],
                "env": arm_env,
                "exit": rc,
                "seconds": seconds,
                "log": str(log_path.relative_to(outdir)),
                "prompt_tokens": parsed["prompt_tokens"],
                "output_sha256": parsed["sha256"],
                "output_preview": (parsed["text"] or "")[:200],
                "error": parsed["error"],
            }
            arms_out.append(arm_res)
            print(f"[identity:{name}] {label}: rc={rc} sha={parsed['sha256']} tokens={parsed['prompt_tokens']}")
            if rc != 0:
                errors.append(f"identity {name}/{label}: exit {rc}")
            if parsed["error"]:
                errors.append(f"identity {name}/{label}: {parsed['error']}")
                arm_res["error"] = parsed["error"]
            if expected_tokens is not None and parsed["prompt_tokens"] != expected_tokens:
                msg = f"prompt token count {parsed['prompt_tokens']} != expected {expected_tokens}"
                arm_res["error"] = msg
                errors.append(f"identity {name}/{label}: {msg}")
        hashes = [a["output_sha256"] for a in arms_out]
        identical = all(h is not None for h in hashes) and len(set(hashes)) == 1
        if not identical:
            summary = ", ".join("%s=%s" % (a["label"], a["output_sha256"]) for a in arms_out)
            errors.append(f"identity {name}: arms diverged ({summary})")
        arms_ok = all(a["exit"] == 0 and not a.get("error") for a in arms_out)
        res = {
            "name": name,
            "model": case["model"],
            "prompt": prompt_info,
            "tokens": tokens,
            "expected_prompt_tokens": expected_tokens,
            "arms": arms_out,
            "identical": identical,
            "ok": bool(identical and arms_ok),
        }
        results.append(res)
        write_json(id_dir / f"{safe_name(name)}.json", res)
    return results, errors


# ---------------------------------------------------------------------------
# nsys runner
# ---------------------------------------------------------------------------


def run_nsys_cases(
    cfg: dict[str, Any],
    *,
    outdir: Path,
    ctx: dict[str, Any],
    cases: list[dict[str, Any]],
    gpu: str,
    cuda_home: str | None,
    nsys_bin: str | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    nsys_dir = outdir / "nsys"
    nsys_dir.mkdir(parents=True, exist_ok=True)
    nsys_path = nsys_bin or os.environ.get("NSYS") or shutil.which("nsys") or "nsys"
    if os.sep in nsys_path or nsys_path.startswith("."):
        nsys_exe = str(expand_path(nsys_path).resolve())
    else:
        nsys_exe = shutil.which(nsys_path) or nsys_path
    ver = _run_capture([nsys_exe, "--version"], timeout=20)
    nsys_version = (ver["stdout"] + ver["stderr"]).strip().splitlines()[0] if (ver["stdout"] + ver["stderr"]).strip() else None
    for case in cases:
        name = str(case["name"])
        mode = str(case.get("mode", "prefill"))
        graph_trace = str(case.get("graph_trace", "graph"))
        if mode == "decode":
            pp = 0
            n = int(case["n"])
            # `passes` below assumes the case env sets MINFER_BENCH_WARMUP_MS=0:
            # the engine's default 2 s warmup budget runs additional passes, so
            # only with warmup=0 is the census 2 * (N + 1) decode forwards. The
            # summary records the env and the exact profile_command.
            passes = "decode-only, 1 warmup + 1 measured pass"
            app_tail = ["-p", "0", "-n", str(n), "-r", "1", "--n-ctx"]
        else:
            pp = int(case.get("pp", 2048))
            n = 0
            passes = "prefill-only, 1 warmup + 1 measured pass"
            app_tail = ["-p", str(pp), "-n", "0", "-r", "1", "--n-ctx"]
        n_ctx = int(case.get("n_ctx", cfg.get("run", {}).get("n_ctx", 4096)))
        model_path = ctx["models"][case["model"]]["first_part"]
        bin_path = ctx["binaries"][case["binary"]]["path"]
        arm_env = _as_str_map(case.get("env"), f"nsys {name}.env")
        run_env = build_runtime_env(gpu, cuda_home, arm_env)
        app = [bin_path, "bench"] + app_tail + [str(n_ctx), model_path]
        stem = nsys_dir / safe_name(name)
        rep = Path(str(stem) + ".nsys-rep")
        profile_cmd = [nsys_exe, "profile", "--force-overwrite", "true", "-t", "cuda"]
        if graph_trace == "node":
            # CUDA Graph replay hides the per-node kernels from the default
            # graph-level trace; a decode launch census needs the node-level
            # trace (the `bench` warmup/measured passes run graph replays).
            profile_cmd.append("--cuda-graph-trace=node")
        profile_cmd += ["-o", str(stem), "--"] + app
        prof_log = Path(str(stem) + ".log")
        prof_err = None
        profile_seconds = None
        t0 = time.time()
        try:
            p = subprocess.run(profile_cmd, env=run_env, text=True, capture_output=True, timeout=900)
            prof_text = p.stdout + p.stderr
            prof_rc = p.returncode
        except subprocess.TimeoutExpired as exc:
            prof_text = (exc.stdout or "") + (exc.stderr or "") + "\nTIMEOUT\n"
            prof_rc = 124
        profile_seconds = round(time.time() - t0, 3)
        prof_log.write_text(prof_text)
        if prof_rc != 0 or not rep.is_file():
            msg = f"nsys {name}: profile failed (exit {prof_rc}, rep={'yes' if rep.is_file() else 'no'})"
            errors.append(msg)
            res = {"name": name, "profile": str(rep), "error": msg, "profile_exit": prof_rc}
            results.append(res)
            write_json(nsys_dir / f"{safe_name(name)}.summary.json", res)
            print(f"[nsys:{name}] FAILED: {msg}")
            continue
        stats_cmd = [nsys_exe, "stats", "--report", "cuda_gpu_kern_sum",
                     "--format", "csv", "--force-export", "true", str(rep)]
        st = subprocess.run(stats_cmd, env=run_env, text=True, capture_output=True, timeout=300)
        raw_csv = st.stdout + ("\n# stderr\n" + st.stderr if st.stderr else "")
        csv_path = Path(str(stem) + ".kernels.csv")
        csv_path.write_text(raw_csv)
        if st.returncode != 0:
            msg = f"nsys {name}: stats failed (exit {st.returncode})"
            errors.append(msg)
            res = {"name": name, "profile": str(rep), "csv": str(csv_path), "error": msg}
            results.append(res)
            write_json(nsys_dir / f"{safe_name(name)}.summary.json", res)
            print(f"[nsys:{name}] FAILED: {msg}")
            continue
        rows = parse_nsys_csv(st.stdout)
        custom = _as_str_map(case.get("families"), f"nsys {name}.families")
        summary = aggregate_nsys(rows, custom)
        expect = {str(k): int(v) for k, v in (case.get("expect") or {}).items()}
        checks, expected_ok = nsys_expected_check(summary, expect) if expect else ([], True)
        if expect and not expected_ok:
            bad = ", ".join(f"{c['key']} expected {c['expected']} got {c['actual']}" for c in checks if not c["pass"])
            errors.append(f"nsys {name}: expected launch counts differ: {bad}")
        res = {
            "name": name,
            "profile": str(rep),
            "csv": str(csv_path),
            "log": str(prof_log.relative_to(outdir)),
            "mode": mode,
            "passes": passes,
            "graph_trace": graph_trace,
            "pp": pp,
            "n": n,
            "n_ctx": n_ctx,
            "gpu": gpu,
            "env": arm_env,
            "command": app,
            "profile_command": profile_cmd,
            "nsys_version": nsys_version,
            "profile_seconds": profile_seconds,
            "total_kernel_launches": summary["total_kernel_launches"],
            "families": summary["families"],
            "top": summary["top"],
            "expect": expect,
            "expect_checks": checks,
            "expect_pass": expected_ok if expect else None,
        }
        results.append(res)
        write_json(nsys_dir / f"{safe_name(name)}.summary.json", res)
        print(f"[nsys:{name}] launches={summary['total_kernel_launches']} expect={'n/a' if not expect else ('PASS' if expected_ok else 'FAIL')}")
    return results, errors


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _median(values: list[float]) -> float | None:
    good = [v for v in values if isinstance(v, (int, float))]
    return statistics.median(good) if good else None


def _fmt_vals(values: list[Any]) -> str:
    return ", ".join(f"{v:,.1f}" if isinstance(v, (int, float)) else "—" for v in values)


def _bar_verdict(bar: dict[str, Any], values_by_arm: dict[str, list[Any]]) -> dict[str, Any]:
    arm, base = str(bar["arm"]), str(bar["base"])
    av = [v for v in values_by_arm.get(arm, []) if isinstance(v, (int, float))]
    bv = [v for v in values_by_arm.get(base, []) if isinstance(v, (int, float))]
    out = {"arm": arm, "base": base, "issue": bar.get("issue"), "verdict": "missing", "ratio": None, "pct": None}
    if not av or not bv:
        return out
    am, bm = statistics.median(av), statistics.median(bv)
    if bm == 0:
        return out
    ratio = am / bm
    pct = (ratio - 1.0) * 100.0
    out.update({"ratio": ratio, "pct": pct, "separation": min(av) > max(bv),
                "arm_median": am, "base_median": bm})
    if "min_ratio" in bar:
        passed = ratio >= float(bar["min_ratio"])
        out["criterion"] = f"ratio >= {bar['min_ratio']}"
    else:
        passed = pct >= float(bar["min_pct"])
        out["criterion"] = f"pct >= {bar['min_pct']:+.2f}%"
    if bar.get("require_separation") and not out["separation"]:
        passed = False
        out["criterion"] += " & min(arm) > max(base)"
    out["verdict"] = "pass" if passed else "fail"
    return out


def summarize_cell(cfg: dict[str, Any], cell: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    settings = _cell_settings(cfg, cell)
    arm_order = [a["label"] for a in cell["arm"]]
    values_by_arm: dict[str, list[Any]] = {label: [] for label in arm_order}
    rounds_by_arm: dict[str, list[dict[str, Any]]] = {label: [] for label in arm_order}
    planes_by_arm: dict[str, list[dict[str, Any]]] = {label: [] for label in arm_order}
    for rec in sorted(records, key=lambda r: (r.get("round", 0), arm_order.index(r["arm"]) if r.get("arm") in arm_order else 999)):
        label = rec.get("arm")
        if label in values_by_arm:
            values_by_arm[label].append(rec.get("value"))
            admitted, skipped, families = _plane_totals(rec.get("optional_planes"))
            if isinstance(rec.get("optional_planes"), dict):
                planes_by_arm[label].append(rec["optional_planes"])
            rounds_by_arm[label].append({
                "round": rec.get("round"),
                "value": rec.get("value"),
                "exit": rec.get("exit"),
                "peak_vram_mib": rec.get("peak_vram_mib"),
                "optional_plane_skips": skipped,
                "optional_plane_admitted": admitted,
                "optional_plane_skipped_families": families,
            })
    arms = {}
    for label in arm_order:
        vals = values_by_arm[label]
        good = [v for v in vals if isinstance(v, (int, float))]
        peaks = [r["peak_vram_mib"] for r in rounds_by_arm[label]
                 if isinstance(r.get("peak_vram_mib"), (int, float))]
        reports = planes_by_arm[label]
        skipped_counts = [s for (_a, s, _f) in (_plane_totals(r) for r in reports) if s is not None]
        admitted_counts = [a for (a, _s, _f) in (_plane_totals(r) for r in reports) if a is not None]
        skipped_families = sorted({f for r in reports for f in _plane_totals(r)[2]})
        arms[label] = {
            "values": list(vals),
            "median": statistics.median(good) if good else None,
            "min": min(good) if good else None,
            "max": max(good) if good else None,
            "n": len(good),
            "peak_vram_mib": max(peaks) if peaks else None,
            "optional_plane_skips": max(skipped_counts) if skipped_counts else None,
            "optional_plane_admitted": max(admitted_counts) if admitted_counts else None,
            "optional_plane_skipped_families": skipped_families,
            "optional_planes": reports[0] if reports else None,
            "rounds": rounds_by_arm[label],
        }
    base_label = arm_order[0]
    for label in arm_order:
        m = arms[label]["median"]
        b = arms[base_label]["median"]
        arms[label]["ratio_vs_first"] = (m / b) if (m is not None and b not in (None, 0)) else None
    bars = [_bar_verdict(bar, values_by_arm) for bar in cell.get("bars", [])]
    return {
        "name": cell["name"],
        "model": cell["model"],
        "mode": settings["mode"],
        "pp": settings["pp"],
        "n": settings["n"],
        "reps": settings["reps"],
        "n_ctx": settings["n_ctx"],
        "test": settings["test"],
        "rounds": settings["rounds"],
        "order": settings["order"],
        "arms": arms,
        "bars": bars,
    }


def build_summary(outdir: Path, cfg: dict[str, Any], env: dict[str, Any] | None,
                  cells_out: list[dict[str, Any]], identity_out: list[dict[str, Any]],
                  nsys_out: list[dict[str, Any]], errors: list[str],
                  strict_bars: bool, strict_planes: bool = False,
                  plane_skips_allowed: bool = False) -> dict[str, Any]:
    env = env or {}
    records: list[dict[str, Any]] = []
    rounds_path = outdir / "rounds.jsonl"
    if rounds_path.exists():
        for line in rounds_path.read_text().splitlines():
            if line.strip():
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    cell_results = []
    for cell in cfg.get("cell", []):
        cell_records = [r for r in records if r.get("cell") == cell["name"]]
        if not cell_records:
            continue
        cell_results.append(summarize_cell(cfg, cell, cell_records))
    bar_misses = [{"cell": c["name"], **b} for c in cell_results for b in c["bars"] if b["verdict"] != "pass"]
    # #1133: every cell round that reported skipped optional planes. A skipped
    # plane is a different experiment (the raw fallback served the tensor), so
    # the summary records it whether or not the run is strict about it.
    plane_skips: list[dict[str, Any]] = []
    for rec in records:
        admitted, skipped, families = _plane_totals(rec.get("optional_planes"))
        if skipped:
            plane_skips.append({
                "cell": rec.get("cell"),
                "round": rec.get("round"),
                "arm": rec.get("arm"),
                "skipped": skipped,
                "admitted": admitted,
                "families": families,
            })
    plane_skip_failures: list[str] = []
    if strict_planes and plane_skips:
        for item in plane_skips:
            fams = ", ".join(item["families"]) or "unknown family"
            plane_skip_failures.append(
                f"{item['cell']} round {item['round']} {item['arm']}: "
                f"{item['skipped']} optional plane(s) skipped ({fams}); "
                "evict model files from page cache or pass --allow-plane-skips"
            )
    llama_actual = []
    for rec in records:
        if rec.get("kind") == "llama" and rec.get("build_commit") and rec["build_commit"] not in llama_actual:
            llama_actual.append(rec["build_commit"])
    nsys_failures = [n for n in nsys_out if n.get("expect_pass") is False]
    identity_failures = [i for i in identity_out if not i.get("ok", i.get("identical"))]
    command_failures = [e for e in errors if "exit" in e or "no value" in e or "profile failed" in e or "stats failed" in e]
    provenance_failures = [e for e in errors if "build_commit" in e or "build commit" in e]
    checks = {
        "command_failures": len(command_failures),
        "provenance_failures": len(provenance_failures),
        "identity_failures": len(identity_failures),
        "nsys_expected_failures": len(nsys_failures),
        "bar_misses": len(bar_misses),
        "llama_build_commits_seen": llama_actual,
        "llama_build_commit_expected": env.get("llama_build_commit_expected"),
        "strict_bars": strict_bars,
        "plane_skip_rounds": len(plane_skips),
        "plane_skip_failures": len(plane_skip_failures),
        "strict_planes": strict_planes,
        "plane_skips_allowed": plane_skips_allowed,
    }
    summary = {
        "schema": SCHEMA,
        "generated_at": now_iso(),
        "run": cfg["run"]["name"],
        "config": {"path": cfg["_path"], "sha256": cfg["_sha256"]},
        "env": env,
        "cells": cell_results,
        "identity": identity_out,
        "nsys": nsys_out,
        "errors": errors,
        "bar_misses": bar_misses,
        "plane_skips": plane_skips,
        "plane_skip_failures": plane_skip_failures,
        "checks": checks,
    }
    write_json(outdir / "summary.json", summary)
    write_summary_md(outdir / "summary.md", summary)
    return summary


def write_summary_md(path: Path, summary: dict[str, Any]) -> None:
    L: list[str] = []
    env = summary.get("env", {})
    L.append(f"# Benchmark summary — {summary.get('run', '')}")
    L.append("")
    L.append(f"Generated: {summary.get('generated_at')}")
    L.append("")
    host = env.get("host", {})
    gpu = env.get("gpu_selection")
    L.append("## Environment")
    L.append("")
    L.append(f"- host: {host.get('hostname')} ({host.get('platform')})")
    L.append(f"- selected GPU: `{gpu}`; idle: `{env.get('gpu_idle')}`; probe skipped: `{env.get('gpu_probe', {}).get('skipped', False)}`")
    cuda = env.get("cuda", {})
    L.append(f"- CUDA: `{cuda.get('cuda_home')}`; nvcc: `{cuda.get('version')}`")
    L.append(f"- llama build commit expected: `{env.get('llama_build_commit_expected')}`; seen in run JSON: `{summary['checks'].get('llama_build_commits_seen')}`")
    L.append(f"- optional planes: {summary['checks'].get('plane_skip_rounds', 0)} round(s) with skips; strict: `{summary['checks'].get('strict_planes')}` (skips allowed: `{summary['checks'].get('plane_skips_allowed')}`)")
    L.append("")
    bins = env.get("binaries", {})
    if bins:
        L.append("| binary | kind | path | sha256 | version |")
        L.append("|---|---|---|---|---|")
        for label, info in bins.items():
            L.append(f"| {label} | {info.get('kind')} | `{info.get('path')}` | `{info.get('sha256')}` | {info.get('version') or '—'} |")
        L.append("")
    models = env.get("models", {})
    if models:
        L.append("| model | first part | sha256 | match |")
        L.append("|---|---|---|---|")
        for name, info in models.items():
            first = info["parts"][0]
            L.append(f"| {name} | `{first['path']}` | `{first.get('sha256')}` | {first.get('sha256_match')} |")
        L.append("")
    prompts = env.get("prompts", {})
    if prompts:
        L.append("| prompt | path | sha256 |")
        L.append("|---|---|---|")
        for name, info in prompts.items():
            L.append(f"| {name} | `{info['path']}` | `{info['sha256']}` |")
        L.append("")
    for cell in summary.get("cells", []):
        L.append(f"## Cell: {cell['name']} ({cell['mode']}, {cell['test']}, {cell['rounds']} rounds)")
        L.append("")
        first = next(iter(cell["arms"]))
        L.append(f"| arm | rounds (tok/s) | median | min | max | ratio vs {first} | peak VRAM MiB | optional planes |")
        L.append("|---|---|---:|---:|---:|---:|---:|---|")
        for label, data in cell["arms"].items():
            ratio = data.get("ratio_vs_first")
            med = f"{data['median']:,.1f}" if data["median"] is not None else "—"
            low = f"{data['min']:,.1f}" if data["min"] is not None else "—"
            high = f"{data['max']:,.1f}" if data["max"] is not None else "—"
            ratio_s = f"{ratio:.4f}×" if ratio is not None else "—"
            peak = data.get("peak_vram_mib")
            peak_s = f"{peak:,.0f}" if isinstance(peak, (int, float)) else "—"
            skips = data.get("optional_plane_skips")
            if skips is None:
                planes_s = "—"
            elif skips:
                fams = ", ".join(data.get("optional_plane_skipped_families") or [])
                planes_s = f"**{skips} skipped**" + (f" ({fams})" if fams else "")
            else:
                planes_s = f"0 skipped / {data.get('optional_plane_admitted') or 0} admitted"
            L.append(f"| {label} | {_fmt_vals(data['values'])} | {med} | {low} | {high} | {ratio_s} | {peak_s} | {planes_s} |")
        L.append("")
        if cell.get("bars"):
            L.append("Bars:")
            L.append("")
            L.append("| issue | comparison | criterion | ratio | pct | separated | verdict |")
            L.append("|---|---|---|---:|---:|---|---|")
            for bar in cell["bars"]:
                ratio = f"{bar['ratio']:.4f}×" if bar.get("ratio") is not None else "—"
                pct = f"{bar['pct']:+.2f}%" if bar.get("pct") is not None else "—"
                L.append(f"| {bar.get('issue') or '—'} | {bar['arm']} / {bar['base']} | {bar.get('criterion', '—')} | {ratio} | {pct} | {bar.get('separation', '—')} | **{bar['verdict']}** |")
            L.append("")
    if summary.get("plane_skips"):
        L.append("## Optional-plane skips")
        L.append("")
        L.append("| cell | round | arm | skipped | admitted | families |")
        L.append("|---|---:|---|---:|---:|---|")
        for item in summary["plane_skips"]:
            L.append(f"| {item['cell']} | {item['round']} | {item['arm']} | {item['skipped']} | "
                     f"{item['admitted'] if item['admitted'] is not None else '—'} | "
                     f"{', '.join(item['families']) or '—'} |")
        L.append("")
    if summary.get("plane_skip_failures"):
        L.append("## Plane-skip failures (strict)")
        L.append("")
        for item in summary["plane_skip_failures"]:
            L.append(f"- {item}")
        L.append("")
    for item in summary.get("identity", []):
        L.append(f"## Identity: {item['name']} ({item['tokens']} greedy tokens)")
        L.append("")
        L.append(f"- prompt: `{item['prompt']['path']}` (sha256 `{item['prompt']['sha256']}`)")
        L.append(f"- expected prompt tokens: `{item.get('expected_prompt_tokens')}`; identical: **{item.get('identical')}**")
        L.append("")
        L.append("| arm | exit | prompt tokens | output sha256 | log |")
        L.append("|---|---:|---:|---|---|")
        for arm in item.get("arms", []):
            L.append(f"| {arm['label']} | {arm['exit']} | {arm.get('prompt_tokens')} | `{arm.get('output_sha256')}` | `{arm.get('log')}` |")
        L.append("")
    for item in summary.get("nsys", []):
        L.append(f"## nsys: {item['name']}")
        L.append("")
        if item.get("error"):
            L.append(f"- ERROR: {item['error']}")
            L.append("")
            continue
        L.append(f"- profile: `{item['profile']}`; launches: **{item.get('total_kernel_launches')}**; expect: `{item.get('expect_pass')}`")
        L.append("")
        L.append("| family | actual | expected | pass |")
        L.append("|---|---:|---:|---|")
        checks = {c["key"]: c for c in item.get("expect_checks", [])}
        for fam, count in item.get("families", {}).items():
            if checks and fam not in checks:
                continue
            check = checks.get(fam)
            L.append(f"| {fam} | {count} | {check['expected'] if check else '—'} | {check['pass'] if check else '—'} |")
        if "total_kernel_launches" in checks:
            c = checks["total_kernel_launches"]
            L.append(f"| total_kernel_launches | {c['actual']} | {c['expected']} | {c['pass']} |")
        L.append("")
    if summary.get("errors"):
        L.append("## Errors")
        L.append("")
        for e in summary["errors"]:
            L.append(f"- {e}")
        L.append("")
    path.write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# Selection / CLI
# ---------------------------------------------------------------------------


def _select(cfg: dict[str, Any], args: argparse.Namespace) -> tuple[list, list, list]:
    only = {x.strip() for x in str(getattr(args, "only", "preflight,cells,identity,nsys")).split(",") if x.strip()}
    unknown = only - {"preflight", "cells", "identity", "nsys"}
    if unknown:
        raise BenchError(f"--only has unknown sections: {', '.join(sorted(unknown))}")
    cell_filter = set(getattr(args, "cell", None) or [])
    id_filter = set(getattr(args, "identity_case", None) or [])
    nsys_filter = set(getattr(args, "nsys_case", None) or [])
    cells = [c for c in cfg.get("cell", []) if not cell_filter or c["name"] in cell_filter]
    idcases = [c for c in cfg.get("identity", []) if not id_filter or c["name"] in id_filter]
    ncases = [c for c in cfg.get("nsys", []) if not nsys_filter or c["name"] in nsys_filter]
    for name in sorted(cell_filter - {c["name"] for c in cells}):
        raise BenchError(f"--cell {name!r}: not in config")
    for name in sorted(id_filter - {c["name"] for c in idcases}):
        raise BenchError(f"--identity-case {name!r}: not in config")
    for name in sorted(nsys_filter - {c["name"] for c in ncases}):
        raise BenchError(f"--nsys-case {name!r}: not in config")
    return (cells if "cells" in only else [],
            idcases if "identity" in only else [],
            ncases if "nsys" in only else [])


def _gpu_arg(args: argparse.Namespace) -> str | None:
    gpu = getattr(args, "gpu", None)
    if gpu:
        return str(gpu)
    env_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    return env_gpu.strip() if env_gpu and env_gpu.strip() else None


def cmd_preflight(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    cells, idcases, ncases = _select(cfg, args)
    models_root = expand_path(args.models_root or cfg.get("run", {}).get("models_root", "~/.cache/minfer/models/hf/Qwen")).resolve()
    cuda_home = args.cuda_home or cfg.get("run", {}).get("cuda_home") or os.environ.get("CUDA_HOME")
    env, _ = preflight(
        cfg, outdir=outdir, gpu=_gpu_arg(args), models_root=models_root,
        binary_overrides=parse_kv_list(args.binary, "--binary"),
        cuda_home=cuda_home, llama_commit=args.llama_commit,
        allow_busy=args.allow_busy, no_gpu_probe=args.no_gpu_probe,
        selected_cells=cells, selected_identity=idcases, selected_nsys=ncases,
    )
    print(f"preflight: wrote {outdir / 'env.json'}")
    print(f"  host={env['host'].get('hostname')} gpu={env.get('gpu_selection')} idle={env.get('gpu_idle')}")
    print(f"  cuda={env['cuda'].get('cuda_home')} nvcc={env['cuda'].get('version')}")
    print(f"  binaries={len(env['binaries'])} models={len(env['models'])} prompts={len(env['prompts'])}")
    return 0


def _plane_policy(cfg: dict[str, Any], args: argparse.Namespace) -> tuple[bool, bool]:
    """`(strict, allowed)` for optional-plane skips (#1133).

    `[run].require_zero_plane_skips` or `--strict-planes` asks for zero skipped
    planes; `--allow-plane-skips` is the explicit override and wins over both the
    flag and the config (the help text promises exactly that).
    """
    strict_flag = bool(getattr(args, "strict_planes", False))
    allowed = bool(getattr(args, "allow_plane_skips", False))
    required = strict_flag or bool(cfg.get("run", {}).get("require_zero_plane_skips", False))
    return (required and not allowed), allowed


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config))
    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    cells, idcases, ncases = _select(cfg, args)
    gpu = _gpu_arg(args)
    if gpu is None and (cells or idcases or ncases):
        raise BenchError("no GPU selected: pass --gpu <UUID> or set CUDA_VISIBLE_DEVICES")
    models_root = expand_path(args.models_root or cfg.get("run", {}).get("models_root", "~/.cache/minfer/models/hf/Qwen")).resolve()
    cuda_home = args.cuda_home or cfg.get("run", {}).get("cuda_home") or os.environ.get("CUDA_HOME")
    env, ctx = preflight(
        cfg, outdir=outdir, gpu=gpu, models_root=models_root,
        binary_overrides=parse_kv_list(args.binary, "--binary"),
        cuda_home=cuda_home, llama_commit=args.llama_commit,
        allow_busy=args.allow_busy, no_gpu_probe=args.no_gpu_probe,
        selected_cells=cells, selected_identity=idcases, selected_nsys=ncases,
    )
    # Snapshot the config beside the results so report --out can regenerate the summary.
    shutil.copyfile(Path(cfg["_path"]), outdir / "config.toml")
    strict_planes, plane_skips_allowed = _plane_policy(cfg, args)
    errors: list[str] = []
    identity_out: list[dict[str, Any]] = []
    nsys_out: list[dict[str, Any]] = []
    if cells:
        _, errs = run_cells(cfg, outdir=outdir, env=env, ctx=ctx, cells=cells, gpu=gpu,
                            resume=args.resume, cuda_home=cuda_home)
        errors.extend(errs)
    if idcases:
        identity_out, errs = run_identities(cfg, outdir=outdir, ctx=ctx, cases=idcases,
                                            gpu=gpu, cuda_home=cuda_home)
        errors.extend(errs)
    if ncases:
        nsys_out, errs = run_nsys_cases(cfg, outdir=outdir, ctx=ctx, cases=ncases, gpu=gpu,
                                        cuda_home=cuda_home, nsys_bin=args.nsys)
        errors.extend(errs)
    # Load previous identity/nsys results only when a section was filtered out this time.
    if not idcases:
        for case in cfg.get("identity", []):
            f = outdir / "identity" / f"{safe_name(case['name'])}.json"
            if f.exists():
                try:
                    identity_out.append(json.loads(f.read_text()))
                except Exception:
                    pass
    if not ncases:
        for case in cfg.get("nsys", []):
            f = outdir / "nsys" / f"{safe_name(case['name'])}.summary.json"
            if f.exists():
                try:
                    nsys_out.append(json.loads(f.read_text()))
                except Exception:
                    pass
    # Recompute cells from the full rounds file (resume-safe).
    summary = build_summary(outdir, cfg, env, cells, identity_out, nsys_out, errors,
                            args.strict_bars, strict_planes=strict_planes,
                            plane_skips_allowed=plane_skips_allowed)
    checks = summary["checks"]
    print(f"summary: {outdir / 'summary.md'} / {outdir / 'summary.json'}")
    ok = (checks["command_failures"] == 0 and checks["identity_failures"] == 0
          and checks["nsys_expected_failures"] == 0 and checks["provenance_failures"] == 0)
    if args.strict_bars and checks["bar_misses"]:
        ok = False
    if checks["plane_skip_failures"]:
        ok = False
    return 0 if ok else 1


def cmd_report(args: argparse.Namespace) -> int:
    outdir = Path(args.out).resolve()
    cfg_path = outdir / "config.toml"
    if not cfg_path.exists():
        raise BenchError(f"no config snapshot at {cfg_path}; run `run` first")
    cfg = load_config(cfg_path)
    env_path = outdir / "env.json"
    env = json.loads(env_path.read_text()) if env_path.exists() else {}
    identity_out = []
    for case in cfg.get("identity", []):
        f = outdir / "identity" / f"{safe_name(case['name'])}.json"
        if f.exists():
            identity_out.append(json.loads(f.read_text()))
    nsys_out = []
    for case in cfg.get("nsys", []):
        f = outdir / "nsys" / f"{safe_name(case['name'])}.summary.json"
        if f.exists():
            nsys_out.append(json.loads(f.read_text()))
    # Recover errors from the existing summary when available; report is a view, not a re-run.
    errors: list[str] = []
    old_summary = outdir / "summary.json"
    if old_summary.exists():
        try:
            errors = json.loads(old_summary.read_text()).get("errors", [])
        except Exception:
            pass
    strict_planes, plane_skips_allowed = _plane_policy(cfg, args)
    summary = build_summary(outdir, cfg, env, cfg.get("cell", []), identity_out, nsys_out, errors,
                            args.strict_bars, strict_planes=strict_planes,
                            plane_skips_allowed=plane_skips_allowed)
    print(f"summary: {outdir / 'summary.md'} / {outdir / 'summary.json'} (cells={len(summary['cells'])})")
    if summary["checks"].get("plane_skip_failures"):
        return 1
    return 0


# ---------------------------------------------------------------------------
# Selftests
# ---------------------------------------------------------------------------


def _fake_scripts(root: Path) -> dict[str, Path]:
    minfer = root / "fake_minfer.py"
    minfer.write_text("""#!/usr/bin/env python3
import json, os, sys
argv = sys.argv[1:]
log = os.environ.get("FAKE_LOG")
if log:
    with open(log, "a") as f:
        f.write(os.environ.get("FAKE_LABEL", "?") + "\\n")
if argv and argv[0] == "--version":
    print("minfer v0.0.9-selftest")
    sys.exit(0)
if argv and argv[0] == "bench":
    p = 0; n = 0; test_out = []
    for i, a in enumerate(argv):
        if a == "-p":
            p = int(argv[i + 1])
        elif a == "-n":
            n = int(argv[i + 1])
    val = float(os.environ.get("FAKE_BASE", "100")) * float(os.environ.get("FAKE_FACTOR", "1"))
    skips = int(os.environ.get("FAKE_PLANE_SKIPS", "0"))
    admitted = int(os.environ.get("FAKE_PLANE_ADMITTED", "3"))
    planes = {
        "admitted": admitted,
        "skipped": skips,
        "admitted_families": {"q80_pad48": admitted} if admitted else {},
        "skipped_families": ([{"family": "q6k_dsc", "count": skips, "tensor": "blk.0.ffn_down",
                               "need_bytes": 1024, "reason": "fake low memory"}] if skips else []),
        "load": {"free_start_bytes": 16 << 30, "total_bytes": 124 << 30,
                 "raw_bytes": 9 << 30, "reserve_bytes": 4 << 30,
                 "cap_bytes": 3 << 30, "used_bytes": 1 << 30},
    }
    if p > 0:
        test_out.append({"test": f"pp{p}", "ts_mean": val, "samples_ts": [val, val, val],
                         "optional_planes": planes})
    if n > 0:
        test_out.append({"test": f"tg{n}", "ts_mean": val * 0.5, "samples_ts": [val * 0.5],
                         "optional_planes": planes})
    print(json.dumps(test_out, indent=2))
    sys.exit(0)
if "--greedy" in argv:
    toks = int(os.environ.get("FAKE_PROMPT_TOKENS", "134"))
    n_gen = 40
    for i, a in enumerate(argv):
        if a == "-n":
            n_gen = int(argv[i + 1])
    text = os.environ.get("FAKE_TEXT", "same generated text")
    print(f"Prompt: {toks} tokens")
    print(f"Prefill: {toks} tokens in 0.01s (1000.0 tok/s)")
    print(text)
    print("---")
    print(f"Generated: {n_gen} tokens in 0.01s (100.0 tok/s)")
    print(f"Total: {toks + n_gen} tokens in 0.02s (100.0 tok/s)")
    sys.exit(0)
print("fake minfer: unsupported args", argv, file=sys.stderr)
sys.exit(2)
""")
    minfer.chmod(0o755)
    llama = root / "fake_llama.py"
    llama.write_text("""#!/usr/bin/env python3
import json, os, sys
argv = sys.argv[1:]
log = os.environ.get("FAKE_LOG")
if log:
    with open(log, "a") as f:
        f.write(os.environ.get("FAKE_LABEL", "?") + "\\n")
p = 0; n = 0
for i, a in enumerate(argv):
    if a == "-p":
        p = int(argv[i + 1])
    elif a == "-n":
        n = int(argv[i + 1])
val = float(os.environ.get("FAKE_BASE", "100")) * float(os.environ.get("FAKE_FACTOR", "1"))
test = f"pp{p}" if n == 0 and p > 0 else f"tg{n}"
print(json.dumps([{
    "build_commit": "ca3d5a3e1",
    "build_number": 11829,
    "model_filename": "fake.gguf",
    "test": test,
    "avg_ts": val,
    "stddev_ts": 0.0,
    "samples_ts": [val, val, val],
}]))
""")
    llama.chmod(0o755)
    nsys = root / "fake_nsys.py"
    nsys.write_text("""#!/usr/bin/env python3
import os, sys
from pathlib import Path
argv = sys.argv[1:]
if argv and argv[0] == "--version":
    print("NVIDIA Nsight Systems version selftest-1")
    sys.exit(0)
if argv and argv[0] == "profile":
    out = None
    for i, a in enumerate(argv):
        if a == "-o":
            out = argv[i + 1]
    if out is None:
        sys.exit(2)
    Path(out + ".nsys-rep").parent.mkdir(parents=True, exist_ok=True)
    Path(out + ".nsys-rep").write_text("fake rep\\n")
    sys.exit(0)
if argv and argv[0] == "stats":
    print("Generating SQLite file from fake.nsys-rep")
    print("Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name")
    print('50.0,1000,110,9,9,9,9,0,"void rms_norm_quant_swz_nw(const float *, const float *, unsigned char *, unsigned int *, int, float, int)"')
    print('20.0,500,54,9,9,9,9,0,"void swiglu_quant_swz_nw(const float *, const float *, unsigned char *, unsigned int *, int, int, int, int)"')
    print('10.0,400,56,7,7,7,7,0,"void fa_prefill_kv<(bool)1, (bool)0, (int)1, (int)128, (bool)1, (bool)1>(const float *, const void *, const void *, float *, int, int, int, float, int)"')
    print('10.0,300,386,1,1,1,1,0,"void gemm_f16_nt_kernel_t<(int)128, (int)32, (bool)0>(const __half *, const __half *, float *, int, int, int)"')
    print('10.0,100,222,1,1,1,1,0,"rms_norm_f32(const float *, const float *, float *, int, float, int)"')
    sys.exit(0)
print("fake nsys: unsupported args", argv, file=sys.stderr)
sys.exit(2)
""")
    nsys.chmod(0o755)
    nvidia_smi = root / "nvidia-smi"
    nvidia_smi.write_text("""#!/usr/bin/env python3
import sys
if "--query-gpu=memory.used" in " ".join(sys.argv):
    print("1234")
    sys.exit(0)
print("", end="")
""")
    nvidia_smi.chmod(0o755)
    return {"minfer": minfer, "llama": llama, "nsys": nsys, "nvidia-smi": nvidia_smi}


def selftest() -> int:
    failures: list[str] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        if cond:
            print(f"PASS {name}")
        else:
            print(f"FAIL {name}: {detail}")
            failures.append(name)

    # Pure parser / helper tests.
    m = parse_minfer_output(json.dumps([{"test": "pp2048", "ts_mean": 123.5, "samples_ts": [123.0, 124.0]},
                                        {"test": "tg8", "ts_mean": 9.0}]),
                             "pp2048")
    check("minfer-json", bool(m and m["value"] == 123.5 and m["samples"] == [123.0, 124.0]), repr(m))
    # #1133: a bench row may carry the optional-plane report; older binaries
    # and the table fallback have none (None), and the report normalizes.
    pm = parse_minfer_output(json.dumps([{
        "test": "pp2048", "ts_mean": 100.0, "samples_ts": [100.0],
        "optional_planes": {
            "admitted": 2, "skipped": 1,
            "admitted_families": {"q80_pad48": 2},
            "skipped_families": [{"family": "q80_p32", "count": 1, "tensor": "attn_k",
                                  "need_bytes": 64, "reason": "cap 0"}],
            "load": {"free_start_bytes": 1, "total_bytes": 2, "raw_bytes": 3,
                     "reserve_bytes": 4, "cap_bytes": 5, "used_bytes": 6},
        },
    }]), "pp2048")
    check("minfer-json-optional-planes",
          bool(pm and isinstance(pm.get("optional_planes"), dict)
               and _plane_totals(pm["optional_planes"]) == (2, 1, ["q80_p32"])), repr(pm))
    check("minfer-json-no-planes",
          (parse_minfer_output('[{"test": "pp8", "ts_mean": 1.0}]', "pp8") or {}).get("optional_planes") is None)
    check("plane-totals-none", _plane_totals(None) == (None, None, []))
    ll = parse_llama_output(json.dumps([{"test": "pp2048", "avg_ts": 99.25, "build_commit": "ca3d5a3e1",
                                         "samples_ts": [99.0]}]),
                            "pp2048")
    check("llama-json", bool(ll and ll["value"] == 99.25 and ll["build_commit"] == "ca3d5a3e1"), repr(ll))
    check("table-fallback", (parse_llama_output("| pp2048 | 1234.5 |", "pp2048") or {}).get("value") == 1234.5)
    old_llama = parse_llama_output(json.dumps([{"n_prompt": 512, "n_gen": 0, "avg_ts": 42.0,
                                                 "build_commit": "ca3d5a3e1"}]), "pp512")
    check("llama-json-no-test", bool(old_llama and old_llama["value"] == 42.0
                                      and old_llama["build_commit"] == "ca3d5a3e1"), repr(old_llama))
    check("commit-match", commit_matches("ca3d5a3e1", "ca3d5a3e10d53f7ea672cb9b6178faca3e2807bc")
          and not commit_matches("ca3d5a3e1", "184f65360"), "commit prefix check failed")
    # #851: decode-at-depth cells (pp > 0 on a decode cell). minfer prefills pp
    # then decodes n; llama-bench decodes n at KV depth d pp. pp = 0 stays the
    # empty-KV protocol (existing cells unchanged).
    depth_cfg = {"run": {"minfer_reps": 3, "n_ctx": 4096, "rounds": 5}}
    depth_cell = {"name": "depth", "model": "m", "mode": "decode", "pp": 2048, "minfer_n": 128}
    depth_set = _cell_settings(depth_cfg, depth_cell)
    depth_bins = {"b": {"path": "minfer"}, "l": {"path": "llama-bench"}}
    dm = build_arm_command({"kind": "minfer", "binary": "b", "label": "baseline"}, depth_cell,
                           depth_set, depth_bins, "model.gguf")
    dl = build_arm_command({"kind": "llama", "binary": "l", "label": "llama"}, depth_cell,
                           depth_set, depth_bins, "model.gguf")
    d0_cell = {"name": "d0", "model": "m", "mode": "decode", "minfer_n": 128}
    d0_cmd = build_arm_command({"kind": "minfer", "binary": "b", "label": "baseline"}, d0_cell,
                               _cell_settings(depth_cfg, d0_cell), depth_bins, "model.gguf")
    check("decode-depth-minfer", dm[1:7] == ["bench", "-p", "2048", "-n", "128", "-r"], repr(dm))
    check("decode-depth-llama", dl[1:8] == ["-p", "0", "-n", "128", "-r", "3", "-d"]
          and dl[8] == "2048", repr(dl))
    check("decode-depth-zero", d0_cmd[1:7] == ["bench", "-p", "0", "-n", "128", "-r"], repr(d0_cmd))
    check("decode-depth-test-name", depth_set["test"] == "tg128", repr(depth_set))
    # llama-bench's -d JSON carries no `test` field; the n_gen/n_prompt fallback
    # must still resolve the tg test.
    depth_llama = parse_llama_output(json.dumps([{"n_prompt": 0, "n_gen": 128, "n_depth": 2048,
                                                   "avg_ts": 385.2,
                                                   "build_commit": "ca3d5a3e1"}]), "tg128")
    check("llama-json-depth", bool(depth_llama and depth_llama["value"] == 385.2), repr(depth_llama))
    rows = parse_nsys_csv(
        "Generating SQLite...\n"
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        '60.0,100,110,1,1,1,1,0,"void rms_norm_quant_swz_nw(const float *, int)"\n'
        '30.0,100,54,1,1,1,1,0,"swiglu_quant_swz_nw(const float *, int)"\n'
        '10.0,100,56,1,1,1,1,0,"void fa_prefill_kv<(bool)1, (int)128>(const float *)"\n'
    )
    fam = aggregate_nsys(rows)
    check("nsys-csv", fam["families"]["rms_norm_quant_swz_nw"] == 110
          and fam["families"]["swiglu_quant_swz_nw"] == 54
          and fam["families"]["fa_prefill_kv"] == 56
          and fam["total_kernel_launches"] == 220, repr(fam))
    split_rows = parse_nsys_csv(
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        '40.0,100,24,1,1,1,1,0,"quantize_q8_0_pad40_t(const float *, unsigned char *, unsigned char *, int, int, int, int, int)"\n'
        '5.0,100,2,1,1,1,1,0,"quantize_q8_0_pad40(const float *, unsigned char *, int, int, int, int)"\n'
        '25.0,100,24,1,1,1,1,0,"rms_norm_f32(const float *, const float *, float *, int, float, int)"\n'
        '15.0,100,70,1,1,1,1,0,"rms_norm_quant_f32_t(const float *, const float *, float *, unsigned char *, unsigned char *, int, float, int, int, int, int)"\n'
    )
    split = aggregate_nsys(
        split_rows,
        {
            "rms_f32": "^rms_norm_f32",
            "rms_fused": "^rms_norm_quant_f32_t",
            "q8_pad40": "^quantize_q8_0_pad40_t",
        },
    )
    check("nsys-csv-split-families",
          split["families"]["rms_f32"] == 24
          and split["families"]["rms_fused"] == 70
          and split["families"]["q8_pad40"] == 24
          and split["families"]["quantize_q8_0_pad40"] == 2
          and split["total_kernel_launches"] == 120,
          repr(split["families"]))
    # A decode nsys case profiles `bench -p 0 -n N -r 1`: it needs a positive
    # `n`, refuses a context prefill in the same invocation, and keeps the
    # prefill default for the existing schema.
    nsys_base = {
        "name": "selftest-nsys-decode",
        "model": "qwen3-0.6b-q8_0",
        "binary": "minfer_current",
    }

    def _nsys_cfg(case: dict[str, Any]) -> dict[str, Any]:
        return {
            "run": {"name": "selftest"},
            "models": {"qwen3-0.6b-q8_0": "x.gguf"},
            "binaries": {"minfer_current": "x"},
            "nsys": [case],
        }

    for label, case, want in [
        ("nsys-decode-ok", {**nsys_base, "mode": "decode", "n": 2}, True),
        ("nsys-decode-node-trace", {**nsys_base, "mode": "decode", "n": 2, "graph_trace": "node"}, True),
        ("nsys-decode-needs-n", {**nsys_base, "mode": "decode"}, False),
        ("nsys-decode-rejects-pp", {**nsys_base, "mode": "decode", "n": 2, "pp": 8}, False),
        ("nsys-bad-mode", {**nsys_base, "mode": "turbo"}, False),
        ("nsys-bad-graph-trace", {**nsys_base, "mode": "decode", "n": 2, "graph_trace": "edge"}, False),
        ("nsys-prefill-default", {**nsys_base, "pp": 8}, True),
    ]:
        try:
            validate_config(_nsys_cfg(case))
            got = True
        except BenchError:
            got = False
        check(label, got == want, f"got={got}")
    # #1133: [run].require_zero_plane_skips must be a bool, and the strict/allow
    # flag combination is a usage error rather than one silently winning.
    plane_cfg = {
        "run": {"name": "selftest", "require_zero_plane_skips": True},
        "models": {"m": "x.gguf"},
        "binaries": {"b": "x"},
        "cell": [{"name": "c", "model": "m", "mode": "prefill", "pp": 8,
                  "arm": [{"label": "a", "kind": "minfer", "binary": "b"}]}],
    }
    validate_config(plane_cfg)
    check("require-zero-planes-bool-ok", True)
    try:
        validate_config({**plane_cfg, "run": {**plane_cfg["run"], "require_zero_plane_skips": "yes"}})
        planes_cfg_ok = True
    except BenchError:
        planes_cfg_ok = False
    check("require-zero-planes-must-be-bool", not planes_cfg_ok, f"got={planes_cfg_ok}")
    from argparse import Namespace as _NS
    check("plane-policy-config-strict",
          _plane_policy({"run": {"require_zero_plane_skips": True}},
                        _NS(strict_planes=False, allow_plane_skips=False)) == (True, False))
    check("plane-policy-allow-overrides-config",
          _plane_policy({"run": {"require_zero_plane_skips": True}},
                        _NS(strict_planes=False, allow_plane_skips=True)) == (False, True))
    check("plane-policy-flag-strict",
          _plane_policy({"run": {}}, _NS(strict_planes=True, allow_plane_skips=False)) == (True, False))
    check("plane-policy-allow-wins-flags",
          _plane_policy({"run": {}}, _NS(strict_planes=True, allow_plane_skips=True)) == (False, True))
    ident = parse_identity_output("Prompt: 134 tokens\nPrefill: 134 tokens in 0.1s\nhello\n---\nGenerated: 40 tokens in 0.1s\n")
    check("identity-parse", ident["prompt_tokens"] == 134 and ident["text"] == "hello\n---" and ident["sha256"], repr(ident))
    check("identity-empty", parse_identity_output("Prefill: x\n\nGenerated: y\n")["error"] is not None)
    vals = {"a": [10.0, 11.0], "b": [5.0, 5.5]}
    bar = _bar_verdict({"arm": "a", "base": "b", "min_pct": 50.0}, vals)
    check("bar-verdict", bar["verdict"] == "pass" and bar["separation"] is True, repr(bar))
    bar2 = _bar_verdict({"arm": "b", "base": "a", "min_ratio": 1.0}, vals)
    check("bar-miss", bar2["verdict"] == "fail", repr(bar2))

    with tempfile.TemporaryDirectory(prefix="bench-matrix-selftest-") as td:
        root = Path(td)
        fakes = _fake_scripts(root)
        model_dir = root / "models"
        model_dir.mkdir()
        (model_dir / "qwen3-0.6b-q8_0.gguf").write_bytes(b"fake gguf")
        (model_dir / "qwen3-0.6b-q5_k_m.gguf").write_bytes(b"fake gguf 2")
        prompt = root / "prompt.txt"
        prompt.write_text("prompt text")
        log = root / "order.log"
        out = root / "out"
        cfg_path = root / "cells.toml"
        cfg_path.write_text(f'''
[run]
name = "selftest"
models_root = "{model_dir}"
llama_build_commit = "ca3d5a3e1"
n_ctx = 4096

[binaries]
minfer_current = "{fakes['minfer']}"
minfer_pre1005 = "{fakes['minfer']}"
llama = "{fakes['llama']}"

[models."qwen3-0.6b-q8_0"]
path = "qwen3-0.6b-q8_0.gguf"

[models."qwen3-0.6b-q5_k_m"]
path = "qwen3-0.6b-q5_k_m.gguf"

[[cell]]
name = "selftest-pp"
model = "qwen3-0.6b-q8_0"
mode = "prefill"
pp = 512
rounds = 2
order = "alternate"
minfer_n = 8
reps = 3
bars = [
  {{ arm = "default", base = "llama", min_ratio = 1.5, issue = "#selftest" }},
  {{ arm = "pre1005", base = "a_fuse0", min_pct = 5.0, issue = "#selftest" }},
  {{ arm = "a_fuse1", base = "pre1005", min_pct = 1.0, issue = "#selftest" }},
]

[[cell.arm]]
label = "llama"
kind = "llama"
binary = "llama"
[cell.arm.env]
FAKE_LOG = "{log}"
FAKE_LABEL = "llama"
FAKE_FACTOR = "1"

[[cell.arm]]
label = "default"
kind = "minfer"
binary = "minfer_current"
[cell.arm.env]
FAKE_LOG = "{log}"
FAKE_LABEL = "default"
FAKE_FACTOR = "2"

[[cell.arm]]
label = "a_fuse0"
kind = "minfer"
binary = "minfer_current"
[cell.arm.env]
FAKE_LOG = "{log}"
FAKE_LABEL = "a_fuse0"
FAKE_FACTOR = "1.5"

[[cell.arm]]
label = "a_fuse1"
kind = "minfer"
binary = "minfer_current"
[cell.arm.env]
FAKE_LOG = "{log}"
FAKE_LABEL = "a_fuse1"
FAKE_FACTOR = "1.6"

[[cell.arm]]
label = "pre1005"
kind = "minfer"
binary = "minfer_pre1005"
[cell.arm.env]
FAKE_LOG = "{log}"
FAKE_LABEL = "pre1005"
FAKE_FACTOR = "1.6"

[[cell]]
name = "selftest-tg"
model = "qwen3-0.6b-q8_0"
mode = "decode"
pp = 0
minfer_n = 128
rounds = 1
reps = 3

[[cell.arm]]
label = "llama"
kind = "llama"
binary = "llama"

[[cell.arm]]
label = "default"
kind = "minfer"
binary = "minfer_current"

[[cell]]
name = "selftest-peak"
model = "qwen3-0.6b-q8_0"
mode = "prefill"
pp = 16
rounds = 1
reps = 1
peak_vram = true

[[cell.arm]]
label = "default"
kind = "minfer"
binary = "minfer_current"

[[identity]]
name = "selftest-id"
model = "qwen3-0.6b-q8_0"
prompt = "{prompt}"
expected_prompt_tokens = 134
tokens = 40

[[identity.arm]]
label = "current"
binary = "minfer_current"
[identity.arm.env]
FAKE_TEXT = "same output"

[[identity.arm]]
label = "alt"
binary = "minfer_pre1005"
[identity.arm.env]
FAKE_TEXT = "same output"

[[nsys]]
name = "selftest-nsys"
model = "qwen3-0.6b-q8_0"
binary = "minfer_current"
pp = 2048
expect = {{ quantize_q8_0_a_swz = 0, rms_norm_quant_swz_nw = 110, swiglu_quant_swz_nw = 54, fa_prefill_kv = 56, gemm_f16_nt = 386 }}

[[nsys]]
name = "selftest-nsys-decode"
model = "qwen3-0.6b-q8_0"
binary = "minfer_current"
mode = "decode"
n = 2
graph_trace = "node"
expect = {{ gemm_f16_nt = 386, total_kernel_launches = 828 }}
''')
        cmd = [sys.executable, str(SCRIPT_PATH), "run", "--config", str(cfg_path), "--out", str(out),
               "--gpu", "GPU-selftest", "--no-gpu-probe", "--nsys", str(fakes["nsys"])]
        fake_env = {**os.environ, "PATH": str(fakes["nvidia-smi"].parent) + os.pathsep + os.environ.get("PATH", "")}
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=120, env=fake_env)
        check("e2e-run-exit", p.returncode == 0, f"rc={p.returncode}\nstdout={p.stdout[-800:]}\nstderr={p.stderr[-800:]}")
        summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
        cell = next((c for c in summary.get("cells", []) if c["name"] == "selftest-pp"), None)
        check("e2e-cell-values", bool(cell and cell["arms"]["llama"]["median"] == 100.0
                                     and cell["arms"]["default"]["median"] == 200.0
                                     and cell["arms"]["a_fuse0"]["median"] == 150.0
                                     and cell["arms"]["a_fuse1"]["median"] == 160.0
                                     and cell["arms"]["pre1005"]["median"] == 160.0), repr(cell))
        check("e2e-bars", bool(cell and [b["verdict"] for b in cell["bars"]] == ["pass", "pass", "fail"]), repr(cell.get("bars") if cell else None))
        check("e2e-planes-clean", bool(
            summary.get("plane_skips") == []
            and summary.get("checks", {}).get("plane_skip_rounds") == 0
            and summary.get("checks", {}).get("plane_skip_failures") == 0
            and cell and cell["arms"]["default"]["optional_plane_skips"] == 0
            and cell["arms"]["default"]["optional_plane_admitted"] == 3
            and cell["arms"]["llama"]["optional_plane_skips"] is None),
            repr(summary.get("plane_skips")))
        md_main = (out / "summary.md").read_text() if (out / "summary.md").exists() else ""
        check("e2e-planes-md", "0 skipped / 3 admitted" in md_main, md_main[:400])
        tg = next((c for c in summary.get("cells", []) if c["name"] == "selftest-tg"), None)
        check("e2e-decode", bool(tg and tg["test"] == "tg128" and tg["arms"]["default"]["median"] == 50.0), repr(tg))
        peak_cell = next((c for c in summary.get("cells", []) if c["name"] == "selftest-peak"), None)
        check("e2e-peak-vram", bool(peak_cell and peak_cell["arms"]["default"]["peak_vram_mib"] == 1234.0),
              repr(peak_cell))
        check("e2e-identity", bool(summary.get("identity") and summary["identity"][0]["identical"] is True
                                   and summary["identity"][0]["arms"][0]["prompt_tokens"] == 134), repr(summary.get("identity")))
        nsys_items = summary.get("nsys", [])
        check("e2e-nsys", bool(nsys_items and nsys_items[0]["expect_pass"] is True
                               and nsys_items[0]["mode"] == "prefill"
                               and nsys_items[0]["graph_trace"] == "graph"
                               and "--cuda-graph-trace=node" not in nsys_items[0]["profile_command"]
                               and nsys_items[0]["pp"] == 2048
                               and nsys_items[0]["families"]["gemm_f16_nt"] == 386),
              repr(nsys_items))
        dec = nsys_items[1] if len(nsys_items) > 1 else {}
        dec_cmd = dec.get("command", [])
        check("e2e-nsys-decode", bool(
            len(nsys_items) == 2
            and dec.get("expect_pass") is True
            and dec.get("mode") == "decode"
            and dec.get("pp") == 0
            and dec.get("n") == 2
            and dec.get("graph_trace") == "node"
            and "--cuda-graph-trace=node" in dec.get("profile_command", [])
            and dec_cmd[1:9] == ["bench", "-p", "0", "-n", "2", "-r", "1", "--n-ctx"]
            and dec_cmd[-1].endswith("qwen3-0.6b-q8_0.gguf")),
            repr(dec))
        order_lines = [l for l in log.read_text().splitlines() if l.strip()] if log.exists() else []
        check("e2e-order", order_lines[:10] == ["llama", "default", "a_fuse0", "a_fuse1", "pre1005",
                                                "pre1005", "a_fuse1", "a_fuse0", "default", "llama"], repr(order_lines[:12]))
        # Resume: a second run must skip all completed rounds and preserve the summary.
        p2 = subprocess.run(cmd + ["--resume"], text=True, capture_output=True, timeout=120, env=fake_env)
        check("e2e-resume-exit", p2.returncode == 0 and p2.stdout.count("[skip]") == 13,
              f"rc={p2.returncode} skips={p2.stdout.count('[skip]')}")
        check("e2e-files", all((out / f).exists() for f in ("env.json", "rounds.jsonl", "summary.json", "summary.md",
                                                            "config.toml", "logs", "identity", "nsys")))
        # Divergent identity: rewrite the config arms to force different text and expect exit 1.
        cfg2 = root / "diverge.toml"
        cfg2.write_text(cfg_path.read_text().replace('FAKE_TEXT = "same output"', 'FAKE_TEXT = "other output"', 1))
        out2 = root / "out-diverge"
        p3 = subprocess.run([sys.executable, str(SCRIPT_PATH), "run", "--config", str(cfg2), "--out", str(out2),
                             "--gpu", "GPU-selftest", "--no-gpu-probe", "--only", "identity"],
                            text=True, capture_output=True, timeout=120, env=fake_env)
        s3 = json.loads((out2 / "summary.json").read_text()) if (out2 / "summary.json").exists() else {}
        check("identity-diverges-fails", p3.returncode == 1 and s3.get("checks", {}).get("identity_failures") == 1,
              f"rc={p3.returncode} checks={s3.get('checks')}")
        # Token-count mismatch must fail even when the two arms agree.
        cfg3 = root / "tokens.toml"
        cfg3.write_text(cfg_path.read_text().replace("expected_prompt_tokens = 134", "expected_prompt_tokens = 133"))
        out3 = root / "out-tokens"
        p4 = subprocess.run([sys.executable, str(SCRIPT_PATH), "run", "--config", str(cfg3), "--out", str(out3),
                             "--gpu", "GPU-selftest", "--no-gpu-probe", "--only", "identity"],
                            text=True, capture_output=True, timeout=120, env=fake_env)
        check("identity-token-mismatch-fails", p4.returncode == 1, f"rc={p4.returncode}")
        # Strict bars turn the recorded miss into a non-zero exit.
        out4 = root / "out-strict"
        p5 = subprocess.run([sys.executable, str(SCRIPT_PATH), "run", "--config", str(cfg_path), "--out", str(out4),
                             "--gpu", "GPU-selftest", "--no-gpu-probe", "--nsys", str(fakes["nsys"]),
                             "--only", "cells", "--strict-bars"],
                            text=True, capture_output=True, timeout=120, env=fake_env)
        check("strict-bars-fails", p5.returncode == 1, f"rc={p5.returncode}\n{p5.stderr[-400:]}")
        # #1133: a low-memory minfer arm reports skipped planes; the summary
        # records them, --strict-planes (or require_zero_plane_skips) fails,
        # and --allow-plane-skips is the explicit override.
        cfg_planes = root / "planes.toml"
        cfg_planes.write_text(f'''
[run]
name = "selftest-planes"
models_root = "{model_dir}"
n_ctx = 4096

[binaries]
minfer_current = "{fakes['minfer']}"

[models."qwen3-0.6b-q8_0"]
path = "qwen3-0.6b-q8_0.gguf"

[[cell]]
name = "planes-pp"
model = "qwen3-0.6b-q8_0"
mode = "prefill"
pp = 8
minfer_n = 8
rounds = 1
reps = 1

[[cell.arm]]
label = "lowmem"
kind = "minfer"
binary = "minfer_current"
[cell.arm.env]
FAKE_PLANE_SKIPS = "2"
FAKE_PLANE_ADMITTED = "1"
''')

        def _run_planes(outdir: Path, *extra: str):
            return subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "run", "--config", str(cfg_planes),
                 "--out", str(outdir), "--gpu", "GPU-selftest", "--no-gpu-probe",
                 "--only", "cells", *extra],
                text=True, capture_output=True, timeout=120, env=fake_env)

        out_p = root / "out-planes"
        p_planes = _run_planes(out_p)
        s_planes = json.loads((out_p / "summary.json").read_text()) if (out_p / "summary.json").exists() else {}
        skips = s_planes.get("plane_skips", [])
        check("plane-skips-recorded", bool(
            p_planes.returncode == 0 and len(skips) == 1
            and skips[0].get("cell") == "planes-pp" and skips[0].get("arm") == "lowmem"
            and skips[0].get("skipped") == 2 and skips[0].get("families") == ["q6k_dsc"]
            and s_planes.get("checks", {}).get("plane_skip_rounds") == 1
            and s_planes.get("checks", {}).get("plane_skip_failures") == 0
            and s_planes.get("checks", {}).get("strict_planes") is False),
            f"rc={p_planes.returncode} skips={skips!r} checks={s_planes.get('checks')}")
        arm_p = next((c for c in s_planes.get("cells", []) if c["name"] == "planes-pp"), {})
        arm_low = arm_p.get("arms", {}).get("lowmem", {})
        check("plane-skips-arm-summary", bool(
            arm_low.get("optional_plane_skips") == 2
            and arm_low.get("optional_plane_admitted") == 1
            and arm_low.get("optional_plane_skipped_families") == ["q6k_dsc"]),
            repr(arm_low))
        md_p = (out_p / "summary.md").read_text() if (out_p / "summary.md").exists() else ""
        check("plane-skips-md", "Optional-plane skips" in md_p and "**2 skipped**" in md_p
              and "| lowmem |" in md_p, md_p[-400:])

        out_strict = root / "out-planes-strict"
        p_strict = _run_planes(out_strict, "--strict-planes")
        s_strict = json.loads((out_strict / "summary.json").read_text()) if (out_strict / "summary.json").exists() else {}
        fails = s_strict.get("plane_skip_failures", [])
        check("strict-planes-fails", bool(
            p_strict.returncode == 1
            and s_strict.get("checks", {}).get("plane_skip_failures") == 1
            and s_strict.get("checks", {}).get("strict_planes") is True
            and len(fails) == 1 and "2 optional plane(s) skipped (q6k_dsc)" in fails[0]),
            f"rc={p_strict.returncode} fails={fails!r} checks={s_strict.get('checks')}")

        out_allow = root / "out-planes-allow"
        p_allow = _run_planes(out_allow, "--strict-planes", "--allow-plane-skips")
        s_allow = json.loads((out_allow / "summary.json").read_text()) if (out_allow / "summary.json").exists() else {}
        check("allow-plane-skips-overrides", bool(
            p_allow.returncode == 0
            and s_allow.get("checks", {}).get("plane_skip_failures") == 0
            and s_allow.get("checks", {}).get("strict_planes") is False
            and s_allow.get("checks", {}).get("plane_skips_allowed") is True),
            f"rc={p_allow.returncode} checks={s_allow.get('checks')}")

        # The config can demand zero skips itself; the override still works.
        cfg_planes_req = root / "planes-req.toml"
        cfg_planes_req.write_text(cfg_planes.read_text().replace(
            "n_ctx = 4096", "n_ctx = 4096\nrequire_zero_plane_skips = true", 1))
        out_req = root / "out-planes-req"
        p_req = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "run", "--config", str(cfg_planes_req),
             "--out", str(out_req), "--gpu", "GPU-selftest", "--no-gpu-probe", "--only", "cells"],
            text=True, capture_output=True, timeout=120, env=fake_env)
        s_req = json.loads((out_req / "summary.json").read_text()) if (out_req / "summary.json").exists() else {}
        check("require-zero-planes-config-fails", bool(
            p_req.returncode == 1
            and s_req.get("checks", {}).get("plane_skip_failures") == 1
            and s_req.get("checks", {}).get("strict_planes") is True),
            f"rc={p_req.returncode} checks={s_req.get('checks')}")
        out_req_allow = root / "out-planes-req-allow"
        p_req_allow = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "run", "--config", str(cfg_planes_req),
             "--out", str(out_req_allow), "--gpu", "GPU-selftest", "--no-gpu-probe",
             "--only", "cells", "--allow-plane-skips"],
            text=True, capture_output=True, timeout=120, env=fake_env)
        check("require-zero-planes-allow-override", p_req_allow.returncode == 0,
              f"rc={p_req_allow.returncode}\n{p_req_allow.stderr[-400:]}")
        # report re-evaluates the recorded cells, including the strict plane check.
        p_report = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "report", "--out", str(out_strict), "--strict-planes"],
            text=True, capture_output=True, timeout=120, env=fake_env)
        p_report_ok = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "report", "--out", str(out_strict)],
            text=True, capture_output=True, timeout=120, env=fake_env)
        check("report-strict-planes", p_report.returncode == 1 and p_report_ok.returncode == 0,
              f"strict_rc={p_report.returncode} plain_rc={p_report_ok.returncode}")
        # The shipped first-user config must parse and validate in CI (no model files needed).
        shipped = REPO_ROOT / "scripts" / "bench_cells" / "1010-nuc11.toml"
        try:
            shipped_cfg = load_config(shipped)
            check("shipped-config-parses", bool(shipped_cfg.get("cell")) and bool(shipped_cfg.get("identity")))
            prompt_path = resolve_prompt(str(shipped_cfg["identity"][0]["prompt"]), shipped)
            check("shipped-prompt-sha", sha256_file(prompt_path) == "fea438e661a1b70001adbbe2f6de65046c6cb915622bef594281043a42cbd77f")
        except Exception as exc:
            check("shipped-config-parses", False, repr(exc))
        memory_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1038-memory.toml"
        try:
            parsed = load_config(memory_cfg)
            check("1038-config-parses", bool(parsed.get("cell")) and any(c.get("peak_vram") for c in parsed["cell"]))
        except Exception as exc:
            check("1038-config-parses", False, repr(exc))
        readme_cfg_path = REPO_ROOT / "scripts" / "bench_cells" / "readme-perf-gb10.toml"
        try:
            readme_cfg = load_config(readme_cfg_path)
            check("readme-config-requires-zero-plane-skips",
                  readme_cfg.get("run", {}).get("require_zero_plane_skips") is True
                  and len(readme_cfg.get("cell", [])) == 24,
                  repr(readme_cfg.get("run")))
        except Exception as exc:
            check("readme-config-requires-zero-plane-skips", False, repr(exc))
        plane_fixture = REPO_ROOT / "scripts" / "bench_cells" / "1133-plane-report.toml"
        try:
            pf = load_config(plane_fixture)
            check("1133-config-parses",
                  bool(pf.get("cell")) and pf.get("run", {}).get("require_zero_plane_skips") is True,
                  repr(pf.get("run")))
        except Exception as exc:
            check("1133-config-parses", False, repr(exc))
        refresh_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1058-gb10.toml"
        try:
            parsed = load_config(refresh_cfg)
            cells = parsed.get("cell", [])
            raw_cmd = build_arm_command(
                next(a for a in cells[0]["arm"] if a["label"] == "raw"),
                cells[0], _cell_settings(parsed, cells[0]),
                {"minfer_current": {"path": "minfer"}}, "model.gguf")
            check("1058-config-parses",
                  len(cells) == 3 and all(c.get("minfer_n") == 0 for c in cells)
                  and all(any(a.get("env", {}).get("MINFER_MMQ_LEGACY_NB") == "0" for a in c["arm"])
                          for c in cells),
                  f"cells={len(cells)}")
            check("1058-minfer-n0-command",
                  raw_cmd[1:6] == ["bench", "-p", "2048", "-n", "0"],
                  repr(raw_cmd))
        except Exception as exc:
            check("1058-config-parses", False, repr(exc))
        dsc_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1031-gb10.toml"
        try:
            parsed = load_config(dsc_cfg)
            cells = parsed.get("cell", [])
            identities = parsed.get("identity", [])
            has_dsc = any(
                a.get("env", {}).get("MINFER_MMQ_Q5K_DSC") == "1"
                for c in cells for a in c["arm"])
            check("1031-config-parses",
                  len(cells) == 8 and len(identities) == 2 and has_dsc
                  and all(c.get("minfer_n") in (0, 8) for c in cells),
                  f"cells={len(cells)} identities={len(identities)}")
        except Exception as exc:
            check("1031-config-parses", False, repr(exc))
        dsc_mem_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1031-memory-nuc11.toml"
        try:
            parsed = load_config(dsc_mem_cfg)
            cells = parsed.get("cell", [])
            check("1031-memory-config-parses",
                  len(cells) == 4 and any(c.get("peak_vram") for c in cells),
                  f"cells={len(cells)}")
        except Exception as exc:
            check("1031-memory-config-parses", False, repr(exc))
        reg_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1022-regression-gb10.toml"
        try:
            parsed = load_config(reg_cfg)
            cells = parsed.get("cell", [])
            check("1022-regression-config-parses",
                  len(cells) == 11
                  and all(len(c.get("bars", [])) == 1 for c in cells)
                  and all({a["label"] for a in c["arm"]} == {"baseline", "current"} for c in cells),
                  f"cells={len(cells)}")
        except Exception as exc:
            check("1022-regression-config-parses", False, repr(exc))
        attrib_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1022-regression-q40-attrib.toml"
        try:
            parsed = load_config(attrib_cfg)
            cells = parsed.get("cell", [])
            check("1022-q40-attrib-config-parses",
                  len(cells) == 2
                  and all({a["label"] for a in c["arm"]} == {"baseline", "pre1039", "current"}
                          for c in cells),
                  f"cells={len(cells)}")
        except Exception as exc:
            check("1022-q40-attrib-config-parses", False, repr(exc))
        gb10_q80_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1067-gb10-7b-q80.toml"
        try:
            parsed = load_config(gb10_q80_cfg)
            cells = parsed.get("cell", [])
            check("1067-config-parses",
                  len(cells) == 2
                  and all({a["label"] for a in c["arm"]} == {"llama", "minfer"} for c in cells)
                  and all(c.get("minfer_n") == 8 for c in cells)
                  and all(len(c.get("bars", [])) == 1 for c in cells),
                  f"cells={len(cells)}")
        except Exception as exc:
            check("1067-config-parses", False, repr(exc))
        tail_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1068-05b-tail-gb10.toml"
        try:
            parsed = load_config(tail_cfg)
            cells = parsed.get("cell", [])
            check("1068-config-parses",
                  len(cells) == 3
                  and all({a["label"] for a in c["arm"]} == {"llama", "current", "generic"}
                          for c in cells)
                  and all(c.get("minfer_n") == 0 for c in cells)
                  and all(len(c.get("bars", [])) == 1 for c in cells),
                  f"cells={len(cells)}")
        except Exception as exc:
            check("1068-config-parses", False, repr(exc))
        reg1068_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1068-regression-gb10.toml"
        try:
            parsed = load_config(reg1068_cfg)
            cells = parsed.get("cell", [])
            check("1068-regression-config-parses",
                  len(cells) == 6
                  and all({a["label"] for a in c["arm"]} == {"baseline", "current"} for c in cells)
                  and all(len(c.get("bars", [])) == 1 for c in cells),
                  f"cells={len(cells)}")
        except Exception as exc:
            check("1068-regression-config-parses", False, repr(exc))
        attrib1074_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1074-05b-attrib-nuc11.toml"
        try:
            parsed = load_config(attrib1074_cfg)
            cells = parsed.get("cell", [])
            check("1074-attrib-config-parses",
                  len(cells) == 3
                  and all({a["label"] for a in c["arm"]}
                          == {"llama", "pre", "current", "p1only", "p2only", "generic"}
                          for c in cells)
                  and all(len(c.get("bars", [])) == 1 for c in cells),
                  f"cells={len(cells)}")
        except Exception as exc:
            check("1074-attrib-config-parses", False, repr(exc))
        reg1074_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1074-regression-nuc11.toml"
        try:
            parsed = load_config(reg1074_cfg)
            cells = parsed.get("cell", [])
            check("1074-regression-config-parses",
                  len(cells) == 5
                  and all({a["label"] for a in c["arm"]} == {"baseline", "current"} for c in cells)
                  and all(len(c.get("bars", [])) == 1 for c in cells),
                  f"cells={len(cells)}")
        except Exception as exc:
            check("1074-regression-config-parses", False, repr(exc))
        q1116_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1116-gb10.toml"
        try:
            parsed = load_config(q1116_cfg)
            cells = parsed.get("cell", [])
            identities = parsed.get("identity", [])
            check("1116-config-parses",
                  len(cells) == 5
                  and all({a["label"] for a in c["arm"]} == {"baseline", "candidate"}
                          for c in cells)
                  and all(len(c.get("bars", [])) == 1 for c in cells)
                  and all(any(a.get("env", {}).get("MINFER_CACHE_TYPE") == "f16"
                              for a in c["arm"]) for c in cells)
                  and len(identities) == 1
                  and {a["label"] for a in identities[0]["arm"]} == {"baseline", "candidate"}
                  and identities[0].get("expected_prompt_tokens") == 155,
                  f"cells={len(cells)} identities={len(identities)}")
        except Exception as exc:
            check("1116-config-parses", False, repr(exc))
        q1070_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1070-a2000.toml"
        try:
            parsed = load_config(q1070_cfg)
            cells = parsed.get("cell", [])
            identities = parsed.get("identity", [])
            by_name = {c["name"]: c for c in cells}
            check("1070-config-parses",
                  len(cells) == 4
                  and {a["label"] for a in by_name["a2000-7b-q80-pp512"]["arm"]}
                  == {"llama", "baseline", "candidate"}
                  and all({a["label"] for a in c["arm"]} == {"baseline", "candidate"}
                          for c in cells if c is not by_name["a2000-7b-q80-pp512"])
                  and all(len(c.get("bars", [])) == 1 for c in cells)
                  and all(any(a.get("env", {}).get("MINFER_CACHE_TYPE") == "f16"
                              for a in c["arm"]) for c in cells)
                  and len(identities) == 1
                  and {a["label"] for a in identities[0]["arm"]} == {"baseline", "candidate"}
                  and identities[0].get("expected_prompt_tokens") == 155,
                  f"cells={len(cells)} identities={len(identities)}")
        except Exception as exc:
            check("1070-config-parses", False, repr(exc))
        q1121_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1121-a2000.toml"
        try:
            parsed = load_config(q1121_cfg)
            cells = parsed.get("cell", [])
            identities = parsed.get("identity", [])
            by_name = {c["name"]: c for c in cells}
            bars = by_name["a2000-7b-q80-pp512"].get("bars", [])
            check("1121-config-parses",
                  len(cells) == 4
                  and {a["label"] for a in by_name["a2000-7b-q80-pp512"]["arm"]}
                  == {"llama", "baseline", "candidate"}
                  and all({a["label"] for a in c["arm"]} == {"baseline", "candidate"}
                          for c in cells if c is not by_name["a2000-7b-q80-pp512"])
                  and len(bars) == 2
                  and {(b["arm"], b["base"], b["min_ratio"]) for b in bars}
                  == {("candidate", "baseline", 1.03), ("candidate", "llama", 0.95)}
                  and all(len(c.get("bars", [])) == 1 for c in cells
                          if c is not by_name["a2000-7b-q80-pp512"])
                  and len(identities) == 1
                  and {a["label"] for a in identities[0]["arm"]} == {"baseline", "candidate"}
                  and identities[0].get("expected_prompt_tokens") == 155,
                  f"cells={len(cells)} identities={len(identities)}")
        except Exception as exc:
            check("1121-config-parses", False, repr(exc))
        q1107_gates_gb10_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1107-gates-gb10.toml"
        try:
            parsed = load_config(q1107_gates_gb10_cfg)
            cells = parsed.get("cell", [])
            by_name = {c["name"]: c for c in cells}
            check("1107-gates-gb10-config-parses",
                  len(cells) == 10
                  and all({"llama", "base"} <= {x["label"] for x in c["arm"]} for c in cells)
                  and {x["label"] for x in by_name["gb10-06b-q80-tg128"]["arm"]}
                  == {"llama", "base", "gate_q80"}
                  and {x["label"] for x in by_name["gb10-06b-q4km-tg128"]["arm"]}
                  == {"llama", "base", "gate_q4k", "gate_q6k"}
                  and {x["label"] for x in by_name["gb10-7b-q5km-tg128"]["arm"]}
                  == {"llama", "base", "gate_q5k", "gate_q6k"}
                  and all(len(c.get("bars", [])) == 0 for c in cells)
                  and all(all(a.get("env", {}).get("MINFER_CACHE_TYPE") == "f16"
                              for a in c["arm"] if a["kind"] == "minfer")
                          for c in cells),
                  f"cells={len(cells)}")
        except Exception as exc:
            check("1107-gates-gb10-config-parses", False, repr(exc))
        q1107_gates_a2000_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1107-gates-a2000.toml"
        try:
            parsed = load_config(q1107_gates_a2000_cfg)
            cells = parsed.get("cell", [])
            by_name = {c["name"]: c for c in cells}
            check("1107-gates-a2000-config-parses",
                  len(cells) == 8
                  and all({"llama", "base"} <= {x["label"] for x in c["arm"]} for c in cells)
                  and {x["label"] for x in by_name["a2000-06b-q4km-tg128"]["arm"]}
                  == {"llama", "base", "gate_q4k", "gate_q6k"}
                  and {x["label"] for x in by_name["a2000-7b-q5km-tg128"]["arm"]}
                  == {"llama", "base", "gate_q5k", "gate_q6k"}
                  and all(len(c.get("bars", [])) == 0 for c in cells)
                  and all(all(a.get("env", {}).get("MINFER_CACHE_TYPE") == "f16"
                              for a in c["arm"] if a["kind"] == "minfer")
                          for c in cells),
                  f"cells={len(cells)}")
        except Exception as exc:
            check("1107-gates-a2000-config-parses", False, repr(exc))
        q1107_gb10_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1107-gb10.toml"
        try:
            parsed = load_config(q1107_gb10_cfg)
            cells = parsed.get("cell", [])
            identities = parsed.get("identity", [])
            by_name = {c["name"]: c for c in cells}
            decode = [c for c in cells if c.get("mode") == "decode"]
            prefill = [c for c in cells if c.get("mode") == "prefill"]
            want_bars = {
                "gb10-06b-q80-tg128": {("candidate", "baseline", 1.05), ("candidate", "llama", 0.95)},
                "gb10-06b-q4km-tg128": {("candidate", "baseline", 1.1), ("candidate", "llama", 0.85)},
                "gb10-05b-q4km-tg128": {("candidate", "baseline", 1.02), ("candidate", "llama", 0.9)},
                "gb10-7b-q5km-tg128": {("candidate", "baseline", 1.1), ("candidate", "llama", 0.95)},
                "gb10-06b-q5km-tg128": {("candidate", "baseline", 1.1)},
                "gb10-06b-q6k-tg128": {("candidate", "baseline", 1.05)},
                "gb10-7b-q4km-tg128": {("candidate", "baseline", 0.99)},
                "gb10-7b-q40-tg128": {("candidate", "baseline", 0.99)},
                "gb10-7b-q80-tg128": {("candidate", "baseline", 0.99)},
                "gb10-14b-q4km-tg128": {("candidate", "baseline", 0.99)},
                "gb10-06b-q80-pp2048": {("candidate", "baseline", 0.995)},
                "gb10-7b-q4km-pp2048": {("candidate", "baseline", 0.995)},
            }
            check("1107-gb10-config-parses",
                  len(cells) == 12 and len(decode) == 10 and len(prefill) == 2
                  and all({a["label"] for a in c["arm"]}
                          == {"llama", "baseline", "candidate"} for c in decode)
                  and all({a["label"] for a in c["arm"]}
                          == {"baseline", "candidate"} for c in prefill)
                  and all({(b["arm"], b["base"], b["min_ratio"])
                           for b in c.get("bars", [])} == want_bars[c["name"]]
                          for c in cells)
                  and all(all(a.get("env", {}).get("MINFER_CACHE_TYPE") == "f16"
                              for a in c["arm"] if a["kind"] == "minfer")
                          for c in cells)
                  and len(identities) == 1
                  and {a["label"] for a in identities[0]["arm"]} == {"baseline", "candidate"}
                  and identities[0].get("expected_prompt_tokens") == 155,
                  f"cells={len(cells)} identities={len(identities)}")
        except Exception as exc:
            check("1107-gb10-config-parses", False, repr(exc))
        q1107_a2000_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1107-a2000.toml"
        try:
            parsed = load_config(q1107_a2000_cfg)
            cells = parsed.get("cell", [])
            identities = parsed.get("identity", [])
            decode = [c for c in cells if c.get("mode") == "decode"]
            prefill = [c for c in cells if c.get("mode") == "prefill"]
            want_bars = {
                "a2000-06b-q80-tg128": {("candidate", "baseline", 1.1)},
                "a2000-06b-q4km-tg128": {("candidate", "baseline", 1.03)},
                "a2000-05b-q4km-tg128": {("candidate", "baseline", 1.03)},
                "a2000-7b-q5km-tg128": {("candidate", "baseline", 1.3)},
                "a2000-06b-q5km-tg128": {("candidate", "baseline", 1.3)},
                "a2000-7b-q4km-tg128": {("candidate", "baseline", 0.99)},
                "a2000-7b-q40-tg128": {("candidate", "baseline", 0.99)},
                "a2000-7b-q80-tg128": {("candidate", "baseline", 0.99)},
                "a2000-06b-q80-pp2048": {("candidate", "baseline", 0.99)},
                "a2000-7b-q4km-pp512": {("candidate", "baseline", 0.99)},
            }
            check("1107-a2000-config-parses",
                  len(cells) == 10 and len(decode) == 8 and len(prefill) == 2
                  and all({a["label"] for a in c["arm"]}
                          == {"llama", "baseline", "candidate"} for c in decode)
                  and all({a["label"] for a in c["arm"]}
                          == {"baseline", "candidate"} for c in prefill)
                  and all({(b["arm"], b["base"], b["min_ratio"])
                           for b in c.get("bars", [])} == want_bars[c["name"]]
                          for c in cells)
                  and all(all(a.get("env", {}).get("MINFER_CACHE_TYPE") == "f16"
                              for a in c["arm"] if a["kind"] == "minfer")
                          for c in cells)
                  and len(identities) == 1
                  and {a["label"] for a in identities[0]["arm"]} == {"baseline", "candidate"}
                  and identities[0].get("expected_prompt_tokens") == 155,
                  f"cells={len(cells)} identities={len(identities)}")
        except Exception as exc:
            check("1107-a2000-config-parses", False, repr(exc))
        centering1065_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1065-q40-centering-gb10.toml"
        try:
            parsed = load_config(centering1065_cfg)
            cells = parsed.get("cell", [])
            identities = parsed.get("identity", [])
            arms_ok = (
                all({a["label"] for a in c["arm"]} == {"pre1039", "base", "candidate"}
                    for c in cells[:3])
            ) if len(cells) >= 4 else False
            check("1065-config-parses",
                  len(cells) == 4
                  and arms_ok
                  and {a["label"] for a in cells[3]["arm"]} == {"base", "candidate"}
                  and all(len(c.get("bars", [])) >= 1 for c in cells)
                  and len(identities) == 3
                  and all({a["label"] for a in i["arm"]} == {"base", "candidate", "generic"}
                          for i in identities),
                  f"cells={len(cells)} identities={len(identities)}")
        except Exception as exc:
            check("1065-config-parses", False, repr(exc))
        q5k1072_cfg = REPO_ROOT / "scripts" / "bench_cells" / "1072-a2000.toml"
        try:
            parsed = load_config(q5k1072_cfg)
            cells = parsed.get("cell", [])
            identities = parsed.get("identity", [])
            q5km_arms = {a["label"] for a in cells[0]["arm"]} if cells else set()
            control_arms = {a["label"] for a in cells[1]["arm"]} if len(cells) > 1 else set()
            check("1072-config-parses",
                  len(cells) == 6
                  and q5km_arms == {"llama", "baseline", "candidate", "dsc"}
                  and control_arms == {"llama", "baseline", "candidate"}
                  and all({a["label"] for a in c["arm"]} == {"llama", "baseline", "candidate"}
                          for c in cells[1:])
                  and all(len(c.get("bars", [])) >= 1 for c in cells)
                  and len(identities) == 3
                  and {a["label"] for a in identities[0]["arm"]}
                  == {"baseline", "candidate", "mode1", "generic"}
                  and all({a["label"] for a in i["arm"]} == {"baseline", "candidate", "generic"}
                          for i in identities[1:]),
                  f"cells={len(cells)} identities={len(identities)}")
        except Exception as exc:
            check("1072-config-parses", False, repr(exc))
        for name, want_cells, want_ids, want_nsys, arms in [
            ("1081-a2000", 6, 4, 6, {"llama", "baseline", "candidate"}),
            ("1081-gb10", 8, 3, 6, {"baseline", "candidate"}),
            ("1084-a2000", 10, 5, 10, {"llama", "baseline", "candidate"}),
            ("1084-gb10", 10, 5, 10, {"baseline", "candidate"}),
            ("1087-a2000", 10, 5, 4, {"baseline", "candidate"}),
            ("1087-gb10", 10, 5, 4, {"baseline", "candidate"}),
        ]:
            q = f"{name}-config-parses"
            try:
                parsed = load_config(REPO_ROOT / "scripts" / "bench_cells" / f"{name}.toml")
                cells = parsed.get("cell", [])
                identities = parsed.get("identity", [])
                check(q,
                      len(cells) == want_cells
                      and len(identities) == want_ids
                      and len(parsed.get("nsys", [])) == want_nsys
                      and all({a["label"] for a in c["arm"]} == arms for c in cells)
                      and all(len(c.get("bars", [])) >= 1 for c in cells)
                      and all({a["label"] for a in i["arm"]}
                              == {"baseline", "candidate", "mode1", "unfused"}
                              for i in identities),
                      f"cells={len(cells)} identities={len(identities)} nsys={len(parsed.get('nsys', []))}")
            except Exception as exc:
                check(q, False, repr(exc))
        for name, require_expect in [("1084-gb10", True), ("1084-a2000", False)]:
            q = f"{name}-nsys-and-bars"
            try:
                parsed = load_config(REPO_ROOT / "scripts" / "bench_cells" / f"{name}.toml")
                cells = parsed.get("cell", [])
                identities = parsed.get("identity", [])
                nsys_cases = parsed.get("nsys", [])
                q4 = [c for c in cells if c.get("model") == "qwen2.5-0.5b-q4_0"]
                check(
                    q,
                    all(
                        c.get("families", {}).get("q8_pad40") == "^quantize_q8_0_pad40_t"
                        and "fa_prefill_kv" not in c.get("families", {})
                        and c.get("env", {}).get("MINFER_BENCH_WARMUP_MS") == "0"
                        for c in nsys_cases
                    )
                    and all(c.get("expected_prompt_tokens") == 155 for c in identities)
                    and len(q4) == 1
                    and q4[0].get("bars", [{}])[0].get("min_ratio") == 1.010
                    and all(
                        b.get("min_ratio") == 0.995
                        for c in cells
                        if c is not q4[0]
                        for b in c.get("bars", [])
                    ),
                    f"nsys={len(nsys_cases)} q4={len(q4)} identities={len(identities)}",
                )
                if require_expect:
                    q8 = [c.get("expect", {}).get("q8_pad40") for c in nsys_cases]
                    check(
                        f"{name}-nsys-expects",
                        all("expect" in c for c in nsys_cases)
                        and q8 == [48, 0, 48, 0, 48, 0, 72, 24, 72, 24]
                        and all(c["expect"].get("fa_prefill_kv") == 48 for c in nsys_cases)
                        and all(c["expect"].get("total_kernel_launches") is not None for c in nsys_cases),
                        f"q8_pad40={q8}",
                    )
            except Exception as exc:
                check(q, False, repr(exc))
        for name in ("1087-a2000", "1087-gb10"):
            q = f"{name}-mixed-nsys-and-bars"
            try:
                parsed = load_config(REPO_ROOT / "scripts" / "bench_cells" / f"{name}.toml")
                cells = parsed.get("cell", [])
                identities = parsed.get("identity", [])
                nsys_cases = parsed.get("nsys", [])
                q8 = [c.get("expect", {}).get("q8_pad40") for c in nsys_cases]
                rms_f32 = [c.get("expect", {}).get("rms_f32") for c in nsys_cases]
                rms_fused = [c.get("expect", {}).get("rms_fused") for c in nsys_cases]
                swz = [c.get("expect", {}).get("quantize_q8_0_a_swz") for c in nsys_cases]
                fa = [c.get("expect", {}).get("fa_prefill_kv") for c in nsys_cases]
                tot = [c.get("expect", {}).get("total_kernel_launches") for c in nsys_cases]
                check(
                    q,
                    all(
                        c.get("families", {}).get("q8_pad40") == "^quantize_q8_0_pad40_t"
                        and c.get("families", {}).get("rms_f32") == "^rms_norm_f32"
                        and c.get("families", {}).get("rms_fused")
                        == "^rms_norm_quant_f32_t"
                        and "fa_prefill_kv" not in c.get("families", {})
                        and "quantize_q8_0_a_swz" not in c.get("families", {})
                        and c.get("env", {}).get("MINFER_BENCH_WARMUP_MS") == "0"
                        for c in nsys_cases
                    )
                    and all(c.get("expected_prompt_tokens") == 155 for c in identities)
                    and all(
                        b.get("min_ratio") == 0.995
                        for c in cells
                        for b in c.get("bars", [])
                    )
                    and q8 == [24, 0, 24, 0]
                    and rms_f32 == [24, 0, 24, 0]
                    and rms_fused == [70, 94, 70, 94]
                    and swz == [24, 24, 24, 24]
                    and fa == [48, 48, 48, 48]
                    and tot == [1212, 1188, 1210, 1186],
                    f"q8_pad40={q8} rms_f32={rms_f32} rms_fused={rms_fused} "
                    f"swz={swz} fa={fa} total={tot}",
                )
            except Exception as exc:
                check(q, False, repr(exc))

    print(f"bench_matrix selftest: {len(failures)} failure(s)")
    return 1 if failures else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="minfer / llama.cpp measurement fixture")
    ap.add_argument("--selftest", action="store_true", help="run offline parser/runner selftests")
    sub = ap.add_subparsers(dest="command")
    for name in ("preflight", "run"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--gpu", help="GPU UUID (or CUDA_VISIBLE_DEVICES value); run requires it")
        p.add_argument("--models-root", help="override [run].models_root")
        p.add_argument("--binary", action="append", default=[], metavar="LABEL=PATH", help="override a binary path")
        p.add_argument("--cuda-home", help="CUDA toolkit root to put on PATH and CUDA_HOME")
        p.add_argument("--llama-commit", help="expected llama-bench build commit (verified against run JSON)")
        p.add_argument("--allow-busy", action="store_true", help="allow a non-idle GPU and record it")
        p.add_argument("--no-gpu-probe", action="store_true", help="skip nvidia-smi (CI/selftest only)")
        p.add_argument("--only", default="preflight,cells,identity,nsys",
                       help="comma list of sections: preflight,cells,identity,nsys")
        p.add_argument("--cell", action="append", default=[], help="run only this cell")
        p.add_argument("--identity-case", action="append", default=[], help="run only this identity case")
        p.add_argument("--nsys-case", action="append", default=[], help="run only this nsys case")
        if name == "run":
            p.add_argument("--resume", action="store_true", help="skip completed cell rounds in an existing out dir")
            p.add_argument("--strict-bars", action="store_true", help="exit non-zero when a pre-registered bar misses")
            p.add_argument("--strict-planes", action="store_true",
                           help="fail when a minfer arm reports skipped optional planes "
                                "(also implied by [run].require_zero_plane_skips)")
            p.add_argument("--allow-plane-skips", action="store_true",
                           help="explicitly allow optional-plane skips despite --strict-planes or the config")
            p.add_argument("--nsys", help="nsys binary path (default: $NSYS or PATH)")
    pr = sub.add_parser("report")
    pr.add_argument("--out", required=True)
    pr.add_argument("--strict-bars", action="store_true")
    pr.add_argument("--strict-planes", action="store_true",
                    help="exit non-zero when the recorded minfer cells skipped optional planes")
    pr.add_argument("--allow-plane-skips", action="store_true",
                    help="explicitly allow recorded optional-plane skips")
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("--selftest", "selftest"):
        return selftest()
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    try:
        if args.command == "preflight":
            return cmd_preflight(args)
        if args.command == "run":
            return cmd_run(args)
        if args.command == "report":
            return cmd_report(args)
        ap.print_help()
        return 2
    except BenchError as exc:
        print(f"bench_matrix: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
