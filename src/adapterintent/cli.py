"""Command-line interface: plan, diff, compile."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .architectures import build_model, inventory
from .compiler import compile_spec
from .diff import diff_manifests
from .peft_oracle import observe_spec
from .planner import build_manifest, detect_issues, manifests_match
from .spec import IntentSpec


def _load_json(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def _load_spec(path: str) -> IntentSpec:
    return IntentSpec.from_dict(_load_json(path))


def _load_manifest_or_spec(path: str) -> dict[str, Any]:
    data = _load_json(path)
    if "targets" in data and "family" not in data:
        return data
    spec = IntentSpec.from_dict(data)
    model = build_model(spec.family, spec.model_config)
    return build_manifest(spec, inventory(model))


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def cmd_plan(args: argparse.Namespace) -> int:
    spec = _load_spec(args.spec)
    model = build_model(spec.family, spec.model_config)
    inv = inventory(model)
    intended = build_manifest(spec, inv)
    observed = observe_spec(spec)
    issues = detect_issues(spec, inv, observed)
    payload = {
        "spec_id": spec.id,
        "family": spec.family,
        "intended_manifest": intended,
        "observed_manifest": observed,
        "issues": issues,
        "matches": manifests_match(intended, observed),
        "verified": not issues and manifests_match(intended, observed),
    }
    if args.json:
        _print_json(payload)
    else:
        print(
            f"{spec.id}: {len(intended['targets'])} intended target(s), "
            f"{len(observed['targets'])} PEFT target(s), "
            f"{len(issues)} issue(s)"
        )
        for target in intended["targets"]:
            print(
                f"  {target['target']}  r={target['rank']} "
                f"alpha={target['alpha']} scale={target['scaling']:.6g} "
                f"params={target['trainable_params']}"
            )
        for issue in issues:
            print(f"  ISSUE {issue['code']}: {issue['message']}")
    return 0 if payload["verified"] else 1


def cmd_diff(args: argparse.Namespace) -> int:
    before = _load_manifest_or_spec(args.before)
    after = _load_manifest_or_spec(args.after)
    result = diff_manifests(before, after)
    if args.json:
        _print_json(result)
    else:
        if result["identical"]:
            print("manifests are identical")
        for entry in result["added"]:
            print(f"+ {entry['target']} rank={entry['rank']} alpha={entry['alpha']}")
        for entry in result["removed"]:
            print(f"- {entry['target']} rank={entry['rank']} alpha={entry['alpha']}")
        for entry in result["changed"]:
            print(f"~ {entry['target']}: {json.dumps(entry['changes'], sort_keys=True)}")
    return 0 if result["identical"] else 1


def cmd_compile(args: argparse.Namespace) -> int:
    spec = _load_spec(args.spec)
    model = build_model(spec.family, spec.model_config)
    inv = inventory(model)
    intended = build_manifest(spec, inv)
    compiled = compile_spec(spec, inv)
    compiled_spec = IntentSpec.from_dict(compiled)
    compiled_manifest = build_manifest(compiled_spec, inv)
    compiled_issues = detect_issues(compiled_spec, inv)
    observed = observe_spec(compiled_spec)
    payload = {
        "spec_id": spec.id,
        "compiled_config": compiled,
        "intended_manifest": intended,
        "compiled_manifest": compiled_manifest,
        "observed_manifest": observed,
        "compiled_issues": compiled_issues,
        "manifest_preserved": manifests_match(intended, compiled_manifest),
        "observed_matches_intended": manifests_match(intended, observed),
    }
    if args.out:
        Path(args.out).write_text(
            json.dumps(compiled, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if args.json:
        _print_json(payload)
    else:
        print(
            f"{spec.id}: compiled {len(compiled['target_modules'])} explicit target(s); "
            f"issues={len(compiled_issues)}; "
            f"manifest_preserved={payload['manifest_preserved']}"
        )
    ok = (
        payload["manifest_preserved"]
        and payload["observed_matches_intended"]
        and not compiled_issues
    )
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adapterintent",
        description="Plan, diff and compile LoRA training intent through real PEFT.",
    )
    parser.add_argument("--version", action="version", version=f"adapterintent {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="Plan a spec and compare with real PEFT")
    plan.add_argument("--spec", required=True, help="Intent spec JSON file")
    plan.add_argument("--json", action="store_true", help="Emit JSON")
    plan.set_defaults(func=cmd_plan)

    diff = subparsers.add_parser("diff", help="Diff two specs or manifests")
    diff.add_argument("before", help="Spec or manifest JSON file")
    diff.add_argument("after", help="Spec or manifest JSON file")
    diff.add_argument("--json", action="store_true", help="Emit JSON")
    diff.set_defaults(func=cmd_diff)

    compile_cmd = subparsers.add_parser(
        "compile", help="Compile a spec into an explicit non-overlapping config"
    )
    compile_cmd.add_argument("--spec", required=True, help="Intent spec JSON file")
    compile_cmd.add_argument("--out", help="Write compiled spec JSON to this path")
    compile_cmd.add_argument("--json", action="store_true", help="Emit JSON")
    compile_cmd.set_defaults(func=cmd_compile)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"adapterintent: error: {exc}", file=sys.stderr)
        return 2
