"""Layer-by-layer manifest diffing."""

from __future__ import annotations

import math
from typing import Any


def _same_number(left: Any, right: Any) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)


def diff_manifests(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Return added, removed and changed targets between two manifests."""
    before_map = {entry["target"]: entry for entry in before.get("targets", [])}
    after_map = {entry["target"]: entry for entry in after.get("targets", [])}
    added = [
        after_map[path] for path in sorted(set(after_map) - set(before_map))
    ]
    removed = [
        before_map[path] for path in sorted(set(before_map) - set(after_map))
    ]
    changed: list[dict[str, Any]] = []
    for path in sorted(set(before_map) & set(after_map)):
        left = before_map[path]
        right = after_map[path]
        fields: dict[str, Any] = {}
        if int(left["rank"]) != int(right["rank"]):
            fields["rank"] = {"before": left["rank"], "after": right["rank"]}
        if not _same_number(left["alpha"], right["alpha"]):
            fields["alpha"] = {"before": left["alpha"], "after": right["alpha"]}
        if not _same_number(left["scaling"], right["scaling"]):
            fields["scaling"] = {"before": left["scaling"], "after": right["scaling"]}
        if int(left["trainable_params"]) != int(right["trainable_params"]):
            fields["trainable_params"] = {
                "before": left["trainable_params"],
                "after": right["trainable_params"],
            }
        if fields:
            changed.append({"target": path, "changes": fields})
    identical = not added and not removed and not changed
    return {
        "identical": identical,
        "added": added,
        "removed": removed,
        "changed": changed,
        "counts": {
            "before": len(before_map),
            "after": len(after_map),
            "added": len(added),
            "removed": len(removed),
            "changed": len(changed),
        },
    }
