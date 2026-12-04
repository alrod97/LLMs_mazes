"""Independent direction-path scorer for the two-floor image benchmark."""

from __future__ import annotations

from typing import Any

MOVES = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
TOKENS = set(MOVES) | {"ASCEND", "DESCEND"}
FIELDS = {"grid_size", "floor_count", "start_found", "goal_found", "reachable",
          "path_length", "path", "confidence", "image_ambiguity"}


def replay_path(annotation: dict[str, Any], path: list[str]) -> dict[str, Any]:
    """Check every move using private annotation geometry, with no path-length cap."""
    pos = tuple(annotation["start"])
    route = [list(pos)]
    floors = annotation["grids"]
    ladders = {
        tuple(endpoint)
        for pair in annotation["ladders"].values()
        for endpoint in pair
    }
    for step, token in enumerate(path, 1):
        if token not in TOKENS:
            return {"valid": False, "reason": f"move {step}: unknown action {token!r}", "route": route}
        floor, row, col = pos
        if token in MOVES:
            dr, dc = MOVES[token]
            nxt = (floor, row + dr, col + dc)
        else:
            df = 1 if token == "ASCEND" else -1
            nxt = (floor + df, row, col)
            if pos not in ladders or nxt not in ladders:
                return {"valid": False, "reason": f"move {step}: no vertical connection at {pos}", "route": route}
            if not any(tuple(a) == pos and tuple(b) == nxt or tuple(b) == pos and tuple(a) == nxt
                       for a, b in annotation["ladders"].values()):
                return {"valid": False, "reason": f"move {step}: ladder endpoints do not match", "route": route}
        f, r, c = nxt
        if not (1 <= f <= len(floors) and 1 <= r <= len(floors[f - 1])
                and 1 <= c <= len(floors[f - 1][r - 1])):
            return {"valid": False, "reason": f"move {step}: outside grid at {nxt}", "route": route}
        if floors[f - 1][r - 1][c - 1] == "#":
            return {"valid": False, "reason": f"move {step}: blocked cell at {nxt}", "route": route}
        pos = nxt
        route.append(list(pos))
    if pos != tuple(annotation["goal"]):
        return {"valid": False, "reason": f"route ends at {pos}, not treasure", "route": route}
    return {"valid": True, "reason": None, "route": route}


def evaluate_answer(parsed: dict[str, Any] | None, annotation: dict[str, Any]) -> dict[str, Any]:
    if parsed is None:
        return {"correct": False, "format_valid": False, "format_issues": ["no JSON object"],
                "path_valid": False, "reason": "no JSON object", "route": []}
    issues = []
    if set(parsed) != FIELDS:
        issues.append("response fields differ from required schema")
    size = parsed.get("grid_size")
    if size is not None and (not isinstance(size, list) or len(size) != 2
                             or any(type(n) is not int or n < 1 for n in size)):
        issues.append("grid_size is malformed")
    count = parsed.get("floor_count")
    if count is not None and (type(count) is not int or count < 1):
        issues.append("floor_count is malformed")
    for key in ("start_found", "goal_found"):
        if type(parsed.get(key)) is not bool:
            issues.append(f"{key} is not boolean")
    reachable = parsed.get("reachable")
    if reachable is not None and type(reachable) is not bool:
        issues.append("reachable is not boolean or null")
    path = parsed.get("path")
    if not isinstance(path, list) or any(not isinstance(move, str) or move not in TOKENS for move in path):
        issues.append("path contains invalid actions")
        path = []
    length = parsed.get("path_length")
    if reachable is True:
        if type(length) is not int or length != len(path):
            issues.append("path_length does not equal number of moves")
        if parsed.get("start_found") is not True or parsed.get("goal_found") is not True:
            issues.append("reachable answer requires identified start and goal")
    elif length is not None or path:
        issues.append("unreachable/undetermined answer must have null length and empty path")
    if parsed.get("confidence") not in {"high", "medium", "low"}:
        issues.append("invalid confidence")
    if parsed.get("image_ambiguity") not in {"none", "minor", "major"}:
        issues.append("invalid image_ambiguity")
    if reachable is None and (parsed.get("confidence") != "low" or parsed.get("image_ambiguity") == "none"):
        issues.append("undetermined answer must report low confidence and ambiguity")
    metadata_correct = (size == [annotation["dimensions"]["rows"], annotation["dimensions"]["columns"]]
                        and count == annotation["dimensions"]["floors"]
                        and parsed.get("start_found") is True and parsed.get("goal_found") is True)
    if reachable is True:
        replay = replay_path(annotation, path)
        correct = bool(annotation["reachable"] and replay["valid"])
        reason = replay["reason"] if not replay["valid"] else (
            "legal route, but ground truth is unreachable" if not annotation["reachable"] else None)
        path_valid = replay["valid"]
        route = replay["route"]
    elif reachable is False:
        correct = not annotation["reachable"]
        reason = None if correct else "false negative: a legal route exists"
        path_valid = False
        route = []
    else:
        correct = False
        reason = "undetermined or invalid reachability"
        path_valid = False
        route = []
    return {"correct": correct, "format_valid": not issues, "format_issues": issues,
            "metadata_correct": metadata_correct, "path_valid": path_valid,
            "reason": reason, "route": route}
