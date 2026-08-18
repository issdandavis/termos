#!/usr/bin/env python3
"""Terminal graph inspector for the celltrack cellular-automaton receipt.

This is deliberately a renderer, not a second simulator. It reads the exact
JSON payload used by the Desmos page so physical, relational, and complex views
cannot drift apart.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Iterable


RESET = "\x1b[0m"
COLORS = {
    "dim": "\x1b[38;2;98;109;93m",
    "truth": "\x1b[38;2;114;173;101m",
    "detection": "\x1b[38;2;217;164;65m",
    "edge": "\x1b[38;2;107;145;217m",
    "added": "\x1b[38;2;75;179;167m",
    "removed": "\x1b[38;2;224;93;79m",
    "shared": "\x1b[38;2;245;206;92m",
    "fork": "\x1b[38;2;232;104;89m",
}


class Canvas:
    def __init__(self, width: int, height: int, bounds: tuple[float, float, float, float]):
        self.width = max(width, 8)
        self.height = max(height, 5)
        self.bounds = bounds
        self.cells = [[(" ", "dim", 0) for _ in range(self.width)] for _ in range(self.height)]

    def _screen(self, x: float, y: float) -> tuple[int, int] | None:
        left, right, bottom, top = self.bounds
        if right == left or top == bottom:
            return None
        sx = round((x - left) / (right - left) * (self.width - 1))
        sy = round((top - y) / (top - bottom) * (self.height - 1))
        if 0 <= sx < self.width and 0 <= sy < self.height:
            return sx, sy
        return None

    def put(self, x: float, y: float, char: str, color: str, priority: int = 2) -> None:
        point = self._screen(x, y)
        if point is None:
            return
        sx, sy = point
        if priority >= self.cells[sy][sx][2]:
            self.cells[sy][sx] = (char, color, priority)

    def segment(self, x1: float, y1: float, x2: float, y2: float, color: str, priority: int = 1) -> None:
        a, b = self._screen(x1, y1), self._screen(x2, y2)
        if a is None or b is None:
            return
        x0, y0 = a
        x1s, y1s = b
        dx, sx = abs(x1s - x0), 1 if x0 < x1s else -1
        dy, sy = -abs(y1s - y0), 1 if y0 < y1s else -1
        error = dx + dy
        while True:
            if priority >= self.cells[y0][x0][2]:
                self.cells[y0][x0] = ("·", color, priority)
            if (x0, y0) == (x1s, y1s):
                break
            twice = 2 * error
            if twice >= dy:
                error += dy
                x0 += sx
            if twice <= dx:
                error += dx
                y0 += sy

    def rows(self, color: bool) -> list[str]:
        if not color:
            return ["".join(char for char, _, _ in row) for row in self.cells]
        return ["".join(COLORS[name] + char for char, name, _ in row) + RESET for row in self.cells]


def load_payload(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["desmos"] if "desmos" in data else data


def expanded_bounds(points: Iterable[tuple[float, float]], minimum: float = 1.0) -> tuple[float, float, float, float]:
    points = list(points)
    if not points:
        return (-minimum, minimum, -minimum, minimum)
    xs, ys = [point[0] for point in points], [point[1] for point in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    xpad, ypad = max((x1 - x0) * 0.12, minimum * 0.1), max((y1 - y0) * 0.12, minimum * 0.1)
    return x0 - xpad, x1 + xpad, y0 - ypad, y1 + ypad


def right_point(point: dict, mode: str) -> tuple[float, float]:
    if mode == "complex":
        return point["latent_re"], point["latent_im"]
    if mode == "co-moving":
        return point["rel_x"], point["rel_y"]
    if mode == "relative":
        return point["nearest_distance_um"], point["closing_speed_um"]
    return point["cycle_phase"], point["field"]


def render(payload: dict, frame_index: int, arm: str, mode: str, width: int, height: int, color: bool) -> str:
    frame = payload["frames"][frame_index % len(payload["frames"])]
    gap = 3
    left_width = max(30, (width - gap) // 2)
    right_width = max(30, width - gap - left_width)
    plot_height = max(8, height - 8)
    cfg = payload["config"]
    physical = Canvas(left_width, plot_height, (-1.0, cfg["width"], -1.0, cfg["height"]))
    right_points = [right_point(point, mode) for point in frame["truth"]]
    right_bounds = (-1.05, 1.05, -1.05, 1.05) if mode == "complex" else expanded_bounds(right_points)
    state = Canvas(right_width, plot_height, right_bounds)

    selected = frame["arms"][arm]
    for edge in selected["edges"]:
        physical.segment(edge["x1"], edge["y1"], edge["x2"], edge["y2"], "edge", 1)
    for edge in selected["added"]:
        physical.segment(edge["x1"], edge["y1"], edge["x2"], edge["y2"], "added", 2)
    for edge in selected["removed"]:
        physical.segment(edge["x1"], edge["y1"], edge["x2"], edge["y2"], "removed", 2)
    for point in frame["truth"]:
        physical.put(point["x"], point["y"], "●", "truth", 3)
        x, y = right_point(point, mode)
        state.put(x, y, "●", "truth", 3)
    for point in frame["detections"]:
        physical.put(point["x"], point["y"], "○" if point["truth_node_id"] is not None else "×", "detection" if point["truth_node_id"] is not None else "removed", 4)
    if mode == "complex":
        for decision in frame["decisions"]:
            for child in decision["child_states"]:
                state.segment(decision["input_re"], decision["input_im"], child[0], child[1], "fork" if decision["branch"] == "divide" else "edge", 1)
                if decision["branch"] == "divide":
                    state.put(child[0], child[1], "◆", "fork", 4)
        state.put(frame["shared"]["real"], frame["shared"]["imag"], "✚", "shared", 5)

    left_rows, right_rows = physical.rows(color), state.rows(color)
    titles = {"complex": "bounded z / unbounded lift", "co-moving": "relative to centroid", "relative": "neighbor distance / closing", "conditioned": "cycle phase / field"}
    lines = [f"physical detections + {arm}".ljust(left_width) + " " * gap + titles[mode]]
    lines.extend(left.ljust(left_width + (len(left) - len(left.encode('ascii', 'ignore')) if color else 0)) + " " * gap + right for left, right in zip(left_rows, right_rows))
    points = frame["truth"]
    max_winding = max((abs(point["winding"]) for point in points), default=0.0)
    max_path = max((point["path_length"] for point in points), default=0.0)
    levels = [point["level"] for point in points] or [0]
    shed = sum(decision["shed_mass"] for decision in frame["decisions"])
    shared = frame["shared"]
    lines.append(f"t={frame['t']:02d} cells={len(points):3d} shared=({shared['real']:+.3f},{shared['imag']:+.3f}i)  |winding|max={max_winding:.3f} path|max={max_path:.3f} level={min(levels)}..{max(levels)} shed={shed:.4f}")
    forks = [decision for decision in frame["decisions"] if decision["branch"] == "divide"]
    if forks:
        lines.append("forks: " + " | ".join(f"e{item['parent_entity_id']} -> {','.join(map(str,item['child_entity_ids']))} L={','.join(map(str,item['child_levels']))} vacuum={item['vacuum_run']}" for item in forks))
    else:
        lines.append("forks: none; local complex rules still advanced every cell")
    lines.append("legend: ● truth  ○ detection  × false detection  · relation/link  ◆ bifurcation  ✚ one shared variable")
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--frame", type=int, default=1)
    parser.add_argument("--arm", choices=("greedy_post", "global_assignment", "p95_future_veto", "orphan_safe"), default="global_assignment")
    parser.add_argument("--right", choices=("complex", "co-moving", "relative", "conditioned"), default="complex")
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()
    payload = load_payload(args.receipt)
    terminal = shutil.get_terminal_size((120, 38))
    width, height = args.width or terminal.columns, args.height or terminal.lines
    if not args.animate:
        print(render(payload, args.frame, args.arm, args.right, width, height, not args.no_color))
        return 0
    delay = 1.0 / max(args.fps, 0.1)
    try:
        for _ in range(max(args.cycles, 1)):
            for frame in range(len(payload["frames"])):
                sys.stdout.write("\x1b[2J\x1b[H" + render(payload, frame, args.arm, args.right, width, height, not args.no_color))
                sys.stdout.flush()
                time.sleep(delay)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write(RESET + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
