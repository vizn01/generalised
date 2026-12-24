"""Localize colored squares from two rendered RGB views of a synthetic scene."""

import argparse
import json
import math
import random
import statistics
from dataclasses import dataclass

WIDTH, HEIGHT = 160, 120
FOCAL_PX = 130.0
COLORS = ((230, 70, 65), (40, 205, 85))


@dataclass(frozen=True)
class Square:
    color: tuple[int, int, int]
    center: tuple[float, float, float]
    size: float


def render(scene, camera_x):
    """Render fronto-parallel squares from far to near, with RGB output only."""
    image = bytearray(WIDTH * HEIGHT * 3)
    for square in sorted(scene, key=lambda item: item.center[2], reverse=True):
        x, y, z = square.center
        u = WIDTH / 2 + FOCAL_PX * (x - camera_x) / z
        v = HEIGHT / 2 + FOCAL_PX * y / z
        radius = FOCAL_PX * square.size / (2 * z)
        left = max(0, math.ceil(u - radius - 0.5))
        right = min(WIDTH, math.ceil(u + radius - 0.5))
        top = max(0, math.ceil(v - radius - 0.5))
        bottom = min(HEIGHT, math.ceil(v + radius - 0.5))
        if right <= left or bottom <= top:
            continue
        row = bytes(square.color) * (right - left)
        for y_pixel in range(top, bottom):
            start = (y_pixel * WIDTH + left) * 3
            image[start : start + len(row)] = row
    return bytes(image)


def detect(image):
    """Use visible RGB pixels to estimate each known color's image centroid."""
    totals = {color: [0, 0.0, 0.0] for color in COLORS}
    for offset in range(0, len(image), 3):
        color = tuple(image[offset : offset + 3])
        if color in totals:
            y, x = divmod(offset // 3, WIDTH)
            total = totals[color]
            total[0] += 1
            total[1] += x + 0.5
            total[2] += y + 0.5
    return {
        color: (sum_x / count, sum_y / count)
        for color, (count, sum_x, sum_y) in totals.items()
        if count
    }


def triangulate(left, right, baseline_m):
    """Recover the 3D point in the left camera frame from horizontal disparity."""
    disparity = left[0] - right[0]
    if disparity <= 0:
        return None
    z = FOCAL_PX * baseline_m / disparity
    x = (left[0] - WIDTH / 2) * z / FOCAL_PX
    y = ((left[1] + right[1]) / 2 - HEIGHT / 2) * z / FOCAL_PX
    return x, y, z


def make_scene(rng, layout):
    near_x = rng.uniform(-0.08, 0.05)
    near_y = rng.uniform(-0.08, 0.08)
    near_z = rng.uniform(0.75, 1.25)
    far_z = rng.uniform(1.35, 2.1)
    far_x = rng.uniform(0.25, 0.38)
    far_y = rng.uniform(-0.09, 0.09)
    overlap_x = rng.uniform(-0.08, 0.12)
    overlap_y = rng.uniform(-0.08, 0.08)
    if layout == "occlusion_stress":
        # Put the two centers near the same viewing ray, then jitter the far one.
        far_x = near_x * far_z / near_z + overlap_x
        far_y = near_y * far_z / near_z + overlap_y
    near_color, far_color = rng.sample(COLORS, k=2)
    return (
        Square(near_color, (near_x, near_y, near_z), 0.13),
        Square(far_color, (far_x, far_y, far_z), 0.19),
    )


def evaluate(seed, scenes, baseline_m):
    results = {}
    for layout in ("separated", "occlusion_stress"):
        rng = random.Random(seed)
        errors_by_range = {"near": [], "far": []}
        for _ in range(scenes):
            scene = make_scene(rng, layout)
            left = detect(render(scene, camera_x=0.0))
            right = detect(render(scene, camera_x=baseline_m))
            for name, square in zip(errors_by_range, scene):
                if square.color in left and square.color in right:
                    point = triangulate(left[square.color], right[square.color], baseline_m)
                    if point is not None:
                        errors_by_range[name].append(math.dist(point, square.center))
        results[layout] = {
            name: {
                "localized": len(errors),
                "total": scenes,
                "coverage": len(errors) / scenes,
                "median_error_m": statistics.median(errors) if errors else None,
                "p90_error_m": (
                    sorted(errors)[math.ceil(0.9 * len(errors)) - 1] if errors else None
                ),
                "within_5cm_rate": sum(error <= 0.05 for error in errors) / scenes,
            }
            for name, errors in errors_by_range.items()
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--scenes", type=int, default=120, help="Scenes per layout")
    parser.add_argument("--baseline-m", type=float, default=0.12)
    args = parser.parse_args()
    if args.scenes < 1:
        parser.error("--scenes must be positive")
    if not math.isfinite(args.baseline_m) or args.baseline_m <= 0:
        parser.error("--baseline-m must be finite and positive")
    print(json.dumps({
        "seed": args.seed,
        "scenes_per_layout": args.scenes,
        "baseline_m": args.baseline_m,
        "results": evaluate(args.seed, args.scenes, args.baseline_m),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
