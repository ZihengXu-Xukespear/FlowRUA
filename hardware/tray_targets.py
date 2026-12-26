"""Locate blue and yellow block candidates in a global RGB-D frame.

Positions are optical-frame millimeters. Color thresholds depend on lighting.
"""

import numpy as np


def locate(frame, min_area=100):
    """Return the largest depth-valid candidate of each color."""
    if min_area < 1:
        raise ValueError("min_area must be positive")
    r, g, b = frame.rgb.astype(np.int16).transpose(2, 0, 1)
    masks = {
        "PICK_BLUE": (b > 65) & (b > 1.30 * g + 15) & (b > 1.5 * r + 15),
        "PICK_YELLOW": (r > 85)
        & (g > 65)
        & (r > 1.35 * b + 25)
        & (g > 1.30 * b + 20)
        # Warm wood can satisfy the channel ratios while remaining much
        # less saturated than the yellow block.
        & (g - b > 45)
        & (g - b > 0.48 * np.maximum(r, g))
        & (r > 0.9 * g),
    }
    results = {}
    for label, mask in masks.items():
        small = mask[::2, ::2].copy()
        height, width = small.shape
        candidates = []
        ys, xs = np.nonzero(small)
        for y0, x0 in zip(ys, xs):
            if not small[y0, x0]:
                continue
            small[y0, x0] = False
            stack, component = [(int(y0), int(x0))], []
            while stack:
                y, x = stack.pop()
                component.append((y, x))
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < height and 0 <= nx < width and small[ny, nx]:
                        small[ny, nx] = False
                        stack.append((ny, nx))
            area = len(component) * 4
            if area < min_area:
                continue
            pixels = np.asarray(component) * 2
            ylo, xlo = pixels.min(axis=0)
            yhi, xhi = pixels.max(axis=0)
            w, h = xhi - xlo + 2, yhi - ylo + 2
            if not 0.45 <= w / h <= 2.2 or area > mask.size * 0.15:
                continue
            center = pixels.mean(axis=0)
            y, x = pixels[np.argmin(((pixels - center) ** 2).sum(axis=1))]
            xyz = frame.point(int(x), int(y))
            if xyz is None or not np.isfinite(xyz).all():
                continue
            candidates.append(
                (
                    area,
                    {
                        "pixel": [int(x), int(y)],
                        "box": [int(xlo), int(ylo), int(xhi), int(yhi)],
                        "xyz_mm": [round(float(v) * 1000, 1) for v in xyz],
                    },
                )
            )
        if candidates:
            results[label] = max(candidates, key=lambda item: item[0])[1]
    return results
