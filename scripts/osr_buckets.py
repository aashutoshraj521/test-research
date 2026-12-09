"""Synthetic research prototype. Sizes are width, height."""
import json
import math
from itertools import combinations
from statistics import fmean


def ratio(size):
    w, h = size
    if any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("Invalid dimensions")
    return math.log(w/h)


def footprint(size, box):
    ratio(size)
    ratio(box)
    s = min(b/n for b, n in zip(box, size))
    return tuple(max(1, min(b, round(n*s))) for b, n in zip(box, size))


def waste(size, box):
    return 1 - math.prod(footprint(size, box))/math.prod(box)


def choose(size, model):
    method, boxes = model
    z = ratio(size)
    def cost(b):
        return abs(z-ratio(b)) if method == "log" else waste(size, b)
    return min(boxes, key=lambda b: (cost(b), b))


def load(data):
    method, raw = json.loads(data)
    boxes = tuple(map(tuple, raw))
    if method not in ("log", "grid") or not boxes or len(set(boxes)) != len(boxes):
        raise ValueError("Invalid model")
    return method, tuple(sorted(boxes, key=lambda b: (ratio(b), b)))


def fit(training, k, *, alignment, minimum, maximum, area, tolerance, grid=None, population=1):
    """Records are (partition, size). Never supply evaluation records."""
    if not training or any(p != "known_train" for p, _ in training):
        raise ValueError("Known training only")
    sizes = [s for _, s in training]
    zs = sorted(map(ratio, sizes))
    if min(k, alignment, minimum, area, population) <= 0 or maximum < minimum or not 0 <= tolerance < 1:
        raise ValueError("Invalid constraints")
    def valid(b):
        ratio(b)
        return (all(minimum <= n <= maximum and n % alignment == 0 for n in b)
                and abs(math.prod(b)-area) <= area*tolerance)
    if grid is None:
        unique = sorted(set(zs))
        count = min(k, len(unique))
        centers = [unique[(2*i+1)*len(unique)//(2*count)] for i in range(count)]
        for _ in range(100):
            groups = {c: [] for c in centers}
            for z in zs:
                groups[min(centers, key=lambda c: abs(c-z))].append(z)
            updated = sorted(set(fmean(g) for g in groups.values() if g))
            if updated == centers:
                break
            centers = updated
        low, high = math.ceil(minimum/alignment), maximum//alignment
        def snap(n):
            return alignment*max(low, min(high, round(n/alignment)))
        boxes = {(snap(math.sqrt(area*math.exp(c))), snap(math.sqrt(area/math.exp(c)))) for c in centers}
        if not all(map(valid, boxes)):
            # Project to the nearest feasible aspect for small constrained grids.
            domain = range(low*alignment, high*alignment+1, alignment)
            allowed = [(w,h) for w in domain for h in domain if valid((w,h))]
            if not allowed:
                raise ValueError("Infeasible rounded budget")
            boxes = {min(allowed, key=lambda b: (abs(ratio(b)-c), b)) for c in centers}
        model = load(json.dumps(["log", sorted(boxes)]))
        assigned = [choose(s, model) for s in sizes]
        if any(assigned.count(b) < population for b in boxes):
            raise ValueError("Sparse cluster")
        return model
    candidates = sorted(set(tuple(b) for b in grid if valid(b)))
    def options():
        for n in range(1, min(k, len(candidates))+1):
            for boxes in combinations(candidates, n):
                model = ("grid", boxes)
                assigned = [choose(s, model) for s in sizes]
                if all(assigned.count(b) >= population for b in boxes):
                    yield fmean(waste(s,b) for s,b in zip(sizes,assigned)), n, boxes
    return load(json.dumps(["grid", min(options())[2]]))
