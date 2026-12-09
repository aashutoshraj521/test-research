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


def batches(sizes, model, batch, epoch):
    """Indices address the unchanged identity table. None selects ordered evaluation."""
    import hashlib
    import random
    if batch < 1:
        raise ValueError("Invalid batch")
    key = json.dumps([42,"bucket","","","",epoch,""], separators=(",",":")).encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:4],"big"))
    groups = {}
    for i, s in enumerate(sizes):
        groups.setdefault(choose(s,model), []).append(i)
    result = []
    for box, ids in sorted(groups.items()):
        if epoch is not None:
            rng.shuffle(ids)
        result.extend((box,ids[i:i+batch]) for i in range(0,len(ids),batch))
    if epoch is not None:
        rng.shuffle(result)
    return result


def report(sizes, model, batch, patch, masks=None):
    import numpy as np
    from PIL import Image
    if not sizes or patch < 1 or (masks is not None and len(masks)!=len(sizes)):
        raise ValueError("Invalid cohort")
    plan = batches(sizes, model, batch, None)
    pads, scales, pixels, external, tokens, fg = [], [], 0, 0, 0, 0
    population = {str(b):0 for b in model[1]}
    for box, ids in plan:
        population[str(box)] += len(ids)
        for i in ids:
            size = sizes[i]
            dims = footprint(size,box)
            pads.append(waste(size,box))
            scales.append(min(b/n for b,n in zip(box,size)))
            pixels += math.prod(box)
            external += math.prod(box)-math.prod(dims)
            tokens += math.prod(math.ceil(n/patch) for n in box)
            if masks is not None:
                m = masks[i]
                if m.shape != size[::-1] or m.dtype != np.bool_:
                    raise ValueError("Bad mask")
                fg += int(np.asarray(Image.fromarray(m).resize(dims,Image.Resampling.NEAREST)).sum())
    return dict(mean=fmean(pads), aggregate=external/pixels, p50_p95=np.percentile(pads,[50,95]).tolist(),
                scales=sorted(scales), pixels=pixels, external=external, footprint=pixels-external,
                foreground=fg if masks is not None else None, occupancy=fg/pixels if masks is not None else None,
                internal=pixels-external-fg if masks is not None else None,
                background=pixels-fg if masks is not None else None, tokens=tokens, buckets=len(population),
                population=population, partial=sum(len(ids)<batch for _,ids in plan),
                utilization=len(sizes)/(len(plan)*batch))
