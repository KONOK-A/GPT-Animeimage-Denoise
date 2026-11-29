"""Group visible uncertainty for review on the original image grid."""
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np

from .editor import DEFAULT_MODULES, MODULES


_OBJECT = 7
_TRANSPARENT = 254
_UNKNOWN = 255
_EYES_AND_MOUTH = {MODULES['eyes'], MODULES['mouth']}
_NEIGHBORHOOD = np.ones((3, 3), np.uint8)


@dataclass(frozen=True, slots=True)
class ReviewGroup:
    id: int
    bbox: tuple[int, int, int, int]
    pixels: int
    priority: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ReviewGroups:
    component_count: int
    groups: tuple[ReviewGroup, ...]
    focus_mask: np.ndarray

    @property
    def group_count(self):
        return len(self.groups)

    @property
    def focus_count(self):
        return sum(group.priority for group in self.groups)


@dataclass(slots=True)
class _Region:
    bbox: tuple[int, int, int, int]
    pixels: int
    neighbors: frozenset[int]
    object_contact: bool


def _crop(bbox, margin, shape):
    x0, y0, x1, y1 = bbox
    height, width = shape
    return (slice(max(0, y0 - margin), min(height, y1 + margin)),
            slice(max(0, x0 - margin), min(width, x1 + margin)))


def _fits(bbox, limit):
    x0, y0, x1, y1 = bbox
    return max(x1 - x0, y1 - y0) <= limit


def _union(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _regions(components, stats, codes, suspected_objects):
    regions = {}
    neighbor_sets = {}
    for component, values in enumerate(stats[1:], 1):
        x, y, width, height, pixels = map(int, values)
        bbox = (x, y, x + width, y + height)
        tile = _crop(bbox, 1, components.shape)
        own = components[tile] == component
        nearby = cv2.dilate(own.view(np.uint8), _NEIGHBORHOOD).view(bool)
        local_codes = codes[tile]
        neighbors = frozenset(np.unique(local_codes[nearby & ~own]).tolist()) - {_TRANSPARENT, _UNKNOWN}
        neighbors = neighbor_sets.setdefault(neighbors, neighbors)
        contact = _OBJECT in neighbors or bool(np.any(own & (local_codes == _OBJECT)))
        if not contact and suspected_objects is not None:
            contact = bool(np.any(nearby & suspected_objects[tile] & (local_codes != _TRANSPARENT)))
        regions[component] = _Region(bbox, pixels, neighbors, contact)
    return regions


def _distance_to(mask):
    return cv2.distanceTransform((~mask).view(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _merge_regions(components, regions, gap, limit):
    # Components are in top-to-bottom scan order. Favor the nearest eligible
    # neighbor for each component, then scan order for equal distances.
    parents = list(range(len(regions) + 1))

    def root(component):
        while parents[component] != component:
            parents[component] = parents[parents[component]]
            component = parents[component]
        return component

    if gap >= 2 and len(regions) > 1:
        original_boxes = [region.bbox for region in regions.values()]
        max_squared_gap = int(gap * gap)
        for component, bbox in enumerate(original_boxes, 1):
            if not _fits(bbox, limit):
                continue
            local = components[_crop(bbox, ceil(gap), components.shape)]
            possible = local > component
            if not possible.any():
                continue
            distances = _distance_to(local == component)[possible]
            # Source pixel centers lie on the integer grid. Round their
            # squared distances before comparing to the scaled cutoff.
            squared = np.rint(np.square(distances))
            within = squared <= max_squared_gap
            if not within.any():
                continue
            candidates, indices = np.unique(local[possible][within], return_inverse=True)
            nearest = np.full(len(candidates), np.inf, dtype=np.float32)
            np.minimum.at(nearest, indices, squared[within])
            for index in np.argsort(nearest, kind='stable'):
                a, b = sorted((root(component), root(int(candidates[index]))))
                if a == b:
                    continue
                first, second = regions[a], regions[b]
                if first.neighbors != second.neighbors:
                    continue
                combined = _union(first.bbox, second.bbox)
                if _fits(combined, limit):
                    first.bbox = combined
                    first.pixels += second.pixels
                    first.object_contact |= second.object_contact
                    parents[b] = a
                    del regions[b]
    return np.fromiter((root(component) for component in range(len(parents))), dtype=np.int32, count=len(parents))


def _feather_area(components, owners, component, bbox, codes, enabled, radius):
    if not enabled or radius <= 1:
        return 0
    tile = _crop(bbox, ceil(radius), components.shape)
    editable = np.isin(codes[tile], list(enabled))
    if not editable.any():
        return 0
    own = owners[components[tile]] == component
    return int(np.count_nonzero(editable & (_distance_to(own) < radius)))


def build_review_groups(labels, objects, unknown, alpha, *, settings, suspected_objects=None):
    """Classify visible uncertainty using the current semantic masks and strengths.

    The focus mask contains only the original uncertainty pixels of priority
    groups. Box coordinates are half-open and anchored to the oriented source.
    """
    visible = unknown if alpha is None else unknown & (alpha != 0)
    if not visible.any():
        return ReviewGroups(0, (), np.zeros_like(visible, dtype=bool))

    # SAUF assigns component IDs in scan order, including for parallel runs.
    count, components, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        visible.view(np.uint8), 8, cv2.CV_32S, cv2.CCL_SAUF)
    codes = labels.copy()
    codes[visible] = _UNKNOWN
    codes[objects] = _OBJECT
    if alpha is not None:
        codes[alpha == 0] = _TRANSPARENT

    short_edge = min(visible.shape)
    regions = _regions(components, stats, codes, suspected_objects)
    owners = _merge_regions(components, regions, 6 * short_edge / 960, 72 * short_edge / 960)
    feather_radius = 16 * short_edge / 2048
    strengths = settings.get('part_strengths', {})
    overall = settings.get('strength', 1)
    effective = {code: 0 for code in (*MODULES.values(), _OBJECT)}
    for module in settings.get('modules', DEFAULT_MODULES):
        effective[MODULES[module]] = overall * strengths.get(module, 1)
    enabled = {code for code, strength in effective.items() if strength > 0}

    focus = np.zeros(count, bool)
    ordered = []
    for component, region in regions.items():
        face_detail = not _EYES_AND_MOUTH.isdisjoint(region.neighbors)
        strength_boundary = len({effective[code] for code in region.neighbors}) > 1
        feather = _feather_area(components, owners, component, region.bbox, codes,
                                enabled & region.neighbors, feather_radius)
        reasons = tuple(reason for present, reason in (
            (face_detail, 'eyes_or_mouth'), (region.object_contact, 'object_contact'),
            (strength_boundary, 'strength_boundary'), (region.pixels * 2000 >= visible.size, 'group_area'),
            (feather * 2000 >= visible.size, 'feather_area'),
        ) if present)
        focus[component] = bool(reasons)
        risk = 3 if face_detail or region.object_contact else 2 if strength_boundary else int(bool(reasons))
        x0, y0, _, _ = region.bbox
        group = ReviewGroup(component, region.bbox, region.pixels, bool(reasons), reasons)
        ordered.append(((-risk, -max(region.pixels, feather), y0, x0, component), group))

    ordered.sort()
    groups = tuple(group for _, group in ordered)
    focus_mask = focus[owners][components] if focus.any() else np.broadcast_to(False, visible.shape)
    return ReviewGroups(count - 1, groups, focus_mask)
