"""Conservative, opt-in repair of the remaining post-fusion unknown pixels."""

import cv2
import numpy as np

from .fusion import _competing_see, _EDGE_COLOR_SCALE, _EDGE_MAX_DELTA, _RESOLVABLE_GROUPS
from .grouping import NAMES


_STAGES = ('seam', 'boundary', 'outfit')
_NARROW_GROUPS = (0, 1, 2, 3)
_OUTFIT_MIN_SEEDS = 32


def component_report(unknown):
    return {
        'unknown_before': unknown, 'unknown_after': unknown,
        'seam_pixels': 0, 'boundary_pixels': 0, 'outfit_pixels': 0,
        'narrow_components': 0, 'split_components_rejected': 0,
        'outfit_eligible_pixels': 0, 'outfit_anchor_components': 0,
        'by_group': {NAMES[group]: dict.fromkeys(_STAGES, 0) for group in _RESOLVABLE_GROUPS},
    }


def report_final_repairs(regions, unknown):
    """Count surviving automatic provenance after the manual layer."""
    report = regions['component_repair']
    codes = regions['policy']['source_codes']
    for stage in _STAGES:
        report['final_' + stage + '_pixels'] = int((regions['source_map'] == codes['component_' + stage]).sum())
    report['final_unknown_pixels'] = int(unknown.sum())


def _view_logits_above(see, original_see, channels, threshold):
    mask = np.zeros(see.shape[1:], bool)
    for channel in channels:
        mask |= (see[channel] > threshold) | (original_see[channel] > threshold)
    return mask


def _dark_lines(rgb, scale, valid_mask=None):
    # A dark interior can still be a real surface. Only block dark pixels
    # with a visible local luminance drop at the scale of this narrow repair.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if valid_mask is not None:
        gray[~valid_mask] = 0
    radius = max(1, round(2 * scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    contrast = cv2.subtract(cv2.dilate(gray, kernel), gray)
    return (gray <= 64) & (contrast >= 18)


def _ray_to_seed(rgb, traversable, resolved, seed_groups, starts, dy, dx, gap_steps, core_steps):
    """Find the first reliable resolved label and its original RGB path cost."""
    height, width = traversable.shape
    y, x = np.divmod(starts, width)
    colors = rgb.reshape(-1, 3)
    traversable, resolved, seed_groups = traversable.ravel(), resolved.ravel(), seed_groups.ravel()
    groups = np.full(starts.size, 255, np.uint8)
    color_cost = np.full(starts.size, np.inf, np.float32)
    path_cost = color_cost.copy()
    active = np.arange(starts.size)
    costs = np.zeros(starts.size, np.float32)
    first_groups = groups.copy()
    first_steps = np.zeros(starts.size, np.int32)
    observed = np.zeros(starts.size, np.uint8)
    shift = dy * width + dx
    for distance in range(1, gap_steps + core_steps + 1):
        ny, nx = y[active] + dy * distance, x[active] + dx * distance
        inside = (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
        active = active[inside]
        if not active.size:
            break
        node = starts[active] + shift * distance
        delta = np.abs(colors[node].astype(np.int16) - colors[node - shift]).max(axis=1)
        continuous = delta <= _EDGE_MAX_DELTA
        costs[active] += np.where(continuous, delta / _EDGE_COLOR_SCALE, np.inf)
        decided = resolved[node]
        inside_gap = first_groups[active] == 255
        first_decided = inside_gap & (decided != 255)
        first_groups[active[first_decided]] = decided[first_decided]
        first_steps[active[first_decided]] = distance
        group = seed_groups[node]
        reachable = (group != 255) & np.isfinite(costs[active])
        observed[active[reachable]] |= np.left_shift(np.uint8(1), group[reachable])
        other_region = ~inside_gap & (decided != 255) & (decided != first_groups[active])
        other_region &= np.isfinite(costs[active])
        observed[active[other_region]] |= np.left_shift(np.uint8(1), decided[other_region])
        # Continue briefly into the first decided region to verify its core.
        # A different decided group ends the search and can only compete.
        same_region = (decided != 255) & (decided == first_groups[active])
        verified_surface = same_region & (first_decided | continuous)
        found = (group != 255) & verified_surface
        hit = active[found]
        groups[hit] = group[found]
        color_cost[hit] = costs[hit]
        path_cost[hit] = first_steps[hit] + costs[hit]
        walk_gap = inside_gap & traversable[node] & (distance < gap_steps)
        walk_core = verified_surface & ~found & (distance - first_steps[active] < core_steps)
        active = active[walk_gap | walk_core]
    return groups, color_cost, path_cost, observed


def _side_votes(rgb, traversable, resolved, seed_groups, starts, white, original, max_depth, core_steps):
    """Accept opposite anchors only and require visible contrast for a side choice."""
    seen = np.zeros(starts.size, np.uint8)
    seam = seen.copy()
    boundary = seen.copy()
    gap_steps = int(np.ceil(2 * max_depth)) + 1
    budget = 2 * gap_steps
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a, a_color, a_path, a_seen = _ray_to_seed(
            rgb, traversable, resolved, seed_groups, starts, dy, dx, gap_steps, core_steps)
        b, b_color, b_path, b_seen = _ray_to_seed(
            rgb, traversable, resolved, seed_groups, starts, -dy, -dx, gap_steps, core_steps)
        a_bit = np.left_shift(np.uint8(1), a)
        b_bit = np.left_shift(np.uint8(1), b)
        seen |= a_seen | b_seen
        paired = (a != 255) & (b != 255)
        seen[paired] |= a_bit[paired] | b_bit[paired]

        same = paired & (a == b) & (a == white) & (a == original)
        same &= (a_path <= budget) & (b_path <= budget)
        seam[same] |= a_bit[same]

        mixed = paired & (a != b)
        favor_a = mixed & ((a == white) | (a == original)) & (a_path <= budget)
        favor_a &= (a_path + 2 < b_path) & (a_color + 1 < b_color)
        favor_b = mixed & ((b == white) | (b == original)) & (b_path <= budget)
        favor_b &= (b_path + 2 < a_path) & (b_color + 1 < a_color)
        boundary[favor_a] |= a_bit[favor_a]
        boundary[favor_b] |= b_bit[favor_b]
    # Multiple directions may provide evidence. Keep it only when they agree
    # on a single semantic choice and there is no third reliable class.
    remaining_bits = seen & (seen - 1)
    seam[seam != seen] = 0
    boundary[(remaining_bits == 0) | ((remaining_bits & (remaining_bits - 1)) != 0)
             | ((boundary & (boundary - 1)) != 0)] = 0
    return seam, boundary


def _split_components(components, starts, count):
    """Detect proposed edits that split one residual unknown into islands."""
    touched = np.zeros(count, bool)
    touched[components.ravel()[starts]] = True
    residual = touched[components]
    residual.ravel()[starts] = False
    remaining_count, remaining = cv2.connectedComponents(residual.astype(np.uint8), connectivity=8)
    original_for_remaining = np.zeros(remaining_count, np.int32)
    np.maximum.at(original_for_remaining, remaining[residual], components[residual])
    return np.bincount(original_for_remaining[1:], minlength=count) > 1


def _repair_narrow(rgb, person, unknown, blocked, hints, trusted, alpha, see, original_see, policy, report):
    possible = np.isin(hints[0], _NARROW_GROUPS) | np.isin(hints[1], _NARROW_GROUPS)
    traversable = unknown & ~blocked
    if not (traversable & possible).any():
        return []
    scale = min(person.shape) / 2048
    max_depth = max(1., 3 * scale)
    binary = unknown.astype(np.uint8)
    count, components = cv2.connectedComponents(binary, connectivity=8)
    # The crop boundary is also an edge of the unknown component.
    distance = cv2.distanceTransform(np.pad(binary, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    wide = np.bincount(components[distance > max_depth], minlength=count) > 0
    del distance
    starts = np.flatnonzero((traversable & possible & ~wide[components]).ravel())
    if not starts.size:
        return []
    report['narrow_components'] = int(np.unique(components.ravel()[starts]).size)
    resolved = np.where(~blocked, person, 255)
    seed_groups = np.where(trusted, person, 255)
    white, original = (view.ravel()[starts] for view in hints)
    seam, boundary = _side_votes(rgb, traversable, resolved, seed_groups, starts, white, original,
                                 max_depth, max(1, round(3 * scale)))
    sky = alpha.ravel()[starts]
    proposed = []
    for group in _NARROW_GROUPS:
        bit = 1 << group
        valid = sky <= .08 if group == 0 else sky >= .93
        own = ((seam == bit) | (boundary == bit)) & valid
        if not own.any():
            continue
        matches = np.flatnonzero(own)
        competing = _competing_see(see, original_see, group, max(2, policy['see'])).ravel()
        matches = matches[~competing[starts[matches]]]
        for stage, votes in (('seam', seam), ('boundary', boundary)):
            hits = starts[matches[votes[matches] == bit]]
            if hits.size:
                proposed.append((stage, group, hits))
    if not proposed:
        return []
    split = _split_components(components, np.concatenate([hits for _, _, hits in proposed]), count)
    report['split_components_rejected'] = int(split.sum())
    return [(stage, group, hits[~split[components.ravel()[hits]]]) for stage, group, hits in proposed]


def _repair_outfit(result, unknown, blocked, alpha, see, original_see, white_view, original_view, report):
    removed = result.get('_outfit_reference_removed')
    if removed is None or not (unknown & removed).any():
        return np.empty(0, np.intp)
    person = result['person_labels']
    white, white_strong = white_view
    original, original_strong = original_view
    features = _view_logits_above(see, original_see, (0, 2, 3, 8), 2.)
    strong_see = max(2., result['policy']['see'])
    for channel in (5, 7, 9):  # Ears, nose and neck require independent corroboration.
        features |= (see[channel] > strong_see) & (original_see[channel] > strong_see)
    wear = _view_logits_above(see, original_see, (11, 13), strong_see)
    reliable = (original == 6) & original_strong & (alpha >= .93) & ~blocked & ~features
    eligible = (unknown & removed & reliable & wear & ~(white_strong & (white != 6))
                & ~result['_outfit_reference_removed_conflict'])
    report['outfit_eligible_pixels'] = int(eligible.sum())
    seeds = reliable & (person == 6) & (white == 6) & white_strong & ~result['conflict']
    if not eligible.any() or seeds.sum() < _OUTFIT_MIN_SEEDS:
        return np.empty(0, np.intp)
    network = (reliable & (person == 6) & ~result['conflict']) | eligible
    count, components = cv2.connectedComponents(network.astype(np.uint8), connectivity=8)
    anchors = np.bincount(components[seeds], minlength=count) >= _OUTFIT_MIN_SEEDS
    report['outfit_anchor_components'] = int(anchors.sum())
    return np.flatnonzero((eligible & anchors[components]).ravel())


def repair_components(rgb, result, alpha, see, original_see, white_view, original_view, trusted, *, valid_mask=None,
                      mask_hidden_color=False):
    """Extend the existing result in place using the already validated model arrays."""
    person = result['person_labels']
    if rgb.dtype != np.uint8 or rgb.shape != (*person.shape, 3):
        raise ValueError('Component repair needs original-grid uint8 RGB')
    if valid_mask is not None and (not isinstance(valid_mask, np.ndarray)
                                   or valid_mask.dtype != bool or valid_mask.shape != person.shape):
        raise ValueError('Component repair needs an aligned bool valid_mask')
    unknown = person == 255
    before = int(unknown.sum())
    report, policy = result['component_repair'], result['policy']
    report.update(unknown_before=before, unknown_after=before)
    if not before:
        return
    invalid = False if valid_mask is None else ~valid_mask
    white, white_strong = white_view
    original, original_strong = original_view
    blocked = (invalid | result['objects'] | result.get('suspected_objects', False)
               | result.get('_view_conflict', False)
               | _view_logits_above(see, original_see, (18,), min(1., policy['see']))
               | _dark_lines(rgb, min(person.shape) / 2048, valid_mask if mask_hidden_color else None))
    features = (_view_logits_above(see, original_see, (3, 8), 2.)
                | np.isin(white, (4, 5)) | np.isin(original, (4, 5)))
    narrow_blocked = blocked | features | result['conflict'] | result.get('_outfit_reference_removed', False)
    # A decided foreground class with one strong, unopposed M2F vote can be
    # a reliable anchor. Background keeps the legacy exterior restriction.
    foreground = (person > 0) & (person < 7) & (alpha >= .93)
    same_primary = ((person == white) & white_strong) | ((person == original) & original_strong)
    anchors = (trusted | (foreground & same_primary)) & ~narrow_blocked
    # A decided eye or mouth is competing evidence even though it is never
    # a positive source or a surface that the ray may traverse.
    feature_anchors = foreground & same_primary & np.isin(person, (4, 5)) & ~blocked & ~result['conflict']
    repairs = _repair_narrow(rgb, person, unknown, narrow_blocked, (white, original), anchors | feature_anchors,
                             alpha, see, original_see, policy, report)
    outfit = _repair_outfit(result, unknown, blocked | features, alpha, see, original_see,
                            white_view, original_view, report)
    repairs.append(('outfit', 6, outfit))
    if any(hits.size for _, _, hits in repairs):
        for key in ('source_map', 'conflict', 'consensus'):
            result[key] = result[key].copy()
    for stage, group, hits in repairs:
        person.flat[hits] = group
        result['uncertain'].flat[hits] = False
        result['conflict'].flat[hits] = False
        result['consensus'].flat[hits] = False
        result['source_map'].flat[hits] = policy['source_codes']['component_' + stage]
        report[stage + '_pixels'] += int(hits.size)
        report['by_group'][NAMES[group]][stage] += int(hits.size)
    report['unknown_after'] = before - sum(report[stage + '_pixels'] for stage in _STAGES)
