"""Extend proven foreground material along longer, source-continuous paths."""

import cv2
import numpy as np
from scipy.sparse.csgraph import dijkstra

from .boundary_assignment import (_SEE_GROUPS, _coherent_palette, _drawn_lines, _graph,
                                  _material_context, _opposed_support, _semantic_prior,
                                  _surface_anchors, _surface_samples)
from .grouping import NAMES


_FOREGROUND = (1, 2, 3, 6)


def _distance(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)


def _unavailable(result, see, original_see, valid_mask):
    invalid = False if valid_mask is None else ~valid_mask
    threshold = min(1., result['policy']['see'])
    objects = (result['objects'] | result.get('suspected_objects', False)
               | (see[18] > threshold) | (original_see[18] > threshold))
    source = result.get('source_map')
    manual = False if source is None else np.isin(source, (10, 12, 13, 14))
    return invalid | objects | manual | result.get('boundary_line_protection', False)


def _group_evidence(starts, see, original_see, white, original, policy):
    hard, _, middle, _, plausible = _semantic_prior(starts, see, original_see, white, original, policy)
    positive = np.where(middle < 7, np.left_shift(np.uint8(1), middle.astype(np.uint8)), 0).astype(np.uint8)
    threshold = max(2., policy['see'])
    for group in _FOREGROUND:
        bit = 1 << group
        for channel in _SEE_GROUPS[group]:
            first = see[channel].ravel()[starts] > threshold
            second = original_see[channel].ravel()[starts] > threshold
            positive[first & second] |= bit
            plausible[first | second] |= bit
    return hard, positive, plausible


def _reached(rgb, labels, unknown, shell, seeds, targets, limit):
    graph, flat, nodes = _graph(rgb, labels, unknown, shell, line=False, continuation=True)
    sources = np.flatnonzero(seeds.ravel()[flat])
    if not sources.size:
        return np.empty(0, np.intp)
    distance, _, source = dijkstra(graph, indices=sources, min_only=True,
                                    return_predecessors=True, limit=limit)
    destination = nodes[targets]
    within = np.isfinite(distance[destination])
    arrived, destination = targets[within], destination[within]
    pixels = rgb.reshape(-1, 3)
    same_material = np.abs(pixels[arrived].astype(np.int16) - pixels[flat[source[destination]]]).max(axis=1) <= 16
    return arrived[same_material]


def find_material_continuations(rgb, result, alpha, see, original_see, white, original, *, valid_mask=None):
    """Return new flat positions and labels, leaving the completed contour grid intact."""
    labels, policy = result['person_labels'], result['policy']
    unknown = labels == 255
    report = {'unknown_before': int(unknown.sum()), 'unknown_after': int(unknown.sum()),
              'positive_pixels': 0, 'color_path_pixels': 0, 'competing_pixels': 0, 'changed_pixels': 0,
              'by_group': {NAMES[group]: 0 for group in _FOREGROUND}}
    empty = np.empty(0, np.intp), np.empty(0, np.uint8), report
    if not unknown.any():
        return empty
    blocked = _unavailable(result, see, original_see, valid_mask)
    pending = unknown & ~blocked & (alpha >= .58)
    decided = ~unknown & ~blocked
    reliable = (((white[0] == labels) & white[1]) | ((original[0] == labels) & original[1]))
    reliable &= decided & ~(white[1] & original[1] & (white[0] != original[0]))
    reliable &= (labels != 0) | (alpha <= .4)
    if not pending.any() or not (reliable & (labels != 0)).any():
        return empty
    radius = max(4, min(24, round(14 * min(labels.shape) / 2048)))
    extent = max(20, min(96, 6 * radius))
    near_decided = _distance(decided) <= radius + 2
    near_reference = _distance(reliable & (labels != 0)) <= extent
    pending &= near_reference
    starts = np.flatnonzero(pending.ravel())
    if not starts.size:
        return empty
    hard, positive, plausible = _group_evidence(starts, see, original_see, white, original, policy)
    foreground_bits = np.left_shift(np.uint8(1), np.asarray(_FOREGROUND, dtype=np.uint8))
    eligible = (np.isin(positive, foreground_bits) & ((hard & ~positive) == 0)
                & near_decided.ravel()[starts])
    if not eligible.any():
        return empty
    line_band = cv2.dilate(pending.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    lines = _drawn_lines(rgb, line_band & ~blocked, ~blocked, max(1, round(3 * min(labels.shape) / 2048)))
    clear = ~lines.ravel()[starts]
    eligible &= clear
    report['positive_pixels'] = int(eligible.sum())
    seeds = _surface_anchors(reliable, labels, _coherent_palette(rgb, ~blocked))
    positions, groups = [], []
    pixels = rgb.reshape(-1, 3)
    # The preceding contour pass can have filled a short weakly supported
    # shell. Its pixels may carry a path from a core without acting as seeds.
    shell_radius = 2 * radius + 2
    shell_kernel = np.ones((2 * shell_radius + 1,) * 2, np.uint8)
    for group in _FOREGROUND:
        bit = 1 << group
        group_seeds = seeds & (labels == group)
        targets = eligible & (positive == bit)
        if not targets.any() or not group_seeds.any():
            continue
        near_seed = _distance(group_seeds).ravel()[starts] <= extent
        targets &= near_seed
        if not targets.any():
            continue
        walkable = clear & near_seed & ((hard & ~np.uint8(bit)) == 0) & (((plausible & bit) != 0) | targets)
        network = np.zeros_like(unknown)
        network.flat[starts[walkable]] = True
        shell = decided & ~lines & (labels == group) & (cv2.dilate(network.astype(np.uint8), shell_kernel) != 0)
        shell_pixels = np.flatnonzero(shell.ravel())
        shell_hard, _, _ = _group_evidence(shell_pixels, see, original_see, white, original, policy)
        shell.flat[shell_pixels[(shell_hard & ~np.uint8(bit)) != 0]] = False
        hits = _reached(rgb, labels, network, shell, group_seeds, starts[targets], extent)
        report['color_path_pixels'] += int(hits.size)
        if not hits.size:
            continue
        y, x = np.divmod(hits, labels.shape[1])
        rival = np.zeros(hits.size, bool)
        for other in range(len(NAMES)):
            other_seeds = seeds & (labels == other)
            if other != group and other_seeds.any():
                match = _material_context(rgb, other_seeds, y, x, pixels[hits], 2 * radius)
                rival |= np.isfinite(match)
        report['competing_pixels'] += int(rival.sum())
        hits = hits[~rival]
        positions.append(hits)
        groups.append(np.full(hits.size, group, np.uint8))
        report['by_group'][NAMES[group]] = int(hits.size)
    if not positions:
        return empty
    hits, labels_at_hits = np.concatenate(positions), np.concatenate(groups)
    ordered = hits.argsort()
    report['changed_pixels'] = int(hits.size)
    report['unknown_after'] -= int(hits.size)
    return hits[ordered], labels_at_hits[ordered], report


def find_cloth_patch_assignments(rgb, result, original_unknown, alpha, see, original_see, white, original,
                                 *, valid_mask=None):
    """Continue a proven garment patch on the original source's continuous color plane."""
    labels, policy, source = result['person_labels'], result['policy'], result['source_map']
    codes = policy['source_codes']
    report = {'anchor_pixels': 0, 'reassigned_surface_pixels': 0, 'reassigned_material_pixels': 0,
              'newly_assigned_unknown_pixels': 0, 'prior_skin_in_patch_pixels': 0, 'updated_pixels': 0}
    empty = np.empty(0, np.intp), np.empty(0, np.uint8), report
    stable_cloth = original_unknown & (labels == 6) & (source == codes['contour_outfit'])
    if not stable_cloth.any():
        return empty
    provisional_skin = (labels == 1) & np.isin(source, (codes['contour_surface'], codes['contour_material']))
    targets = original_unknown & ((labels == 255) | provisional_skin)
    if not targets.any():
        return empty

    blocked = _unavailable(result, see, original_see, valid_mask)
    visible_person = ~blocked & (alpha >= .55)
    stable_cloth &= visible_person
    radius = max(4, min(24, round(14 * min(labels.shape) / 2048)))
    seeds = _occluded_cloth_seeds(rgb, labels, original_unknown, stable_cloth, visible_person,
                                 white, original, radius)
    if not seeds.any():
        return empty
    reach = max(17, 2 * radius)
    near = cv2.dilate(seeds.astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8)) != 0
    targets &= near & visible_person
    if not targets.any():
        return empty

    prior_skin = ~original_unknown & (labels == 1) & visible_person
    dual_skin = (white[0] == 1) & white[1] & (original[0] == 1) & original[1]
    skin_core = cv2.erode((prior_skin & dual_skin).astype(np.uint8), np.ones((5, 5), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
    skin_core &= _coherent_palette(rgb, ~blocked, 2)
    bridges = prior_skin & near
    starts = np.flatnonzero((targets | bridges | seeds).ravel())
    y, x = np.divmod(starts, labels.shape[1])
    hard, _, _, _, plausible = _semantic_prior(starts, see, original_see, white, original, policy)
    allowed = (hard & ~np.uint8((1 << 1) | (1 << 6))) == 0
    allowed &= (plausible & (1 << 6)) != 0
    view_conflict = white[1][y, x] & original[1][y, x] & (white[0][y, x] != original[0][y, x])
    see_threshold = max(2., policy['see'])
    bare_neck = (see[9, y, x] > see_threshold) & (original_see[9, y, x] > see_threshold)
    # Independent evidence blocks paths as well as endpoints and seeds.
    allowed &= ~(view_conflict | dual_skin[y, x] | bare_neck)
    if skin_core.any():
        resembles_skin = _material_context(rgb, skin_core, y, x, rgb[y, x], max(5, radius // 2), min_samples=2)
        allowed &= ~np.isfinite(resembles_skin)
    walkable = np.zeros(labels.shape, bool)
    walkable.flat[starts[allowed]] = True
    seeds &= walkable
    if not seeds.any():
        return empty

    # Visibly distinct ink is a barrier even if the earlier passes did not
    # assign it. A narrow garment ridge can remain on the path when its color
    # closely matches multiple already proven garment samples.
    lines = _drawn_lines(rgb, walkable, ~blocked, max(1, round(3 * min(labels.shape) / 2048)))
    ly, lx = np.nonzero(lines & ~seeds)
    same_cloth = _material_context(rgb, seeds, ly, lx, rgb[ly, lx], max(5, radius))
    walkable[ly, lx] &= same_cloth <= 6
    graph, flat, nodes = _graph(rgb, np.full(labels.shape, 255, np.uint8), walkable, False,
                                line=False, material=True)
    roots = nodes[np.flatnonzero(seeds.ravel())]
    distance, _, origin = dijkstra(graph, indices=roots, min_only=True,
                                    return_predecessors=True, limit=reach)
    reached = np.flatnonzero(np.isfinite(distance))
    rgb_flat = rgb.reshape(-1, 3)
    delta = np.abs(rgb_flat[flat[reached]].astype(np.int16) - rgb_flat[flat[origin[reached]]]).max(axis=1)
    same_patch = flat[reached[delta <= 22]]
    found = same_patch[targets.ravel()[same_patch]]
    old_codes = source.ravel()[found]
    report.update(anchor_pixels=int(seeds.sum()),
                  reassigned_surface_pixels=int((old_codes == codes['contour_surface']).sum()),
                  reassigned_material_pixels=int((old_codes == codes['contour_material']).sum()),
                  newly_assigned_unknown_pixels=int((labels.ravel()[found] == 255).sum()),
                  prior_skin_in_patch_pixels=int(prior_skin.ravel()[same_patch].sum()),
                  updated_pixels=int(found.size))
    return found, np.full(found.size, 6, np.uint8), report


def _occluded_cloth_seeds(rgb, labels, original_unknown, stable_cloth, visible, white, original, radius):
    """Reconstruct occluded garment seeds without treating an open hem as a pocket."""
    old_cloth = ~original_unknown & (labels == 6)
    empty = np.zeros_like(stable_cloth)
    if not old_cloth.any():
        return empty
    # A chain of new garment pixels can touch the garment even when an
    # individual seed is several pixels past the original seam.
    _, components = cv2.connectedComponents((old_cloth | stable_cloth).astype(np.uint8), connectivity=8)
    short_gap = cv2.dilate(old_cloth.astype(np.uint8), np.ones((7, 7), np.uint8)) != 0
    touching = old_cloth | (stable_cloth & short_gap)
    attached = np.unique(components[touching])
    isolated = stable_cloth & ~np.isin(components, attached)
    if not isolated.any():
        return empty

    occluding = ~original_unknown & visible & np.isin(labels, (1, 2, 3))
    y, x = np.nonzero(isolated)
    bracketed = _opposed_support(occluding, y, x, radius)
    y, x = y[bracketed], x[bracketed]
    if not y.size:
        return empty
    reliable = ((white[1] & (white[0] == labels)) | (original[1] & (original[0] == labels)))
    reliable &= ~(white[1] & original[1] & (white[0] != original[0]))
    cloth_core = _surface_anchors(old_cloth & visible & reliable, labels, _coherent_palette(rgb, visible))
    match = _material_context(rgb, cloth_core, y, x, rgb[y, x], 8 * radius)
    proven = np.isfinite(match)
    y, x = y[proven], x[proven]
    if not y.size:
        return empty

    # Use coherent surfaces of the actual occluder for color comparison.
    # A few mislabeled pixels of the same fabric cannot provide that proof.
    occluding_core = _surface_anchors(occluding & reliable, labels, _coherent_palette(rgb, visible, 2), 2)
    sy, sx = np.nonzero(occluding_core)
    if not sy.size:
        return empty
    difference, proximity, _ = _surface_samples(
        rgb[y, x].astype(np.int16), np.column_stack((y, x)), np.column_stack((sy, sx)), rgb[sy, sx], radius + 2)
    distinct = np.isfinite(proximity) & (difference >= 28)
    empty[y[distinct], x[distinct]] = True
    support = cv2.boxFilter(empty.astype(np.uint8), -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
    return empty & (support >= 3)
