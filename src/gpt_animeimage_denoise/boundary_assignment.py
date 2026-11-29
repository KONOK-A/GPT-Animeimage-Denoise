"""Assign short residual contours from original-grid image and semantic evidence."""

from itertools import combinations

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .grouping import NAMES


_PAINTABLE = (0, 1, 2, 3, 6)
_OCCLUDERS = (1, 2, 3)
_OCCLUDER_BITS = np.uint8(sum(1 << group for group in _OCCLUDERS))
_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
_SEE_GROUPS = {1: (9,), 2: (2, 5, 7), 3: (0,), 4: (3,), 5: (8,), 6: (1, 4, 6, 10, 11, 13, 15)}
_STAGES = ('surface', 'line', 'outfit', 'material', 'patch', 'tiny')
_REASONS = ('resolved', 'source_transparency', 'object_evidence', 'local_support', 'semantic_conflict', 'appearance')
_TINY_GAP_MAX_PIXELS = 12


def assignment_report(unknown):
    return {
        'unknown_before': unknown, 'unknown_after': unknown, 'changed_pixels': 0,
        'line_protected_pixels': 0,
        **{f'{stage}_pixels': 0 for stage in _STAGES},
        'occluded_material': {'anchor_pixels': 0, 'extension_pixels': 0},
        'by_group': {name: dict.fromkeys(_STAGES, 0) for name in NAMES},
        'unassigned_by_reason': dict.fromkeys(_REASONS[1:], 0),
        'unassigned_by_reason_basis': 'local_contour',
    }


def report_final_assignment(regions, unknown):
    """Count automatic assignments and line protection surviving manual edits."""
    report = regions['boundary_assignment']
    codes = regions['policy']['source_codes']
    for stage in _STAGES:
        report[f'final_{stage}_pixels'] = int((regions['source_map'] == codes['contour_' + stage]).sum())
    report['final_unknown_pixels'] = int(unknown.sum())
    report['final_line_protected_pixels'] = int(regions['boundary_line_protection'].sum())


def source_visibility(shape, valid_mask, source_alpha):
    if valid_mask is not None and (not isinstance(valid_mask, np.ndarray)
                                   or valid_mask.dtype != bool or valid_mask.shape != shape):
        raise ValueError('Contour assignment needs an aligned bool valid_mask')
    if source_alpha is not None:
        if (not isinstance(source_alpha, np.ndarray) or source_alpha.dtype != np.uint8
                or source_alpha.shape != shape):
            raise ValueError('Contour assignment needs aligned uint8 source alpha')
        visible = source_alpha != 0
        return visible if valid_mask is None else visible & valid_mask
    return valid_mask


def stable_visibility(valid, source_alpha):
    if source_alpha is None:
        return valid
    kernel = np.ones((3, 3), np.uint8)
    alpha_edge = cv2.morphologyEx(source_alpha, cv2.MORPH_GRADIENT, kernel)
    return valid & ((source_alpha == 255) | (alpha_edge < 24))


def _visible_rgb(rgb, source_alpha):
    # Measure contrast against the same white backdrop as the inference views.
    if source_alpha is None or (source_alpha == 255).all():
        return rgb
    attenuation = source_alpha[..., None].astype(np.uint16)
    difference = (255 - rgb).astype(np.uint16) * attenuation
    return (255 - (difference + 127) // 255).astype(np.uint8)


def _box_count(integral, y, x, y0, x0, y1, x1):
    height, width = np.array(integral.shape) - 1
    top, bottom = (np.clip(y + dy, 0, height) for dy in (y0, y1 + 1))
    left, right = (np.clip(x + dx, 0, width) for dx in (x0, x1 + 1))
    return integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left]


def _opposed_support(anchors, y, x, radius):
    """Find bracketed pixels with reliable samples in two opposite neighborhoods."""
    integral = cv2.integral(anchors.astype(np.uint8), sdepth=cv2.CV_32S)
    side = radius // 2
    opposed = np.zeros(y.size, bool)
    for first, second in (
        ((-side, -radius, side, -1), (-side, 1, side, radius)),
        ((-radius, -side, -1, side), (1, -side, radius, side)),
        ((-radius, -radius, -1, -1), (1, 1, radius, radius)),
        ((-radius, 1, -1, radius), (1, -radius, radius, -1)),
    ):
        opposed |= (_box_count(integral, y, x, *first) >= 2) & (_box_count(integral, y, x, *second) >= 2)
    return opposed


def _drawn_lines(rgb, band, available, radius):
    """Detect a thin luminance valley with continuation along its tangent."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
    height, width = gray.shape
    y, x = np.nonzero(band)
    center = gray[y, x]
    lines = np.zeros_like(band)
    for dy, dx in _DIRECTIONS:
        left = center.copy()
        right = center.copy()
        visible_left = np.ones(y.size, bool)
        visible_right = visible_left.copy()
        for step in range(1, radius + 1):
            for sign, brighter, visible in ((-1, left, visible_left), (1, right, visible_right)):
                ny, nx = y + sign * step * dy, x + sign * step * dx
                visible &= (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
                look = np.flatnonzero(visible)
                look = look[available[ny[look], nx[look]]]
                visible[:] = False
                visible[look] = True
                brighter[look] = np.maximum(brighter[look], gray[ny[look], nx[look]])
        contrast = np.minimum(left, right) - center
        ridge = np.zeros_like(band, dtype=np.uint8)
        ridge[y, x] = (contrast >= 14) & (contrast >= center * .15)
        tangent = np.zeros((3, 3), np.uint8)
        tangent[1 - dx, 1 + dy] = tangent[1 + dx, 1 - dy] = 1
        lines |= (ridge != 0) & (cv2.dilate(ridge, tangent) != 0)
    return lines


def _graph(rgb, labels, unknown, decided, *, line, material=False, continuation=False, diagonal=False):
    """Let paths enter the gap from known surfaces without passing through rivals."""
    height, width = labels.shape
    flat = np.flatnonzero((unknown | decided).ravel())
    index = np.full(labels.size, -1, np.int32)
    index[flat] = np.arange(flat.size, dtype=np.int32)
    y, x = np.divmod(flat, width)
    labels = labels.ravel()
    colors = rgb.reshape(-1, 3)
    starts, ends, costs = [], [], []
    directions = ((0, 1), (0, -1), (1, 0), (-1, 0))
    if diagonal:
        directions += ((1, 1), (1, -1), (-1, 1), (-1, -1))
    for dy, dx in directions:
        inside = (y + dy >= 0) & (y + dy < height) & (x + dx >= 0) & (x + dx < width)
        here = flat[inside]
        there = here + dy * width + dx
        link = (index[there] >= 0) & ((labels[there] == 255) | (labels[there] == labels[here]))
        here, there = here[link], there[link]
        delta = np.abs(colors[here].astype(np.int16) - colors[there]).max(axis=1).astype(np.float32)
        if material or continuation:
            alike = delta <= (9 if continuation else 13)
            here, there, delta = here[alike], there[alike], delta[alike]
        cost = 1 + delta / (28 if line else 18)
        if continuation:
            cost = 1 + delta / 8
        elif not line:
            cost += (delta / 38) ** 2
        if dy and dx:
            cost *= np.sqrt(2)
        starts.append(index[here])
        ends.append(index[there])
        costs.append(cost)
    graph = csr_matrix((np.concatenate(costs), (np.concatenate(starts), np.concatenate(ends))),
                       shape=(flat.size, flat.size))
    return graph, flat, index


def _without_crossings(graph, blocked):
    if not blocked.size:
        return graph
    mask = np.zeros(graph.shape[0], bool)
    mask[blocked] = True
    crossing = mask[graph.indices] | np.repeat(mask, np.diff(graph.indptr))
    clean = graph.copy()
    clean.data[crossing] = 0
    clean.eliminate_zeros()
    return clean


def _semantic_prior(starts, see, original_see, white, original, policy):
    labels, reliable, probability, margin, plausible = (array.ravel()[starts] for array in white)
    other, other_reliable, other_probability, other_margin, other_plausible = (
        array.ravel()[starts] for array in original)
    priors = np.zeros((len(NAMES), starts.size), np.float32)
    hard = np.zeros(starts.size, np.uint8)
    bits = (1 << np.arange(len(NAMES))).astype(np.uint8)
    for view, strong, p, m in ((labels, reliable, probability, margin),
                                (other, other_reliable, other_probability, other_margin)):
        priors[view, np.arange(starts.size)] += np.clip(p - .40, 0, .5) * 1.5
        hard |= np.where(strong, bits[view], 0)
    middle = ((labels == other) & (probability >= .55) & (other_probability >= .55)
              & (margin >= .12) & (other_margin >= .12))
    threshold = max(2., policy['see'])
    for group, channels in _SEE_GROUPS.items():
        feature = group in (4, 5)
        votes = np.zeros(starts.size, bool)
        for channel in channels:
            a = see[channel].ravel()[starts] > threshold
            b = original_see[channel].ravel()[starts] > threshold
            votes |= (a | b) if feature else (a & b)
        priors[group, votes] += .6
        hard[votes] |= bits[group]
    shared = plausible & other_plausible
    for group, bit in enumerate(bits):
        priors[group, (shared & bit) != 0] += .45
    return hard, priors, np.where(middle, labels, 255), shared, plausible | other_plausible


def _surface_samples(colors, targets, seed_coordinates, seed_colors, radius):
    """Compare to several nearby known samples without crossing another label."""
    count = min(4, len(seed_coordinates))
    distances, indices = cKDTree(seed_coordinates).query(targets, k=list(range(1, count + 1)),
                                                        distance_upper_bound=radius + 1)
    possible = np.isfinite(distances)
    sampled = seed_colors[np.where(possible, indices, 0)].astype(np.int16)
    delta = np.abs(sampled - colors[:, None]).max(axis=2)
    delta = np.where(possible, delta, np.inf)
    closest = delta.argmin(axis=1)
    q = np.arange(colors.shape[0])
    return delta[q, closest], distances[:, 0], sampled[q, closest].astype(np.uint8)


def _coherent_palette(rgb, available, radius=1):
    """Ignore isolated off-color seed pixels and hidden RGB at source transparency."""
    size = 2 * radius + 1
    kernel = np.ones((size, size), np.uint8)
    bright = cv2.dilate(np.where(available[..., None], rgb, 0), kernel)
    dark = cv2.erode(np.where(available[..., None], rgb, 255), kernel)
    contrast = cv2.subtract(bright, dark).max(axis=2)
    neighbors = cv2.boxFilter(available.astype(np.uint8), -1, kernel.shape, normalize=False,
                              borderType=cv2.BORDER_CONSTANT)
    return available & (contrast <= 38) & (neighbors > size * size // 2)


def _surface_anchors(anchors, labels, coherent, radius=1):
    size = 2 * radius + 1
    seeds = np.zeros_like(anchors)
    for group in range(len(NAMES)):
        group_anchors = anchors & (labels == group)
        if not group_anchors.any():
            continue
        neighbors = cv2.boxFilter(group_anchors.astype(np.uint8), -1, (size, size), normalize=False,
                                  borderType=cv2.BORDER_CONSTANT)
        seeds |= group_anchors & coherent & (neighbors > size * size // 2)
    return seeds


def _material_context(rgb, seeds, y, x, colors, size, *, min_samples=4):
    """Check whether a color recurs in the interior of a nearby known surface."""
    if not y.size:
        return np.empty(0, np.float32)
    location = np.zeros_like(seeds, np.uint8)
    location[y, x] = 1
    context = cv2.dilate(location, np.ones((2 * size + 1,) * 2, np.uint8)) != 0
    sy, sx = np.nonzero(seeds & context)
    if sy.size < min_samples:
        return np.full(y.size, np.inf, np.float32)
    scale = 12 / size
    samples = np.column_stack((sy * scale, sx * scale, rgb[sy, sx]))
    targets = np.column_stack((y * scale, x * scale, colors))
    ranks = [1, min_samples]
    distances, hits = cKDTree(samples).query(targets, k=ranks, p=np.inf, distance_upper_bound=12.01)
    match = np.isfinite(distances[:, -1])
    deltas = np.full(y.size, np.inf, np.float32)
    deltas[match] = np.abs(samples[hits[match, 0], 2:] - colors[match]).max(axis=1)
    return deltas


def _same_color_neighbors(rgb, available, y, x, colors):
    """A disconnected surface must be visible over an area, even in a narrow gap."""
    height, width = available.shape
    neighbors = np.zeros(y.size, np.uint8)
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        inside = (y + dy >= 0) & (y + dy < height) & (x + dx >= 0) & (x + dx < width)
        ny, nx = y[inside] + dy, x[inside] + dx
        delta = np.abs(rgb[ny, nx].astype(np.int16) - colors[inside]).max(axis=1)
        neighbors[inside] += available[ny, nx] & (delta <= 12)
    return neighbors >= 2


def _mixed_edge(colors, references, geometry, local, reachable, eligible, middle):
    """Recover a narrow anti-aliased transition between two proven source colors."""
    pick = np.full(colors.shape[0], 255, np.uint8)
    for a, b in combinations(_PAINTABLE, 2):
        both = (1 << a) | (1 << b)
        index = np.flatnonzero(eligible & (local == both) & (reachable == both))
        if not index.size:
            continue
        reference_a = references[a, index].astype(np.float32)
        change = references[b, index].astype(np.float32) - reference_a
        distinct = np.abs(change).max(axis=1) >= 48
        index, reference_a, change = index[distinct], reference_a[distinct], change[distinct]
        delta = colors[index] - reference_a
        fraction = np.sum(delta * change, axis=1) / np.sum(change ** 2, axis=1)
        error = np.abs(delta - fraction[:, None] * change).max(axis=1)
        is_mix = (fraction >= .10) & (fraction <= .90) & (error <= 9)
        index, fraction = index[is_mix], fraction[is_mix]
        prefer_b = (fraction > .52) | ((fraction >= .48) & (geometry[b, index] < geometry[a, index]))
        tie = ((fraction >= .48) & (fraction <= .52) & (geometry[a, index] == geometry[b, index]))
        prefer_b |= tie & (middle[index] == b)
        pick[index] = np.where(prefer_b, b, a)
    return pick


def _extend_material(rgb, labels, starts, colors, y, x, anchors, possible, interior, radius):
    """Complete a coherent source-color patch from proven occluded cloth anchors."""
    seed_mask = np.zeros_like(labels, bool)
    seed_mask.flat[starts[anchors]] = True
    steps = max(3, radius // 2)
    nearby = cv2.dilate(seed_mask.astype(np.uint8), np.ones((2 * steps + 1,) * 2, np.uint8)) != 0
    potential = possible & nearby[y, x] & ~anchors
    if not potential.any():
        return potential
    for group in _OCCLUDERS:
        competitor = interior & (labels == group)
        sample = _material_context(rgb, competitor, y[potential], x[potential], colors[potential], 4 * radius)
        potential[potential] &= ~np.isfinite(sample)
    if not potential.any():
        return potential
    available = seed_mask.copy()
    available.flat[starts[potential]] = True
    graph, flat, nodes = _graph(rgb, labels, available, False, line=False, material=True)
    seed_nodes = nodes[starts[anchors]]
    distance, _, source = dijkstra(graph, indices=seed_nodes, min_only=True, return_predecessors=True, limit=steps)
    selected = np.flatnonzero(potential)
    reached = nodes[starts[selected]]
    passed = np.isfinite(distance[reached])
    selected, reached = selected[passed], reached[passed]
    source_pixels = flat[source[reached]]
    colors_rgb = rgb.reshape(-1, 3)
    difference = np.abs(colors[selected] - colors_rgb[source_pixels].astype(np.int16)).max(axis=1)
    extended = np.zeros_like(anchors)
    extended[selected[difference <= 15]] = True
    return extended


def _compete(rgb, labels, anchors, context, walkable, candidates, depth, alpha, see, original_see,
             white, original, policy, reasons, report, radius, *, line, suspected_line):
    starts = np.flatnonzero(candidates.ravel())
    if not starts.size:
        return starts, np.empty(0, np.uint8)
    height, width = labels.shape
    y, x = np.divmod(starts, width)
    palette_coords = np.column_stack((y, x))
    colors = rgb[y, x].astype(np.int16)
    bracketed = _opposed_support(context, y, x, radius)
    hard, priors, middle, shared, plausible = _semantic_prior(starts, see, original_see, white, original, policy)
    # Keep known pixels through a short shell so SAM contours can be used
    # if connected to an independently reliable seed of the same class.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    vicinity = cv2.dilate(candidates.astype(np.uint8), kernel) != 0
    graph, flat, nodes = _graph(rgb, labels, candidates, walkable & vicinity, line=line)
    at = nodes[starts]
    feature = (hard & np.uint8((1 << 4) | (1 << 5))) != 0
    graph = _without_crossings(graph, at[feature])
    local = np.zeros(starts.size, np.uint8)
    reachable = np.zeros(starts.size, np.uint8)
    score = np.full((len(NAMES), starts.size), np.inf, np.float32)
    cost = np.full_like(score, np.inf)
    palette = np.full_like(score, np.inf)
    direct_color = np.full_like(score, np.inf)
    geometry = np.full_like(score, np.inf)
    references = np.zeros((*score.shape, 3), np.uint8)
    a = alpha[y, x]
    seed_pixels = anchors.ravel()[flat]
    flat_labels = labels.ravel()[flat]
    for group in range(len(NAMES)):
        seed_nodes = np.flatnonzero(seed_pixels & (flat_labels == group))
        if not seed_nodes.size:
            continue
        seed_flat = flat[seed_nodes]
        sy, sx = np.divmod(seed_flat, width)
        difference, proximity, reference = _surface_samples(
            colors, palette_coords, np.column_stack((sy, sx)), rgb[sy, sx], radius)
        near = np.isfinite(proximity)
        local[near] |= 1 << group
        palette[group] = difference
        geometry[group] = proximity
        references[group] = reference
        class_graph = _without_crossings(graph, at[(hard & ~np.uint8(1)) != 0]) if group == 0 else graph
        distance, _, source = dijkstra(class_graph, indices=seed_nodes, min_only=True,
                                       return_predecessors=True, limit=2.5 * radius + (16 if line else 35))
        seen = near & (source[at] >= 0)
        reachable[seen] |= 1 << group
        competing = near & ~seen & ((hard & (1 << group)) != 0)
        if competing.any():
            steps = dijkstra(class_graph, indices=seed_nodes, min_only=True, unweighted=True, limit=2 * radius + 2)
            reachable[competing & np.isfinite(steps[at])] |= 1 << group
        found = flat[source[at[seen]]]
        seed_y, seed_x = np.divmod(found, width)
        delta = np.abs(rgb[seed_y, seed_x].astype(np.int16) - colors[seen]).max(axis=1)
        direct_color[group, seen] = delta
        cost[group, seen] = distance[at[seen]]
        score[group, seen] = distance[at[seen]] + delta / (32 if line else 15)
        score[group] -= priors[group]
        # The model matte is a preference at exterior contours, including
        # ink on a silhouette. It is not a foreground eligibility threshold.
        if group == 0:
            score[0] += a * 3 + (2 if line else 0)
        else:
            score[group] += (1 - a) * ((local & 1) != 0) * 1.25

    cloth_pocket = np.zeros(starts.size, bool)
    if not line and (context & (labels == 6)).any():
        # An opening through fingers, hair or another foreground surface can
        # show more of a nearby garment. Verify the visible patch against
        # repeated cloth samples and the appearance of the enclosing surface.
        pocket = (bracketed & (depth[y, x] <= max(2, radius / 3))
                  & ((local & _OCCLUDER_BITS) != 0)
                  & ((shared & (1 << 6)) != 0)
                  & ((hard & ~np.uint8(1 << 6)) == 0)
                  & _same_color_neighbors(rgb, candidates, y, x, colors))
        if pocket.any():
            # Sampling can reach farther than a repair path, but the target
            # stays in the narrow band. A locally mislabeled fringe cannot
            # compete unless its color also recurs inside that surface.
            available = walkable | candidates
            interior = _surface_anchors(context, labels, _coherent_palette(rgb, available, 2), 2)
            position = np.flatnonzero(pocket)
            py, px, target_color = y[pocket], x[pocket], colors[pocket]
            cloth = interior & (labels == 6)
            cloth_delta = _material_context(rgb, cloth, py, px, target_color, 8 * radius)
            rivals = np.full(position.size, np.inf, np.float32)
            for group in range(6):
                nearby = (local[pocket] & (1 << group)) != 0
                if group not in _OCCLUDERS:
                    nearby &= (shared[pocket] & (1 << group)) != 0
                if not nearby.any():
                    continue
                competitor = interior & (labels == group)
                same_color = _material_context(rgb, competitor, py[nearby], px[nearby], target_color[nearby], 4 * radius)
                rivals[nearby] = np.minimum(rivals[nearby], same_color)
            proven = np.isfinite(cloth_delta) & ~np.isfinite(rivals)
            bridge = position[proven]
            cloth_pocket[bridge] = True
            if bridge.size:
                narrow = depth[y, x] <= max(2, radius / 3) + 1
                possible = (narrow & ~suspected_line[y, x] & ((plausible & (1 << 6)) != 0)
                            & ((hard & ~np.uint8(1 << 6)) == 0))
                extension = _extend_material(rgb, labels, starts, colors, y, x, cloth_pocket, possible, interior, radius)
                cloth_pocket |= extension
                report['occluded_material']['anchor_pixels'] = int(bridge.size)
                report['occluded_material']['extension_pixels'] = int(extension.sum())
                direct_color[6, bridge] = cloth_delta[proven]
                direct_color[6, extension] = 0
                cost[6, cloth_pocket] = np.minimum(cost[6, cloth_pocket], radius + direct_color[6, cloth_pocket] / 5)
                score[:, cloth_pocket] = np.inf
                score[6, cloth_pocket] = cost[6, cloth_pocket] - priors[6, cloth_pocket]
                reachable[cloth_pocket] |= 1 << 6

    third_class = (hard & ~reachable) != 0
    third_class |= (hard & np.uint8((1 << 4) | (1 << 5))) != 0
    winner = score.argmin(axis=0)
    own = score[winner, np.arange(starts.size)]
    sufficiently_close = np.isfinite(own) & (cost[winner, np.arange(starts.size)] <= 2 * radius + 4)
    dual_short = (middle == winner) & (cost[winner, np.arange(starts.size)] <= max(2.5, radius / 2))
    supported = bracketed | dual_short
    if line:
        supported = bracketed
    score[winner, np.arange(starts.size)] = np.inf
    rival = score.min(axis=0)
    too_close = own + (1.1 if line else 1.4) >= rival
    appearance = np.zeros(starts.size, bool)
    if not line:
        best_color = direct_color[winner, np.arange(starts.size)]
        palette[winner, np.arange(starts.size)] = np.inf
        closest_rival_color = palette.min(axis=0)
        appearance = (best_color > 42) | ((best_color + 7 >= closest_rival_color) & (middle != winner))
        appearance[cloth_pocket & (winner == 6)] = False
        appearance |= suspected_line[y, x] & ~(cloth_pocket & (winner == 6))
    accepted = (~third_class & (supported | cloth_pocket) & sufficiently_close & ~too_close & ~appearance
                & np.isin(winner, _PAINTABLE))
    if not line:
        transition = (~accepted & ~third_class & bracketed & ~suspected_line[y, x]
                      & (depth[y, x] <= max(2, radius / 3)))
        mixed = _mixed_edge(colors, references, geometry, local, reachable, transition, middle)
        accepted |= mixed != 255
        winner[mixed != 255] = mixed[mixed != 255]
    reasons.flat[starts[third_class]] = 4
    reasons.flat[starts[supported & ~third_class]] = 5
    return starts[accepted], winner[accepted].astype(np.uint8)


def _background_gap(rgb, labels, pending, anchors, decided, depth, alpha, see, original_see,
                    white, original, policy, radius):
    """Follow the same visible background color into an opening between hairs."""
    bg = decided & (labels == 0) & (alpha <= .52)
    # Only known exterior-connected background may reenter the search. Pale
    # enclosed shapes can be incorrectly labeled as background by the models.
    _, regions = cv2.connectedComponents(bg.astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate((regions[0], regions[-1], regions[:, 0], regions[:, -1])))
    exterior = np.isin(regions, edge[edge != 0])
    bg_anchors = anchors & exterior
    if not bg_anchors.any():
        return np.empty(0, np.intp)
    extent = 3 * radius
    near = cv2.distanceTransform((~bg_anchors).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5) <= extent
    network = pending & near & (alpha <= .56)
    corridor = np.flatnonzero(network.ravel())
    hard, _, _, _, _ = _semantic_prior(corridor, see, original_see, white, original, policy)
    network.flat[corridor[(hard & ~np.uint8(1)) != 0]] = False
    starts = np.flatnonzero((network & (depth <= radius)).ravel())
    if not starts.size:
        return starts
    graph, flat, nodes = _graph(rgb, labels, network, exterior & near, line=False)
    seed_nodes = np.flatnonzero(bg_anchors.ravel()[flat])
    if not seed_nodes.size:
        return np.empty(0, np.intp)
    distance, _, sources = dijkstra(graph, indices=seed_nodes, min_only=True,
                                    return_predecessors=True, limit=extent + 4)
    indices = nodes[starts]
    reachable = (sources[indices] >= 0) & (distance[indices] <= extent + 4)
    visible = starts[reachable]
    seeds = flat[sources[indices[reachable]]]
    colors = rgb.reshape(-1, 3)
    delta = np.abs(colors[visible].astype(np.int16) - colors[seeds]).max(axis=1)
    return visible[delta <= 21]


def _record(result, positions, groups, stage=None):
    if not positions.size:
        return
    for key in ('source_map', 'conflict', 'consensus'):
        result[key] = result[key].copy()
    result['person_labels'].flat[positions] = groups
    for key in ('uncertain', 'conflict', 'consensus'):
        result[key].flat[positions] = False
    if stage == 'line':
        result['boundary_line_protection'].flat[positions] = True
    report = result['boundary_assignment']
    for group in np.unique(groups):
        group_stage = stage or ('outfit' if group == 6 else 'surface')
        hits = positions[groups == group]
        result['source_map'].flat[hits] = result['policy']['source_codes']['contour_' + group_stage]
        report[f'{group_stage}_pixels'] += int(hits.size)
        report['by_group'][NAMES[group]][group_stage] += int(hits.size)


def _resolve_tiny_gaps(rgb, result, see, original_see, white, original, blocked, line_radius):
    """Choose the best bordering surface for isolated pixel-scale gaps."""
    labels = result['person_labels']
    unknown = labels == 255
    if not unknown.any():
        return np.empty(0, np.intp)
    _, components, stats, _ = cv2.connectedComponentsWithStats(unknown.astype(np.uint8), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] <= _TINY_GAP_MAX_PIXELS
    small[0] = False
    candidates = small[components] & ~blocked
    starts = np.flatnonzero(candidates)
    if not starts.size:
        return starts

    # Size is measured before excluding protected pixels, so a long seam
    # does not turn into several tiny gaps when a veto cuts through it.
    vicinity = (cv2.dilate(candidates.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0) & ~blocked
    ring = vicinity & ~unknown & ~result['boundary_line_protection']
    if not ring.any():
        return starts[:0]
    hard, priors, middle, _, _ = _semantic_prior(starts, see, original_see, white, original, result['policy'])
    graph, flat, nodes = _graph(rgb, labels, candidates, ring, line=False, diagonal=True)
    at = nodes[starts]
    features = (hard & ((1 << 4) | (1 << 5))) != 0
    graph = _without_crossings(graph, at[features])
    colors = rgb.reshape(-1, 3)
    target = colors[starts].astype(np.int16)
    adjacent = np.zeros(starts.size, np.uint8)
    color_match = np.zeros(starts.size, bool)
    scores = np.full_like(priors, np.inf)
    references = np.zeros((*scores.shape, 3), np.uint8)
    seed_groups = labels.ravel()[flat]
    for group in _PAINTABLE:
        seeds = np.flatnonzero(seed_groups == group)
        if not seeds.size:
            continue
        distance, _, source = dijkstra(graph, indices=seeds, min_only=True, return_predecessors=True)
        reached = source[at] >= 0
        reference = colors[flat[source[at[reached]]]]
        delta = np.abs(target[reached] - reference).max(axis=1)
        color_match[reached] |= delta <= 60
        adjacent[reached] |= 1 << group
        scores[group, reached] = distance[at[reached]] + delta / 24 - priors[group, reached]
        references[group, reached] = reference

    ink = _drawn_lines(rgb, vicinity, ~blocked, line_radius).ravel()[starts]
    mixed = _mixed_edge(target, references, scores, adjacent, adjacent, ~color_match & ~ink, middle) != 255
    # No score margin is required. Keep separate pigment and strong evidence
    # of a third feature out of the nearest-surface fallback.
    accepted = (adjacent != 0) & ((hard & ~adjacent) == 0) & (color_match | mixed | ink)
    hits = starts[accepted]
    _record(result, hits, scores[:, accepted].argmin(axis=0).astype(np.uint8), 'tiny')
    result['boundary_line_protection'].flat[hits[ink[accepted]]] = True
    return hits


def assign_boundaries(rgb, result, alpha, see, original_see, white, original, *, valid_mask=None, source_alpha=None):
    """Extend a post-fusion grid in place, accepting only source-supported local contours."""
    from .material_continuation import find_cloth_patch_assignments, find_material_continuations

    labels, policy = result['person_labels'], result['policy']
    if rgb.dtype != np.uint8 or rgb.shape != (*labels.shape, 3):
        raise ValueError('Contour assignment needs original-grid uint8 RGB')
    rgb = _visible_rgb(rgb, source_alpha)
    unknown = labels == 255
    report = assignment_report(int(unknown.sum()))
    result['boundary_assignment'] = report
    lines_protected = result.get('boundary_line_protection', np.zeros(labels.shape, bool)).copy()
    result['boundary_line_protection'] = lines_protected

    invalid = False if valid_mask is None else ~valid_mask
    object_threshold = min(1., policy['see'])
    objects = (result['objects'] | result.get('suspected_objects', False)
               | (see[18] > object_threshold) | (original_see[18] > object_threshold))
    reasons = np.zeros(labels.shape, np.uint8)
    reasons[unknown] = 3
    reasons[unknown & objects] = 2
    reasons[unknown & invalid] = 1
    blocked = invalid | objects | np.isin(result['source_map'], (10, 12, 13, 14))
    decided = ~unknown & ~blocked
    lines_protected &= decided
    old_repair_sources = ('unknown_agreement', 'unknown_boundary', 'component_seam', 'component_boundary', 'component_outfit')
    old_codes = [policy['source_codes'][source] for source in old_repair_sources]
    old_repair = decided & np.isin(result['source_map'], old_codes)
    competing_views = white[1] & original[1] & (white[0] != original[0])
    support = ((white[1] & (white[0] == labels)) | (original[1] & (original[0] == labels)))
    anchors = decided & support & ~competing_views
    anchors &= (labels != 0) | (alpha <= .4)
    radius = max(4, min(24, round(14 * min(labels.shape) / 2048)))
    line_radius = max(1, round(3 * min(labels.shape) / 2048))
    if (report['unknown_before'] and anchors.any()) or old_repair.any():
        depth = cv2.distanceTransform((~decided).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
        candidates = unknown & ~blocked & (depth <= radius)
        line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        line_band = cv2.dilate((candidates | old_repair).astype(np.uint8), line_kernel) != 0
        lines = _drawn_lines(rgb, line_band & ~blocked, ~blocked, line_radius)
        lines_protected |= old_repair & lines
    if report['unknown_before'] and anchors.any():
        seeds_from_surfaces = _surface_anchors(anchors, labels, _coherent_palette(rgb, ~blocked))
        for line in (False, True):
            eligible = candidates & (labels == 255)
            if line:
                eligible &= lines
            surface = decided if line else (decided & ~lines)
            seeds = anchors if line else (seeds_from_surfaces & ~lines)
            hits, groups = _compete(rgb, labels, seeds, anchors, surface, eligible, depth, alpha, see, original_see,
                                    white, original, policy, reasons, report, radius, line=line, suspected_line=lines)
            _record(result, hits, groups, 'line' if line else None)
            reasons.flat[hits] = 0
            decided.flat[hits] = True
            anchors.flat[hits] = True
            seeds_from_surfaces.flat[hits] = not line
        pending = (labels == 255) & ~blocked & ~lines
        if (pending & (alpha <= .56)).any() and (anchors & (labels == 0)).any():
            hits = _background_gap(rgb, labels, pending, seeds_from_surfaces, decided, depth, alpha, see, original_see,
                                   white, original, policy, radius)
            _record(result, hits, np.zeros(hits.size, np.uint8))
            reasons.flat[hits] = 0

    hits, groups, material_report = find_material_continuations(
        rgb, result, alpha, see, original_see, white, original, valid_mask=valid_mask)
    _record(result, hits, groups, 'material')
    reasons.flat[hits] = 0
    report['material_continuation'] = material_report

    hits, groups, patch_report = find_cloth_patch_assignments(
        rgb, result, unknown, alpha, see, original_see, white, original, valid_mask=valid_mask)
    for stage in ('surface', 'material'):
        reassigned = patch_report[f'reassigned_{stage}_pixels']
        report[f'{stage}_pixels'] -= reassigned
        report['by_group']['skin'][stage] -= reassigned
    _record(result, hits, groups, 'patch')
    reasons.flat[hits] = 0
    report['patch_consistency'] = patch_report

    hits = _resolve_tiny_gaps(rgb, result, see, original_see, white, original, blocked, line_radius)
    reasons.flat[hits] = 0

    report['unknown_after'] = int((labels == 255).sum())
    report['changed_pixels'] = report['unknown_before'] - report['unknown_after']
    report['line_protected_pixels'] = int(result['boundary_line_protection'].sum())
    counts = np.bincount(reasons.ravel(), minlength=len(_REASONS))
    report['unassigned_by_reason'] = {name: int(counts[i]) for i, name in enumerate(_REASONS) if i}
