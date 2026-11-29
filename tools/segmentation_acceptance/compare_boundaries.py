"""Measure real unknown pixels on a fixed original-grid boundary mask."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from gpt_animeimage_denoise.editor import MODULES
from gpt_animeimage_denoise.fusion_comparison import (
    _check_output, _checked_prediction, _is_sha256, _ratio, _read_map, _verified_artifact,
)
from gpt_animeimage_denoise.pipeline import _assert_inputs_safe, _json, _read_source, _sha

from .prepare_regions import _rectangle


PROTOCOL = 'contour-boundary-comparison-v1'
NORMAL_LABELS = (0, 1, 2, 3, 6)
FEATURE_LABELS = (4, 5)
LINE_FILE = 'boundary_line_protection.png'
REGIONS = Path(__file__).with_name('regions.json')
EXPOSED_REGION = 'dark-dress-arm'
EXPOSED_SHA256 = 'c855a1f1b06580edc3d6f9918c237288a708e905811adf7b0bbbc995a3910aaf'
ZERO_COUNTS = {
    'candidate': (
        'active_unknown_pixels', 'active_confirmed_object_pixels', 'active_transparent_pixels',
        'active_line_protected_pixels', 'active_exported_protected_pixels',
    ),
    'invariants': (
        'known_labels_changed_pixels', 'new_unknown_pixels',
        'confirmed_object_mask_changed_pixels', 'suspected_object_mask_changed_pixels',
        'confirmed_object_labels_changed_pixels', 'suspected_object_labels_changed_pixels',
        'transparent_labels_changed_pixels', 'active_unselected_label_pixels',
        'newly_active_suspected_object_pixels', 'new_eye_or_mouth_pixels',
    ),
}


@dataclass
class Prediction:
    labels: np.ndarray
    unknown: np.ndarray
    objects: np.ndarray
    suspected: np.ndarray
    protected: np.ndarray
    lines: np.ndarray
    weight: np.ndarray


def _load_prediction(folder, identity, shape, *, check_boundary):
    hashes = identity['output_hashes']
    labels = _read_map(folder / 'person_labels.png', shape, digest=hashes['person_labels.png'])
    unknown, objects, suspected, protected = (
        _read_map(folder / name, shape, binary=True, digest=hashes[name])
        for name in ('unknown.png', 'objects.png', 'suspected_objects.png', 'protected.png')
    )
    if not np.isin(labels, (*MODULES.values(), 255)).all() or np.any(unknown != (labels == 255)):
        raise ValueError(f'{folder} has invalid labels or an inconsistent unknown mask')
    if np.any(objects & suspected):
        raise ValueError(f'{folder} overlaps confirmed and suspected objects')
    weight = np.load(_verified_artifact(folder / 'weight.npy', hashes['weight.npy']), allow_pickle=False)
    if (not isinstance(weight, np.ndarray) or weight.shape != shape or weight.dtype != np.float32
            or not np.isfinite(weight).all() or np.any((weight < 0) | (weight > 1))):
        raise ValueError(f'{folder} must contain finite float32 original-grid weights in [0, 1]')
    line_path = folder / LINE_FILE
    if LINE_FILE in hashes:
        lines = _read_map(line_path, shape, binary=True, digest=hashes[LINE_FILE])
    else:
        if line_path.exists():
            raise ValueError(f'{line_path} is missing from the hashed artifacts')
        lines = np.zeros(shape, dtype=bool)
    if check_boundary:
        with _verified_artifact(Path(identity['report']), identity['report_sha256']) as stream:
            summary = json.load(stream).get('boundary_assignment')
        count = summary.get('final_line_protected_pixels') if isinstance(summary, dict) else None
        if type(count) is not int or count != np.count_nonzero(lines):
            raise ValueError(f'{folder} has an inconsistent final line protection count')
    return Prediction(labels, unknown, objects, suspected, protected, lines, weight)


def _match_inputs(case_id, baseline, candidate):
    evidence = baseline['provenance']
    model_hashes = evidence.get('model_hashes')
    if (evidence != candidate['provenance'] or not _is_sha256(baseline['models'])
            or baseline['models'] != candidate['models'] or evidence.get('signature') != baseline['models']
            or evidence.get('grid') != 'EXIF-oriented-original' or not evidence.get('input_shape')
            or not isinstance(model_hashes, dict) or not model_hashes
            or not all(_is_sha256(digest) for digest in model_hashes.values())
            or not (evidence.get('device') and evidence['device'] == baseline['device'] == candidate['device'])
            or not (baseline['evidence_header_verified'] and candidate['evidence_header_verified'])
            or baseline['evidence_header_sha256'] != candidate['evidence_header_sha256']):
        raise ValueError(f'{case_id} has different or incomplete original-grid model evidence')
    for name in ('settings', 'parameter_strength', 'structure_protection'):
        if baseline[name] != candidate[name]:
            raise ValueError(f'{case_id} has different weight settings ({name})')
    for identity, mode in zip((baseline, candidate), ('component-guided', 'contour-guided'), strict=True):
        if (identity['policy'] or {}).get('unknown_resolution') != mode:
            raise ValueError(f'{case_id} expected {mode} in {identity["report"]}')


def _boundary_scope(baseline, visible):
    radius = max(3, round(12 * min(visible.shape) / 2048))
    eligible = visible & ~baseline.objects & ~baseline.suspected
    unknown = eligible & baseline.unknown
    if not unknown.any():
        return radius, unknown

    # Dilation with an exact pixel-centre disk measures Euclidean proximity without using
    # component size. A thin branch connected to a wide unknown region still contributes.
    offsets = np.arange(-radius, radius + 1)
    disk = (offsets[:, None] ** 2 + offsets[None, :] ** 2 <= radius ** 2).astype(np.uint8)

    def nearby(seeds):
        return cv2.dilate(seeds.astype(np.uint8), disk, borderType=cv2.BORDER_CONSTANT, borderValue=0)

    near_classes = np.zeros(visible.shape, dtype=np.uint8)
    for label in NORMAL_LABELS:
        near_classes += nearby(eligible & (baseline.labels == label))
    near_features = nearby(eligible & np.isin(baseline.labels, FEATURE_LABELS)) != 0
    return radius, unknown & (near_classes >= 2) & ~near_features


def _side_counts(prediction, visible, boundary):
    active = prediction.weight > 0
    return {
        'unknown_pixels': int(prediction.unknown.sum()),
        'visible_unknown_pixels': int((prediction.unknown & visible).sum()),
        'boundary_unknown_pixels': int((prediction.unknown & boundary).sum()),
        'confirmed_object_pixels': int(prediction.objects.sum()),
        'suspected_object_pixels': int(prediction.suspected.sum()),
        'line_protected_pixels': int(prediction.lines.sum()),
        'active_pixels': int(active.sum()),
        'active_unknown_pixels': int((active & prediction.unknown).sum()),
        'active_confirmed_object_pixels': int((active & prediction.objects).sum()),
        'active_suspected_object_pixels': int((active & prediction.suspected).sum()),
        'active_transparent_pixels': int((active & ~visible).sum()),
        'active_line_protected_pixels': int((active & prediction.lines).sum()),
        'active_exported_protected_pixels': int((active & prediction.protected).sum()),
    }


def _pair_counts(baseline, candidate, visible, boundary, modules):
    changed = baseline.labels != candidate.labels
    classified = baseline.unknown & ~candidate.unknown
    selected = np.isin(candidate.labels, [MODULES[name] for name in modules])
    active = candidate.weight > 0
    known = ~baseline.unknown
    counters = {
        'known_labels_changed_pixels': int((changed & known).sum()),
        'new_unknown_pixels': int((known & candidate.unknown).sum()),
        'confirmed_object_mask_changed_pixels': int((baseline.objects ^ candidate.objects).sum()),
        'suspected_object_mask_changed_pixels': int((baseline.suspected ^ candidate.suspected).sum()),
        'confirmed_object_labels_changed_pixels': int((changed & baseline.objects).sum()),
        'suspected_object_labels_changed_pixels': int((changed & baseline.suspected).sum()),
        'transparent_labels_changed_pixels': int((changed & ~visible).sum()),
        'active_unselected_label_pixels': int((active & ~selected).sum()),
        'newly_active_suspected_object_pixels': int((baseline.suspected & (baseline.weight == 0) & active).sum()),
        'new_eye_or_mouth_pixels': int((classified & np.isin(candidate.labels, FEATURE_LABELS)).sum()),
        'previously_active_known_pixels_now_zero_outside_lines': int((
            known & (baseline.weight > 0) & ~active & ~candidate.lines).sum()),
        'line_pixels_formerly_active': int((candidate.lines & (baseline.weight > 0)).sum()),
        'line_pixels_on_preexisting_known_labels': int((candidate.lines & known).sum()),
        'line_pixels_on_selected_labels': int((candidate.lines & selected & visible & ~candidate.objects).sum()),
    }
    before = _side_counts(baseline, visible, boundary)
    after = _side_counts(candidate, visible, boundary)
    boundary_classified = classified & boundary
    resolved_counts = np.bincount(candidate.labels[classified], minlength=7)
    boundary_counts = np.bincount(candidate.labels[boundary_classified], minlength=7)
    active_counts = np.bincount(candidate.labels[boundary_classified & active], minlength=7)
    by_label = {
        name: {'classified': int(resolved_counts[label]), 'boundary_classified': int(boundary_counts[label]),
               'boundary_classified_with_positive_weight': int(active_counts[label])}
        for name, label in MODULES.items()
    }
    return _with_reduction(before, after) | {'invariants': counters, 'classified_by_label': by_label}


def _with_reduction(before, after):
    before_u, after_u = before['boundary_unknown_pixels'], after['boundary_unknown_pixels']
    visible_before, visible_after = before['visible_unknown_pixels'], after['visible_unknown_pixels']
    return {
        'baseline': before, 'candidate': after,
        'boundary_unknown_reduction': _ratio(before_u - after_u, before_u),
        'visible_unknown_reduction': _ratio(visible_before - visible_after, visible_before),
    }


def _summarize(rows):
    if not rows:
        return {'images': 0, 'boundary_unknown_reduction': None}

    def sum_counts(values):
        return {key: sum(group[key] for group in values) for key in values[0]}

    before, after = (sum_counts([row[side] for row in rows]) for side in ('baseline', 'candidate'))
    reductions = [row['boundary_unknown_reduction'] for row in rows if row['boundary_unknown_reduction'] is not None]
    return _with_reduction(before, after) | {
        'images': len(rows), 'images_with_boundary_support': len(reductions),
        'median_image_boundary_unknown_reduction': median(reductions) if reductions else None,
        'invariants': sum_counts([row['invariants'] for row in rows]),
        'classified_by_label': {
            name: sum_counts([row['classified_by_label'][name] for row in rows]) for name in MODULES
        },
    }


def _structural_failures(rows, totals):
    failures = []
    if totals['boundary_unknown_reduction'] is None:
        failures.append({'check': 'no_fixed_boundary_support'})
    elif totals['boundary_unknown_reduction'] <= 0:
        failures.append({'check': 'fixed_boundary_unknown_pixels_did_not_decrease'})
    for row in rows:
        for section, names in ZERO_COUNTS.items():
            for name in names:
                pixels = row[section][name]
                if pixels:
                    failures.append({'id': row['id'], 'check': name, 'pixels': pixels})
    return failures


def compare_boundaries(manifest, baseline, candidate, *, output=None):
    """Compare component-guided with contour-guided on all eligible frozen cases."""
    manifest, baseline, candidate = (Path(path).resolve() for path in (manifest, baseline, candidate))
    if baseline == candidate:
        raise ValueError('Baseline and candidate must be distinct prediction folders')
    manifest_sha = _sha(manifest)
    items = json.load(_verified_artifact(manifest, manifest_sha))['items']
    if len({item['id'] for item in items}) != len(items):
        raise ValueError('Duplicate frozen dataset IDs')
    eligible = [item for item in items if item['status'] == 'eligible']
    if not eligible:
        raise ValueError('No eligible frozen cases')
    inputs = [manifest, REGIONS, *(Path(item['path']) for item in items)]
    if output is not None:
        target = Path(output)
        _check_output(target, {baseline, candidate}, inputs)
        if target.exists() and json.loads(target.read_text(encoding='utf-8')).get('protocol') != PROTOCOL:
            raise ValueError(f'Existing output is not a {PROTOCOL} report: {target}')

    exposed_groups = {item['group_id'] for item in eligible if item['sha256'] == EXPOSED_SHA256 and item.get('group_id')}
    rows = []
    exposed_regressions = []
    for item in eligible:
        source = Path(item['path']).resolve()
        if _sha(source) != item['sha256']:
            raise ValueError(f'{source} differs from the frozen source hash')
        rgb, alpha, _ = _read_source(source)
        shape = rgb.shape[:2]
        del rgb
        if shape != (item['height'], item['width']):
            raise ValueError(f'{source} differs from the frozen EXIF-oriented size')
        visible = np.ones(shape, dtype=bool) if alpha is None else alpha != 0
        old_folder, old_input = _checked_prediction(baseline, item, shape, inputs)
        new_folder, new_input = _checked_prediction(candidate, item, shape, inputs)
        _match_inputs(item['id'], old_input, new_input)
        before = _load_prediction(old_folder, old_input, shape, check_boundary=False)
        after = _load_prediction(new_folder, new_input, shape, check_boundary=True)
        radius, boundary = _boundary_scope(before, visible)
        modules = new_input['settings']['modules']
        exposed = item['sha256'] == EXPOSED_SHA256 or item.get('group_id') in exposed_groups
        result = {
            'id': item['id'], 'source_sha256': item['sha256'], 'size': [shape[1], shape[0]],
            'split': item['split'], 'group_id': item.get('group_id'), 'exposed': exposed,
            'visible_pixels': int(visible.sum()), 'boundary_radius_px': radius,
            'inputs': {'baseline': old_input, 'candidate': new_input},
        }
        rows.append(result | _pair_counts(before, after, visible, boundary, modules))
        if item['sha256'] == EXPOSED_SHA256:
            regions = json.loads(REGIONS.read_text(encoding='utf-8'))['regions']
            spec = next(region for region in regions if region['id'] == EXPOSED_REGION)
            box = _rectangle(spec['xyxy_norm'], result['size'])
            x0, y0, x1, y1 = box
            roi = np.s_[y0:y1, x0:x1]
            exposed_regressions.append({
                'id': item['id'], 'region': EXPOSED_REGION, 'bbox_xyxy': list(box), 'exposed': True,
                **_with_reduction(_side_counts(_crop(before, roi), visible[roi], boundary[roi]),
                                  _side_counts(_crop(after, roi), visible[roi], boundary[roi])),
            })

    totals = _summarize(rows)
    unexposed_holdout = [row for row in rows if row['split'] == 'holdout' and not row['exposed']]
    failures = _structural_failures(rows, totals)
    result = {
        'protocol': PROTOCOL, 'manifest': {'path': str(manifest), 'sha256': manifest_sha},
        'metric_definitions': {
            'fixed_boundary': {
                'unit': 'EXIF-oriented original pixels', 'denominator': 'baseline unknown pixels in this mask',
                'radius_px': 'max(3, round(12 * min(height, width) / 2048))',
                'distance': 'Euclidean distances between pixel centres',
                'required_neighbor_classes': 2, 'neighbor_label_ids': NORMAL_LABELS,
                'excluded_pixels': ['fully transparent', 'baseline confirmed objects', 'baseline suspected objects',
                                    'within the same radius of baseline visible eye or mouth labels'],
                'meaning': 'Structural unknown burden. The geometry uses baseline labels and no manual gold labels.',
            },
            'active_weight': 'strictly positive float32 weight.npy on the original grid',
            'suspected_object_weight_regression': 'baseline suspected-object pixels activating from W=0 to W>0',
            'visible': 'source alpha > 0 (or an image with no alpha)',
        },
        'structural_check': {'status': 'failed' if failures else 'passed', 'failures': failures},
        'quality': {'status': 'unassessed', 'reason': 'no independent semantic reference scored',
                    'excluded_exposed_case_ids': [row['id'] for row in rows if row['exposed']]},
        'all_cases': totals, 'unexposed_holdout_descriptive': _summarize(unexposed_holdout),
        'exposed_regressions': exposed_regressions, 'cases': rows,
    }
    if output is not None:
        _assert_inputs_safe([target, target.with_suffix(target.suffix + '.tmp')], inputs)
        target.parent.mkdir(parents=True, exist_ok=True)
        _json(target, result)
    return result


def _crop(prediction, roi):
    return Prediction(**{name: pixels[roi] for name, pixels in vars(prediction).items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = compare_boundaries(args.manifest, args.baseline, args.candidate, output=args.out)
    totals = result['all_cases']
    before, after = (totals[side]['boundary_unknown_pixels'] for side in ('baseline', 'candidate'))
    print(f"{totals['images']} images, fixed boundary unknown pixels {before:,} -> {after:,}, "
          f"structural check {result['structural_check']['status']}, semantic quality unassessed")
    return int(result['structural_check']['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
