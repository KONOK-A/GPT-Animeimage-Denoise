"""Compare two unedited fusion runs without re-running segmentation or denoising."""
from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label

from .editor import DEFAULT_MODULES, MODULES
from .fusion_evaluation import (
    _read_reviewed_labels, _validate_review_document, aggregate_metrics, apply_review_runs, segmentation_metrics,
)
from .pipeline import _assert_inputs_safe, _case_folder, _json, _read_source, _sha

MAP_FILES = ('person_labels.png', 'objects.png', 'unknown.png', 'suspected_objects.png',
             'protected.png', 'weight.npy')
ANCHORS = ('blue-skirt', 'white-blouse', 'basket')
REVIEW_PROTOCOL = 'curated-roi-v1'
REVIEW_COUNTS = {'tune': 12, 'holdout': 12}
HOLDOUT_TAGS = {*DEFAULT_MODULES, 'eyes', 'mouth', 'outfit', 'external-objects', 'keep-line'}
GOLD_LABEL_IDS = (*range(8), 255)
SYMPTOMS = ('raw_components', 'groups', 'focus_groups', 'thin_unknown_components',
            'unknown_pixels', 'unknown_fraction', 'focus_pixels', 'suspected_object_pixels',
            'object_pixels', 'active_pixels', 'protected_active_pixels')
CONNECTED_8 = np.ones((3, 3), dtype=bool)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _gate(failures, pending=()):
    return {'status': 'failed' if failures else 'pending' if pending else 'passed',
            'failures': list(failures), 'pending': list(pending)}


def _verified_artifact(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Prediction artifact hash differs: {path}')
    return io.BytesIO(data)


def _read_map(path, shape, *, binary=False, digest=None):
    with Image.open(path if digest is None else _verified_artifact(path, digest)) as image:
        values = np.asarray(image)
    if values.shape != shape or values.dtype not in (np.uint8, np.bool_):
        raise ValueError(f'{path} must use the original HxW grid and single-channel 8-bit values')
    if binary and values.dtype != np.bool_ and ((values != 0) & (values != 255)).any():
        raise ValueError(f'{path} must be a binary 0/255 mask')
    return values > 0 if binary else values


def _thin_unknown_components(unknown):
    components, count = label(unknown, structure=CONNECTED_8)
    if not count:
        return 0
    distance = distance_transform_edt(np.pad(unknown, 1))[1:-1, 1:-1]
    thick = np.unique(components[distance > 2.0]).size
    return count - int(thick)


def _checked_prediction(root, item, shape, inputs):
    folder = _case_folder(root, item['id'])
    path = folder / 'report.json'
    inputs.append(path)
    if path.resolve().parent != folder:
        raise ValueError(f'{path} must remain within the case folder')
    report_bytes = path.read_bytes()
    report = json.loads(report_bytes)
    if report.get('status') != 'complete' or report.get('profile') != 'fusion':
        raise ValueError(f'{path} must report a complete fusion prediction')
    if report.get('edits') != {} or any(
            record.get('manual') or record.get('origin') == 'manual' or record.get('prompt_source') == 'manual'
            for record in report.get('sam_records', [])):
        raise ValueError(f'{path} must use unedited fusion predictions')
    if report.get('source_sha256') != item['sha256'] or report.get('id') != item['id']:
        raise ValueError(f'{path} differs from the frozen source identity')
    if report.get('size') != [shape[1], shape[0]]:
        raise ValueError(f'{path} differs from the original grid')
    parameters = report.get('parameters', {})
    models = parameters.get('models')
    if not isinstance(models, str) or not models.strip() or parameters.get('profile', 'fusion') != 'fusion':
        raise ValueError(f'{path} lacks a fusion model signature')
    provenance = report.get('provenance') or {}
    if (provenance.get('grid', 'EXIF-oriented-original') != 'EXIF-oriented-original'
            or provenance.get('input_shape', [*shape, 3]) != [*shape, 3]
            or provenance.get('signature', models) != models):
        raise ValueError(f'{path} has incompatible original-grid/model provenance')
    hashes = report.get('output_hashes')
    if not isinstance(hashes, dict) or not set(MAP_FILES).issubset(hashes):
        raise ValueError(f'{path} lacks hashes for required prediction artifacts')
    for name, expected in hashes.items():
        if name in ('', '.', '..', 'report.json') or any(char in name for char in '/\\:*?"<>|'):
            raise ValueError(f'{path} has an invalid artifact name')
        artifact = folder / name
        if (not _is_sha256(expected)
                or not artifact.is_file() or artifact.resolve().parent != folder
                or (name not in MAP_FILES and _sha(artifact) != expected)):
            raise ValueError(f'Prediction artifact hash differs: {artifact}')
        inputs.append(artifact)
    settings = parameters.get('settings', report.get('settings', {}))
    group_settings = {'modules': settings.get('modules', list(DEFAULT_MODULES)),
                      'part_strengths': settings.get('part_strengths', {}),
                      'strength': settings.get('strength', parameters.get('strength', 1.0))}
    modules = group_settings['modules']
    if (not isinstance(modules, list) or any(module not in MODULES for module in modules)
            or len(set(modules)) != len(modules)):
        raise ValueError(f'{path} has invalid module settings')
    selected = set(modules)
    strengths = group_settings['part_strengths']
    if not isinstance(strengths, dict) or any(part not in MODULES for part in strengths):
        raise ValueError(f'{path} has invalid part strengths')
    values = [group_settings['strength'], *strengths.values()]
    if any(type(value) not in (int, float) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError(f'{path} has invalid strengths')
    group_settings['modules'] = [name for name in MODULES if name in selected]
    structure = parameters.get('structure_protection', .2)
    evidence_header_sha = report.get('evidence_header_sha256')
    evidence_header_verified = False
    if evidence_header_sha is not None:
        header_name = 'model_evidence.json'
        if not _is_sha256(evidence_header_sha) or hashes.get(header_name) != evidence_header_sha:
            raise ValueError(f'{path} lacks the hashed model evidence header')
        header = json.load(_verified_artifact(folder / header_name, evidence_header_sha))
        arrays = header.get('arrays')
        if (header.get('grid') != [*shape, 3] or header.get('signature') != models
                or header.get('provenance') != provenance or not isinstance(arrays, dict) or not arrays
                or not all(_is_sha256(value) for value in arrays.values())):
            raise ValueError(f'{path} has inconsistent model evidence header')
        evidence_header_verified = True
    identity = {'report': str(path), 'report_sha256': hashlib.sha256(report_bytes).hexdigest(),
                'fingerprint': report.get('fingerprint'), 'artifact_kind': report.get('artifact_kind'),
                'device': parameters.get('device'), 'parameter_strength': parameters.get('strength'),
                'evidence_header_sha256': evidence_header_sha, 'evidence_header_verified': evidence_header_verified,
                'output_hashes': hashes,
                'models': models, 'provenance': provenance, 'settings': group_settings,
                'implementation': parameters.get('implementation'), 'policy': parameters.get('policy'),
                'structure_protection': settings.get('structure_protection', structure),
                'parameter_structure_protection': parameters.get('structure_protection')}
    return folder, identity


def _release_configuration(old, new):
    from .fusion import COMPONENT_SOURCE_CODES, DEFAULT_POLICY
    from .fusion_pipeline import DEFAULT_STRUCTURE_PROTECTION, OUTPUT_FILES

    reasons = []
    default_settings = {'modules': list(DEFAULT_MODULES), 'part_strengths': {}, 'strength': 1.0}
    for identity in (old, new):
        if (identity['settings'] != default_settings or identity['parameter_strength'] != 1
                or identity['structure_protection'] != DEFAULT_STRUCTURE_PROTECTION
                or identity['parameter_structure_protection'] != DEFAULT_STRUCTURE_PROTECTION):
            reasons.append('nondefault_weight_settings')
            break
    if not old['device'] or old['device'] != new['device']:
        reasons.append('different_devices_or_missing_device')
    # A later change to the application default must not move the release baseline.
    baseline_codes = {name: code for name, code in DEFAULT_POLICY['source_codes'].items()
                      if name not in COMPONENT_SOURCE_CODES}
    old_policy = dict(DEFAULT_POLICY, unknown_resolution='edge-guided', source_codes=baseline_codes)
    new_policy = dict(old_policy, unknown_resolution='component-guided',
                      source_codes={**baseline_codes, **COMPONENT_SOURCE_CODES})
    if old['policy'] != old_policy or new['policy'] != new_policy:
        reasons.append('expected_default_edge_guided_vs_component_guided_policies')
    evidence = old['provenance']
    if (evidence != new['provenance'] or evidence.get('grid') != 'EXIF-oriented-original'
            or not evidence.get('input_shape') or evidence.get('signature') != old['models']
            or not _is_sha256(old['models']) or not evidence.get('device')
            or not isinstance(evidence.get('model_hashes'), dict) or not evidence['model_hashes']
            or not all(_is_sha256(value) for value in evidence['model_hashes'].values())):
        reasons.append('missing_or_different_original_grid_model_evidence')
    native = all(set(OUTPUT_FILES).issubset(identity['output_hashes']) for identity in (old, new))
    if not native:
        if (not all(identity['evidence_header_verified'] for identity in (old, new))
                or old['evidence_header_sha256'] != new['evidence_header_sha256']):
            reasons.append('missing_or_different_workbench_evidence_header')
    return reasons


def _verified_review_release(path, document, inputs):
    proof_fields = ('draft_review_manifest', 'draft_review_manifest_sha256',
                    'approval_export', 'approval_export_sha256')
    if (document.get('review_protocol') != REVIEW_PROTOCOL
            or not all(document.get(field) for field in proof_fields)):
        return None
    draft_path = path.parent / document['draft_review_manifest']
    approval_path = path.parent / document['approval_export']
    inputs.extend([draft_path, approval_path])
    draft = json.load(_verified_artifact(draft_path, document['draft_review_manifest_sha256']))
    approval = json.load(_verified_artifact(approval_path, document['approval_export_sha256']))
    if (draft.get('review_protocol') != REVIEW_PROTOCOL
            or draft['source_manifest_sha256'] != document['source_manifest_sha256']):
        raise ValueError('Curated approval must be bound to the exact reviewed dataset draft')
    _validate_review_document(draft)
    before = {case['id']: case for case in draft['cases']}
    after = {case['id']: case for case in document['cases']}
    if before.keys() != after.keys():
        raise ValueError('Approved case list differs from frozen draft')
    counts = Counter()
    roi_ids = set()
    holdout_tags = set()
    fields = ('source', 'source_sha256', 'split', 'group_id', 'size', 'reference_labels', 'keep_original_mask',
              'baseline_mask_sha256', 'rois')
    for case_id, draft_case in before.items():
        approved = after[case_id]
        if (draft_case.get('approved') is not False or approved.get('approved') is not True
                or any(draft_case.get(key) != approved.get(key) for key in fields)):
            raise ValueError(f'Approved case or ROI metadata differs from frozen draft: {case_id}')
        for roi in draft_case['rois']:
            roi_id = roi.get('id')
            if not isinstance(roi_id, str) or not roi_id or roi_id in roi_ids:
                raise ValueError('Frozen draft requires unique ROI IDs')
            roi_ids.add(roi_id)
            counts[draft_case['split']] += 1
            if draft_case['split'] == 'holdout':
                holdout_tags.update(roi.get('tags', []))
        for field in ('reference_labels', 'keep_original_mask'):
            if field not in draft_case or not _is_sha256(draft_case.get(field + '_sha256')):
                raise ValueError(f'Frozen draft lacks provenance for {field}: {case_id}')
            inputs.append(draft_path.parent / draft_case[field])
    if counts != REVIEW_COUNTS or not HOLDOUT_TAGS.issubset(holdout_tags):
        raise ValueError('Frozen draft requires 12 ROIs per split and all holdout coverage tags')
    decisions = approval.get('regions')
    if (approval.get('schema_version') != 1 or approval.get('approved') is not True
            or approval.get('manifest_sha256') != document['draft_review_manifest_sha256']
            or not isinstance(decisions, dict) or decisions.keys() != roi_ids
            or any(not isinstance(decision, dict) or decision.get('confirmed') is not True
                   for decision in decisions.values())):
        raise ValueError('Curated approval export must explicitly confirm every frozen ROI')
    trace = {'draft_review_manifest': str(draft_path.resolve()),
             'draft_review_manifest_sha256': document['draft_review_manifest_sha256'],
             'approval_export': str(approval_path.resolve()), 'approval_export_sha256': document['approval_export_sha256'],
             'roi_counts': dict(counts)}
    return draft_path, before, decisions, trace


def _check_output(target, input_roots, inputs):
    targets = [target, target.with_suffix(target.suffix + '.tmp')]
    for path in targets:
        if any(path.absolute().is_relative_to(root) or path.resolve().is_relative_to(root) for root in input_roots):
            raise ValueError('Output would overwrite an input or be located inside a prediction or review tree')
    if any(path.exists() for path in targets):
        inputs.extend(path for root in input_roots for path in root.rglob('*') if path.is_file())
    _assert_inputs_safe(targets, inputs)


def _verify_approved_pixels(proof, case, gold):
    draft_path, before, decisions, _ = proof
    draft_case = before[case['id']]
    labels, _, keep, trace = gold
    if trace['missing_approval_hashes'] or keep is None:
        raise ValueError(f"Curated approval lacks hashes for labeled/keep-original masks: {case['id']}")
    for field, new, allowed in (('reference_labels', labels, GOLD_LABEL_IDS),
                                ('keep_original_mask', keep.astype(np.uint8) * 255, (0, 255))):
        path = draft_path.parent / draft_case[field]
        old = _read_map(path, labels.shape, digest=draft_case[field + '_sha256']).copy()
        decision_field = 'labels' if field == 'reference_labels' else 'keep'
        for roi in draft_case['rois']:
            x0, y0, x1, y1 = roi['xyxy']
            region = np.s_[y0:y1, x0:x1]
            old[region] = apply_review_runs(old[region].copy(), decisions[roi['id']].get(decision_field), allowed)
        if not np.array_equal(old, new):
            raise ValueError(f'Approved {field} differs from the replayed approval export: {case["id"]}')


def _load_gold(review_path, case, inputs):
    path = review_path.parent / case['reference_labels']
    inputs.append(path)
    for roi in case['rois']:
        xyxy = roi['xyxy']
        if len(xyxy) != 4 or any(type(coordinate) is not int for coordinate in xyxy):
            raise ValueError('Reviewed ROI bounds must be four original-grid integer coordinates')
    digest = _sha(path)
    expected = case.get('reference_labels_sha256')
    if expected is not None and digest != expected:
        raise ValueError(f'Reviewed label hash differs: {path}')
    labels, valid = _read_reviewed_labels(review_path, case)
    if not np.isin(labels, GOLD_LABEL_IDS).all():
        raise ValueError(f'Reviewed label IDs are invalid: {path}')
    keep_path = case.get('keep_original_mask')
    keep = None
    trace = {'reference_labels': str(path), 'reference_labels_sha256': digest,
             'rois': case['rois'], 'missing_approval_hashes': []}
    if expected is None:
        trace['missing_approval_hashes'].append('reference_labels_sha256')
    if keep_path:
        path = review_path.parent / keep_path
        inputs.append(path)
        digest = _sha(path)
        expected = case.get('keep_original_mask_sha256')
        if expected is not None and digest != expected:
            raise ValueError(f'Reviewed keep-original mask hash differs: {path}')
        keep = _read_map(path, labels.shape, binary=True)
        trace.update(keep_original_mask=str(path), keep_original_mask_sha256=digest)
        if expected is None:
            trace['missing_approval_hashes'].append('keep_original_mask_sha256')
    return labels, valid, keep, trace


def _roi_anchor_names(roi):
    tags = roi.get('tags', [])
    return [name for name in ANCHORS if roi.get('name') == name or name in tags]


def _anchor_metrics(case, gold, labels, objects, active):
    reference, valid, _, _ = gold
    records = {name: {'support': 0, 'correct_pixels': 0, 'outfit_pixels': 0,
                      'active_pixels': 0, 'rois': []} for name in ANCHORS}
    basket_outfit = np.empty(0, dtype=np.intp)
    for name, row in records.items():
        target = np.zeros(reference.shape, dtype=bool)
        for roi in case['rois']:
            if name in _roi_anchor_names(roi):
                x0, y0, x1, y1 = roi['xyxy']
                target[y0:y1, x0:x1] = True
                row['rois'].append(roi.get('id', roi['name']))
        if row['rois']:
            basket = name == 'basket'
            target &= valid & (reference == (7 if basket else 6))
            correct = objects & (labels == 0) if basket else (labels == 6) & ~objects
            outfit = target & (labels == 6)
            if basket:
                basket_outfit = np.flatnonzero(outfit)
            row.update(support=int(target.sum()), correct_pixels=int((target & correct).sum()),
                       outfit_pixels=int(outfit.sum()),
                       active_pixels=int((target & active).sum()))
    return records, basket_outfit


def _quality_metrics(gold, labels, objects, active):
    reference, valid, keep, _ = gold
    metrics = segmentation_metrics(reference, labels, objects, valid, boundary_support=True)
    protected = valid & np.isin(reference, [0, 4, 5, 6, 7])
    if keep is not None:
        keep = keep & valid
        protected |= keep
    metrics.update(protected_roi_pixels=int(protected.sum()),
                   protected_roi_active_pixels=int((protected & active).sum()),
                   manual_keep_pixels=int(keep.sum()) if keep is not None else 0,
                   manual_keep_active_pixels=int((keep & active).sum()) if keep is not None else 0)
    for scope in ('protected_roi', 'manual_keep'):
        metrics[scope + '_active_rate'] = _ratio(metrics[scope + '_active_pixels'], metrics[scope + '_pixels'])
    return metrics


def _prediction_metrics(folder, identity, alpha, visible, case, gold):
    from .review_groups import build_review_groups

    shape = visible.shape
    hashes = identity['output_hashes']
    labels = _read_map(folder / 'person_labels.png', shape, digest=hashes['person_labels.png'])
    mask_files = ('unknown.png', 'objects.png', 'suspected_objects.png', 'protected.png')
    unknown, objects, suspected, protected = (
        _read_map(folder / name, shape, binary=True, digest=hashes[name]) for name in mask_files)
    if not np.isin(labels, [*range(7), 255]).all() or np.any(unknown != (labels == 255)):
        raise ValueError(f'{folder} has invalid labels or an inconsistent unknown mask')
    weight = np.load(_verified_artifact(folder / 'weight.npy', hashes['weight.npy']), allow_pickle=False)
    if (weight.shape != shape or weight.dtype != np.float32 or not np.isfinite(weight).all()
            or (weight < 0).any() or (weight > 1).any()):
        raise ValueError(f'{folder} must contain finite float32 original-grid weights in [0, 1]')
    active = weight > 0
    groups = build_review_groups(labels, objects, unknown, alpha, settings=identity['settings'],
                                 suspected_objects=suspected)
    unknown &= visible
    area = int(unknown.sum())
    result = {'input': identity, 'symptoms': {
        'raw_components': groups.component_count, 'groups': groups.group_count,
        'focus_groups': groups.focus_count, 'thin_unknown_components': _thin_unknown_components(unknown),
        'unknown_pixels': area, 'unknown_fraction': _ratio(area, int(visible.sum())),
        'focus_pixels': int(groups.focus_mask.sum()),
        'suspected_object_pixels': int((suspected & visible).sum()),
        'object_pixels': int((objects & visible).sum()), 'active_pixels': int(active.sum()),
        'protected_active_pixels': int((active & (protected | objects | unknown | ~visible)).sum()),
    }}
    basket_outfit = None
    if gold is not None:
        if case['split'] == 'holdout':
            result['quality'] = _quality_metrics(gold, labels, objects, active)
        else:
            result['anchors'], basket_outfit = _anchor_metrics(case, gold, labels, objects, active)
    return result, basket_outfit


def _summarize_symptoms(cases):
    totals = {}
    for side in ('baseline', 'candidate'):
        metrics = {}
        for metric in SYMPTOMS:
            values = [row[side]['symptoms'][metric] for row in cases if row[side]['symptoms'][metric] is not None]
            metrics[metric] = {'sum': sum(values) if values else None, 'median': median(values) if values else None,
                               'defined_images': len(values), 'undefined_images': len(cases) - len(values)}
        totals[side] = metrics
    old, new = totals['baseline'], totals['candidate']
    known = [row['focus_change_vs_baseline_raw'] for row in cases
             if row['focus_change_vs_baseline_raw'] is not None]
    paired_median = median(known) if known else None
    failures = []
    pending = [] if known else ['no_images_with_baseline_unknown']
    if paired_median is not None and paired_median < .5:
        failures.append('median_focus_reduction_below_50_percent')
    if new['raw_components']['median'] >= old['raw_components']['median']:
        failures.append('raw_component_median_did_not_decrease')
    if new['thin_unknown_components']['sum'] >= old['thin_unknown_components']['sum']:
        failures.append('thin_unknown_component_total_did_not_decrease')
    if new['protected_active_pixels']['sum']:
        failures.append('active_weight_inside_candidate_protection')
    regressions = []
    for row in cases:
        baseline, candidate = (row[side]['symptoms'] for side in ('baseline', 'candidate'))
        changes = {metric: {'baseline': baseline[metric], 'candidate': candidate[metric],
                            'increase': candidate[metric] - baseline[metric]}
                   for metric in ('raw_components', 'groups', 'focus_groups', 'thin_unknown_components',
                                  'unknown_pixels', 'focus_pixels', 'protected_active_pixels')
                   if candidate[metric] > baseline[metric]}
        if changes:
            regressions.append({'id': row['id'], 'changes': changes})
    return {**totals, 'paired_focus_reduction': {'median': paired_median, 'required_median': .5,
            'defined_images': len(known), 'zero_baseline_images': len(cases) - len(known)},
            'per_image_regressions': regressions, 'gate': _gate(failures, pending)}


def _summarize_quality(cases, pending):
    if not cases:
        return {'gate': _gate([], pending)}
    totals = {}
    for side in ('baseline', 'candidate'):
        rows = [case[side]['quality'] for case in cases]
        score = aggregate_metrics(rows)
        unsupported_boundaries = []
        defined_boundaries = []
        for name, module in score['modules'].items():
            support = sum(row['modules'][name]['gold_boundary_pixels'] for row in rows)
            module['gold_boundary_pixels'] = support
            if support:
                defined_boundaries.append(module['boundary_iou'])
            else:
                unsupported_boundaries.append(name)
        score.update(mean_boundary_iou=mean(defined_boundaries) if defined_boundaries else None,
                     unsupported_boundary_modules=unsupported_boundaries,
                     unsupported_f1_modules=[name for name, module in score['modules'].items()
                                             if not module['support']])
        for scope in ('protected_roi', 'manual_keep'):
            support = sum(row[scope + '_pixels'] for row in rows)
            active = sum(row[scope + '_active_pixels'] for row in rows)
            score[scope + '_pixels'] = support
            score[scope + '_active_pixels'] = active
            score[scope + '_active_rate'] = _ratio(active, support)
        score['zero_denominators'] = [metric for metric in ('macro_f1', 'mean_boundary_iou',
            'outfit_object_leakage', 'protected_roi_active_rate', 'manual_keep_active_rate')
            if score[metric] is None]
        totals[side] = score
    baseline, candidate = totals['baseline'], totals['candidate']
    fail = []
    for metric, greater_is_better in [('macro_f1', True), ('mean_boundary_iou', True),
                                      ('outfit_object_leakage', False),
                                      ('protected_roi_active_rate', False),
                                      ('manual_keep_active_rate', False)]:
        before, after = baseline[metric], candidate[metric]
        if before is None or after is None:
            if metric != 'manual_keep_active_rate':
                pending.append('undefined_' + metric)
        elif (after < before if greater_is_better else after > before):
            fail.append('regressed_' + metric)
    if baseline['unsupported_f1_modules']:
        pending.append('missing_reference_classes')
    if baseline['unsupported_boundary_modules']:
        pending.append('missing_reference_class_boundaries')
    return {**totals, 'gate': _gate(fail, pending)}


def _summarize_anchors(cases):
    summary = {}
    failures, pending = [], []
    for name in ANCHORS:
        rows = [row for row in cases if row['baseline']['anchors'][name]['rois']]
        totals = {}
        for side in ('baseline', 'candidate'):
            rows_on_side = [row[side]['anchors'][name] for row in rows]
            totals[side] = {key: sum(row[key] for row in rows_on_side)
                            for key in ('support', 'correct_pixels', 'outfit_pixels', 'active_pixels')}
            data = totals[side]
            data['correct_rate'] = _ratio(data['correct_pixels'], data['support'])
        summary[name] = {**totals, 'cases': [row['id'] for row in rows]}
        old, new = totals['baseline'], totals['candidate']
        if name == 'basket':
            new['new_outfit_pixels'] = sum(row['candidate']['anchors'][name]['new_outfit_pixels'] for row in rows)
        if not old['support']:
            pending.append('missing_approved_' + name)
        elif name == 'blue-skirt' and new['correct_pixels'] <= old['correct_pixels']:
            failures.append('blue_skirt_outfit_recall_did_not_improve')
        elif name == 'white-blouse' and new['correct_pixels'] <= old['correct_pixels']:
            failures.append('white_blouse_outfit_recall_did_not_improve')
        elif name == 'basket' and (new['correct_pixels'] < old['correct_pixels']
                or new['new_outfit_pixels'] or new['active_pixels'] > old['active_pixels']):
            failures.append('basket_exclusion_regressed')
    if any(row['review']['missing_approval_hashes'] for row in cases):
        pending.append('missing_anchor_approval_hashes')
    return {'anchors': summary, 'gate': _gate(failures, pending)}


def compare_fusion(manifest, baseline, candidate, *, output=None, review=None, split=None):
    """Score paired symptoms, optional approved holdout quality and tune anchors."""
    if split not in (None, 'tune', 'holdout'):
        raise ValueError('Expected an optional tune or holdout split')
    manifest = Path(manifest).resolve()
    baseline, candidate = Path(baseline).resolve(), Path(candidate).resolve()
    if baseline == candidate:
        raise ValueError('Baseline and candidate must be distinct fusion prediction folders')
    manifest_sha = _sha(manifest)
    items = json.loads(manifest.read_text(encoding='utf-8'))['items']
    inputs = [manifest, *[Path(item['path']) for item in items]]
    if len({item['id'] for item in items}) != len(items):
        raise ValueError('Duplicate frozen dataset IDs')
    eligible = [item for item in items if item['status'] == 'eligible']
    selected = {item['id'] for item in eligible if split is None or item['split'] == split}
    if not selected:
        raise ValueError('No eligible frozen cases in the requested comparison scope')
    reviewed, quality_pending = {}, []
    review_record = None
    proof = None
    input_roots = {baseline, candidate}
    if review is not None:
        review = Path(review).resolve()
        input_roots.add(review.parent)
        inputs.append(review)
        document = json.loads(review.read_text(encoding='utf-8'))
        if (Path(document['source_manifest']).resolve() != manifest
                or document['source_manifest_sha256'] != manifest_sha):
            raise ValueError('Review is not bound to the supplied frozen manifest')
        _validate_review_document(document)
        review_record = {'path': str(review), 'sha256': _sha(review)}
        proof = _verified_review_release(review, document, inputs)
        if proof is not None:
            input_roots.add(proof[0].resolve().parent)
            review_record['approval'] = proof[3]
        holdout = [case for case in document['cases'] if case['split'] == 'holdout']
        unapproved = [case['id'] for case in holdout if case.get('approved') is not True]
        review_record['unapproved_holdout_cases'] = unapproved
        if split == 'tune':
            quality_pending.append('holdout_split_not_selected')
        elif not holdout or unapproved:
            quality_pending.append('holdout_review_incomplete')
        for case in document['cases']:
            inputs.append(review.parent / case['reference_labels'])
            if case.get('keep_original_mask'):
                inputs.append(review.parent / case['keep_original_mask'])
            tune_anchor = case['split'] == 'tune' and any(_roi_anchor_names(roi) for roi in case['rois'])
            if (case['id'] in selected and case.get('approved') is True
                    and (proof is not None or tune_anchor or (case['split'] == 'holdout' and not unapproved))):
                reviewed[case['id']] = case
    else:
        quality_pending.append('approved_holdout_review_required')

    if output is not None:
        _check_output(Path(output), input_roots, inputs)
    records, configuration_issues = [], []
    for item in eligible:
        case_id = item['id']
        if case_id not in selected:
            continue
        source = Path(item['path'])
        if _sha(source) != item['sha256']:
            raise ValueError(f'{source} differs from the frozen source hash')
        rgb, alpha, _ = _read_source(source)
        shape = rgb.shape[:2]
        del rgb
        if shape != (item['height'], item['width']):
            raise ValueError(f'{source} differs from the frozen EXIF-oriented size')
        visible = np.ones(shape, dtype=bool) if alpha is None else alpha != 0
        case = reviewed.get(case_id)
        gold = None if case is None else _load_gold(review, case, inputs)
        if gold is not None and proof is not None:
            _verify_approved_pixels(proof, case, gold)
        old_folder, old_identity = _checked_prediction(baseline, item, shape, inputs)
        new_folder, new_identity = _checked_prediction(candidate, item, shape, inputs)
        if proof is not None and case is not None:
            names = ('person_labels.png', 'objects.png', 'unknown.png')
            if case.get('baseline_mask_sha256') != {name: old_identity['output_hashes'][name] for name in names}:
                raise ValueError(f'{case_id} approval prelabels were prepared from a different baseline')
        if (old_identity['models'] != new_identity['models']
                or old_identity['provenance'].get('model_hashes') != new_identity['provenance'].get('model_hashes')):
            raise ValueError(f'{case_id} baseline and candidate model identities differ')
        if (old_identity['settings'] != new_identity['settings']
                or old_identity['structure_protection'] != new_identity['structure_protection']):
            raise ValueError(f'{case_id} baseline and candidate weight settings differ')
        reasons = _release_configuration(old_identity, new_identity)
        if reasons:
            configuration_issues.append({'id': case_id, 'reasons': reasons})
        old_metrics, old_basket = _prediction_metrics(old_folder, old_identity, alpha, visible, case, gold)
        new_metrics, new_basket = _prediction_metrics(new_folder, new_identity, alpha, visible, case, gold)
        if old_basket is not None:
            new_pixels = np.setdiff1d(new_basket, old_basket, assume_unique=True)
            new_metrics['anchors']['basket']['new_outfit_pixels'] = int(new_pixels.size)
        row = {'id': case_id, 'split': item['split'], 'group_id': item.get('group_id'),
               'source': str(source.resolve()), 'source_sha256': item['sha256'],
               'size': [shape[1], shape[0]], 'visible_pixels': int(visible.sum()),
               'baseline': old_metrics, 'candidate': new_metrics}
        raw = row['baseline']['symptoms']['raw_components']
        row['focus_change_vs_baseline_raw'] = _ratio(raw - row['candidate']['symptoms']['focus_groups'], raw)
        if gold is not None:
            row['review'] = gold[3]
        records.append(row)

    symptoms = _summarize_symptoms(records)
    quality_cases = [row for row in records if 'quality' in row['baseline']]
    if any(row['review']['missing_approval_hashes'] for row in quality_cases):
        quality_pending.append('missing_holdout_approval_hashes')
    quality = _summarize_quality(quality_cases, quality_pending)
    anchors = _summarize_anchors([row for row in records if 'anchors' in row['baseline']])
    release_pending = []
    if proof is None:
        release_pending.append('verified_curated_approval_required')
    if configuration_issues:
        release_pending.append('unverified_release_configuration')
    run_identity = {(row['baseline']['input']['models'], row['baseline']['input']['device']) for row in records}
    if len(run_identity) != 1:
        release_pending.append('mixed_evaluation_models_or_devices')
    release_evidence = {'configuration_issues': configuration_issues, 'gate': _gate([], release_pending)}
    gates = {'symptoms': symptoms['gate'], 'holdout_quality': quality['gate'], 'tune_anchors': anchors['gate'],
             'release_evidence': release_evidence['gate']}
    pending = [name for name, gate in gates.items() if gate['status'] == 'pending']
    failures = [name for name, gate in gates.items() if gate['status'] == 'failed']
    if split is not None:
        pending.append('full_manifest_comparison_required')
    # A missing review keeps the promotion decision pending, even if a measured gate also failed.
    default_switch = _gate(failures, pending)
    if pending:
        default_switch['status'] = 'pending'
    result = {'schema_version': 1, 'profile': 'fusion', 'split': split or 'all',
              'manifest': {'path': str(manifest), 'sha256': manifest_sha}, 'review': review_record,
              'metric_definitions': {'thin_unknown': {'connectivity': 8, 'max_euclidean_distance_px': 2,
                                                     'fully_transparent_excluded': True},
                                     'focus_reduction_denominator': 'per-image baseline raw components',
                                     'gold_protected_class_ids': [0, 4, 5, 6, 7], 'active_weight_threshold': 0},
              'symptoms': symptoms, 'holdout_quality': quality, 'tune_anchors': anchors,
              'release_evidence': release_evidence, 'default_switch': default_switch, 'cases': records}
    if output is not None:
        target = Path(output)
        _assert_inputs_safe([target, target.with_suffix(target.suffix + '.tmp')], inputs)
        target.parent.mkdir(parents=True, exist_ok=True)
        _json(target, result)
    return result
