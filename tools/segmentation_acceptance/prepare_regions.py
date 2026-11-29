"""Build a local ROI reviewer and apply the owner's exported corrections."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import shutil
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from gpt_animeimage_denoise.fusion_evaluation import COLORS, NAMES, _validate_review_document, apply_review_runs
from gpt_animeimage_denoise.pipeline import _case_folder, _json, _sha


LABELS = (*NAMES, 'external_objects')
LABEL_IDS = {str(index): name for index, name in enumerate(LABELS)} | {
    '255': 'ignore_ambiguous_reference',
}
LABEL_VALUES = frozenset(map(int, LABEL_IDS))
STATIC = Path(__file__).with_name('review_web')
APPROVAL_FILENAME = 'review-approval.json'
REVIEW_PROTOCOL = 'curated-roi-v1'
COUNTS = {'tune': 12, 'holdout': 12}
REQUIRED = {'skin', 'face', 'hair', 'eyes', 'mouth', 'outfit', 'external-objects', 'keep-line'}


@contextmanager
def _new_directory(path: Path, protected: list[Path]):
    path = path.absolute()
    root = path.resolve()
    for source in protected:
        if root.is_relative_to(source.resolve()):
            raise ValueError(f'Output cannot be inside protected input: {source}')
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Choose a new output directory: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{path.name}-', dir=path.parent) as temporary:
        stage = Path(temporary) / path.name
        stage.mkdir()
        yield stage
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Output already exists: {path}')
        stage.rename(path)


def _json_value(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write_map(folder: Path, case: dict, field: str, array: np.ndarray):
    path = folder / Path(case[field]).name
    Image.fromarray(array).save(path)
    case[f'{field}_sha256'] = _sha(path)


def _draft_map(root: Path, case: dict, field: str, values: frozenset[int]):
    path = root / case[field]
    if _sha(path) != case[f'{field}_sha256']:
        raise ValueError(f'Draft changed since the review was prepared: {path}')
    with Image.open(path) as image:
        if image.mode != 'L' or list(image.size) != case['size']:
            raise ValueError(f'Invalid draft mask: {path}')
        data = np.array(image)
    if not np.isin(data, list(values)).all():
        raise ValueError(f'Unexpected pixel values: {path}')
    return data


def _visible_source(source: Path) -> Image.Image:
    with Image.open(source) as stored:
        oriented = ImageOps.exif_transpose(stored).convert('RGBA')
    white = Image.new('RGBA', oriented.size, 'white')
    white.alpha_composite(oriented)
    return white.convert('RGB')


def _read_baseline(folder: Path, size: tuple[int, int], source_sha256: str):
    report = _json_value(folder / 'report.json')
    if (report.get('status') != 'complete' or report.get('profile') != 'fusion'
            or report.get('source_sha256') != source_sha256
            or report.get('parameters', {}).get('policy', {}).get('unknown_resolution') != 'edge-guided'
            or report.get('source_release') != '053797a'
            or report.get('edits') or report.get('sam_records')):
        raise ValueError(f'Expected unchanged 053797a fusion baseline: {folder}')
    hashes = report.get('output_hashes', {})
    inputs = ('person_labels.png', 'objects.png', 'unknown.png')
    arrays = []
    for name in inputs:
        path = folder / name
        if _sha(path) != hashes.get(name):
            raise ValueError(f'Baseline mask identity differs: {path}')
        with Image.open(path) as image:
            if image.size != size or image.mode != 'L':
                raise ValueError(f'Misaligned baseline mask: {path}')
            arrays.append(np.array(image))
    labels, objects, unknown = arrays
    if not np.isin(labels, [0, 1, 2, 3, 4, 5, 6, 255]).all():
        raise ValueError(f'Unexpected baseline label values: {folder}')
    labels[unknown != 0] = 255
    labels[objects != 0] = 7
    return labels, {name: hashes[name] for name in inputs}


def _rectangle(points, size):
    if (len(points) != 4 or not all(type(value) in (int, float) for value in points)
            or not (0 <= points[0] < points[2] <= 1 and 0 <= points[1] < points[3] <= 1)):
        raise ValueError(f'Invalid normalized rectangle: {points}')
    x0, y0, x1, y1 = (round(value * size[index % 2]) for index, value in enumerate(points))
    if x0 == x1 or y0 == y1:
        raise ValueError(f'Empty rectangle after mapping to source pixels: {points}')
    return x0, y0, x1, y1


def _region_specs(inventory, specifications):
    items = {Path(item['path']).name: item for item in inventory['items']}
    if len(items) != len(inventory['items']):
        raise ValueError('Dataset source filenames must be unique for the curated coordinates')
    counts, tags, boxes = Counter(), set(), {}
    ids = set()
    for spec in specifications:
        item = items.get(spec['source_file'])
        if item is None or item['status'] != 'eligible' or item['split'] != spec['split']:
            raise ValueError(f"Region differs from frozen eligibility or split: {spec['id']}")
        if spec['id'] in ids or _case_folder(Path.cwd(), spec['id']).name != spec['id']:
            raise ValueError(f"Invalid or duplicate region id: {spec['id']}")
        ids.add(spec['id'])
        size = item['width'], item['height']
        x0, y0, x1, y1 = box = _rectangle(spec['xyxy_norm'], size)
        previous = boxes.setdefault(item['id'], [])
        if any(x0 < a1 and x1 > a0 and y0 < b1 and y1 > b0 for a0, b0, a1, b1 in previous):
            raise ValueError(f"Overlapping regions have conflicting edits: {spec['id']}")
        previous.append(box)
        counts[item['split']] += 1
        if item['split'] == 'holdout':
            tags.update(spec['tags'])
        yield spec, item, box
    if counts != COUNTS or not REQUIRED.issubset(tags):
        raise ValueError(f'Expected 12 regions per split and holdout coverage {sorted(REQUIRED)}')


def _pixel_points(points, size, box):
    x0, y0, x1, y1 = box
    result = []
    for x, y in points:
        xi, yi = round(x * size[0]), round(y * size[1])
        if not (x0 <= xi < x1 and y0 <= yi < y1):
            raise ValueError('Manual prelabel point is outside its region')
        result.append((xi - x0, yi - y0))
    return result


def _initial_arrays(spec, baseline, box):
    x0, y0, x1, y1 = box
    size = baseline.shape[1], baseline.shape[0]
    labels = Image.fromarray(baseline[y0:y1, x0:x1])
    labeled = ImageDraw.Draw(labels)
    for seed in spec.get('label_polygons', []):
        if seed['label'] not in LABEL_VALUES:
            raise ValueError('Unknown manual prelabel')
        polygon = _pixel_points(seed['points'], size, box)
        labeled.polygon(polygon, fill=seed['label'])
    keep = Image.new('L', labels.size)
    for proposal in spec.get('keep_lines', []):
        line = _pixel_points(proposal['points'], size, box)
        width = max(1, round(min(size) * proposal.get('width_norm', .001)))
        ImageDraw.Draw(keep).line(line, fill=255, width=width, joint='curve')
    return np.array(labels), np.array(keep)


def _pack_arrays(labels, keep):
    raw = labels.tobytes() + keep.tobytes()
    return base64.b64encode(gzip.compress(raw, mtime=0)).decode('ascii')


def build_review(manifest: Path, baseline: Path, regions: Path, out: Path):
    manifest_hash = _sha(manifest)
    inventory = _json_value(manifest)
    chosen = list(_region_specs(inventory, _json_value(regions)['regions']))
    order = {spec['id']: index for index, (spec, _, _) in enumerate(chosen)}
    protected = [baseline, manifest, regions, *(Path(item['path']).parent for _, item, _ in chosen)]
    with _new_directory(out, protected) as stage:
        crop_dir = stage / 'crops'
        crop_dir.mkdir()
        cases, crops = {}, []
        by_case = {}
        for spec, item, box in chosen:
            by_case.setdefault(item['id'], []).append((spec, item, box))
        for case_id, selections in by_case.items():
            item = selections[0][1]
            source = Path(item['path']).resolve()
            if _sha(source) != item['sha256']:
                raise ValueError(f'Source differs from the frozen manifest: {source}')
            original = _visible_source(source)
            if list(original.size) != [item['width'], item['height']]:
                raise ValueError(f'Source size differs from the frozen manifest: {source}')
            labels, mask_hashes = _read_baseline(_case_folder(baseline.resolve(), case_id), original.size,
                                                  item['sha256'])
            draft = np.full(labels.shape, 255, np.uint8)
            keep = np.zeros(labels.shape, np.uint8)
            folder = _case_folder(stage / 'cases', case_id)
            folder.mkdir(parents=True)
            relative = folder.relative_to(stage)
            context = original.copy()
            context.thumbnail((420, 420), Image.Resampling.LANCZOS)
            context.save(folder / 'context.jpg', quality=87)
            case = {'id': case_id, 'split': item['split'], 'group_id': item['group_id'],
                    'source': str(source), 'source_sha256': item['sha256'], 'size': list(original.size),
                    'reference_labels': (relative / 'reference_labels.png').as_posix(),
                    'keep_original_mask': (relative / 'keep_original_mask.png').as_posix(),
                    'prelabel_available': True, 'approved': False, 'approval_note': '',
                    'baseline_mask_sha256': mask_hashes, 'rois': []}
            for spec, _, box in selections:
                x0, y0, x1, y1 = box
                selected, lines = _initial_arrays(spec, labels, box)
                draft[y0:y1, x0:x1] = selected
                keep[y0:y1, x0:x1] = lines
                filename = f"{spec['id']}.png"
                original.crop(box).save(crop_dir / filename)
                roi = {'id': spec['id'], 'name': spec.get('name', spec['id']), 'xyxy': list(box),
                       'tags': spec['tags'], 'note': spec['note'], 'restoration_judgment': 'pending',
                       'texture_kind': 'unclassified'}
                case['rois'].append(roi)
                crops.append(dict(roi, title=spec['title'], case_id=case_id, split=item['split'],
                                  source_file=source.name, source_size=list(original.size),
                                  context=(relative / 'context.jpg').as_posix(), original=f'crops/{filename}',
                                  data=_pack_arrays(selected, lines)))
            _write_map(folder, case, 'reference_labels', draft)
            _write_map(folder, case, 'keep_original_mask', keep)
            cases[case_id] = case
        document = {'schema_version': 1, 'review_protocol': REVIEW_PROTOCOL,
                    'source_manifest': str(manifest.resolve()),
                    'source_manifest_sha256': manifest_hash, 'region_spec_sha256': _sha(regions),
                    'label_ids': LABEL_IDS, 'cases': list(cases.values()), 'approval_required': True,
                    'prediction_unknown_counts_as_error': True}
        _validate_review_document(document)
        review_manifest = stage / 'review_manifest.json'
        _json(review_manifest, document)
        browser_data = {'manifest_sha256': _sha(review_manifest), 'colors': COLORS.tolist(),
                        'regions': sorted(crops, key=lambda crop: order[crop['id']])}
        (stage / 'review-data.js').write_text('window.GAID_REVIEW = ' + json.dumps(browser_data) + ';\n',
                                              encoding='utf-8')
        for asset in STATIC.iterdir():
            if asset.is_file():
                shutil.copyfile(asset, stage / asset.name)
    return out / 'index.html'


def apply_approval(review: Path, approval: Path, out: Path):
    review_manifest = review / 'review_manifest.json'
    draft_bytes = review_manifest.read_bytes()
    draft_hash = hashlib.sha256(draft_bytes).hexdigest()
    document = json.loads(draft_bytes)
    approval_bytes = approval.read_bytes()
    response = json.loads(approval_bytes)
    if (document.get('review_protocol') != REVIEW_PROTOCOL or response.get('schema_version') != 1
            or response.get('approved') is not True or response.get('manifest_sha256') != draft_hash):
        raise ValueError('Expected the finalized review export for this exact draft')
    _validate_review_document(document)
    input_rois = {roi['id'] for case in document['cases'] for roi in case['rois']}
    decisions = response.get('regions', {})
    if not isinstance(decisions, dict) or set(decisions) != input_rois:
        raise ValueError('Approval must cover every region exactly once')
    for region_id, decision in decisions.items():
        if not isinstance(decision, dict) or decision.get('confirmed') is not True:
            raise ValueError(f'Region has no explicit approval: {region_id}')
    protected = [review, approval, Path(document['source_manifest']),
                 *(Path(case['source']).parent for case in document['cases'])]
    with _new_directory(out, protected) as stage:
        for case in document['cases']:
            if case['approved'] is not False or _sha(case['source']) != case['source_sha256']:
                raise ValueError(f"Draft approval or source identity changed: {case['id']}")
            labels = _draft_map(review, case, 'reference_labels', LABEL_VALUES)
            keep = _draft_map(review, case, 'keep_original_mask', frozenset({0, 255}))
            has_reference = False
            for roi in case['rois']:
                x0, y0, x1, y1 = roi['xyxy']
                decision = decisions[roi['id']]
                region = np.s_[y0:y1, x0:x1]
                labels[region] = apply_review_runs(labels[region].copy(), decision.get('labels'), LABEL_VALUES)
                keep[region] = apply_review_runs(keep[region].copy(), decision.get('keep'), frozenset({0, 255}))
                has_reference |= bool(np.any(labels[region] != 255))
            if not has_reference:
                raise ValueError(f"No scored pixels in approved case: {case['id']}")
            folder = _case_folder(stage / 'cases', case['id'])
            folder.mkdir(parents=True)
            _write_map(folder, case, 'reference_labels', labels)
            _write_map(folder, case, 'keep_original_mask', keep)
            case['approved'] = True
            case['approval_note'] = 'All included regions were explicitly confirmed in the local review export.'
        document['draft_review_manifest'] = str(review_manifest.resolve())
        document['draft_review_manifest_sha256'] = draft_hash
        document['approval_export'] = APPROVAL_FILENAME
        document['approval_export_sha256'] = hashlib.sha256(approval_bytes).hexdigest()
        (stage / APPROVAL_FILENAME).write_bytes(approval_bytes)
        _json(stage / 'review_manifest.json', document)
    return out / 'review_manifest.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    build = modes.add_parser('build', help='prepare an unapproved review from the frozen baseline')
    for option in ('manifest', 'baseline', 'regions', 'out'):
        build.add_argument(f'--{option}', type=Path, required=True)
    apply = modes.add_parser('apply', help=f'apply a completed {APPROVAL_FILENAME} to a fresh output folder')
    for option in ('review', 'approval', 'out'):
        apply.add_argument(f'--{option}', type=Path, required=True)
    args = vars(parser.parse_args())
    mode = args.pop('mode')
    try:
        result = build_review(**args) if mode == 'build' else apply_approval(**args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'{error}\n')
    print(result.resolve())


if __name__ == '__main__':
    main()
