from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from gpt_animeimage_denoise.fusion_evaluation import load_reviewed_cases
from gpt_animeimage_denoise.pipeline import _sha
from tools.segmentation_acceptance.prepare_regions import apply_approval, build_review, REQUIRED


def _write_json(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')


def review_fixture(root):
    sources = root / 'source images'
    sources.mkdir()
    baseline = root / 'baseline'
    items, specs = [], []
    for split in ['tune', 'holdout']:
        name = f'{split}.png'
        source = sources / name
        Image.new('RGB', (32, 32), '#aaaacd' if split == 'tune' else '#a8a9ce').save(source)
        case_id = 'case-' + split
        items.append({'id': case_id, 'group_id': 'group-' + split, 'path': str(source),
                      'sha256': _sha(source), 'status': 'eligible', 'split': split,
                      'width': 32, 'height': 32})
        folder = baseline / case_id
        folder.mkdir(parents=True)
        mask = np.zeros((32, 32), np.uint8)
        mask[2, 1] = 255
        mask[2, 2] = 255
        Image.new('L', (32, 32), 6).save(folder / 'person_labels.png')
        Image.fromarray(mask).save(folder / 'unknown.png')
        mask[2, 1] = 0
        Image.fromarray(mask).save(folder / 'objects.png')
        _write_json(folder / 'report.json', {'status': 'complete', 'profile': 'fusion',
                   'source_sha256': _sha(source), 'source_release': '053797a',
                   'parameters': {'policy': {'unknown_resolution': 'edge-guided'}},
                   'output_hashes': {path.name: _sha(path) for path in folder.glob('*.png')}})
        for n in range(12):
            x, y = n % 4 * .25, n // 4 * .25
            specs.append({'id': f'{split}-{n}', 'title': f'{split} {n}', 'note': '测试裁片',
                          'source_file': name, 'split': split, 'tags': sorted(REQUIRED) if not n else [],
                          'xyxy_norm': [x, y, x + .25, y + .25]})
    manifest, regions, review = (root / name for name in ('dataset.json', 'regions.json', 'review'))
    _write_json(manifest, {'items': items})
    _write_json(regions, {'regions': specs})
    build_review(manifest, baseline, regions, review)
    return review


class AcceptanceReviewTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.review = review_fixture(self.root)
        self.draft = self.review / 'review_manifest.json'
        self.document = json.loads(self.draft.read_text(encoding='utf-8'))
        self.approval = self.root / 'review-approval.json'
        self.gold = self.root / 'gold'
        self.response = {'schema_version': 1, 'approved': True, 'manifest_sha256': _sha(self.draft),
                         'regions': {roi['id']: {'confirmed': True, 'labels': [], 'keep': []}
                                     for c in self.document['cases'] for roi in c['rois']}}

    def test_draft_selection_overlays_objects_and_cannot_be_used_for_scoring(self):
        self.assertEqual(Counter({c['split']: len(c['rois']) for c in self.document['cases']}),
                         {'holdout': 12, 'tune': 12})
        case = self.document['cases'][0]
        with Image.open(self.review / case['reference_labels']) as mask:
            self.assertEqual(mask.getpixel((1, 2)), 255)
            self.assertEqual(mask.getpixel((2, 2)), 7)
            self.assertEqual(mask.getpixel((3, 2)), 6)
            self.assertEqual(mask.getpixel((0, 31)), 255)
        with self.assertRaisesRegex(ValueError, 'approval'):
            load_reviewed_cases(self.draft, 'holdout')
        self.assertTrue((self.review / 'index.html').is_file())

    def test_apply_maps_crop_edits_to_full_size_and_preserves_draft(self):
        self.response['regions']['holdout-5'].update(labels=[[9, 1, 7]], keep=[[10, 1, 255]])
        _write_json(self.approval, self.response)
        output = apply_approval(self.review, self.approval, self.gold)
        case, labels, valid = load_reviewed_cases(output, 'holdout')[0]
        self.assertTrue(case['approved'])
        self.assertTrue(valid[9, 9])
        self.assertEqual(labels[9, 9], 7)
        self.assertEqual(labels[31, 31], 255)
        self.assertEqual(case['reference_labels_sha256'], _sha(output.parent / case['reference_labels']))
        keep = output.parent / case['keep_original_mask']
        with Image.open(keep) as mask:
            self.assertEqual(mask.size, (32, 32))
            self.assertEqual(mask.getpixel((10, 9)), 255)
            self.assertEqual(mask.getpixel((9, 9)), 0)
        self.assertEqual(case['keep_original_mask_sha256'], _sha(keep))
        self.assertEqual(_sha(self.draft), self.response['manifest_sha256'])
        verified = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(Path(verified['draft_review_manifest']), self.draft.resolve())
        self.assertEqual(verified['draft_review_manifest_sha256'], _sha(self.draft))
        archive = output.parent / verified['approval_export']
        self.assertEqual(archive.read_bytes(), self.approval.read_bytes())
        self.assertEqual(verified['approval_export_sha256'], _sha(archive))

    def test_refuses_unconfirmed_partial_foreign_and_out_of_bounds_exports(self):
        for change, reason in [({'confirmed': False}, 'no explicit approval'),
                               ({'labels': [[63, 2, 7]]}, 'out-of-bounds'),
                               ({'labels': [[2, 5, 7], [6, 1, 1]]}, 'overlapping')]:
            with self.subTest(change=change):
                self.response['regions']['holdout-5'] = dict(confirmed=True, labels=[], keep=[]) | change
                _write_json(self.approval, self.response)
                with self.assertRaisesRegex(ValueError, reason):
                    apply_approval(self.review, self.approval, self.gold)
                self.assertFalse(self.gold.exists())
        self.response['regions'].pop('holdout-5')
        _write_json(self.approval, self.response)
        with self.assertRaisesRegex(ValueError, 'every region'):
            apply_approval(self.review, self.approval, self.gold)
        self.response['manifest_sha256'] = 'foreign'
        _write_json(self.approval, self.response)
        with self.assertRaisesRegex(ValueError, 'exact draft'):
            apply_approval(self.review, self.approval, self.gold)


if __name__ == '__main__':
    unittest.main()
