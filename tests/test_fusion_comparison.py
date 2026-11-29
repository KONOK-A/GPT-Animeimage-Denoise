import contextlib
from copy import deepcopy
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from gpt_animeimage_denoise.evaluate import main
from gpt_animeimage_denoise.fusion import COMPONENT_SOURCE_CODES, DEFAULT_POLICY, _policy
from gpt_animeimage_denoise.fusion_comparison import HOLDOUT_TAGS, MAP_FILES, _thin_unknown_components, compare_fusion
from gpt_animeimage_denoise.fusion_pipeline import OUTPUT_FILES
from gpt_animeimage_denoise.pipeline import _sha


class FusionComparisonTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / 'dataset.json'
        self.review = self.root / 'review.json'
        self.baseline = self.root / 'baseline'
        self.candidate = self.root / 'candidate'
        self.items = []
        self.cases = []
        for index, (old_count, new_count) in enumerate([(8, 4), (6, 6), (2, 0), (0, 1)]):
            self._create_case(index, old_count, new_count)
        self._write(self.manifest, {'items': self.items})
        self._save_review()

    def _write(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def _save_review(self):
        self._write(self.review, {'source_manifest': str(self.manifest),
                                 'source_manifest_sha256': _sha(self.manifest), 'cases': self.cases})

    def _create_case(self, index, old_count, new_count):
        name = f'img_{index}'
        split = 'tune' if index == 0 else 'holdout'
        width, height = 64, 64
        source = self.root / (name + '.png')
        rgba = np.full((height, width, 4), 255, np.uint8)
        rgba[:, :, 0] = index
        rgba[1, 5, 3] = 0
        Image.fromarray(rgba).save(source)
        item = {'id': name, 'path': str(source), 'sha256': _sha(source), 'width': width, 'height': height,
                'status': 'eligible', 'split': split, 'group_id': name}
        self.items.append(item)
        gold = np.full((height, width), 255, np.uint8)
        gold[4:60, 4:60] = 0
        for code in range(1, 8):
            gold[10:18, 7 * code:7 * code + 4] = code
        gold[30:42, 20:28] = 6
        gold[30:42, 30:42] = 6
        gold[40:54, 45:55] = 7
        rois = [{'name': 'full', 'xyxy': [4, 4, 60, 60]}]
        if split == 'tune':
            rois = [
                {'name': 'the blue garment', 'tags': ['blue-skirt'], 'xyxy': [30, 30, 42, 42]},
                {'name': 'white-blouse', 'xyxy': [20, 30, 28, 42]},
                {'name': 'basket', 'xyxy': [45, 40, 55, 54]},
            ]
        reference = self.root / (name + '-gold.png')
        Image.fromarray(gold).save(reference)
        keep = self.root / (name + '-keep.png')
        keep_values = np.zeros_like(gold)
        keep_values[11, 8] = 255  # Gold skin can be explicitly protected.
        Image.fromarray(keep_values).save(keep)
        case = {'id': name, 'source': str(source), 'source_sha256': item['sha256'], 'size': [width, height],
                'approved': True, 'split': split, 'group_id': name, 'reference_labels': reference.name,
                'reference_labels_sha256': _sha(reference), 'rois': rois,
                'keep_original_mask': keep.name, 'keep_original_mask_sha256': _sha(keep)}
        self.cases.append(case)
        for root, count in ((self.baseline, old_count), (self.candidate, new_count)):
            folder = root / name
            folder.mkdir(parents=True)
            normal = np.where(gold <= 6, gold, 0).astype(np.uint8)
            objects = gold == 7
            if root == self.baseline and split == 'tune':
                normal[30:36, 20:28] = 0
                normal[30:36, 30:42] = 0
                normal[40:54, 45:55] = 6
                objects[40:54, 45:55] = False
            normal[1, 5] = 255  # A transparent unknown never enters raw, groups, or thin.
            for point in range(count):
                x = 8 + 4 * point
                normal[1, x:x + 3] = 255  # Three pixels hit the group-area test on this fixture.
            unknown = normal == 255
            suspected = np.zeros_like(unknown)
            suspected[2, 42:62] = True  # A suspected-only island isn't counted as unknown.
            for file, values in [('person_labels.png', normal), ('objects.png', objects),
                                 ('unknown.png', unknown), ('suspected_objects.png', suspected),
                                 ('protected.png', unknown | objects)]:
                if values.dtype == bool:
                    values = values.astype(np.uint8) * 255
                Image.fromarray(values).save(folder / file)
            np.save(folder / 'weight.npy', np.zeros_like(gold, np.float32), allow_pickle=False)
            (folder / 'diagnostic.json').write_text('{}', encoding='utf-8')
            self._write(folder / 'report.json', {
                'id': name, 'status': 'complete', 'profile': 'fusion', 'edits': {},
                'source_sha256': item['sha256'], 'size': [width, height],
                'parameters': {'models': 'fixture-model-signature', 'strength': 1.0},
                'provenance': {'input_shape': [height, width, 3], 'grid': 'EXIF-oriented-original',
                               'model_hashes': {'part': 'fixture-model-hash'}},
                'output_hashes': {file: _sha(folder / file) for file in [*MAP_FILES, 'diagnostic.json']},
            })

    def _report(self, review=None, **options):
        return compare_fusion(self.manifest, self.baseline, self.candidate, review=review, **options)

    def _set_weights(self, updates):
        folder = self.candidate / 'img_1'
        path = folder / 'weight.npy'
        weights = np.load(path, allow_pickle=False)
        for (y, x), value in updates.items():
            weights[y, x] = value
        np.save(path, weights, allow_pickle=False)
        report_path = folder / 'report.json'
        report = json.loads(report_path.read_text())
        report['output_hashes']['weight.npy'] = _sha(path)
        self._write(report_path, report)

    def _edit_label_map(self, root, case, name, edits):
        folder = root / case
        path = folder / name
        with Image.open(path) as image:
            labels = np.array(image)
        for region, value in edits:
            labels[region] = value
        Image.fromarray(labels).save(path)
        report_path = folder / 'report.json'
        report = json.loads(report_path.read_text())
        report['output_hashes'][name] = _sha(path)
        self._write(report_path, report)

    def _curated_review(self, *, native=False):
        draft_dir, approved_dir = self.root / 'draft', self.root / 'approved'
        draft_dir.mkdir()
        approved_dir.mkdir()
        cases = deepcopy(self.cases)
        for index, case in enumerate(cases):
            while len(case['rois']) < (12 if index == 0 else 4):
                x = len(case['rois'])
                case['rois'].append({'name': 'additional', 'xyxy': [x, 2, x + 1, 3]})
            for number, roi in enumerate(case['rois']):
                roi['id'] = f'{index}-{number}'
            if case['split'] == 'holdout':
                case['rois'][0]['tags'] = sorted(HOLDOUT_TAGS)
            for field in ('reference_labels', 'keep_original_mask'):
                for root in (draft_dir, approved_dir):
                    shutil.copyfile(self.root / case[field], root / case[field])
            hashes = json.loads((self.baseline / case['id'] / 'report.json').read_text())['output_hashes']
            case['baseline_mask_sha256'] = {name: hashes[name] for name in
                                            ('person_labels.png', 'objects.png', 'unknown.png')}
        draft_path = draft_dir / 'review_manifest.json'
        draft_cases = [dict(case, approved=False) for case in cases]
        draft_label = draft_dir / cases[1]['reference_labels']
        with Image.open(draft_label) as image:
            draft_values = np.array(image)
        draft_values[10, 7] = 0
        Image.fromarray(draft_values).save(draft_label)
        draft_cases[1]['reference_labels_sha256'] = _sha(draft_label)
        document = {'review_protocol': 'curated-roi-v1', 'source_manifest': str(self.manifest),
                    'source_manifest_sha256': _sha(self.manifest)}
        self._write(draft_path, {**document, 'cases': draft_cases})
        approval = approved_dir / 'review-approval.json'
        decisions = {roi['id']: {'confirmed': True, 'labels': [], 'keep': []}
                     for case in cases for roi in case['rois']}
        decisions['1-0']['labels'] = [[6 * 56 + 3, 1, 1]]
        self._write(approval, {'approved': True, 'schema_version': 1,
                               'manifest_sha256': _sha(draft_path), 'regions': decisions})
        self.review = approved_dir / 'review_manifest.json'
        self._write(self.review, {**document, 'cases': cases, 'draft_review_manifest': str(draft_path),
                                  'draft_review_manifest_sha256': _sha(draft_path),
                                  'approval_export': approval.name, 'approval_export_sha256': _sha(approval)})
        baseline_policy = dict(DEFAULT_POLICY, unknown_resolution='edge-guided',
                               source_codes={name: code for name, code in DEFAULT_POLICY['source_codes'].items()
                                             if name not in COMPONENT_SOURCE_CODES})
        for root, policy in ((self.baseline, baseline_policy),
                             (self.candidate, _policy(dict(baseline_policy, unknown_resolution='component-guided')))):
            for case in cases:
                folder = root / case['id']
                path = folder / 'report.json'
                report = json.loads(path.read_text())
                report['parameters'].update(models='1' * 64, device='cpu', policy=policy, structure_protection=.2)
                report['provenance'].update(signature='1' * 64, device='cpu', model_hashes={'part': '2' * 64})
                if native:
                    for name in set(OUTPUT_FILES) - report['output_hashes'].keys():
                        (folder / name).write_bytes(b'fixture extra artifact')
                        report['output_hashes'][name] = _sha(folder / name)
                else:
                    header = folder / 'model_evidence.json'
                    self._write(header, {'grid': [64, 64, 3], 'signature': '1' * 64,
                                         'provenance': report['provenance'], 'arrays': {'part': '3' * 64}})
                    report['evidence_header_sha256'] = report['output_hashes'][header.name] = _sha(header)
                self._write(path, report)
        return approval

    def test_cli_reports_paired_median_and_pending_without_an_approved_review(self):
        out = self.root / 'comparison.json'
        with contextlib.redirect_stdout(io.StringIO()):
            status = main(['compare-fusion', '--manifest', str(self.manifest), '--baseline', str(self.baseline),
                           '--candidate', str(self.candidate), '--out', str(out)])
        self.assertEqual(status, 0)
        report = json.loads(out.read_text(encoding='utf-8'))
        symptom = report['symptoms']
        self.assertEqual(symptom['paired_focus_reduction']['median'], .5)
        self.assertEqual(symptom['paired_focus_reduction']['zero_baseline_images'], 1)
        self.assertEqual(symptom['baseline']['raw_components']['median'], 4)
        self.assertEqual(symptom['candidate']['focus_groups']['median'], 2.5)
        self.assertEqual(symptom['baseline']['thin_unknown_components']['sum'], 16)
        self.assertEqual(symptom['candidate']['thin_unknown_components']['sum'], 11)
        self.assertEqual(symptom['baseline']['unknown_pixels']['sum'], 48)
        self.assertEqual(symptom['gate']['status'], 'passed')
        self.assertEqual(symptom['per_image_regressions'][0]['id'], 'img_3')
        self.assertEqual(report['holdout_quality']['gate']['status'], 'pending')
        self.assertEqual(report['default_switch']['status'], 'pending')

    def test_original_two_pixel_distance_uses_zero_padded_edges_and_diagonal_connectivity(self):
        unknown = np.zeros((16, 20), bool)
        unknown[:4, :6] = True
        unknown[8:13, :5] = True  # Maximum EDT 3, so not thin.
        unknown[1, 10] = unknown[2, 11] = True  # One 8-connected component.
        self.assertEqual(_thin_unknown_components(unknown), 2)

    def test_approved_holdout_and_tune_anchors_have_independent_traceable_gates(self):
        report = self._report(self.review)
        quality = report['holdout_quality']
        self.assertEqual(quality['gate']['status'], 'passed')
        self.assertEqual(quality['candidate']['macro_f1'], 1)
        self.assertEqual(quality['candidate']['mean_boundary_iou'], 1)
        self.assertEqual(quality['candidate']['outfit_object_leakage'], 0)
        self.assertEqual(quality['candidate']['manual_keep_pixels'], 3)
        anchors = report['tune_anchors']
        self.assertEqual(anchors['anchors']['blue-skirt']['candidate']['correct_rate'], 1)
        self.assertEqual(anchors['anchors']['blue-skirt']['baseline']['correct_rate'], .5)
        self.assertEqual(anchors['anchors']['white-blouse']['candidate']['correct_rate'], 1)
        self.assertEqual(anchors['anchors']['white-blouse']['baseline']['correct_rate'], .5)
        self.assertEqual(anchors['anchors']['basket']['candidate']['correct_rate'], 1)
        self.assertEqual(report['default_switch']['status'], 'pending')
        self.assertIn('verified_curated_approval_required', report['release_evidence']['gate']['pending'])
        self.assertIn('reference_labels_sha256', report['cases'][0]['review'])
        self.assertIn('weight.npy', report['cases'][0]['baseline']['input']['output_hashes'])

    def test_relocated_basket_leak_and_static_white_recall_both_fail_the_anchor_gate(self):
        basket = np.s_[40:54, 45:55]
        self._edit_label_map(self.baseline, 'img_0', 'person_labels.png', [(basket, 0), ((41, 46), 6)])
        self._edit_label_map(self.baseline, 'img_0', 'objects.png', [(basket, 255), ((41, 46), 0)])
        self._edit_label_map(self.candidate, 'img_0', 'person_labels.png',
                             [((42, 47), 6), (np.s_[30:36, 20:28], 0)])
        self._edit_label_map(self.candidate, 'img_0', 'objects.png', [((42, 47), 0)])
        report = self._report(self.review)['tune_anchors']
        basket_summary = report['anchors']['basket']
        self.assertEqual(basket_summary['baseline']['outfit_pixels'], 1)
        self.assertEqual(basket_summary['candidate']['outfit_pixels'], 1)
        self.assertEqual(basket_summary['candidate']['new_outfit_pixels'], 1)
        self.assertIn('basket_exclusion_regressed', report['gate']['failures'])
        self.assertIn('white_blouse_outfit_recall_did_not_improve', report['gate']['failures'])

    def test_nonzero_weight_on_gold_protection_or_an_explicit_keep_mask_is_a_regression(self):
        # Both skin protected by the manual mask and outfit protected by default count.
        self._set_weights({(11, 8): 1e-8, (32, 32): 1e-8})
        report = self._report(self.review)
        score = report['holdout_quality']['candidate']
        self.assertEqual(score['protected_roi_active_pixels'], 2)
        self.assertEqual(score['manual_keep_active_pixels'], 1)
        self.assertEqual(report['symptoms']['candidate']['protected_active_pixels']['sum'], 0)
        self.assertIn('regressed_protected_roi_active_rate', report['holdout_quality']['gate']['failures'])
        self.assertIn('regressed_manual_keep_active_rate', report['holdout_quality']['gate']['failures'])
        self.assertIn('holdout_quality', report['default_switch']['failures'])

    def test_unapproved_or_unhashed_references_cannot_promote_the_candidate(self):
        self.cases[1]['approved'] = False
        self._save_review()
        report = self._report(self.review)
        self.assertEqual(report['review']['unapproved_holdout_cases'], ['img_1'])
        self.assertEqual(report['holdout_quality']['gate']['status'], 'pending')
        self.assertEqual(report['default_switch']['status'], 'pending')
        self.cases[1]['approved'] = True
        self.cases[1].pop('reference_labels_sha256')
        self._save_review()
        report = self._report(self.review)
        self.assertIn('missing_holdout_approval_hashes', report['holdout_quality']['gate']['pending'])
        self.assertEqual(report['default_switch']['status'], 'pending')

    def test_missing_reference_classes_and_denominators_are_visible_and_pending(self):
        for case in self.cases[1:]:
            path = self.root / case['reference_labels']
            with Image.open(path) as image:
                labels = np.array(image)
            labels[labels == 7] = 255
            labels[labels == 5] = 255
            Image.fromarray(labels).save(path)
            case['reference_labels_sha256'] = _sha(path)
        self._save_review()
        report = self._report(self.review)
        self.assertIn('mouth', report['holdout_quality']['candidate']['unsupported_f1_modules'])
        self.assertIn('mouth', report['holdout_quality']['candidate']['unsupported_boundary_modules'])
        self.assertIn('outfit_object_leakage', report['holdout_quality']['candidate']['zero_denominators'])
        self.assertEqual(report['default_switch']['status'], 'pending')

    def test_split_filters_reports_and_preserves_pending_default(self):
        report = self._report(self.review, split='holdout')
        self.assertEqual([case['id'] for case in report['cases']], ['img_1', 'img_2', 'img_3'])
        self.assertEqual(report['holdout_quality']['gate']['status'], 'passed')
        self.assertIn('full_manifest_comparison_required', report['default_switch']['pending'])
        self.assertEqual(report['default_switch']['status'], 'pending')

    def test_curated_review_replay_and_verified_workbench_evidence_allow_release(self):
        self._curated_review()
        report = self._report(self.review)
        self.assertEqual(report['review']['approval']['roi_counts'], {'tune': 12, 'holdout': 12})
        self.assertEqual(report['release_evidence']['gate']['status'], 'passed')
        self.assertEqual(report['default_switch']['status'], 'passed')

    def test_release_recheck_uses_both_frozen_modes_after_the_application_default_changes(self):
        self._curated_review()
        source_codes = {**DEFAULT_POLICY['source_codes'], **COMPONENT_SOURCE_CODES}
        with patch.dict(DEFAULT_POLICY, unknown_resolution='component-guided', source_codes=source_codes):
            report = self._report(self.review)
        self.assertEqual(report['release_evidence']['gate']['status'], 'passed')
        self.assertEqual(report['default_switch']['status'], 'passed')

    def test_full_native_reports_can_release_without_a_workbench_evidence_header(self):
        self._curated_review(native=True)
        self.assertEqual(self._report(self.review)['default_switch']['status'], 'passed')

    def test_curated_case_and_roi_metadata_cannot_be_trimmed_or_replaced(self):
        self._curated_review()
        original = json.loads(self.review.read_text())
        edits = [
            (lambda document: document['cases'].pop(), 'case list'),
            (lambda document: document['cases'][1]['rois'].pop(), 'ROI metadata'),
            (lambda document: document['cases'][1]['rois'][0].update(xyxy=[5, 4, 60, 60]), 'ROI metadata'),
            (lambda document: document['cases'][1]['baseline_mask_sha256'].update({'objects.png': 'f' * 64}),
             'ROI metadata'),
        ]
        for change, message in edits:
            document = deepcopy(original)
            change(document)
            self._write(self.review, document)
            with self.assertRaisesRegex(ValueError, message):
                self._report(self.review)

    def test_curated_exports_require_explicit_confirmation_and_authentic_gold(self):
        approval = self._curated_review()
        approved = json.loads(self.review.read_text())
        response = json.loads(approval.read_text())
        modified = deepcopy(response)
        modified['regions']['1-0']['confirmed'] = False
        self._write(approval, modified)
        approved['approval_export_sha256'] = _sha(approval)
        self._write(self.review, approved)
        with self.assertRaisesRegex(ValueError, 'explicitly confirm'):
            self._report(self.review)
        self._write(approval, response)
        approved['approval_export_sha256'] = _sha(approval)
        case = approved['cases'][1]
        path = self.review.parent / case['reference_labels']
        with Image.open(path) as image:
            labels = np.array(image)
        labels[10, 7] = 0
        Image.fromarray(labels).save(path)
        case['reference_labels_sha256'] = _sha(path)
        self._write(self.review, approved)
        with self.assertRaisesRegex(ValueError, 'replayed approval'):
            self._report(self.review)

    def test_curated_metrics_cannot_promote_a_different_device_suppressed_weights_or_wrong_policy(self):
        self._curated_review()
        path = self.candidate / 'img_0' / 'report.json'
        old_path = self.baseline / 'img_0' / 'report.json'
        candidate, baseline = (json.loads(item.read_text()) for item in (path, old_path))
        cases = [
            (None, {'device': 'cuda'}, 'different_devices_or_missing_device'),
            ({'strength': 0}, {'strength': 0}, 'nondefault_weight_settings'),
            (None, {'policy': baseline['parameters']['policy']},
             'expected_default_edge_guided_vs_component_guided_policies'),
            (None, {'policy': dict(candidate['parameters']['policy'], margin=.2)},
             'expected_default_edge_guided_vs_component_guided_policies'),
        ]
        for old_patch, new_patch, expected in cases:
            with self.subTest(new_patch=new_patch):
                self._write(old_path, dict(baseline, parameters={**baseline['parameters'], **(old_patch or {})}))
                self._write(path, dict(candidate, parameters={**candidate['parameters'], **new_patch}))
                report = self._report(self.review)
                self.assertIn(expected, report['release_evidence']['configuration_issues'][0]['reasons'])
                self.assertEqual(report['default_switch']['status'], 'pending')

    def test_split_cannot_overwrite_unselected_reports_review_trees_or_input_aliases(self):
        untouched = self.candidate / 'img_1' / 'report.json'
        old = _sha(untouched)
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            self._report(split='tune', output=untouched)
        alias = self.root / 'alias.json'
        os.link(untouched, alias)
        with self.assertRaisesRegex(ValueError, 'alias'):
            self._report(split='tune', output=alias)
        self.assertEqual(_sha(untouched), old)
        self._curated_review()
        with self.assertRaisesRegex(ValueError, 'review tree'):
            self._report(self.review, output=self.review.parent / 'comparison.json')

    def test_incompatible_reports_are_rejected_and_outputs_do_not_replace_inputs(self):
        folder = self.candidate / 'img_0'
        path = folder / 'report.json'
        original = json.loads(path.read_text())
        for change, error in [({'profile': 'reference'}, 'complete fusion'),
                              ({'edits': {'mask': 'test'}}, 'unedited'),
                              ({'sam_records': [{'manual': True}]}, 'unedited'),
                              ({'size': [60, 64]}, 'original grid'),
                              ({'source_sha256': 'changed'}, 'frozen source'),
                              ({'parameters': {'models': 'different'}}, 'model identities')]:
            with self.subTest(change=change):
                self._write(path, {**original, **change})
                with self.assertRaisesRegex(ValueError, error):
                    self._report()
        self._write(path, original)
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            self._report(output=path)
        tested = folder / 'diagnostic.json'
        tested.write_text('tampered', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'artifact hash differs'):
            self._report()


if __name__ == '__main__':
    unittest.main()
