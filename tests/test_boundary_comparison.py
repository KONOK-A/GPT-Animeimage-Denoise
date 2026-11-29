import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from gpt_animeimage_denoise.pipeline import _sha
from tools.segmentation_acceptance import compare_boundaries as comparison


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


class BoundaryComparisonTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.shape = (24, 24)
        self.visible = np.ones(self.shape, dtype=bool)
        self.visible[3, 9] = False
        self.objects = np.zeros(self.shape, dtype=bool)
        self.objects[4, 9] = True
        self.suspected = np.zeros(self.shape, dtype=bool)
        self.suspected[5:7, 8] = True
        self.suspected[5, 9] = True
        self.labels = np.full(self.shape, 6, dtype=np.uint8)
        self.labels[:, :9] = 1
        self.labels[:, 9:11] = 255
        self.labels[10:18, 4:17] = 255
        self.labels[20, 7] = 4
        self.source = self.root / 'source.png'
        rgba = np.full((*self.shape, 4), 255, dtype=np.uint8)
        rgba[:, :, 3][~self.visible] = 0
        Image.fromarray(rgba).save(self.source)
        self.source_sha = _sha(self.source)
        self.manifest = self.root / 'dataset.json'
        _write_json(self.manifest, {'items': [{
            'id': 'sample', 'path': str(self.source), 'sha256': self.source_sha,
            'status': 'eligible', 'width': self.shape[1], 'height': self.shape[0],
            'split': 'holdout', 'group_id': 'group-sample',
        }]})
        self.baseline = self.root / 'baseline'
        self.candidate = self.root / 'candidate'
        self.report = self.root / 'comparison.json'

    def _prediction(self, *, candidate=False):
        labels = self.labels.copy()
        lines = np.zeros(self.shape, dtype=bool)
        weight = np.zeros(self.shape, dtype=np.float32)
        weight[6, 8] = .4  # Preexisting active suspected-object pixel.
        if candidate:
            labels[7, 9] = 1
            labels[7, 10] = 6
            lines[7, 9] = True
        unknown = labels == 255
        protected = (labels != 1) | ~self.visible | self.objects
        return comparison.Prediction(labels, unknown, self.objects, self.suspected, protected, lines, weight)

    def _write_prediction(self, root, prediction, *, mode):
        folder = root / 'sample'
        folder.mkdir(parents=True, exist_ok=True)
        masks = {
            'person_labels.png': prediction.labels,
            'unknown.png': prediction.unknown,
            'objects.png': prediction.objects,
            'suspected_objects.png': prediction.suspected,
            'protected.png': prediction.protected,
            comparison.LINE_FILE: prediction.lines,
        }
        for name, pixels in masks.items():
            Image.fromarray(pixels).save(folder / name)
        np.save(folder / 'weight.npy', prediction.weight, allow_pickle=False)
        signature = '8' * 64
        grid = [*self.shape, 3]
        provenance = {'grid': 'EXIF-oriented-original', 'input_shape': grid, 'signature': signature,
                      'device': 'cpu', 'model_hashes': {'model': 'a' * 64}}
        _write_json(folder / 'model_evidence.json', {'grid': grid, 'signature': signature,
                    'provenance': provenance, 'arrays': {'evidence': 'b' * 64}})
        hashes = {path.name: _sha(path) for path in folder.iterdir() if path.name != 'report.json'}
        _write_json(folder / 'report.json', {
            'id': 'sample', 'status': 'complete', 'profile': 'fusion', 'edits': {},
            'source_sha256': self.source_sha, 'size': self.shape[::-1], 'provenance': provenance,
            'parameters': {'models': signature, 'device': 'cpu', 'policy': {'unknown_resolution': mode}},
            'output_hashes': hashes, 'evidence_header_sha256': hashes['model_evidence.json'],
            'boundary_assignment': {'final_line_protected_pixels': int(prediction.lines.sum())},
        })
        return folder

    def _compare(self):
        return comparison.compare_boundaries(self.manifest, self.baseline, self.candidate, output=self.report)

    def test_geometry_counts_a_thin_branch_connected_to_wide_unknown(self):
        radius, mask = comparison._boundary_scope(self._prediction(), self.visible)
        self.assertEqual(radius, 3)
        self.assertTrue(mask[7, 9])
        self.assertFalse(mask[14, 10])
        for excluded in ((3, 9), (4, 9), (5, 9), (19, 9)):
            with self.subTest(excluded=excluded):
                self.assertFalse(mask[excluded])

    def test_report_uses_fixed_denominator_and_excludes_exposed_source_from_holdout(self):
        self._write_prediction(self.baseline, self._prediction(), mode='component-guided')
        self._write_prediction(self.candidate, self._prediction(candidate=True), mode='contour-guided')
        with patch.object(comparison, 'EXPOSED_SHA256', self.source_sha):
            result = self._compare()
        stats = result['all_cases']
        _, geometry = comparison._boundary_scope(self._prediction(), self.visible)
        self.assertEqual(stats['baseline']['boundary_unknown_pixels'], geometry.sum())
        self.assertEqual(stats['candidate']['boundary_unknown_pixels'], geometry.sum() - 2)
        self.assertEqual(stats['candidate']['line_protected_pixels'], 1)
        self.assertEqual(stats['candidate']['active_suspected_object_pixels'], 1)
        self.assertEqual(stats['invariants']['newly_active_suspected_object_pixels'], 0)
        self.assertEqual(result['unexposed_holdout_descriptive']['images'], 0)
        self.assertEqual(result['exposed_regressions'][0]['region'], 'dark-dress-arm')
        self.assertEqual(result['structural_check']['status'], 'passed')
        self.assertEqual(result['quality']['status'], 'unassessed')
        self.assertEqual(json.loads(self.report.read_text(encoding='utf-8'))['protocol'], comparison.PROTOCOL)

    def test_report_fails_when_label_or_protection_regresses(self):
        self._write_prediction(self.baseline, self._prediction(), mode='component-guided')
        candidate = self._prediction(candidate=True)
        candidate.labels[0, 8] = 6
        candidate.weight[3, 9] = .1  # Fully transparent and still unknown.
        candidate.weight[4, 9] = .1  # Confirmed object.
        candidate.weight[5, 8] = .1  # Newly active suspected object.
        candidate.weight[7, 9] = .1  # Independent line on assigned skin.
        self._write_prediction(self.candidate, candidate, mode='contour-guided')
        result = self._compare()
        self.assertEqual(result['structural_check']['status'], 'failed')
        self.assertTrue(self.report.is_file())
        names = {failure['check'] for failure in result['structural_check']['failures']}
        self.assertTrue({'known_labels_changed_pixels', 'active_transparent_pixels', 'active_confirmed_object_pixels',
                         'newly_active_suspected_object_pixels', 'active_line_protected_pixels'} <= names)

    def test_hashed_maps_and_shared_original_evidence_are_validated(self):
        self._write_prediction(self.baseline, self._prediction(), mode='component-guided')
        candidate = self._write_prediction(self.candidate, self._prediction(candidate=True), mode='contour-guided')
        with (candidate / comparison.LINE_FILE).open('ab') as stream:
            stream.write(b'changed without updating report')
        with self.assertRaisesRegex(ValueError, 'artifact hash differs'):
            self._compare()

        self._write_prediction(self.candidate, self._prediction(candidate=True), mode='contour-guided')
        header = candidate / 'model_evidence.json'
        evidence = json.loads(header.read_text(encoding='utf-8'))
        evidence['arrays']['evidence'] = 'c' * 64
        _write_json(header, evidence)
        report = candidate / 'report.json'
        metadata = json.loads(report.read_text(encoding='utf-8'))
        metadata['output_hashes'][header.name] = metadata['evidence_header_sha256'] = _sha(header)
        _write_json(report, metadata)
        with self.assertRaisesRegex(ValueError, 'model evidence'):
            self._compare()
