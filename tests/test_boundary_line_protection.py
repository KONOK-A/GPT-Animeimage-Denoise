import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from gpt_animeimage_denoise import fusion
from gpt_animeimage_denoise import fusion_pipeline as pipeline
from gpt_animeimage_denoise.editor import MODULES, SelectionEditor
from gpt_animeimage_denoise.workbench.masks import WorkbenchWeightCache, binary_corrections, render_selection
from gpt_animeimage_denoise.workbench.session import WorkbenchSession, _cached_editor
from gpt_animeimage_denoise.workbench.storage import CaseCache
from test_component_repair import seam_fixture
from test_fusion_pipeline import L0, Models, regions


class BoundaryLineProtectionTest(unittest.TestCase):
    def test_workbench_parts_and_range_edits_are_independent(self):
        shape = (64, 96)
        rgb = np.full((*shape, 3), 128, np.uint8)
        labels = np.full(shape, MODULES['skin'], np.uint8)
        empty = np.zeros(shape, bool)
        lines = empty.copy()
        lines[40, 50:59] = True
        alpha = np.full(shape, 255, np.uint8)
        alpha[40, 51] = 0
        editor = SelectionEditor(rgb, alpha, labels, empty, empty, boundary_line_protection=lines)
        cache = WorkbenchWeightCache(editor)
        settings = {'structure_protection': 0, 'strength': .75}
        brush = {'stage': 'range', 'tool': 'include', 'shape': 'brush', 'points': [[50, 40]],
                 'radius': 8, 'feather': 4}
        part = {**brush, 'stage': 'parts', 'tool': 'classify', 'module': 'hair'}

        def replay(edits=(), cursor=None, *, settings=settings):
            return render_selection(editor, settings, edits, len(edits) if cursor is None else cursor,
                                    weight_cache=cache)

        auto = replay()
        self.assertEqual(auto.weight[40, 50], 0)
        self.assertEqual(auto.weight[41, 50], .75)
        self.assertTrue(auto.selected[40, 50])
        np.testing.assert_array_equal(auto.weight, editor.weights(('skin',), **settings))
        self.assertEqual(replay([part]).labels[40, 50], MODULES['hair'])
        self.assertEqual(replay([part]).weight[40, 50], 0)
        self.assertEqual(replay(settings={**settings, 'strength': .95}).weight[40, 50], 0)

        feathered = replay([brush])
        np.testing.assert_allclose(feathered.weight[40, [50, 51, 56, 58]], [.75, 0, .375, 0])
        self.assertGreater(feathered.edit_feedback['changed_pixels'], 0)
        with self.assertRaisesRegex(ValueError, '羽化'):
            binary_corrections(editor, feathered, settings)
        hard = {**brush, 'feather': 0}
        included = replay([hard])
        masks = binary_corrections(editor, included, settings)
        self.assertTrue(masks['allow_mask'][40, 50])
        self.assertFalse(masks['allow_mask'][40, 51])
        corrected = render_selection(editor, settings, [], 0, correction=masks)
        np.testing.assert_array_equal(corrected.weight, included.weight)
        edits = [hard, {**hard, 'tool': 'protect', 'strength': 1}, {**hard, 'tool': 'erase'}]
        self.assertEqual(replay(edits, 1).weight[40, 50], .75)
        self.assertEqual(replay(edits, 2).weight[40, 50], 0)
        self.assertEqual(replay(edits, 3).weight[40, 50], 0)
        mix = {**hard, 'tool': 'mix', 'strength': .4}
        self.assertAlmostEqual(replay([mix]).weight[40, 50], .6)

    def test_cli_protects_classified_ink_and_manual_allow_still_respects_hard_vetoes(self):
        rgb, lines, source = self.image_and_lines()
        root = source.parent
        output = root / 'output'
        allow = lines.copy()
        protect = np.zeros_like(lines)
        protect[20, 21] = True
        edits = root / 'corrections.json'
        for name, mask in [('allow', allow), ('protect', protect)]:
            Image.fromarray(mask).save(root / f'{name}.png')
        digest = pipeline._sha(source)
        edits.write_text(json.dumps({'version': 2, 'source_sha256': digest, 'size': [40, 32],
                                     'allow_mask': 'allow.png', 'protect_mask': 'protect.png'}),
                         encoding='utf-8')
        auto = self.process(source, output, lines, case_id='auto')
        reviewed = self.process(source, output, lines, case_id='reviewed', edits_path=edits)
        folder = output / auto['folder']
        weight = np.load(folder / 'weight.npy')
        result = np.array(Image.open(folder / 'result.png'))
        labels = np.array(Image.open(folder / 'person_labels.png'))
        self.assertTrue((labels[lines] == MODULES['skin']).all())
        self.assertFalse(np.array(Image.open(folder / 'suspected_objects.png'))[lines].any())
        self.assertFalse(np.array(Image.open(folder / 'unknown.png'))[lines].any())
        self.assertFalse(weight[lines].any())
        np.testing.assert_array_equal(result[lines, :3], rgb[lines])
        self.assertGreater(weight[21, 20], 0)
        reviewed_weight = np.load(output / reviewed['folder'] / 'weight.npy')
        self.assertGreater(reviewed_weight[20, 20], 0)
        self.assertEqual(reviewed_weight[20, 21], 0)
        self.assertEqual(reviewed_weight[20, 22], 0)

    def test_workbench_resumes_verified_mask_and_retains_it_when_pruning(self):
        _, lines, source = self.image_and_lines()
        workspace = source.parent / 'work'
        digest = pipeline._sha(source)
        output = workspace / digest
        report = self.process(source, output, lines, case_id='analysis', _workbench=True)
        self.assertFalse(report['resumed'])
        folder = output / report['folder']
        line_path = folder / pipeline.BOUNDARY_LINE_FILE
        self.assertEqual(report['output_hashes'][line_path.name], pipeline._sha(line_path))
        with Image.open(line_path) as image:
            self.assertEqual(image.mode, '1')
        self.assertTrue(self.process(source, output, lines, case_id='analysis', _workbench=True)['resumed'])
        editor = _cached_editor(source, workspace, digest, [40, 32])
        session = WorkbenchSession.from_cache(source, workspace, digest, [40, 32])
        expected = lines & (editor.alpha > 0)
        np.testing.assert_array_equal(editor.boundary_line_protection, expected)
        np.testing.assert_array_equal(session.editor.boundary_line_protection, expected)
        self.assertEqual(render_selection(session.editor, {'strength': .4}, [], 0).weight[20, 20], 0)

        obsolete = folder / 'result.png'
        obsolete.write_bytes(b'extra cache artifact')
        files = set(CaseCache._case_files(output, workspace))
        self.assertIn(line_path, files)
        self.assertEqual(CaseCache._intermediates(output, files, verify=True), {obsolete})
        line_path.write_bytes(b'corrupt mask')
        self.assertFalse(CaseCache._intermediates(output, files, verify=True))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            _cached_editor(source, workspace, digest, [40, 32])
        report = self.process(source, output, lines, case_id='analysis', _workbench=True)
        self.assertFalse(report['resumed'])
        self.assertIn('result cache rejected and recomputed: ValueError', report['warnings'])

    def test_contour_policy_assigns_opaque_ink_and_reports_final_manual_overrides(self):
        evidence, rgb, _ = seam_fixture(shape=(24, 24))
        for name in ('m2f_white', 'm2f_original'):
            evidence[name] = np.repeat(np.repeat(evidence[name], 32, axis=1), 32, axis=2)
        rgb[:, 12] = 24
        alpha = np.full(rgb.shape[:2], 255, np.uint8)
        alpha[-1, 12] = 128
        policy = dict(fusion.DEFAULT_POLICY, unknown_resolution='contour-guided', max_tasks=0)
        with TemporaryDirectory() as temp, patch.object(Models, 'segment_evidence', return_value=evidence):
            root = Path(temp)
            source = root / 'source.png'
            Image.fromarray(np.dstack([rgb, alpha])).save(source)
            allow = np.zeros(rgb.shape[:2], bool)
            allow[12, 12] = True
            Image.fromarray(allow).save(root / 'allow.png')
            edits = root / 'corrections.json'
            digest = pipeline._sha(source)
            edits.write_text(json.dumps({'version': 2, 'source_sha256': digest, 'size': [24, 24],
                                         'allow_mask': 'allow.png'}), encoding='utf-8')
            options = {'policy': policy, 'case_id': 'reviewed', 'edits_path': edits,
                       'l0_fn': L0(), 'structure_protection': 0}
            output = root / 'output'
            models = Models()
            report = pipeline.process_image(source, output, models, **options)
            assignment = report['boundary_assignment']
            self.assertEqual(assignment['line_pixels'], 23)
            self.assertEqual(assignment['final_line_protected_pixels'], 22)
            folder = output / report['folder']
            with Image.open(folder / 'person_labels.png') as image:
                labels = np.array(image)
            self.assertTrue((labels[:-1, 12] == MODULES['hair']).all())
            self.assertEqual(labels[-1, 12], 255)
            weight = np.load(folder / 'weight.npy')
            self.assertEqual(int(np.count_nonzero(weight[:, 12])), 1)
            self.assertGreater(weight[12, 12], 0)
            path = folder / pipeline.BOUNDARY_LINE_FILE
            with Image.open(path) as image:
                self.assertEqual(image.mode, '1')
                mask = np.array(image)
            self.assertEqual(int(mask.sum()), 22)
            self.assertTrue((labels[mask] == MODULES['hair']).all())
            self.assertFalse(weight[mask].any())
            self.assertEqual(report['output_hashes'][path.name], pipeline._sha(path))
            self.assertTrue(pipeline.process_image(source, output, models, **options)['resumed'])
            path.write_bytes(b'invalid PNG')
            rebuilt = pipeline.process_image(source, output, models, **options)
            self.assertFalse(rebuilt['resumed'])
            self.assertIn('result cache rejected and recomputed: ValueError', rebuilt['warnings'])
            self.assertEqual(rebuilt['output_hashes'][path.name], report['output_hashes'][path.name])
            self.assertEqual(rebuilt['output_hashes'][path.name], pipeline._sha(path))

    def test_contour_batch_records_an_empty_mask_in_the_full_case_inventory(self):
        evidence, rgb, _ = seam_fixture(shape=(24, 24))
        for name in ('m2f_white', 'm2f_original'):
            evidence[name] = np.repeat(np.repeat(evidence[name], 32, axis=1), 32, axis=2)
        policy = dict(fusion.DEFAULT_POLICY, unknown_resolution='contour-guided', max_tasks=0)
        with TemporaryDirectory() as temp, patch.object(Models, 'segment_evidence', return_value=evidence):
            root = Path(temp)
            source = root / 'source.png'
            Image.fromarray(rgb).save(source)
            manifest = {'items': [{'id': 'case', 'path': str(source), 'status': 'eligible'}]}
            policy_path = root / 'policy.json'
            policy_path.write_text(json.dumps(policy), encoding='utf-8')
            output = root / 'output'
            report, = pipeline.process_batch(manifest, output, Models(), policy_path=policy_path, l0_fn=L0())
            self.assertEqual(report['status'], 'complete')
            path = output / 'case' / pipeline.BOUNDARY_LINE_FILE
            with Image.open(path) as image:
                self.assertEqual(image.mode, '1')
                self.assertFalse(np.array(image).any())
            records = json.loads((output / 'records.json').read_text(encoding='utf-8'))
            self.assertEqual(records[0]['output_hashes'][path.name], pipeline._sha(path))

    def test_contour_single_and_batch_preflight_reject_an_ink_output_input_alias(self):
        _, _, source = self.image_and_lines()
        other = source.with_name('other.png')
        other.write_bytes(source.read_bytes())
        output = source.parent / 'output'
        target = output / 'first' / pipeline.BOUNDARY_LINE_FILE
        target.parent.mkdir(parents=True)
        target.hardlink_to(other)
        policy = dict(fusion.DEFAULT_POLICY, unknown_resolution='contour-guided')
        models = Models()
        original = other.read_bytes()
        with self.assertRaisesRegex(ValueError, 'overwrite an input file'):
            pipeline.process_image(other, output, models, case_id='first', policy=policy, l0_fn=L0())
        manifest = {'items': [{'id': 'first', 'path': str(source), 'status': 'eligible'},
                              {'id': 'second', 'path': str(other), 'status': 'eligible'}]}
        with self.assertRaisesRegex(ValueError, 'overwrite an input file'):
            pipeline.process_batch(manifest, output, models, policy=policy, l0_fn=L0())
        self.assertEqual(other.read_bytes(), original)
        self.assertFalse((target.parent / 'report.json').exists())
        self.assertFalse(models.calls)

    def image_and_lines(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        source = Path(temp.name) / 'source.png'
        rgba = np.full((32, 40, 4), 255, np.uint8)
        rgba[..., :3] = 150
        rgba[20, 20:23, :3] = 24
        rgba[21, 20, :3] = 24
        rgba[20, 22, 3] = 0
        Image.fromarray(rgba).save(source)
        lines = np.zeros(rgba.shape[:2], bool)
        lines[20, 20:23] = True
        return rgba[..., :3], lines, source

    def process(self, source, output, lines, **kwargs):
        def refine(rgb, evidence, fused, models, policy=None):
            return dict(fused, boundary_line_protection=lines)

        with patch.object(pipeline, 'fuse_evidence', side_effect=regions), \
             patch.object(pipeline, 'refine_regions', side_effect=refine):
            return pipeline.process_image(source, output, Models(), l0_fn=L0(),
                                          structure_protection=0, **kwargs)
