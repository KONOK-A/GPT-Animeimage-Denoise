"""Opt-in component repair on the real fusion, SAM and correction entry points."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from gpt_animeimage_denoise import auto_sam, fusion, fusion_pipeline, semantic_repair
from test_fusion import evidence
from test_fusion_pipeline import L0


CANDIDATE = {**fusion.DEFAULT_POLICY, 'unknown_resolution': 'component-guided'}


def soften(scores, mask, winner, rival):
    scores[:, mask] = np.log(.01)
    scores[winner, mask] = np.log(.46)
    scores[rival, mask] = np.log(.44)


def seam_fixture(*, sides=(3, 3), shape=(8, 8)):
    white = np.full(shape, sides[0], np.uint8)
    center = shape[1] // 2
    white[:, center + 1:] = sides[1]
    gap = np.zeros(shape, bool)
    gap[:, center] = True
    ev = evidence(white, original=white)
    ev['see_original_logits'] = ev['see_logits'].copy()
    for view in ('m2f_white', 'm2f_original'):
        soften(ev[view], gap, sides[0], 1)
    rgb = np.full((*shape, 3), 140, np.uint8)
    return ev, rgb, gap


def evaluate(ev, rgb, policy=CANDIDATE, *, valid_mask=None):
    policy = dict(policy, max_tasks=0)
    regions = fusion.fuse_evidence(ev, policy)
    result = auto_sam.refine_regions(rgb, ev, regions, None, valid_mask=valid_mask)
    return regions, result


class ComponentRepairTests(unittest.TestCase):
    def test_extends_v1_only_on_last_unknown_without_extra_view_computation(self):
        ev, rgb, gap = seam_fixture()
        _, baseline = evaluate(ev, rgb, fusion.DEFAULT_POLICY)
        self.assertTrue((baseline['person_labels'][gap] == 255).all())
        with patch.object(fusion, '_view', wraps=fusion._view) as views:
            _, candidate = evaluate(ev, rgb)
        self.assertEqual(views.call_count, 4)
        self.assertTrue((candidate['person_labels'][gap] == 3).all())
        self.assertTrue(candidate['allowed'][gap].all())
        self.assertFalse(candidate['protected'][gap].any())
        self.assertFalse(candidate['uncertain'][gap].any())
        self.assertTrue((candidate['source_map'][gap] == 29).all())
        for key in ('person_labels', 'source_map', 'conflict', 'consensus', 'objects'):
            np.testing.assert_array_equal(candidate[key][~gap], baseline[key][~gap])
        self.assertEqual(candidate['component_repair']['seam_pixels'], int(gap.sum()))
        self.assertEqual(candidate['component_repair']['unknown_after'], 0)
        self.assertEqual(fusion._policy()['unknown_resolution'], 'edge-guided')
        self.assertEqual(fusion._policy({'version': 'fusion-v1'})['unknown_resolution'], 'off')

    def test_boundary_requires_reliable_sides_and_a_visible_color_lead(self):
        ev, rgb, gap = seam_fixture(sides=(3, 2))
        _, uncolored = evaluate(ev, rgb)
        self.assertTrue((uncolored['person_labels'][gap] == 255).all())
        rgb[:, 5:] = 200
        _, candidate = evaluate(ev, rgb)
        self.assertTrue((candidate['person_labels'][gap] == 3).all())
        self.assertTrue((candidate['source_map'][gap] == 30).all())
        self.assertEqual(candidate['component_repair']['boundary_pixels'], int(gap.sum()))
        ev['alpha'][:, 5:] = .50
        _, one_side = evaluate(ev, rgb)
        self.assertTrue((one_side['person_labels'][gap] == 255).all())

    def test_unpaired_reliable_third_class_also_vetoes_side_votes(self):
        for opposite in (3, 2):
            with self.subTest(opposite=opposite):
                labels = np.full((8, 8), 3, np.uint8)
                labels[:, 5:] = opposite
                labels[0, 4] = 1
                gap = np.zeros_like(labels, bool)
                gap[1, 4] = True
                ev = evidence(labels, original=labels)
                ev['see_original_logits'] = ev['see_logits'].copy()
                for view in ('m2f_white', 'm2f_original'):
                    soften(ev[view], gap, 3, 1)
                rgb = np.full((*labels.shape, 3), 140, np.uint8)
                if opposite == 2:
                    rgb[:, 5:] = 200
                valid = np.ones_like(gap)
                valid[2, 4] = False  # There is no reliable anchor opposite the skin ray.
                _, candidate = evaluate(ev, rgb, valid_mask=valid)
                self.assertEqual(candidate['person_labels'][1, 4], 255)

    def test_short_unchanged_decided_shell_can_lead_to_unopposed_single_view_seed(self):
        ev, rgb, gap = seam_fixture()
        shell = np.zeros_like(gap)
        shell[:, (3, 5)] = True
        core = np.zeros_like(gap)
        core[:, (2, 6)] = True
        for view in ('m2f_white', 'm2f_original'):
            soften(ev[view], shell, 3, 1)
        soften(ev['m2f_white'], core, 3, 1)
        regions = fusion.fuse_evidence(ev, CANDIDATE)
        # Represent labels already assigned by v1's semantic or SAM stage.
        regions['person_labels'][shell] = 3
        regions['uncertain'][shell] = False
        regions['source_map'][shell] = 7
        candidate = fusion.resolve_unknown_regions(rgb, ev, regions)
        self.assertTrue((candidate['person_labels'][gap] == 3).all())
        self.assertTrue((candidate['source_map'][shell] == 7).all())
        rgb[:, 2] = 200
        blocked = fusion.resolve_unknown_regions(rgb, ev, regions)
        self.assertTrue((blocked['person_labels'][gap] == 255).all())
        rgb[:, 2] = 140
        regions['person_labels'][:, 2] = 1
        wrong_class = fusion.resolve_unknown_regions(rgb, ev, regions)
        self.assertTrue((wrong_class['person_labels'][gap] == 255).all())

    def test_outfit_is_not_a_generic_narrow_repair_with_a_custom_policy(self):
        ev, rgb, gap = seam_fixture(sides=(10, 10))
        _, candidate = evaluate(ev, rgb, dict(CANDIDATE, outfit_reference='off'))
        self.assertTrue((candidate['person_labels'][gap] == 255).all())
        self.assertEqual(candidate['component_repair']['seam_pixels'], 0)

    def test_custom_object_gate_and_provenance_are_respected(self):
        ev, rgb, _ = seam_fixture()
        ev['see_original_logits'][18, 0, 4] = .75
        policy = dict(CANDIDATE, see=.5, see_repair_parts=['face', 'mouth', 'hair', 'neck'])
        _, candidate = evaluate(ev, rgb, policy)
        self.assertEqual(candidate['person_labels'][0, 4], 255)
        self.assertTrue((candidate['person_labels'][1:, 4] == 3).all())
        with self.assertRaisesRegex(ValueError, 'uint8 integers'):
            fusion._policy(dict(CANDIDATE, source_codes={'consensus': '29'}))
        with self.assertRaisesRegex(ValueError, 'distinct unused'):
            fusion._policy(dict(CANDIDATE, source_codes={'consensus': 29}))
        self.assertEqual(fusion._policy({'source_codes': {'consensus': '29'}})['source_codes']['consensus'], '29')

    def test_vetoes_preserve_depth_transparency_features_objects_and_dark_lines(self):
        ev, rgb, gap = seam_fixture()
        rgb[0, gap[0]] = 45
        rgb[0, :4] = 65
        ev['see_original_logits'][8, 1, 4] = 3
        ev['see_original_logits'][18, 2, 4] = 2
        valid = np.ones(gap.shape, bool)
        valid[3, 4] = False
        _, candidate = evaluate(ev, rgb, valid_mask=valid)
        self.assertTrue((candidate['person_labels'][:2, 4] == 255).all())
        self.assertTrue(candidate['objects'][2, 4])
        self.assertEqual(candidate['person_labels'][3, 4], 255)
        self.assertTrue((candidate['person_labels'][4:, 4] == 3).all())

        broad = np.repeat(gap[:, 3:6].any(axis=1)[:, None], 3, axis=1)
        gap[:, 3:6] = broad
        for view in ('m2f_white', 'm2f_original'):
            soften(ev[view], gap, 3, 1)
        _, too_wide = evaluate(ev, rgb)
        self.assertEqual(too_wide['component_repair']['seam_pixels'], 0)
        self.assertEqual(too_wide['component_repair']['boundary_pixels'], 0)

    def test_filling_the_middle_does_not_split_unknown_into_two_islands(self):
        ev, rgb, _ = seam_fixture()
        valid = np.ones(rgb.shape[:2], bool)
        valid[:3, 4] = False
        valid[5:, 4] = False
        _, candidate = evaluate(ev, rgb, valid_mask=valid)
        self.assertTrue((candidate['person_labels'][:, 4] == 255).all())
        self.assertEqual(candidate['component_repair']['split_components_rejected'], 1)

    def test_outfit_requires_actual_hard_clip_provenance_foreground_and_connected_seeds(self):
        shape = (8, 11)
        original = np.full(shape, 10, np.uint8)
        labels = np.zeros(shape, np.uint8)
        labels[:, :4] = 10
        ev = evidence(labels, original=original)
        ev['see_original_logits'] = ev['see_logits'].copy()
        weak_white = labels == 0
        soften(ev['m2f_white'], weak_white, 0, 1)
        ev['see_original_logits'][13, :, 4:8] = 3
        ev['see_original_logits'][11, :, 9:] = 3
        ev['see_original_logits'][0, 0, 4] = 3
        ev['see_logits'][18, 1, 4] = 2
        ev['alpha'][2, 4] = .90
        valid = np.ones(shape, bool)
        valid[3, 4] = False
        strong_rival = np.zeros(shape, bool)
        strong_rival[4, 4] = True
        ev['m2f_white'][:, strong_rival] = evidence([[1]])['m2f_white'][:, 0]
        rgb = np.full((*shape, 3), 150, np.uint8)

        initial, candidate = evaluate(ev, rgb, valid_mask=valid)
        self.assertFalse(initial['_outfit_reference_removed'][4, 4])
        self.assertTrue(initial['_outfit_reference_removed'][5, 7])
        self.assertEqual(candidate['component_repair']['outfit_pixels'], 27)
        self.assertEqual(candidate['component_repair']['outfit_anchor_components'], 1)
        self.assertTrue((candidate['person_labels'][5:, 4:8] == 6).all())
        self.assertTrue((candidate['source_map'][5:, 4:8] == 31).all())
        self.assertTrue(candidate['protected'][5:, 4:8].all())
        self.assertTrue((candidate['person_labels'][:, 8:] == 255).all())
        self.assertEqual(candidate['person_labels'][0, 4], 255)
        self.assertNotEqual(candidate['person_labels'][1, 4], 6)
        self.assertTrue((candidate['person_labels'][2:5, 4] == 255).all())
        _, baseline = evaluate(ev, rgb, fusion.DEFAULT_POLICY, valid_mask=valid)
        self.assertNotIn('_outfit_reference_removed', baseline)
        self.assertFalse((baseline['person_labels'][:, 4:] == 6).any())

        ev['alpha'][0, 0] = .90
        _, too_few = evaluate(ev, rgb, valid_mask=valid)
        self.assertEqual(too_few['component_repair']['outfit_pixels'], 0)

    def test_hard_clips_accumulate_real_removals_and_distinguish_existing_conflict(self):
        ev = evidence([[10, 0, 0]], original=[[10, 10, 10]])
        ev['see_original_logits'] = ev['see_logits'].copy()
        soften(ev['m2f_white'], np.array([[False, True, False]]), 0, 1)
        initial = fusion.fuse_evidence(ev, CANDIDATE)
        np.testing.assert_array_equal(initial['_outfit_reference_removed'], [[False, True, False]])
        initial['person_labels'][0, 2] = 6
        second = semantic_repair.enforce_outfit_reference(initial, initial['policy'])
        np.testing.assert_array_equal(second['_outfit_reference_removed'], [[False, True, True]])
        np.testing.assert_array_equal(second['_outfit_reference_removed_conflict'], [[False, False, True]])

    def test_dual_neck_ear_and_nose_votes_veto_outfit_growth_or_anchors(self):
        shape = (8, 8)
        white = np.zeros(shape, np.uint8)
        white[:, :4] = 10
        rgb = np.full((*shape, 3), 150, np.uint8)
        for channel in (5, 7, 9):
            with self.subTest(channel=channel):
                ev = evidence(white, original=np.full(shape, 10, np.uint8))
                ev['see_original_logits'] = ev['see_logits'].copy()
                soften(ev['m2f_white'], white == 0, 0, 1)
                ev['see_original_logits'][11, :, 4:] = 3
                for view in ('see_logits', 'see_original_logits'):
                    ev[view][channel, 0, 4] = 3
                _, candidate = evaluate(ev, rgb)
                self.assertEqual(candidate['person_labels'][0, 4], 255)
                self.assertEqual(candidate['component_repair']['outfit_pixels'], 31)
                for view in ('see_logits', 'see_original_logits'):
                    ev[view][channel, 0, 0] = 3
                _, candidate = evaluate(ev, rgb)
                self.assertEqual(candidate['component_repair']['outfit_pixels'], 0)

    def test_pipeline_passes_source_alpha_reuses_inference_and_exports_final_manual_counts(self):
        ev, rgb, gap = seam_fixture()
        self.assertEqual(gap.sum(), 8)
        for view in ('m2f_white', 'm2f_original'):
            ev[view] = np.stack([cv2.resize(p, (768, 768), interpolation=cv2.INTER_NEAREST) for p in ev[view]])

        class Models:
            signature = 'component-repair-test'
            device = 'cpu'
            segments = 0
            prompts = 0

            def segment_evidence(self, _rgb, *, dual_view):
                self.segments += 1
                return ev

            def predict_candidates(self, rgb, prompt, *, mask_input=None):
                self.prompts += 1
                masks = np.zeros((3, *rgb.shape[:2]), bool)
                masks[:, 1, 1] = True
                return dict(masks=masks, scores=np.ones(3, np.float32), stability=np.ones(3, np.float32),
                            lowres=np.zeros((3, 256, 256), np.float32))

        models = Models()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, edit = root / 'source.png', root / 'edit.json'
            alpha = np.full(rgb.shape[:2], 255, np.uint8)
            alpha[-1, 4] = 0
            rgba = np.dstack([rgb, alpha])
            Image.fromarray(rgba).save(source)
            patch_mask = np.zeros_like(alpha)
            patch_mask[0, 4] = 255
            Image.fromarray(patch_mask).save(root / 'patch.png')
            edit.write_text(json.dumps(dict(
                version=2, size=[8, 8], source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                module_overrides={'outfit': 'patch.png'},
                sam_regions=[{'action': 'protect', 'positive': [[1 / 7, 1 / 7]]}],
            )), encoding='utf-8')
            l0 = L0()
            settings = dict(edits_path=edit, l0_fn=l0)
            baseline = fusion_pipeline.process_image(source, root / 'out', models, case_id='baseline',
                                                     policy=dict(fusion.DEFAULT_POLICY, max_tasks=0), **settings)
            candidate = fusion_pipeline.process_image(source, root / 'out', models, case_id='candidate',
                                                      policy=dict(CANDIDATE, max_tasks=0), **settings)
            self.assertNotIn('component_repair', baseline)
            self.assertEqual((models.segments, models.prompts, l0.calls), (1, 1, 1))
            self.assertTrue(candidate['cache_hits']['evidence'])
            self.assertEqual(candidate['cache_hits']['sam'], 1)
            case = root / 'out' / 'candidate'
            detail = json.loads((case / 'regions.json').read_text(encoding='utf-8'))
            report = candidate['component_repair']
            self.assertEqual(report, detail['component_repair'])
            self.assertEqual([report[key] for key in ('seam_pixels', 'final_seam_pixels', 'final_unknown_pixels')],
                             [7, 6, 1])
            with Image.open(case / 'person_labels.png') as labels, Image.open(case / 'source_map.png') as sources:
                self.assertEqual(labels.getpixel((4, 0)), 6)
                self.assertEqual(sources.getpixel((4, 0)), 11)
                self.assertEqual(labels.getpixel((4, 7)), 255)
            with Image.open(case / 'result.png') as result:
                np.testing.assert_array_equal(np.asarray(result)[-1, 4], rgba[-1, 4])


if __name__ == '__main__':
    unittest.main()
