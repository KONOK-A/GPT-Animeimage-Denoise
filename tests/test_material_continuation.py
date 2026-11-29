"""The final material pass extends only independently supported contours."""

import unittest

import numpy as np

from gpt_animeimage_denoise import fusion
from test_boundary_assignment import CONTOUR, SKIN, fixture
from test_component_repair import soften


HAIR = (41, 52, 71)


def strand_fixture():
    shape = (48, 76)
    labels = np.ones(shape, np.uint8)
    labels[18:30, :12] = 3
    gap = np.zeros(shape, bool)
    gap[21:27, 12:33] = True
    labels[gap] = 3
    rgb = np.where((labels == 3)[..., None], HAIR, SKIN).astype(np.uint8)
    rgb[21:27, 12:33] += np.arange(21, dtype=np.uint8)[None, :, None] // 4
    ev = fixture(labels, gap, original_hint=3)
    for name in ('m2f_white', 'm2f_original'):
        soften(ev[name], gap, 3, 1)
    for name in ('see_logits', 'see_original_logits'):
        ev[name][0, gap] = 3.
    ev['alpha'][:] = .8
    regions = fusion.fuse_evidence(ev, CONTOUR)
    regions['person_labels'][gap] = 255
    regions['uncertain'][gap] = True
    regions['source_map'][gap] = regions['policy']['source_codes']['unknown']
    regions['boundary_line_protection'] = np.zeros(shape, bool)
    return rgb, ev, regions, gap


def added(rgb, evidence, regions, **kwargs):
    positions, groups, report = fusion.material_continuations(rgb, evidence, regions, **kwargs)
    labels = regions['person_labels'].copy()
    labels.flat[positions] = groups
    return labels, report


class MaterialContinuationTests(unittest.TestCase):
    def test_long_same_material_strand_uses_the_same_replay_and_production_algorithm(self):
        rgb, ev, old, gap = strand_fixture()
        labels, report = added(rgb, ev, old)
        self.assertEqual(labels[24, 30], 3)
        self.assertEqual(old['person_labels'][24, 30], 255)
        self.assertEqual(report['by_group']['hair'], report['changed_pixels'])
        np.testing.assert_array_equal(labels[~gap], old['person_labels'][~gap])
        production = fusion.assign_boundary_regions(rgb, ev, old)
        self.assertEqual(production['person_labels'][24, 30], 3)
        self.assertEqual(production['source_map'][24, 30], 35)
        np.testing.assert_array_equal(production['boundary_line_protection'], old['boundary_line_protection'])
        summed = sum(production['boundary_assignment']['unassigned_by_reason'].values())
        self.assertEqual(summed, production['boundary_assignment']['unknown_after'])

    def test_strong_source_crossing_blocks_an_otherwise_matching_strand(self):
        rgb, ev, old, _ = strand_fixture()
        rgb[21:27, 22:24] = (210, 192, 173)
        labels, _ = added(rgb, ev, old)
        self.assertEqual(labels[24, 19], 3)
        self.assertEqual(labels[24, 30], 255)

    def test_nearby_wrong_color_same_class_seed_cannot_explain_the_tip(self):
        rgb, ev, old, _ = strand_fixture()
        rgb[18:30, :12] = (237, 175, 129)
        labels, report = added(rgb, ev, old)
        self.assertEqual(labels[24, 30], 255)
        self.assertEqual(report['changed_pixels'], 0)

    def test_equivalent_nearby_other_surface_keeps_bilateral_ambiguity(self):
        rgb, ev, old, _ = strand_fixture()
        rgb[27:35, 26:40] = HAIR
        labels, report = added(rgb, ev, old)
        self.assertEqual(labels[24, 30], 255)
        self.assertGreater(report['competing_pixels'], 0)

    def test_matte_object_and_semantic_bands_cannot_be_used_as_transit(self):
        for block in ('matte', 'alpha', 'object', 'semantic', 'line'):
            with self.subTest(block=block):
                rgb, ev, old, _ = strand_fixture()
                alpha = np.full(old['person_labels'].shape, 255, np.uint8)
                if block == 'matte':
                    ev['alpha'][21:27, 22:24] = .23
                elif block == 'alpha':
                    alpha[21:27, 22:24] = 0
                elif block == 'object':
                    old['suspected_objects'][21:27, 22:24] = True
                elif block == 'line':
                    old['boundary_line_protection'][21:27, 22:24] = True
                else:
                    for name in ('see_logits', 'see_original_logits'):
                        ev[name][9, 21:27, 22:24] = 3.
                labels, _ = added(rgb, ev, old, source_alpha=alpha)
                self.assertEqual(labels[24, 30], 255)

    def test_matching_color_without_independent_positive_votes_remains_unknown(self):
        rgb, ev, old, gap = strand_fixture()
        ev['see_original_logits'][0, gap] = -4.
        labels, report = added(rgb, ev, old)
        self.assertEqual(labels[24, 30], 255)
        self.assertEqual(report['positive_pixels'], 0)


if __name__ == '__main__':
    unittest.main()
