"""Original-grid contour assignment through the fusion and cached-replay entry points."""

import unittest

import cv2
import numpy as np

from gpt_animeimage_denoise import auto_sam, fusion
from test_component_repair import seam_fixture, soften
from test_fusion import evidence


CONTOUR = dict(fusion.DEFAULT_POLICY, max_tasks=0, outfit_reference='off', unknown_resolution='contour-guided')
COMPONENT = dict(CONTOUR, unknown_resolution='component-guided')
SKIN = (227, 178, 150)
CLOTH = (62, 76, 98)
INK = (27, 30, 37)


def fixture(labels, gap, *, original_hint=1):
    ev = evidence(labels, original=labels)
    ev['see_original_logits'] = ev['see_logits'].copy()
    soften(ev['m2f_white'], gap, 1, 3)
    soften(ev['m2f_original'], gap, original_hint, 2)
    ev['alpha'][:] = .62  # The model's matte cannot decide an internal contour.
    return ev


def refine(rgb, ev, policy=CONTOUR, **kwargs):
    initial = fusion.fuse_evidence(ev, policy)
    return auto_sam.refine_regions(rgb, ev, initial, None, **kwargs)


def split_fixture(shape=(36, 44)):
    edge = shape[1] // 2
    labels = np.ones(shape, np.uint8)
    labels[:, edge:] = 10
    rgb = np.broadcast_to(np.array(SKIN, np.uint8), (*shape, 3)).copy()
    rgb[:, edge:] = CLOTH
    gap = np.zeros(shape, bool)
    gap[:, edge - 2:edge + 2] = True
    return labels, rgb, gap


class BoundaryAssignmentTests(unittest.TestCase):
    def test_closes_internal_ring_and_records_skin_and_outfit_despite_soft_matting(self):
        shape = (42, 50)
        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        arm = (x - 25) ** 2 + (y - 21) ** 2 <= 12 ** 2
        kernel = np.ones((3, 3), np.uint8)
        ring = cv2.dilate(arm.astype(np.uint8), kernel) != cv2.erode(arm.astype(np.uint8), kernel)
        rgb = np.where(arm[..., None], SKIN, CLOTH).astype(np.uint8)
        ev = fixture(np.where(arm, 1, 10), ring, original_hint=3)
        baseline = refine(rgb, ev, COMPONENT)
        self.assertTrue((baseline['person_labels'][ring] == 255).all())
        result = refine(rgb, ev)
        np.testing.assert_array_equal(result['person_labels'], np.where(arm, 1, 6))
        self.assertTrue((result['source_map'][ring & arm] == 32).all())
        self.assertTrue((result['source_map'][ring & ~arm] == 34).all())
        self.assertFalse(result['boundary_line_protection'].any())
        self.assertEqual(result['boundary_assignment']['changed_pixels'], int(ring.sum()))
        for key in ('person_labels', 'source_map', 'conflict', 'consensus', 'objects'):
            np.testing.assert_array_equal(result[key][~ring], baseline[key][~ring])

    def test_resolves_narrow_branches_connected_to_a_large_unclear_surface(self):
        labels, rgb, gap = split_fixture()
        wide = (slice(10, 26), slice(12, 33))
        gap[wide] = True
        rgb[wide] = (143, 131, 169)
        ev = fixture(labels, gap)
        result = refine(rgb, ev)
        self.assertTrue((result['person_labels'][wide] == 255).all())
        self.assertTrue((result['person_labels'][:7, 20:22] == 1).all())
        self.assertTrue((result['person_labels'][29:, 22:24] == 6).all())
        report = result['boundary_assignment']
        self.assertEqual(sum(report['unassigned_by_reason'].values()), report['unknown_after'])
        self.assertGreater(report['unassigned_by_reason']['local_support'], 0)
        self.assertGreater(report['unassigned_by_reason']['appearance'], 0)

    def test_thin_ink_is_assigned_to_adjacent_surface_and_protected_on_original_grid(self):
        labels, rgb, gap = split_fixture()
        rgb[:, 22] = INK
        result = refine(rgb, fixture(labels, gap))
        line = np.zeros(gap.shape, bool)
        line[:, 22] = True
        np.testing.assert_array_equal(result['boundary_line_protection'], line)
        self.assertTrue((result['person_labels'][line] == 6).all())
        self.assertTrue((result['source_map'][line] == 33).all())
        self.assertEqual(result['boundary_assignment']['line_protected_pixels'], line.sum())
        self.assertTrue((result['person_labels'] != 255).all())

    def test_finger_gap_uses_matching_nearby_cloth_across_a_decided_finger(self):
        shape = (28, 29)
        labels = np.ones(shape, np.uint8)
        labels[:, :8] = 10
        rgb = np.broadcast_to(np.array(SKIN, np.uint8), (*shape, 3)).copy()
        rgb[:, :8] = CLOTH
        gap = np.zeros(shape, bool)
        gap[6:12, 9:11] = True
        gap[15:19, 9:11] = True
        gap[21, 9] = True
        rgb[gap] = CLOTH
        rgb[15:19, 9:11] = (39, 92, 133)  # A different small surface.
        ev = fixture(labels, gap)
        for view in ('m2f_white', 'm2f_original'):
            soften(ev[view], gap, 1, 10)
        result = refine(rgb, ev)
        self.assertTrue((result['person_labels'][6:12, 9:11] == 6).all())
        self.assertFalse(result['boundary_line_protection'][6:12, 9:11].any())
        self.assertTrue((result['person_labels'][15:19, 9:11] == 255).all())
        self.assertEqual(result['person_labels'][21, 9], 255)

    def test_occluded_cloth_uses_context_past_a_few_incorrectly_classified_pixels(self):
        shape = (36, 55)
        labels = np.full(shape, 3, np.uint8)
        labels[:, :8] = 10
        rgb = np.broadcast_to(np.array((159, 127, 187), np.uint8), (*shape, 3)).copy()
        rgb[:, :8] = CLOTH
        gap = np.zeros(shape, bool)
        gap[6:15, 29:31] = True
        gap[21, 30] = True
        rgb[gap] = CLOTH
        rgb[8:11, 27:29] = CLOTH  # A few already-known pixels have the wrong class.
        ev = fixture(labels, gap)
        for view in ('m2f_white', 'm2f_original'):
            soften(ev[view], gap, 3, 10)
        result = refine(rgb, ev)
        self.assertTrue((result['person_labels'][6:15, 29:31] == 6).all())
        self.assertTrue((result['person_labels'][8:11, 27:29] == 3).all())
        self.assertEqual(result['person_labels'][21, 30], 255)
        self.assertFalse(result['boundary_line_protection'][gap].any())

    def test_known_two_color_mix_fills_antialias_but_unrelated_tone_stays_open(self):
        labels, rgb, gap = split_fixture()
        rgb[:, 22] = (np.asarray(SKIN) + CLOTH) // 2
        rgb[11:15, 22] = (134, 61, 183)
        result = refine(rgb, fixture(labels, gap))
        self.assertTrue((result['person_labels'][:11, 22] == 6).all())
        self.assertTrue((result['person_labels'][15:, 22] == 6).all())
        self.assertTrue((result['person_labels'][11:15, 22] == 255).all())
        self.assertFalse(result['boundary_line_protection'].any())

    def test_continuous_dark_skin_with_reliable_samples_does_not_turn_into_outfit(self):
        shape = (36, 55)
        labels = np.ones(shape, np.uint8)
        labels[:, :8] = 10
        rgb = np.broadcast_to(np.array(SKIN, np.uint8), (*shape, 3)).copy()
        rgb[:, :8] = CLOTH
        rgb[3:23, 21:40] = CLOTH  # Same hue as the garment, within a proven skin surface.
        gap = np.zeros(shape, bool)
        gap[6:15, 29:31] = True
        ev = fixture(labels, gap)
        for view in ('m2f_white', 'm2f_original'):
            soften(ev[view], gap, 1, 10)
        result = refine(rgb, ev)
        self.assertTrue((result['person_labels'][gap] == 1).all())
        self.assertTrue((result['source_map'][gap] == 32).all())
        self.assertFalse(result['boundary_line_protection'][gap].any())

    def test_coherent_occluded_patch_extends_past_uneven_semantic_votes(self):
        shape = (36, 55)
        labels = np.ones(shape, np.uint8)
        labels[:, :8] = 10
        rgb = np.broadcast_to(np.array(SKIN, np.uint8), (*shape, 3)).copy()
        rgb[:, :8] = CLOTH
        gap = np.zeros(shape, bool)
        gap[9:17, 29:32] = True
        gap[8, 33] = True  # Isolated similarly colored mark.
        rgb[gap] = CLOTH
        rgb[12, 29:32] = INK  # A separate stroke interrupts the RGB path.
        ev = fixture(labels, gap, original_hint=3)
        soften(ev['m2f_white'], gap, 1, 10)
        two_views = np.zeros_like(gap)
        two_views[9:11, 29:31] = True
        soften(ev['m2f_original'], two_views, 1, 10)
        result = refine(rgb, ev)
        self.assertTrue((result['person_labels'][9:12, 29:32] == 6).all())
        self.assertTrue(result['boundary_line_protection'][12, 29:32].all())
        self.assertTrue((result['person_labels'][13:17, 29:32] != 6).all())
        self.assertEqual(result['person_labels'][8, 33], 255)
        report = result['boundary_assignment']
        self.assertEqual(report['occluded_material'], {'anchor_pixels': 4, 'extension_pixels': 5})
        self.assertEqual(report['outfit_pixels'], 9)

    def test_background_reaches_open_hair_gap_but_cannot_cross_semantic_wall(self):
        shape = (36, 44)
        labels = np.full(shape, 3, np.uint8)
        labels[:, :8] = 0
        rgb = np.broadcast_to(np.array((38, 45, 79), np.uint8), (*shape, 3)).copy()
        pale = (211, 224, 236)
        rgb[:, :8] = pale
        gap = np.zeros(shape, bool)
        gap[12:15, 8:18] = True
        gap[22:25, 12:18] = True
        rgb[gap] = pale
        ev = fixture(labels, gap)
        ev['alpha'][:, :8] = .25
        ev['alpha'][12:15, 8:18] = .25
        ev['alpha'][22:25, 12:18] = .9
        result = refine(rgb, ev)
        self.assertTrue((result['person_labels'][12:15, 13:18] == 0).all())
        self.assertTrue((result['person_labels'][22:25, 12:18] != 0).all())
        for view in ('see_logits', 'see_original_logits'):
            ev[view][9, 12:15, 10:12] = 3.
        blocked = refine(rgb, ev)
        self.assertTrue((blocked['person_labels'][12:15, 13:18] == 255).all())

    def test_strong_see_class_across_decided_barrier_still_vetoes_assignment(self):
        shape = (20, 30)
        labels = np.full(shape, 3, np.uint8)
        labels[:, :8] = 1
        rgb = np.broadcast_to(np.array((94, 102, 123), np.uint8), (*shape, 3)).copy()
        rgb[:, :8] = SKIN
        gap = np.zeros(shape, bool)
        gap[:, 10] = True
        ev = fixture(labels, gap, original_hint=3)
        for view in ('see_logits', 'see_original_logits'):
            ev[view][9, 9, 10] = 3.
        result = refine(rgb, ev)
        self.assertEqual(result['person_labels'][9, 10], 255)
        self.assertEqual(result['person_labels'][10, 10], 3)

    def test_invisible_rgb_cannot_supply_contrast_to_neighboring_source_line(self):
        labels, rgb, gap = split_fixture()
        rgb[:, 22:24] = INK
        rgb[:, 24:] = CLOTH
        alpha = np.full(labels.shape, 255, np.uint8)
        alpha[:, 23] = 0
        ev = fixture(labels, gap)
        dark = refine(rgb, ev, source_alpha=alpha)
        rgb[:, 23] = 250
        light = refine(rgb, ev, source_alpha=alpha)
        for name in ('person_labels', 'source_map', 'boundary_line_protection'):
            np.testing.assert_array_equal(dark[name], light[name])
        self.assertFalse(dark['boundary_line_protection'].any())

    def test_keeps_older_stroke_labels_and_protects_only_visible_source_contrast(self):
        ev, rgb, gap = seam_fixture(shape=(32, 40))
        rgb[gap] = 112
        old = refine(rgb, ev, COMPONENT)
        self.assertTrue((old['source_map'][gap] == 29).all())
        current = refine(rgb, ev)
        np.testing.assert_array_equal(current['source_map'], old['source_map'])
        np.testing.assert_array_equal(current['boundary_line_protection'], gap)
        self.assertEqual(current['boundary_assignment']['line_pixels'], 0)
        replayed = fusion.assign_boundary_regions(rgb, ev, current)
        np.testing.assert_array_equal(replayed['boundary_line_protection'], gap)
        again = fusion.resolve_unknown_regions(rgb, ev, current)
        self.assertEqual(again['boundary_assignment']['line_protected_pixels'], gap.sum())
        for amount, visible in ((1, False), (128, False), (254, True)):
            with self.subTest(alpha=amount):
                alpha = np.full(gap.shape, amount, np.uint8)
                translucent = refine(rgb, ev, source_alpha=alpha)
                np.testing.assert_array_equal(translucent['person_labels'], old['person_labels'])
                self.assertEqual(translucent['boundary_line_protection'].any(), visible)

    def test_per_pixel_vetoes_do_not_block_an_entire_contour(self):
        labels, rgb, gap = split_fixture()
        ev = fixture(labels, gap)
        ev['see_original_logits'][18, 3, 22] = 3.
        ev['see_original_logits'][3, 8, 22] = 3.
        ev['m2f_white'][:, 12, 22] = evidence([[3]])['m2f_white'][:, 0, 0]
        ev['m2f_original'][:, 12, 22] = evidence([[10]])['m2f_white'][:, 0, 0]
        source_alpha = np.full(labels.shape, 255, np.uint8)
        source_alpha[16, 22] = 128
        source_alpha[20, 22] = 0
        result = refine(rgb, ev, source_alpha=source_alpha)
        self.assertTrue(result['objects'][3, 22])
        self.assertTrue((result['person_labels'][[8, 12, 16, 20], 22] == 255).all())
        self.assertTrue((result['person_labels'][[4, 9, 13, 17, 21], 22] == 6).all())
        report = result['boundary_assignment']['unassigned_by_reason']
        self.assertEqual(report['semantic_conflict'], 2)
        self.assertEqual(report['source_transparency'], 2)

        baseline = refine(rgb, ev, COMPONENT)
        baseline['suspected_objects'][5, 22] = True
        replayed = fusion.assign_boundary_regions(rgb, ev, baseline, source_alpha=source_alpha)
        self.assertEqual(replayed['person_labels'][5, 22], 255)
        self.assertEqual(replayed['boundary_assignment']['unassigned_by_reason']['object_evidence'], 1)

    def test_exterior_background_and_narrow_foreground_can_both_compete(self):
        labels, rgb, gap = split_fixture()
        labels[:, 22:] = 0
        rgb[:, 22:] = (49, 97, 156)
        ev = fixture(labels, gap)
        ev['alpha'][:, 22:] = .22
        result = refine(rgb, ev)
        np.testing.assert_array_equal(result['person_labels'], labels)
        self.assertTrue((result['source_map'][gap] == 32).all())
        self.assertFalse(result['boundary_line_protection'].any())

    def test_replay_matches_full_contour_and_preserves_manual_unknown(self):
        labels, rgb, gap = split_fixture()
        ev = fixture(labels, gap)
        baseline = refine(rgb, ev, COMPONENT)
        replayed = fusion.assign_boundary_regions(rgb, ev, baseline)
        direct = refine(rgb, ev)
        for key in ('person_labels', 'source_map', 'boundary_line_protection'):
            np.testing.assert_array_equal(replayed[key], direct[key])
        self.assertEqual(replayed['boundary_assignment'], direct['boundary_assignment'])
        self.assertTrue((baseline['person_labels'][gap] == 255).all())
        baseline['source_map'][0, 22] = 13  # Explicit manual protection on a known gap.
        manual = fusion.assign_boundary_regions(rgb, ev, baseline)
        self.assertEqual(manual['person_labels'][0, 22], 255)
        self.assertEqual(manual['source_map'][0, 22], 13)

    def test_lack_of_independent_source_evidence_preserves_real_uncertainty(self):
        labels, rgb, gap = split_fixture()
        rgb[:] = SKIN
        result = refine(rgb, fixture(labels, gap))
        self.assertTrue((result['person_labels'][gap] == 255).all())
        self.assertFalse(result['boundary_line_protection'].any())

    def test_tiny_tied_gaps_use_the_better_local_class_without_filling_a_long_seam(self):
        labels, rgb, gap = split_fixture()
        rgb[:] = 140
        tiny = (slice(2, 5), 21)
        larger = (slice(12, 25), 21)
        gap[:] = False
        gap[tiny] = gap[larger] = True
        ev = fixture(labels, gap)
        for view in ('m2f_white', 'm2f_original'):
            soften(ev[view], gap, 10, 1)

        result = refine(rgb, ev)

        self.assertTrue((result['person_labels'][tiny] == 6).all())
        self.assertTrue((result['source_map'][tiny] == result['policy']['source_codes']['contour_tiny']).all())
        self.assertTrue((result['person_labels'][larger] == 255).all())
        self.assertFalse(result['uncertain'][tiny].any())
        self.assertFalse(result['boundary_line_protection'][tiny].any())

    def test_tiny_ink_gets_a_region_and_keeps_its_original_pixels(self):
        labels, rgb, gap = split_fixture()
        rgb[:] = 140
        rgb[:, 21] = INK
        gap[:] = False
        stroke = (slice(8, 11), 21)
        gap[stroke] = True
        ev = fixture(labels, gap)
        for view in ('m2f_white', 'm2f_original'):
            soften(ev[view], gap, 10, 1)

        result = refine(rgb, ev)

        self.assertTrue(np.isin(result['person_labels'][stroke], (1, 6)).all())
        self.assertTrue(result['boundary_line_protection'][stroke].all())

    def test_tiny_gaps_respect_suspected_objects_manual_protection_and_transparency(self):
        labels, rgb, gap = split_fixture()
        rgb[:] = 140
        gap[:] = False
        rows = [3, 8, 13, 18, 23]
        gap[rows, 21] = True
        ev = fixture(labels, gap)
        baseline = refine(rgb, ev, COMPONENT)
        baseline['suspected_objects'][3, 21] = True
        baseline['source_map'][8, 21] = 13
        ev['see_original_logits'][3, 13, 21] = 3.  # A possible eye, not a surface gap.
        source_alpha = np.full(labels.shape, 255, np.uint8)
        source_alpha[18, 21] = 0

        result = fusion.assign_boundary_regions(rgb, ev, baseline, source_alpha=source_alpha)

        self.assertTrue((result['person_labels'][rows[:-1], 21] == 255).all())
        self.assertEqual(result['person_labels'][23, 21], 1)
        self.assertEqual(result['source_map'][8, 21], 13)


if __name__ == '__main__':
    unittest.main()
