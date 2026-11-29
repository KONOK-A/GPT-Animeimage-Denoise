"""Independent replay of source-continuous garment patch corrections."""

import unittest

import numpy as np

from gpt_animeimage_denoise import fusion
from test_boundary_assignment import CONTOUR, SKIN, fixture
from test_component_repair import soften
from test_fusion import evidence


BASE_CLOTH = np.array((66, 88, 128), np.uint8)


def folded_patch():
    shape = (52, 72)
    old_labels = np.ones(shape, np.uint8)
    old_labels[8:20, :9] = 6
    patch = np.zeros(shape, bool)
    patch[12:17, 18:33] = True
    separate = np.zeros(shape, bool)
    separate[12:17, 34:37] = True
    line = np.zeros(shape, bool)
    line[12:17, 33] = True
    old_labels[patch | separate | line] = 255
    already_skin = np.zeros(shape, bool)
    already_skin[12:17, 24] = True
    old_labels[already_skin] = 1
    r, c = np.indices(shape)
    shading = (c - 18) + (r - 12) * 2
    rgb = np.broadcast_to(np.asarray(SKIN, np.uint8), (*shape, 3)).copy()
    rgb[old_labels == 6] = BASE_CLOTH + 4
    rgb[patch | separate] = BASE_CLOTH + shading[patch | separate, None]
    rgb[line] = (25, 29, 40)
    ev = fixture(np.where(old_labels == 6, 10, 1), old_labels == 255)
    soften(ev['m2f_white'], patch | separate, 1, 10)
    partial = np.zeros(shape, bool)
    partial[12:14, 19:23] = True
    soften(ev['m2f_original'], partial, 1, 10)
    # Later rows can prefer skin in both views without decisive probabilities.
    soften(ev['m2f_original'], patch & (r >= 14) & ~already_skin, 1, 2)
    f2 = fusion.fuse_evidence(ev, CONTOUR)
    f2['person_labels'][:] = old_labels
    f2['person_labels'][patch | separate] = 1
    f2['source_map'][patch | separate] = 32
    f2['source_map'][already_skin] = 3
    f2['source_map'][15, 29] = 35
    f2['person_labels'][16, 32] = 255
    f2['source_map'][16, 32] = 6
    f2['person_labels'][13:15, 18:21] = 6
    f2['source_map'][13:15, 18:21] = 34
    f2['boundary_line_protection'] = line.copy()
    return rgb, ev, f2, old_labels, patch, separate, already_skin


def replay(rgb, ev, f2, original):
    positions, groups, report = fusion.cloth_patch_assignments(rgb, ev, f2, original)
    labels = f2['person_labels'].copy()
    labels.flat[positions] = groups
    return labels, report


class ClothPatchTests(unittest.TestCase):
    def test_consistent_folds_recover_full_patch_past_weak_and_existing_skin_labels(self):
        rgb, ev, f2, old, patch, separate, already_skin = folded_patch()
        original_f2 = f2['person_labels'].copy()
        labels, report = replay(rgb, ev, f2, old)
        self.assertTrue((labels[patch & ~already_skin] == 6).all())
        self.assertTrue((labels[already_skin] == 1).all())
        self.assertTrue((labels[separate] == 1).all())
        np.testing.assert_array_equal(f2['person_labels'], original_f2)
        np.testing.assert_array_equal(labels[old != 255], old[old != 255])
        self.assertEqual(report['reassigned_material_pixels'], 1)
        self.assertEqual(report['newly_assigned_unknown_pixels'], 1)
        self.assertEqual(report['prior_skin_in_patch_pixels'], 5)
        self.assertEqual(report['updated_pixels'], int((labels != original_f2).sum()))

    def test_dark_skin_with_a_solid_original_core_is_not_taken_by_the_cloth_patch(self):
        rgb, ev, f2, old, _, _, _ = folded_patch()
        rgb[7:12, 27:33] = BASE_CLOTH + 14
        labels, _ = replay(rgb, ev, f2, old)
        self.assertEqual(labels[12, 28], 1)
        self.assertEqual(labels[15, 22], 6)

    def test_distinct_source_ink_stops_the_patch_even_without_previous_line_protection(self):
        rgb, ev, f2, old, _, separate, _ = folded_patch()
        f2['boundary_line_protection'][:] = False
        labels, _ = replay(rgb, ev, f2, old)
        self.assertTrue((labels[separate] == 1).all())

    def test_open_same_color_cuff_is_not_an_occluded_pocket(self):
        for mislabeled_width in (0, 1, 2):
            with self.subTest(mislabeled_width=mislabeled_width):
                rgb, ev, f2, old, patch, _, _ = folded_patch()
                hem = slice(13, 18 - mislabeled_width)
                old[12:17, hem] = 6
                f2['person_labels'][12:17, hem] = 6
                rgb[12:17, 13:18] = BASE_CLOTH
                labels, report = replay(rgb, ev, f2, old)
                np.testing.assert_array_equal(labels[patch], f2['person_labels'][patch])
                self.assertEqual(report['updated_pixels'], 0)

    def test_no_cloth_support_in_either_view_preserves_weak_skin(self):
        rgb, ev, f2, old, _, _, _ = folded_patch()
        unsupported = np.zeros(old.shape, bool)
        unsupported[12:16, 31:33] = True
        for view in ('m2f_white', 'm2f_original'):
            soften(ev[view], unsupported, 1, 2)
        labels, _ = replay(rgb, ev, f2, old)
        self.assertTrue((labels[unsupported] == 1).all())
        self.assertEqual(labels[15, 28], 6)

    def test_independent_semantics_create_a_barrier_across_the_source_patch(self):
        for barrier in ('opposed_m2f', 'bare_neck', 'ear', 'known_skin'):
            with self.subTest(barrier=barrier):
                rgb, ev, f2, old, _, _, prior_skin = folded_patch()
                wall = np.zeros(old.shape, bool)
                wall[12:17, 25] = True
                if barrier == 'opposed_m2f':
                    ev['m2f_white'][:, wall] = evidence([[10]])['m2f_white'][:, 0, 0, None]
                    ev['m2f_original'][:, wall] = evidence([[1]])['m2f_white'][:, 0, 0, None]
                elif barrier == 'known_skin':
                    wall = prior_skin
                    for view in ('m2f_white', 'm2f_original'):
                        ev[view][:, wall] = np.log(.001)
                        ev[view][1, wall] = np.log(.80)
                        ev[view][10, wall] = np.log(.19)
                else:
                    channel = 9 if barrier == 'bare_neck' else 5
                    for view in ('see_logits', 'see_original_logits'):
                        ev[view][channel, wall] = 4.
                labels, _ = replay(rgb, ev, f2, old)
                self.assertEqual(labels[15, 22], 6)
                self.assertTrue((labels[wall] == 1).all())
                np.testing.assert_array_equal(labels[12:17, 26:33], f2['person_labels'][12:17, 26:33])


if __name__ == '__main__':
    unittest.main()
