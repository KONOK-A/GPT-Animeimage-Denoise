import unittest

import numpy as np

from gpt_animeimage_denoise.editor import MODULES
from gpt_animeimage_denoise.review_groups import build_review_groups


class ReviewGroupsTest(unittest.TestCase):
    def setUp(self):
        self.labels = np.full((960, 960), MODULES['skin'], dtype=np.uint8)
        self.unknown = np.zeros_like(self.labels, dtype=bool)
        self.objects = np.zeros_like(self.unknown)

    def build(self, *, alpha=None, settings=None, suspected=None):
        return build_review_groups(self.labels, self.objects, self.unknown, alpha,
                                   settings=settings or {}, suspected_objects=suspected)

    def test_component_distance_uses_pixels_inside_boxes_and_diagonal_connectivity(self):
        self.unknown[40, 40:57] = True
        self.unknown[40:57, 40] = True
        self.unknown[57, 41] = True  # Diagonally joins the long side of the L.
        self.unknown[40, [58, 64, 71]] = True  # Gaps of two, six, and seven pixels.
        self.unknown[56, 56] = True  # Inside the L's box but far from the L itself.

        review = self.build()
        self.assertEqual(review.component_count, 5)
        self.assertEqual(review.group_count, 3)
        groups = {group.bbox: group.pixels for group in review.groups}
        self.assertEqual(groups, {(40, 40, 65, 58): 36, (71, 40, 72, 41): 1, (56, 56, 57, 57): 1})

    def test_close_components_require_equal_neighbor_sets_including_background_and_objects(self):
        self.unknown[20, [20, 25, 30, 35]] = True
        self.labels[19, 25] = MODULES['background']
        self.objects[19, 30] = True
        self.objects[19, 35] = True
        review = self.build()
        self.assertEqual(review.component_count, 4)
        self.assertEqual(review.group_count, 3)
        self.assertEqual(review.groups[0].bbox, (30, 20, 36, 21))
        self.assertEqual(review.groups[0].reasons, ('object_contact', 'strength_boundary'))

    def test_group_extent_caps_a_chain_and_leaves_long_components_separate(self):
        self.unknown[50, 10:95:5] = True
        self.unknown[80, 10:83] = True
        self.unknown[80, 85] = True
        result = self.build()
        self.assertEqual(result.component_count, 19)
        self.assertEqual({group.bbox for group in result.groups}, {
            (10, 50, 81, 51), (85, 50, 91, 51), (10, 80, 83, 81), (85, 80, 86, 81),
        })

    def test_priorities_include_effective_strength_area_and_feather(self):
        self.labels[:250, 120:250] = MODULES['outfit']
        self.unknown[30, 119] = True
        self.unknown[60, 300] = True
        self.labels[59, 300] = MODULES['eyes']
        self.unknown[90, 300] = True
        self.labels[89, 300] = MODULES['mouth']
        self.unknown[120, 300] = True
        self.unknown[130, 310] = True
        self.objects[130, 310] = True
        suspect = np.zeros_like(self.unknown)
        suspect[120, 301] = True
        self.unknown[320:342, 300:322] = True
        self.unknown[500, 300:380] = True
        settings = {'modules': ['skin', 'outfit']}

        initial = self.build(settings=settings, suspected=suspect)
        self.assertEqual(initial.component_count, 7)
        self.assertEqual(initial.focus_count, 6)
        by_origin = {group.bbox[:2]: group.reasons for group in initial.groups}
        self.assertEqual(by_origin[(119, 30)], ())
        self.assertEqual(by_origin[(300, 60)], ('eyes_or_mouth', 'strength_boundary'))
        self.assertEqual(by_origin[(300, 90)], ('eyes_or_mouth', 'strength_boundary'))
        self.assertEqual(by_origin[(300, 120)], ('object_contact',))
        self.assertEqual(by_origin[(310, 130)], ('object_contact',))
        self.assertEqual(by_origin[(300, 320)], ('group_area', 'feather_area'))
        self.assertEqual(by_origin[(300, 500)], ('feather_area',))
        self.assertEqual([group.bbox[1] for group in initial.groups], [120, 130, 60, 90, 500, 320, 30])

        flipped = self.build(settings={**settings, 'part_strengths': {'outfit': 0.4}}, suspected=suspect)
        self.assertEqual(flipped.focus_count, 7)
        self.assertEqual(flipped.groups[4].reasons, ('strength_boundary',))
        np.testing.assert_array_equal(flipped.focus_mask, self.unknown)
        disabled = self.build(settings={**settings, 'strength': 0}, suspected=suspect)
        self.assertEqual(disabled.focus_count, 5)
        self.assertFalse(disabled.focus_mask[30, 119])
        self.assertFalse(disabled.focus_mask[500, 300])

    def test_transparent_pixels_do_not_contribute_to_components_or_contacts(self):
        alpha = np.full(self.labels.shape, 255, np.uint8)
        alpha[41, 41] = 0
        alpha[60, 60] = 0
        self.unknown[40, 40] = True
        self.unknown[41, 41] = True
        self.unknown[60, 60] = True
        self.labels[41, 41] = MODULES['eyes']
        suspect = np.zeros_like(self.unknown)
        suspect[41, 41] = True

        review = self.build(alpha=alpha, suspected=suspect)
        self.assertEqual((review.component_count, review.group_count, review.focus_count), (1, 1, 0))
        self.assertEqual(review.groups[0].bbox, (40, 40, 41, 41))
        self.assertFalse(review.focus_mask.any())
        alpha[40, 40] = 0
        self.assertEqual(self.build(alpha=alpha, suspected=suspect).groups, ())

    def test_all_groups_remain_available_in_stable_image_order(self):
        self.unknown[10:210:10, 10:210:10] = True
        review = self.build()
        self.assertEqual((review.component_count, review.group_count, review.focus_count), (400, 400, 0))
        self.assertEqual(review.groups[0].bbox, (10, 10, 11, 11))
        self.assertEqual(review.groups[-1].bbox, (200, 200, 201, 201))
