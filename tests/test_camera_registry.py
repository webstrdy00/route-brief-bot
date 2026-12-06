import unittest
from unittest.mock import patch

from camera_registry import _read_directions, operator_direction


class OperatorRegisterTests(unittest.TestCase):
    def test_matching_current_and_similar_camera_names(self):
        note = operator_direction('[수도권제1순환선] 청계운중교')
        self.assertIn('판교', note)
        self.assertIn('화면 차로 아님', note)
        self.assertEqual(operator_direction('[경부선] 청계운중교'), '')
        self.assertEqual(operator_direction('[수도권제1순환선] 청계운중'), '')

    def test_repeated_or_inactive_units_cannot_supply_a_direction(self):
        row = {'노선명':'도로', 'CCTV명':'중앙', '방향':'서쪽', '운영상태':'정상'}
        for rows in ([row, row], [row, dict(row, 방향='동쪽')], [dict(row, 운영상태='가동중지')]):
            with self.subTest(rows=rows), patch('camera_registry._directions', return_value=_read_directions(rows)):
                self.assertEqual(operator_direction('[도로] 중앙'), '')
