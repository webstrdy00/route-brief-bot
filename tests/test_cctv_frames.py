import unittest
from dataclasses import replace

from cctv_frames import Frame, SYNTHETIC_SCENE, Scene, inspect_frames, synthetic_frames


class CctvFrameTests(unittest.TestCase):
    def setUp(self):
        self.captured_at = 1000.0
        self.passing = synthetic_frames("passing", self.captured_at)

    def inspect(self, frames, now=None, scene=SYNTHETIC_SCENE):
        return inspect_frames(frames, scene, self.captured_at if now is None else now)

    def test_passing_and_queue_come_from_pixels(self):
        for kind, passing, congested in (
            ("passing", True, False),
            ("queued", False, True),
            ("passing_queued", True, True),
        ):
            with self.subTest(kind=kind):
                observation = self.inspect(synthetic_frames(kind, self.captured_at))
                self.assertEqual(observation.status, "observed")
                self.assertIs(observation.passing, passing)
                self.assertIs(observation.congested, congested)
                self.assertEqual(observation.captured_at, self.captured_at)

    def test_positive_crossing_requires_the_expected_direction(self):
        backwards = replace(SYNTHETIC_SCENE, direction=-1)
        observation = self.inspect(self.passing, scene=backwards)
        self.assertIs(observation.passing, False)

        reverse_motion = tuple(
            replace(frame, pixels=reversed_frame.pixels)
            for frame, reversed_frame in zip(self.passing, reversed(self.passing))
        )
        self.assertIs(self.inspect(reverse_motion, scene=backwards).passing, True)

    def test_supports_a_vertical_lane(self):
        frames = tuple(
            Frame(
                frame.captured_at,
                frame.height,
                frame.width,
                bytes(
                    frame.pixels[y * frame.width + x]
                    for x in range(frame.width)
                    for y in range(frame.height)
                ),
            )
            for frame in self.passing
        )
        scene = Scene(roi=(2, 2, 22, 62), line=32, axis="y")
        self.assertIs(self.inspect(frames, scene=scene).passing, True)

    def test_first_half_queue_alone_is_not_persistent(self):
        queued = synthetic_frames("queued", self.captured_at)
        frames = queued[:20] + self.passing[20:]
        observation = self.inspect(frames)
        self.assertIs(observation.passing, True)
        self.assertIs(observation.congested, False)

    def test_empty_view_does_not_supply_a_congestion_result(self):
        observation = self.inspect(synthetic_frames("empty", self.captured_at))
        self.assertEqual(observation.status, "observed")
        self.assertEqual(observation.reason, "few_vehicles")
        self.assertIs(observation.passing, False)
        self.assertIsNone(observation.congested)

    def test_frozen_pixels_fail_even_with_advancing_timestamps(self):
        frames = tuple(replace(frame, pixels=self.passing[10].pixels) for frame in self.passing)
        observation = self.inspect(frames)
        self.assertEqual((observation.status, observation.reason), ("unavailable", "frozen"))
        self.assertIsNone(observation.passing)
        self.assertIsNone(observation.congested)

    def test_saturated_view_is_obscured(self):
        frames = tuple(replace(frame, pixels=bytes(len(frame.pixels))) for frame in self.passing)
        observation = self.inspect(frames)
        self.assertEqual((observation.status, observation.reason), ("unavailable", "obscured"))

    def test_eighty_percent_frame_coverage_is_inclusive(self):
        for missing, status in ((8, "observed"), (9, "unavailable")):
            with self.subTest(missing=missing):
                frames = tuple(
                    replace(frame, pixels=b"") if 0 < index <= missing else frame
                    for index, frame in enumerate(self.passing)
                )
                self.assertEqual(self.inspect(frames).status, status)

    def test_partial_clip_and_still_are_not_movement_evidence(self):
        self.assertEqual(self.inspect(self.passing[-1:]).status, "still_only")
        observation = self.inspect(self.passing[1:])
        self.assertEqual(observation.reason, "short_window")
        self.assertIsNone(observation.passing)

    def test_freshness_includes_exactly_120_seconds(self):
        fresh = self.inspect(self.passing, self.captured_at + 120)
        stale = self.inspect(self.passing, self.captured_at + 121)
        self.assertEqual(fresh.status, "observed")
        self.assertEqual(stale.status, "stale")
        self.assertIsNone(stale.passing)

    def test_invalid_latest_pixels_cannot_make_an_older_clip_fresh(self):
        frames = self.passing[:-1] + (replace(self.passing[-1], pixels=b""),)
        observation = self.inspect(frames, self.captured_at + 120)
        self.assertEqual(observation.status, "stale")
        self.assertEqual(observation.captured_at, self.captured_at - 0.5)

    def test_unknown_future_and_out_of_order_frame_times(self):
        no_timestamp = self.passing[:-1] + (replace(self.passing[-1], captured_at=None),)
        cases = (
            (no_timestamp, self.captured_at, "missing_capture_time"),
            (self.passing, self.captured_at - 1, "future_capture_time"),
            (tuple(reversed(self.passing)), self.captured_at, "invalid_capture_order"),
        )
        for frames, now, reason in cases:
            with self.subTest(reason=reason):
                observation = self.inspect(frames, now)
                self.assertEqual((observation.status, observation.reason), ("time_unknown", reason))
                self.assertIsNone(observation.passing)


if __name__ == "__main__":
    unittest.main()
