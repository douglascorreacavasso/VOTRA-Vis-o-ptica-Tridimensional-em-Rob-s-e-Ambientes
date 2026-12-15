import unittest
from votra.timebase import FrameClock


class FrameClockTests(unittest.TestCase):
    def test_file_time_independent_of_processing_latency(self):
        c = FrameClock(file_source=True, fps=25)
        self.assertEqual(c.sample(0, 100), (0., "video_nominal_fps"))
        self.assertEqual(c.sample(1, 108), (.04, "video_nominal_fps"))

    def test_invalid_fps_suppresses_velocity(self):
        for fps in (0., float("nan"), -1.):
            c = FrameClock(file_source=True, fps=fps)
            t, source = c.sample(0, 10)
            scene = {"tracks": [{"speed_m_s": 100, "velocity_px_s": [1, 2],
                                 "velocity_xyz_m_s": [1, 2, 3]}]}
            c.annotate(scene, t, source, 10)
            self.assertEqual(scene["tracking_time_unit"], "frame")
            self.assertTrue(all(v is None for v in scene["tracks"][0].values()))

    def test_live_clock(self):
        c = FrameClock()
        self.assertEqual(c.sample(0, 1.2), (1.2, "capture_return_monotonic"))
        self.assertEqual(c.sample(1, 1.5)[0], 1.5)
        with self.assertRaises(ValueError):
            c.sample(2, 1.5)

    def test_nominal_fps_explicitly_approximate(self):
        c = FrameClock(file_source=True, fps=30)
        t, source = c.sample(0, 10)
        scene = c.annotate({}, t, source, 10)
        self.assertEqual(scene["velocity_time_basis"], "approximate")
        self.assertEqual(scene["timestamp_monotonic_s"], 10)
        self.assertEqual(scene["tracking_timestamp"], 0)


if __name__ == "__main__":
    unittest.main()
