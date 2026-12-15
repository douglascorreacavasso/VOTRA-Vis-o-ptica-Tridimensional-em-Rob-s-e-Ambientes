"""Time base for tracking: video frame time is not inference wall time."""
import math


class FrameClock:
    def __init__(self, *, file_source=False, fps=0.):
        self.file_source = bool(file_source)
        self.fps = float(fps)
        self.nominal = math.isfinite(self.fps) and self.fps > 0
        self.last = None

    def sample(self, index, arrival):
        """index starts at zero; arrival is monotonic time at capture return."""
        if not isinstance(index, int) or index < 0 or not math.isfinite(arrival):
            raise ValueError("Invalid frame timing")
        if self.file_source:
            if self.nominal:
                t = index / self.fps
                source = "video_nominal_fps"
            else:
                t = float(index)
                source = "frame_index_unscaled"
        else:
            t = float(arrival)
            source = "capture_return_monotonic"
        if not math.isfinite(t) or (self.last is not None and t <= self.last):
            raise ValueError("Frame timing must strictly increase")
        self.last = t
        return t, source

    @staticmethod
    def annotate(scene, tracking_time, source, arrival):
        # Preserve the original monotonic field as wall-clock capture-return time.
        scene["timestamp_monotonic_s"] = float(arrival)
        scene["tracking_timestamp"] = float(tracking_time)
        scene["tracking_time_source"] = source
        scene["tracking_time_unit"] = "frame" if source == "frame_index_unscaled" else "s"
        # Nominal FPS cannot establish physical speed for variable-rate files.
        # Live arrival time can include decode/processing/buffer latency.
        scene["velocity_time_basis"] = (
            "unavailable" if source == "frame_index_unscaled" else "approximate"
        )
        if source == "frame_index_unscaled":
            for track in scene.get("tracks", []):
                for key in ("velocity_px_s", "velocity_xyz_m_s", "speed_m_s"):
                    track[key] = None
        return scene
