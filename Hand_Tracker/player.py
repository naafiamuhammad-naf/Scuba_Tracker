from pathlib import Path
import cv2


class VideoPlayer:
    """
    Loads and plays a local video clip.
    The current frame can be returned to main.py
    for split-screen display.
    """

    def __init__(
        self,
        video_path: Path,
        play_speed: float = 1.0
    ):
        self.video_path = video_path
        self.play_speed = play_speed

        self.cap = cv2.VideoCapture(str(video_path))

        if not self.cap.isOpened():
            raise FileNotFoundError(
                f"Could not open video: {video_path}"
            )

        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(
            self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        self._playing = False
        self._current_frame = None

    @property
    def is_playing(self) -> bool:
        return self._playing

    def play(self) -> None:
        if self._playing:
            return

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._playing = True

    def stop(self) -> None:
        self._playing = False
        self._current_frame = None

        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def tick(self):
        """
        Read the next video frame and return it.
        """

        if not self._playing:
            return None

        ok, frame = self.cap.read()

        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()

        if ok:
            self._current_frame = frame
            return frame

        return None