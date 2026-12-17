import cv2
from pathlib import Path

from gesture import GestureDetector
from player import VideoPlayer


# Create gesture detector
detector = GestureDetector()

# Find fish dance video
video_path = Path(__file__).parent / "fish_dance.mov"

# Create video player
player = VideoPlayer(video_path)

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Could not access camera")
    exit()


while True:

    success, frame = camera.read()

    if not success:
        print("Could not read camera frame")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # Detect gestures
    hand_near_mouth, waving, frame = detector.detect(frame)

    # Check gesture
    if hand_near_mouth and waving:

        message = "SCUBA GESTURE DETECTED!"

        if not player.is_playing:
            player.play()

    else:

        message = "Show the gesture..."

        if player.is_playing:
            player.stop()

    # Get fish video frame
    fish_frame = player.tick()

    # Display message on camera
    cv2.putText(
        frame,
        message,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # If fish is playing, create split screen
    if fish_frame is not None:

        # Resize fish to same height as camera
        height = frame.shape[0]
        width = int(
            fish_frame.shape[1] *
            height /
            fish_frame.shape[0]
        )

        fish_frame = cv2.resize(
            fish_frame,
            (width, height)
        )

        # Make both panels the same width
        target_width = frame.shape[1]

        fish_frame = cv2.resize(
            fish_frame,
            (target_width, height)
        )

        # Side-by-side
        combined = cv2.hconcat(
            [frame, fish_frame]
        )

    else:

        # Before gesture, show only camera
        combined = frame

    # Show final output
    cv2.imshow(
        "Scuba Dance Tracker",
        combined
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Cleanup
camera.release()
detector.close()

if player.is_playing:
    player.stop()

cv2.destroyAllWindows()