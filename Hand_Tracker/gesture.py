import cv2
import mediapipe as mp
import math


class GestureDetector:

    def __init__(self):
        # Hand detection
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Face detection
        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Used for detecting waving
        self.previous_x = None
        self.wave_count = 0
        self.wave_timer = 0

    def detect(self, frame):

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        hand_results = self.hands.process(rgb_frame)
        face_results = self.face_mesh.process(rgb_frame)

        mouth_x = None
        mouth_y = None

        # -------------------------
        # Find the mouth
        # -------------------------

        if face_results.multi_face_landmarks:

            face = face_results.multi_face_landmarks[0]

            upper_lip = face.landmark[13]
            lower_lip = face.landmark[14]

            mouth_x = (upper_lip.x + lower_lip.x) / 2
            mouth_y = (upper_lip.y + lower_lip.y) / 2

        # -------------------------
        # Find hands
        # -------------------------

        hand_near_mouth = False
        waving = False

        if hand_results.multi_hand_landmarks:

            for hand in hand_results.multi_hand_landmarks:

                wrist = hand.landmark[
                    self.mp_hands.HandLandmark.WRIST
                ]

                # Check distance from wrist to mouth
                if mouth_x is not None:

                    distance = math.sqrt(
                        (wrist.x - mouth_x) ** 2 +
                        (wrist.y - mouth_y) ** 2
                    )

                    if distance < 0.25:
                        hand_near_mouth = True

                # Check horizontal movement
                current_x = wrist.x

                if self.previous_x is not None:

                    movement = current_x - self.previous_x

                    if abs(movement) > 0.03:
                        self.wave_count += 1

                self.previous_x = current_x

        # Enough movement = waving
        if self.wave_count >= 5:
            waving = True
            self.wave_count = 0
            self.wave_timer = 30

        if self.wave_timer > 0:
            waving = True
            self.wave_timer -= 1

        # Draw hands
        if hand_results.multi_hand_landmarks:

            for hand in hand_results.multi_hand_landmarks:

                self.mp_draw.draw_landmarks(
                    frame,
                    hand,
                    self.mp_hands.HAND_CONNECTIONS
                )

        return hand_near_mouth, waving, frame

    def close(self):
        self.hands.close()
        self.face_mesh.close()