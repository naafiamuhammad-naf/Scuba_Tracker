import cv2
import mediapipe as mp
import math

# MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

camera = cv2.VideoCapture(0)

while True:
    success, frame = camera.read()

    if not success:
        print("Could not access camera")
        break

    frame = cv2.flip(frame, 1)

    # Convert BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hands and face
    hand_results = hands.process(rgb_frame)
    face_results = face_mesh.process(rgb_frame)

    mouth_x = None
    mouth_y = None

    # Find the mouth
    if face_results.multi_face_landmarks:
        face = face_results.multi_face_landmarks[0]

        # Approximate center of the mouth
        upper_lip = face.landmark[13]
        lower_lip = face.landmark[14]

        mouth_x = (upper_lip.x + lower_lip.x) / 2
        mouth_y = (upper_lip.y + lower_lip.y) / 2

        # Draw face mesh
        mp_draw.draw_landmarks(
            frame,
            face,
            mp_face_mesh.FACEMESH_TESSELATION
        )

    hand_near_mouth = False

    # Check hands
    if hand_results.multi_hand_landmarks:

        for hand in hand_results.multi_hand_landmarks:

            # Wrist position
            wrist = hand.landmark[mp_hands.HandLandmark.WRIST]

            if mouth_x is not None:
                distance = math.sqrt(
                    (wrist.x - mouth_x) ** 2 +
                    (wrist.y - mouth_y) ** 2
                )

                # If wrist is close to mouth
                if distance < 0.25:
                    hand_near_mouth = True

            # Draw hand
            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

    # Display result
    if hand_near_mouth:
        text = "HAND NEAR MOUTH!"
    else:
        text = "NO HAND NEAR MOUTH"

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Gesture Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

hands.close()
face_mesh.close()