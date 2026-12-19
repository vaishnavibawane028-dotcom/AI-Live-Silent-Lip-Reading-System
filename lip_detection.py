
import cv2
import mediapipe as mp
import numpy as np

model_path = "face_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1
)

# Elegant Neon Green
NEON_GREEN = (0, 255, 0)

with FaceLandmarker.create_from_options(options) as landmarker:

    cap = cv2.VideoCapture(0)

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = landmarker.detect(mp_image)

        if result.face_landmarks:

            landmarks = result.face_landmarks[0]
            h, w, _ = frame.shape

            upper_lip_indices = [
                61, 146, 91, 181, 84, 17,
                314, 405, 321, 375, 291
            ]

            lower_lip_indices = [
                291, 308, 324, 318, 402, 317,
                14, 87, 178, 88, 95, 78, 61
            ]

            upper_points = np.array([
                (int(landmarks[i].x * w),
                 int(landmarks[i].y * h))
                for i in upper_lip_indices
            ], dtype=np.int32)

            lower_points = np.array([
                (int(landmarks[i].x * w),
                 int(landmarks[i].y * h))
                for i in lower_lip_indices
            ], dtype=np.int32)

            # Thin green lip outline
            cv2.polylines(
                frame, [upper_points],
                False, NEON_GREEN, 1, cv2.LINE_AA
            )

            cv2.polylines(
                frame, [lower_points],
                False, NEON_GREEN, 1, cv2.LINE_AA
            )

            # Tiny green dots
            for x, y in np.vstack(
                (upper_points, lower_points)
            ):
                cv2.circle(
                    frame, (x, y), 1,
                    NEON_GREEN, -1, cv2.LINE_AA
                )

            cv2.putText(
                frame,
                "LIPS DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                NEON_GREEN,
                1,
                cv2.LINE_AA
            )

        cv2.imshow("AI Lip Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
