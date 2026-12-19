
import cv2
import mediapipe as mp
import os
import threading
import queue
from collections import deque

from avsr_inference import load_pipeline


# ---------------- SETTINGS ----------------

CAMERA_INDEX = 0
FPS = 25
CHUNK_SECONDS = 5
CHUNK_FRAMES = FPS * CHUNK_SECONDS

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_DIR, "face_landmarker.task")

# Upper lip landmarks
UPPER_LIP = [
    61, 185, 40, 39, 37, 0,
    267, 269, 270, 409, 291
]

# Lower lip landmarks
LOWER_LIP = [
    61, 146, 91, 181, 84, 17,
    314, 405, 321, 375, 291
]

# Inner lip landmarks
INNER_LIP = [
    78, 191, 80, 81, 82, 13,
    312, 311, 310, 415, 308
]


# ---------------- SHARED VARIABLES ----------------

frame_queue = queue.Queue(maxsize=1)

result_lock = threading.Lock()
recognized_text = "Waiting for prediction..."
inference_status = "Starting AI..."
running = True


# ---------------- AI WORKER ----------------

def inference_worker(pipeline):

    global recognized_text, inference_status, running

    while running:

        try:
            frames = frame_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        if frames is None:
            break

        try:
            with result_lock:
                inference_status = "AI is analyzing 5-second video..."

            print("\n------------------------------")
            print("VIDEO FRAMES SENT TO AI:", len(frames))
            print("RUNNING ACTUAL MODEL INFERENCE...")

            prediction = pipeline.predict_frames(frames)

            with result_lock:
                recognized_text = str(prediction).strip()
                inference_status = "Prediction completed"

            print("AI ACTUAL PREDICTION:", recognized_text)
            print("------------------------------\n")

        except Exception as e:

            with result_lock:
                inference_status = "Inference error"

            print("AI ERROR:", e)

        finally:
            frame_queue.task_done()


# ---------------- MAIN PROGRAM ----------------

def main():

    global running

    if not os.path.isfile(MODEL_PATH):
        print("ERROR: face_landmarker.task not found!")
        return

    print("Loading Auto-AVSR model...")
    pipeline = load_pipeline()

    worker = threading.Thread(
        target=inference_worker,
        args=(pipeline,),
        daemon=True
    )
    worker.start()

    # Load MediaPipe Face Landmarker
    with open(MODEL_PATH, "rb") as f:
        model_buffer = f.read()

    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarker = mp.tasks.vision.FaceLandmarker
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_buffer=model_buffer
        ),
        running_mode=RunningMode.VIDEO,
        num_faces=1
    )

    landmarker = FaceLandmarker.create_from_options(options)

    # Open webcam
    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_FPS, FPS)

    if not camera.isOpened():
        print("ERROR: Webcam could not be opened.")
        landmarker.close()
        return

    frame_buffer = deque()
    frame_count = 0

    print("\nLIVE SILENT LIP READING STARTED")
    print("Move your lips silently.")
    print("Press Q to quit.\n")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = frame_count * 40
            frame_count += 1

            detection_result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            if detection_result.face_landmarks:

                face_landmarks = detection_result.face_landmarks[0]

                # Draw upper, lower and inner lip landmarks
                all_lip_points = (
                    UPPER_LIP +
                    LOWER_LIP +
                    INNER_LIP
                )

                for idx in all_lip_points:

                    point = face_landmarks[idx]

                    x = int(point.x * frame.shape[1])
                    y = int(point.y * frame.shape[0])

                    cv2.circle(
                        frame,
                        (x, y),
                        2,
                        (0, 255, 0),
                        -1
                    )

                # Add frame for AI inference
                frame_buffer.append(rgb_frame.copy())

            # Submit every 125 detected frames
            if len(frame_buffer) >= CHUNK_FRAMES:

                chunk = list(frame_buffer)
                frame_buffer.clear()

                try:
                    frame_queue.put_nowait(chunk)
                    print("5-second webcam clip submitted.")

                except queue.Full:
                    print("AI busy. Skipping this clip.")

            # Read AI result
            with result_lock:
                display_text = recognized_text
                display_status = inference_status

            cv2.putText(
                frame,
                "LIVE SILENT LIP READING",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                display_status[:65],
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

            cv2.putText(
                frame,
                "PREDICTION:",
                (15, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1
            )

            # Show prediction in multiple lines
            words = display_text.split()
            line = ""
            y_position = 120

            for word in words:

                if len(line) + len(word) > 55:

                    cv2.putText(
                        frame,
                        line,
                        (15, y_position),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1
                    )

                    y_position += 22
                    line = word

                else:
                    line = (line + " " + word).strip()

            if line and y_position < 450:

                cv2.putText(
                    frame,
                    line,
                    (15, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1
                )

            cv2.imshow(
                "AI LIVE SILENT LIP READER",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        running = False

        try:
            frame_queue.put_nowait(None)
        except queue.Full:
            pass

        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()

        print("\nLIVE LIP READER STOPPED.")


if __name__ == "__main__":
    main()
