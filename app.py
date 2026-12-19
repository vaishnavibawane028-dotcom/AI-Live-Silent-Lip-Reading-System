
import cv2
import av
import mediapipe as mp
import streamlit as st

from streamlit_webrtc import webrtc_streamer, WebRtcMode

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Lip Reading System",
    page_icon="👄",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: white;
}
h1, h2, h3 {
    color: #ffffff;
}
.block-container {
    padding-top: 2rem;
}
.metric-card {
    background: #172238;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #293750;
    margin-bottom: 12px;
}
.status {
    color: #22c55e;
    font-weight: bold;
}
.info {
    color: #94a3b8;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL SETUP ----------------

@st.cache_resource
def load_landmarker():

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path="face_landmarker.task"
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1
    )

    return mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    )


landmarker = load_landmarker()

# ---------------- LIP DETECTION ----------------

LIP_POINTS = [
    61, 146, 91, 181, 84, 17,
    314, 405, 321, 375, 291,
    78, 95, 88, 178, 87, 14,
    317, 402, 318, 324, 308
]


def process_frame(frame):

    img = frame.to_ndarray(format="bgr24")

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect(mp_image)

    if result.face_landmarks:

        landmarks = result.face_landmarks[0]

        h, w, _ = img.shape

        for index in LIP_POINTS:

            x = int(landmarks[index].x * w)
            y = int(landmarks[index].y * h)

            cv2.circle(
                img,
                (x, y),
                3,
                (0, 255, 0),
                -1
            )

        cv2.putText(
            img,
            "LIPS DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            img,
            "FACE NOT DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    return av.VideoFrame.from_ndarray(
        img,
        format="bgr24"
    )


# ---------------- DASHBOARD ----------------

st.title("👄 AI Lip Reading System")

st.markdown(
    "### Real-Time Visual Speech Recognition"
)

st.markdown(
    '<p class="info">AI-powered webcam lip detection and speech analysis</p>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- STATUS CARDS ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="metric-card">
    <h3>📷 Camera</h3>
    <p class="status">Ready</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
    <h3>👄 Lip Detection</h3>
    <p class="status">Model Loaded</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
    <h3>🧠 Recognition</h3>
    <p style="color:#facc15;">Model Integration Pending</p>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# ---------------- MAIN LAYOUT ----------------

left, right = st.columns([1.5, 1])

with left:

    st.subheader("📹 Live Webcam")

    st.caption(
        "Allow camera permission to start real-time lip detection."
    )

    webrtc_streamer(
        key="lip-reading-camera",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=process_frame,
        media_stream_constraints={
            "video": True,
            "audio": False
        },
        async_processing=True
    )

with right:

    st.subheader("🧠 AI Prediction Panel")

    st.markdown("""
    <div class="metric-card">
    <h3>Predicted Word</h3>
    <h2 style="color:#38bdf8;">Waiting...</h2>
    <p class="info">Requires trained recognition model</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-card">
    <h3>Predicted Sentence</h3>
    <p style="color:#94a3b8;">
    Recognition model not connected yet.
    </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-card">
    <h3>📊 Recognition Status</h3>
    <p style="color:#facc15;">
    Awaiting trained lip-reading model
    </p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center style='color:#64748b;'>AI Lip Reading System | Computer Vision Project</center>",
    unsafe_allow_html=True
)
