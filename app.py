import threading

import av
import cv2
import mediapipe as mp
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer


st.set_page_config(
    page_title="HandTalk | Class XII AI Project",
    page_icon="🤟",
    layout="centered",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 900px; padding-top: 1.4rem; padding-bottom: 2rem;}
    .stMetric {background: #f7f8fa; border: 1px solid #e5e7eb;
               padding: 12px; border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🤟 HandTalk")
st.caption("Sign Gesture Detection | CBSE Class XII Artificial Intelligence")
st.write(
    "A student project demonstrating hand detection and simple static-pose "
    "classification using a webcam."
)

st.info(
    "Educational prototype only: this application recognises a few approximate "
    "hand poses. It is not a complete Indian Sign Language (ISL) or ASL translator."
)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def classify_pose(hand):
    """Transparent landmark rules for a small set of static hand poses."""
    p = hand.landmark

    index_up = p[8].y < p[6].y
    middle_up = p[12].y < p[10].y
    ring_up = p[16].y < p[14].y
    little_up = p[20].y < p[18].y

    # Approximate thumb extension; camera angle and handedness affect this rule.
    palm_width = abs(p[5].x - p[17].x) + 1e-6
    thumb_out = abs(p[4].x - p[2].x) > 0.55 * palm_width

    count = sum((index_up, middle_up, ring_up, little_up))

    if count == 4:
        return "OPEN PALM"
    if index_up and middle_up and not ring_up and not little_up:
        return "PEACE POSE"
    if index_up and not middle_up and not ring_up and not little_up:
        return "POINTING"
    if count == 0 and thumb_out:
        return "THUMB OUT"
    if count == 0:
        return "FIST"
    if count == 3:
        return "THREE FINGERS"
    return "HAND DETECTED"


class HandTalkProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.hands_lock = threading.Lock()
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        with self.hands_lock:
            result = self.hands.process(rgb)

        label = "NO HAND DETECTED"

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            label = classify_pose(hand)
            mp_draw.draw_landmarks(
                image,
                hand,
                mp_hands.HAND_CONNECTIONS,
            )

        cv2.rectangle(image, (8, 8), (330, 54), (35, 35, 35), -1)
        cv2.putText(
            image,
            label,
            (18, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        return av.VideoFrame.from_ndarray(image, format="bgr24")


st.subheader("Live camera detection")
st.write(
    "Press START and allow camera access when your browser asks. "
    "Use good lighting and keep one hand visible."
)

webrtc_streamer(
    key="handtalk-live-camera",
    video_processor_factory=HandTalkProcessor,
    media_stream_constraints={"video": True, "audio": False},
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    },
    async_processing=True,
)

with st.expander("Supported demo poses"):
    st.markdown(
        "- **Open palm:** four fingers appear extended\n"
        "- **Peace pose:** index and middle fingers appear extended\n"
        "- **Pointing:** index finger appears extended\n"
        "- **Thumb out:** other fingers appear folded and thumb appears extended\n"
        "- **Fist:** fingers appear folded\n"
        "- **Three fingers:** three fingers appear extended\n"
        "- **Hand detected:** a hand is visible but does not match the listed rules"
    )

with st.expander("How the application works"):
    st.markdown(
        "1. The browser captures a live camera stream using WebRTC.\n"
        "2. OpenCV converts each frame from BGR to RGB.\n"
        "3. MediaPipe detects hand landmarks.\n"
        "4. Simple position rules estimate which fingers are extended.\n"
        "5. The application displays the matching pose label."
    )

with st.expander("Limitations and privacy"):
    st.markdown(
        "- This is rule-based computer vision, not a trained machine-learning model.\n"
        "- It recognises a few static poses, not complete signs or sentences.\n"
        "- Camera angle, lighting and hand orientation can affect results.\n"
        "- Sign languages also use movement, facial expression and context.\n"
        "- The application does not intentionally save camera frames."
    )

st.caption(
    "Built with Python, Streamlit, Streamlit-WebRTC, OpenCV and MediaPipe."
)
