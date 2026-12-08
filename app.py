import threading

import av
import cv2
import mediapipe as mp
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer


st.set_page_config(
    page_title="HandTalk | Sign Gesture Demo",
    page_icon="🤟",
    layout="centered",
)

st.title("🤟 HandTalk")
st.caption("A simple computer-vision project for recognising a few static hand poses.")

st.info(
    "This is a classroom demonstration, not a complete sign-language translator. "
    "It recognises a small set of hand shapes; real sign languages also use movement, "
    "orientation, facial expressions and context."
)

# MediaPipe Hands model. It runs inside the WebRTC video processor.
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


def classify_hand(hand_landmarks):
    """Basic geometric rules for a few static hand poses."""
    lm = hand_landmarks.landmark

    # For the four fingers, a fingertip above its PIP joint usually means extended.
    # Image y-coordinates increase downwards.
    index_up = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y
    ring_up = lm[16].y < lm[14].y
    pinky_up = lm[20].y < lm[18].y

    # Thumb extension is estimated using x-distance from the index MCP.
    # This is intentionally a simple heuristic, not a robust sign-language rule.
    thumb_out = abs(lm[4].x - lm[2].x) > 0.08

    fingers = [index_up, middle_up, ring_up, pinky_up]
    count = sum(fingers)

    if count == 4:
        return "OPEN PALM"
    if index_up and middle_up and not ring_up and not pinky_up:
        return "PEACE POSE"
    if index_up and not middle_up and not ring_up and not pinky_up:
        return "POINTING"
    if count == 0 and thumb_out:
        return "THUMB OUT"
    if count == 0:
        return "FIST"
    if count == 3:
        return "THREE FINGERS"
    return "HAND DETECTED"


class HandGestureProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")

        # MediaPipe expects RGB input.
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        with self.lock:
            results = self.hands.process(rgb)

        label = "NO HAND DETECTED"

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                label = classify_hand(hand_landmarks)

                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                )

            # Add a readable label to the video frame.
            cv2.rectangle(image, (8, 8), (310, 55), (25, 25, 25), -1)
            cv2.putText(
                image,
                label,
                (18, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            cv2.rectangle(image, (8, 8), (310, 55), (25, 25, 25), -1)
            cv2.putText(
                image,
                label,
                (18, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return av.VideoFrame.from_ndarray(image, format="bgr24")


st.subheader("Live camera")
st.write("Allow camera access when your browser asks. Keep one hand visible in good lighting.")

webrtc_streamer(
    key="handtalk-camera",
    video_processor_factory=HandGestureProcessor,
    media_stream_constraints={"video": True, "audio": False},
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    },
    async_processing=True,
)

with st.expander("Gestures included"):
    st.markdown(
        "- **Open palm** — four fingers extended\n"
        "- **Peace pose** — index and middle fingers extended\n"
        "- **Pointing** — index finger extended\n"
        "- **Thumb out** — no other fingers extended and thumb appears extended\n"
        "- **Fist** — fingers appear folded\n"
        "- **Three fingers** — three fingers extended\n"
        "- **Hand detected** — a hand is visible but does not match the simple rules"
    )

with st.expander("How it works"):
    st.markdown(
        "1. The browser sends camera frames through WebRTC.\n"
        "2. OpenCV converts each frame from BGR to RGB.\n"
        "3. MediaPipe Hands detects hand landmarks.\n"
        "4. Simple landmark-position rules classify the hand pose.\n"
        "5. OpenCV draws the landmarks and predicted label on the frame."
    )

st.caption(
    "Limitations: lighting, camera angle, left/right hand orientation and individual "
    "differences can affect results. The labels are approximate pose categories, "
    "not verified translations of Indian Sign Language or ASL."
)
