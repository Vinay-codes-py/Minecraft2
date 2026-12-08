import threading
import cv2
import mediapipe as mp
import av
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

st.set_page_config(page_title="HandTalk | Class XII AI Project", page_icon="🤟", layout="wide")

st.markdown("""
<style>
.block-container{max-width:1050px;padding-top:1.2rem}
h1{letter-spacing:-.5px}
.note{color:#64748b;font-size:.9rem}
div[data-testid="stMetric"]{background:#f8fafc;border:1px solid #e2e8f0;padding:10px;border-radius:10px}
</style>
""", unsafe_allow_html=True)

st.title("🤟 HandTalk")
st.caption("Sign Gesture Detection • CBSE Class XII Artificial Intelligence (843)")
st.write("A small student project that uses a webcam, computer vision and simple gesture rules to identify a few hand poses.")

with st.expander("About this project", expanded=False):
    st.markdown("""
    **Objective:** demonstrate how a computer can detect a hand and classify a few visible hand poses.

    **Workflow:** webcam frame → MediaPipe hand landmarks → finger-state estimation → rule-based label.

    **Important:** this is a learning prototype, not a complete Indian Sign Language (ISL) or ASL translator.
    Sign languages use movement, hand orientation, facial expression and context. The labels here describe
    simple demo poses and must not be treated as verified language translations.
    """)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def get_finger_states(hand):
    p = hand.landmark
    # Approximate extension checks in image coordinates; camera angle can affect results.
    index = p[8].y < p[6].y
    middle = p[12].y < p[10].y
    ring = p[16].y < p[14].y
    little = p[20].y < p[18].y
    palm_width = abs(p[5].x - p[17].x) + 1e-6
    thumb = abs(p[4].x - p[2].x) > 0.55 * palm_width
    return {"thumb": bool(thumb), "index": bool(index), "middle": bool(middle),
            "ring": bool(ring), "little": bool(little)}

def classify(states):
    t, i, m, r, l = (states[k] for k in ("thumb", "index", "middle", "ring", "little"))
    if i and m and r and l:
        return "OPEN PALM", "Most fingers appear extended"
    if i and m and not r and not l:
        return "PEACE POSE", "Index and middle fingers appear extended"
    if i and not m and not r and not l:
        return "POINTING", "Index finger appears extended"
    if not i and not m and not r and not l and t:
        return "THUMB OUT", "Four fingers appear curled"
    if not i and not m and not r and not l:
        return "FIST", "Most fingers appear curled"
    if i and m and r and not l:
        return "THREE FINGERS", "Three fingers appear extended"
    return "UNRECOGNISED POSE", "Try a clearer hand position facing the camera"

class HandTalkProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.label = "Waiting for hand"
        self.detail = "Allow camera access and show one hand"
        self.hands = mp_hands.Hands(
            static_image_mode=False, max_num_hands=1, model_complexity=0,
            min_detection_confidence=0.55, min_tracking_confidence=0.55
        )

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)
        label, detail = "No hand detected", "Show one hand clearly in the camera"
        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            states = get_finger_states(hand)
            label, detail = classify(states)
            mp_draw.draw_landmarks(image, hand, mp_hands.HAND_CONNECTIONS)
            cv2.putText(image, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (40, 170, 80), 2, cv2.LINE_AA)
        with self.lock:
            self.label, self.detail = label, detail
        return av_frame(image)

def av_frame(image):
    import av
    return av.VideoFrame.from_ndarray(image, format="bgr24")

st.subheader("Live camera detection")
st.caption("Press START, allow camera permission in your browser, and hold your hand in view.")
ctx = webrtc_streamer(
    key="handtalk-camera",
    video_processor_factory=HandTalkProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

st.subheader("Recognition result")
if ctx and ctx.video_processor:
    with ctx.video_processor.lock:
        current_label = ctx.video_processor.label
        current_detail = ctx.video_processor.detail
    a, b = st.columns([1, 2])
    with a:
        st.metric("Detected pose", current_label)
    with b:
        st.write(current_detail)
else:
    st.info("Start the camera to see the live recognition result.")

st.divider()
st.subheader("Supported demonstration poses")
st.markdown("""
- **OPEN PALM** – most fingers appear extended.
- **PEACE POSE** – index and middle fingers appear extended.
- **POINTING** – index finger appears extended.
- **FIST** – most fingers appear curled.
- **THUMB OUT** – thumb appears extended while other fingers appear curled.
- **THREE FINGERS** – index, middle and ring fingers appear extended.
""")

st.subheader("Limitations")
st.markdown("""
- This version uses transparent hand-position rules, not a trained machine-learning classifier.
- Results depend on lighting, camera angle, hand orientation and individual differences.
- It recognises a few static poses only; it does not translate full sentences or identify all signs.
- No camera frames are intentionally saved by this app.
""")

st.caption("Student project prototype • Python • Streamlit • OpenCV • MediaPipe • streamlit-webrtc")
