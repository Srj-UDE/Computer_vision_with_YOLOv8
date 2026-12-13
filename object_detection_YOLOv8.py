from ultralytics import YOLO
import cv2
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase 
import os
from dotenv import load_dotenv

@st.cache_resource
def load_model():
    model = YOLO("yolov8n.pt")
    return model

load_dotenv()
model= load_model()
st.header("Object Classifier with YOLOv8n", divider="rainbow")

st.sidebar.markdown("#### Project by SRIJAN KUMAR SAHA")

st.markdown("An object detection web application powered by a state-of-the-art real-time object detection model YOLOv8, which enables users to perform live object detection directly through their edge devices.")

st.markdown("##### Project Features:\n"
    "- Real-Time Object Classification, powered by YOLOv8n.\n"
    "- All processing happens in real time without storing images, video, or personal data..\n"
    "- Clear bounding boxes and labels displayed in real time for easy interpretation of detected objects.\n"
    "- Optimized for smooth streaming with minimal latency.\n"
    "- Uses Streamlit caching to avoid reloading the model multiple times for faster performance.\n")

st.markdown("Note: When running this app on a multiple camera device, switch between the camera inputs from the 'SELECT DEVICE' option.")

class YOLOProcessor(VideoTransformerBase):
    
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")

        #flip the image
        #img =cv2.flip(img,1) # 1: rotates the image horizontally, 0: vertically, -1: both horizontally and vertically

        # Run YOLO detection
        results = model(img, show= False)

        # Draw results
        annotated_frame = results[0].plot()

        return annotated_frame


def get_secret(key):
    try:
        return st.secrets[key]
    except Exception:
        return os.getenv(key)

METERED_USERNAME = get_secret("METERED_USERNAME")
METERED_CREDENTIAL = get_secret("METERED_CREDENTIAL")

if not METERED_USERNAME or not METERED_CREDENTIAL:
    st.error("TURN credentials are missing. Check .env or Streamlit Cloud Secrets.")
    
METERED_USERNAME = os.getenv("METERED_USERNAME")
METERED_CREDENTIAL = os.getenv("METERED_CREDENTIAL")
RTC_CONFIGURATION = {
    "iceServers": [
        {"urls": ["stun:stun.relay.metered.ca:80"]},
        {
            "urls": ["turn:global.relay.metered.ca:80"],
            "username": METERED_USERNAME,
            "credential": METERED_CREDENTIAL,
        },
        {
            "urls": ["turn:global.relay.metered.ca:80?transport=tcp"],
            "username": METERED_USERNAME,
            "credential": METERED_CREDENTIAL,
        },
        {
            "urls": ["turn:global.relay.metered.ca:443"],
            "username": METERED_USERNAME,
            "credential": METERED_CREDENTIAL,
        },
        {
            "urls": ["turns:global.relay.metered.ca:443?transport=tcp"],
            "username": METERED_USERNAME,
            "credential": METERED_CREDENTIAL,
        },
    ]
}

webrtc_streamer(
    key="yolo",
    video_processor_factory=YOLOProcessor,
    sendback_audio = False,
    async_processing=True,
    rtc_configuration=RTC_CONFIGURATION,
    media_stream_constraints={"video": True, "audio": False},
)


