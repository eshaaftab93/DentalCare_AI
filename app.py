
from pathlib import Path
from datetime import datetime
from io import BytesIO

import streamlit as st
from PIL import Image
from ultralytics import YOLO


# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="DentalCare AI",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best.pt"

EXPECTED_CLASSES = [
    "Calculus",
    "Caries",
    "Gingivitis",
    "Healthy",
    "Plaque"
]


# ==================================================
# PROFESSIONAL PURPLE + YELLOW THEME
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #FAF8FD 0%, #F3EDF9 100%);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #56347F 0%, #7652A0 100%);
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #F1E8FA;
}

h1, h2, h3 {
    color: #4F326F;
    font-weight: 800;
}

p, label {
    color: #5E536A;
}

.hero {
    background: linear-gradient(120deg, #68458E, #9575B7);
    border-radius: 24px;
    padding: 34px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 10px 30px rgba(91, 56, 127, 0.15);
}

.hero h1 {
    color: white !important;
    font-size: 36px;
    margin-bottom: 8px;
}

.hero p {
    color: #F4ECFC !important;
    font-size: 15px;
}

.hero-tag {
    display: inline-block;
    background: #F8E6A7;
    color: #61451C;
    padding: 7px 14px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 15px;
}

.metric-card {
    background: #FFFFFF;
    border: 1px solid #E9DDF3;
    border-radius: 18px;
    padding: 20px;
    box-shadow: 0 5px 18px rgba(70, 42, 95, 0.05);
    min-height: 110px;
}

.metric-card .number {
    color: #704A98;
    font-size: 27px;
    font-weight: 800;
}

.metric-card .label {
    color: #81738E;
    font-size: 13px;
    margin-top: 5px;
}

.section-card {
    background: #FFFFFF;
    border: 1px solid #E9DDF3;
    border-radius: 18px;
    padding: 22px;
    margin-bottom: 15px;
}

.yellow-card {
    background: #FFF5D8;
    border: 1px solid #F4E4B4;
    border-radius: 16px;
    padding: 17px;
}

.purple-card {
    background: #F0E8F8;
    border: 1px solid #E3D4F0;
    border-radius: 16px;
    padding: 17px;
}

.condition-card {
    background: #FFFFFF;
    border: 1px solid #E8DDF0;
    border-left: 5px solid #9470B5;
    border-radius: 14px;
    padding: 17px;
    margin: 12px 0;
}

.small-muted {
    color: #877A92;
    font-size: 12px;
}

.stButton > button,
.stDownloadButton > button {
    background: #76519D;
    color: white;
    border: none;
    border-radius: 12px;
    padding: 10px 20px;
    font-weight: 700;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #5D3C81;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 2px dashed #B69ACF;
    border-radius: 18px;
    padding: 15px;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E8DDF0;
    padding: 15px;
    border-radius: 14px;
}

hr {
    border-color: #E5D9ED;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# CONDITION INFORMATION
# ==================================================

CONDITION_INFO = {
    "Calculus": {
        "description": (
            "Calculus is hardened dental plaque attached to tooth "
            "surfaces, often near the gumline."
        ),
        "care": [
            "Brush twice daily with fluoride toothpaste.",
            "Clean between teeth daily.",
            "Arrange professional dental cleaning because hardened "
            "calculus usually requires removal by a dentist."
        ]
    },

    "Caries": {
        "description": (
            "Dental caries refers to tooth decay caused by damage "
            "to tooth structure. A dentist must confirm the condition."
        ),
        "care": [
            "Brush twice daily with fluoride toothpaste.",
            "Limit frequent sugary snacks and drinks.",
            "Arrange a dental examination. Treatment depends "
            "on the extent of tooth decay."
        ]
    },

    "Gingivitis": {
        "description": (
            "Gingivitis is inflammation of the gums. Possible signs "
            "include redness, swelling and bleeding during brushing."
        ),
        "care": [
            "Brush gently twice daily along the gumline.",
            "Clean between teeth daily.",
            "Arrange a dental examination and professional cleaning.",
            "Seek dental care if swelling or bleeding persists."
        ]
    },

    "Healthy": {
        "description": (
            "The AI model classified this detected region as Healthy. "
            "This does not guarantee that all teeth and gums are healthy."
        ),
        "care": [
            "Continue brushing twice daily with fluoride toothpaste.",
            "Clean between teeth daily.",
            "Maintain regular dental check-ups."
        ]
    },

    "Plaque": {
        "description": (
            "Dental plaque is a soft bacterial film that forms on "
            "tooth surfaces. If not removed, it can contribute "
            "to tooth decay and gum problems."
        ),
        "care": [
            "Brush twice daily for approximately two minutes.",
            "Clean between teeth every day.",
            "Limit frequent sugary foods and drinks.",
            "Consult a dentist if plaque buildup persists."
        ]
    }
}


# ==================================================
# LOAD YOLO MODEL
# ==================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = YOLO(str(MODEL_PATH))

    actual_names = [
        model.names[i]
        for i in range(len(model.names))
    ]

    if actual_names != EXPECTED_CLASSES:
        raise ValueError(
            f"Incorrect model classes: {actual_names}"
        )

    return model


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.markdown(
        "<h1 style='color:white;font-size:25px;'>🦷 DentalCare AI</h1>",
        unsafe_allow_html=True
    )

    st.caption("SMART DENTAL HEALTH PLATFORM")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Analyze Image",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("### Supported Conditions")

    for condition in EXPECTED_CLASSES:
        st.write(f"• {condition}")

    st.markdown("---")

    st.caption("AI Engine: YOLO11n")
    st.caption("Processing: CPU")
    st.caption("Version: 1.0")


# ==================================================
# LOAD MODEL
# ==================================================

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ==================================================
# DASHBOARD PAGE
# ==================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <span class="hero-tag">AI-POWERED DENTAL ANALYSIS</span>
        <h1>Your Dental Health,<br>Smarter with AI.</h1>
        <p>
            Explore AI-assisted dental condition detection,
            image analysis and educational care guidance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="metric-card">
            <div class="number">05</div>
            <div class="label">Supported Conditions</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="number">YOLO11n</div>
            <div class="label">Object Detection Model</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-card">
            <div class="number">CPU</div>
            <div class="label">Local Processing</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## Welcome to DentalCare AI")

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="purple-card">
            <h3>🔍 AI Image Detection</h3>
            <p>
                Upload dental photographs and analyze possible
                dental conditions using a trained YOLO model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="yellow-card">
            <h3>💛 Dental Care Guidance</h3>
            <p>
                Explore understandable descriptions and
                educational care recommendations.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## Supported Dental Conditions")

    cols = st.columns(5)

    for i, name in enumerate(EXPECTED_CLASSES):
        with cols[i]:
            st.markdown(
                f"""
                <div class="section-card" style="text-align:center;">
                    <h4 style="color:#76519D;">{name}</h4>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")

    st.info(
        "Go to Analyze Image in the sidebar to upload a dental "
        "photograph and view AI predictions."
    )

    st.warning(
        "Educational tool only. AI predictions are not medical diagnoses."
    )


# ==================================================
# ANALYZE IMAGE PAGE
# ==================================================

elif page == "Analyze Image":

    st.markdown("""
    <div class="hero">
        <span class="hero-tag">DENTAL IMAGE ANALYSIS</span>
        <h1>Analyze Your Image</h1>
        <p>
            Upload a clear dental photograph to begin
            AI-assisted condition detection.
        </p>
    </div>
    """, unsafe_allow_html=True)

    confidence = st.slider(
        "Detection Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.15,
        step=0.05
    )

    st.caption(
        "Lower thresholds may show more uncertain predictions. "
        "Changing this setting does not improve model accuracy."
    )

    uploaded_file = st.file_uploader(
        "Upload Dental Image",
        type=["jpg", "jpeg", "png"],
        key="dental_upload"
    )

    if uploaded_file is not None:

        try:

            image = Image.open(
                BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            st.markdown("### Image Preview")

            original_col, result_col = st.columns(2)

            with original_col:
                st.markdown("**Original Image**")
                st.image(
                    image,
                    use_container_width=True
                )

            with st.spinner("AI is analyzing the dental image..."):

                results = model.predict(
                    source=image,
                    imgsz=512,
                    conf=confidence,
                    iou=0.50,
                    max_det=20,
                    device="cpu",
                    verbose=False
                )

            result = results[0]

            annotated_bgr = result.plot()
            annotated_rgb = annotated_bgr[:, :, ::-1]

            annotated_image = Image.fromarray(
                annotated_rgb
            )

            with result_col:
                st.markdown("**AI Detection Result**")
                st.image(
                    annotated_image,
                    use_container_width=True
                )

            # Collect predictions

            detections = []

            if result.boxes is not None:

                for box in result.boxes:

                    class_id = int(box.cls[0].item())
                    score = float(box.conf[0].item())

                    name = model.names[class_id]

                    coords = [
                        round(float(v), 1)
                        for v in box.xyxy[0].tolist()
                    ]

                    detections.append({
                        "name": name,
                        "confidence": score,
                        "box": coords
                    })

            st.markdown("---")
            st.markdown("## Analysis Report")

            if not detections:

                st.warning(
                    "No dental condition was detected above "
                    "the selected confidence threshold."
                )

                st.info(
                    "This does not mean the teeth are Healthy. "
                    "The model may have missed a condition."
                )

            else:

                st.markdown(
                    f"**{len(detections)} possible detection(s) found.**"
                )

                st.warning(
                    "AI predictions are not confirmed dental diagnoses."
                )

                for index, detection in enumerate(
                    detections,
                    start=1
                ):

                    name = detection["name"]
                    score = detection["confidence"]
                    percentage = score * 100

                    info = CONDITION_INFO[name]

                    st.markdown(
                        f"""
                        <div class="condition-card">
                            <h3>{index}. {name}</h3>
                            <p>
                                <b>Confidence:</b> {percentage:.1f}%
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    if score < 0.40:

                        st.warning(
                            "Low confidence: This prediction is "
                            "highly uncertain."
                        )

                    elif score < 0.60:

                        st.info(
                            "Moderate confidence: Professional "
                            "verification is recommended."
                        )

                    else:

                        st.success(
                            "Higher model confidence. This is "
                            "still not a confirmed diagnosis."
                        )

                    with st.expander(
                        f"View {name} Description and Care Guidance",
                        expanded=True
                    ):

                        st.markdown("**Description**")
                        st.write(info["description"])

                        st.markdown("**Care and Guidance**")

                        for advice in info["care"]:
                            st.markdown(f"- {advice}")

                        x1, y1, x2, y2 = detection["box"]

                        st.caption(
                            f"Bounding Box: {detection['box']}"
                        )

            # Downloads

            st.markdown("---")
            st.markdown("## Download Your Results")

            image_buffer = BytesIO()

            annotated_image.save(
                image_buffer,
                format="PNG"
            )

            report = [
                "DENTALCARE AI - DETECTION REPORT",
                "=" * 45,
                f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"Image: {uploaded_file.name}",
                f"Confidence threshold: {confidence:.2f}",
                "",
                "AI-generated educational report only.",
                ""
            ]

            for index, detection in enumerate(
                detections,
                start=1
            ):

                name = detection["name"]
                score = detection["confidence"]

                report.extend([
                    f"{index}. {name}",
                    f"Confidence: {score * 100:.1f}%",
                    f"Bounding Box: {detection['box']}",
                    f"Description: {CONDITION_INFO[name]['description']}",
                    "Care Guidance:"
                ])

                for advice in CONDITION_INFO[name]["care"]:
                    report.append(f"- {advice}")

                report.append("")

            if not detections:
                report.append(
                    "No condition detected above the selected threshold."
                )
                report.append(
                    "This does not confirm that the teeth are healthy."
                )

            report.extend([
                "",
                "DISCLAIMER:",
                "This report is for educational purposes only.",
                "It is not a medical diagnosis.",
                "Consult a qualified dental professional."
            ])

            d1, d2 = st.columns(2)

            with d1:
                st.download_button(
                    "⬇ Download Annotated Image",
                    data=image_buffer.getvalue(),
                    file_name="dental_detection_result.png",
                    mime="image/png",
                    use_container_width=True
                )

            with d2:
                st.download_button(
                    "⬇ Download Detection Report",
                    data="\n".join(report),
                    file_name="dental_detection_report.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            st.caption(
                "AI predictions may be incorrect or incomplete. "
                "Consult a qualified dentist for diagnosis and treatment."
            )

        except Exception as e:

            st.error(
                f"Image processing error: {e}"
            )


# ==================================================
# ABOUT PROJECT PAGE
# ==================================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <span class="hero-tag">ABOUT THE PROJECT</span>
        <h1>DentalCare AI</h1>
        <p>
            AI-Based Dental Condition Detection System
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Project Overview")

    st.write(
        "DentalCare AI is an AI-powered object detection "
        "application designed to analyze dental images and "
        "identify possible dental conditions."
    )

    st.markdown("## Technologies Used")

    technologies = [
        "Python",
        "Streamlit",
        "YOLO11n",
        "PyTorch",
        "OpenCV",
        "Pillow"
    ]

    for tech in technologies:
        st.write(f"• {tech}")

    st.markdown("## Supported Classes")

    for index, name in enumerate(EXPECTED_CLASSES):
        st.write(f"**Class {index}:** {name}")

    st.markdown("## Main Features")

    features = [
        "Dental image upload",
        "AI-based object detection",
        "Bounding box visualization",
        "Confidence score display",
        "Dental condition descriptions",
        "Educational care guidance",
        "Annotated image download",
        "Detection report download"
    ]

    for feature in features:
        st.write(f"✓ {feature}")

    st.warning(
        "DentalCare AI is an educational AI project. "
        "It cannot replace professional dental diagnosis."
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;padding:15px;">
        <h4 style="color:#76519D;">🦷 DentalCare AI</h4>
        <p style="color:#8B7B99;font-size:12px;">
            AI-Based Dental Condition Detection |
            Built with Python, Streamlit and YOLO11n
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

