
import streamlit as st
import torch
import torch.nn.functional as F
import pandas as pd

from pathlib import Path
from PIL import Image
from torchvision import transforms

from src.mlp_model import MarineAnimalMLP


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "mlp_model.pth"
OUTPUT_PATH = ROOT / "outputs"

st.set_page_config(
    page_title="Marine AI | Species Intelligence",
    page_icon="🪼",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# MIDNIGHT AURORA THEME
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --background: #090914;
    --surface: #121225;
    --surface2: #191931;
    --surface3: #22223e;
    --primary: #a78bfa;
    --secondary: #818cf8;
    --accent: #67e8f9;
    --pink: #f0abfc;
    --text: #f5f3ff;
    --muted: #a5a2c3;
    --border: rgba(167,139,250,0.17);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 90% 0%, rgba(139,92,246,0.17), transparent 32%),
        radial-gradient(ellipse at 5% 45%, rgba(56,189,248,0.09), transparent 30%),
        linear-gradient(135deg, #090914, #101020 55%, #0b1020);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(9,9,20,0.8);
}

[data-testid="stMainBlockContainer"] {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #131326, #0b0b19);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label {
    color: var(--muted);
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(35,35,65,0.42);
    border: 1px solid transparent;
    border-radius: 11px;
    padding: 10px 12px;
    margin-bottom: 6px;
    transition: all 0.2s ease;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(139,92,246,0.15);
    border-color: var(--border);
}

.main-title {
    font-family: 'Space Grotesk', sans-serif;
    color: #ffffff;
    font-size: clamp(31px,4vw,45px);
    font-weight: 700;
    letter-spacing: -1.8px;
    margin-bottom: 6px;
}

.subtitle {
    color: #aaa8c6;
    font-size: 15px;
    line-height: 1.7;
    margin-bottom: 28px;
}

.section-heading {
    font-family: 'Space Grotesk', sans-serif;
    color: #eeeaff;
    font-size: 21px;
    font-weight: 700;
    letter-spacing: -0.4px;
    margin: 32px 0 17px;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    padding: 42px;
    border-radius: 23px;
    background:
        radial-gradient(circle at 90% 15%, rgba(240,171,252,0.20), transparent 28%),
        radial-gradient(circle at 5% 100%, rgba(103,232,249,0.13), transparent 35%),
        linear-gradient(120deg, #25204a, #30245e 55%, #38285f);
    border: 1px solid rgba(167,139,250,0.35);
    box-shadow: 0 22px 60px rgba(0,0,0,0.28);
    margin-bottom: 25px;
}

.hero-label {
    color: #c4b5fd;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 17px;
}

.hero h1 {
    color: white;
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(30px,4vw,44px);
    font-weight: 700;
    line-height: 1.17;
    letter-spacing: -1.2px;
    margin-bottom: 15px;
}

.hero p {
    color: #dedaf7;
    font-size: 15px;
    line-height: 1.8;
    max-width: 760px;
}

.hero-tag {
    display: inline-block;
    padding: 7px 13px;
    margin: 12px 7px 0 0;
    border: 1px solid rgba(196,181,253,0.3);
    background: rgba(167,139,250,0.12);
    color: #e5ddff;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.6px;
}

/* METRICS */

.metric-card {
    background: linear-gradient(145deg, #1b1b35, #111123);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 21px;
    min-height: 133px;
    height: 100%;
    transition: 0.25s ease;
    box-shadow: 0 12px 30px rgba(0,0,0,0.15);
}

.metric-card:hover {
    transform: translateY(-4px);
    border-color: rgba(167,139,250,0.55);
    box-shadow: 0 14px 35px rgba(139,92,246,0.12);
}

.metric-label {
    color: #aaa6c8;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.1px;
}

.metric-value {
    color: #c4b5fd;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 30px;
    font-weight: 700;
    margin-top: 14px;
}

/* CONTENT CARDS */

.info-card {
    background: linear-gradient(145deg, #19192f, #111123);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 14px;
    min-height: 112px;
    transition: 0.2s ease;
}

.info-card:hover {
    transform: translateY(-3px);
    border-color: rgba(167,139,250,0.45);
}

.info-card h4 {
    color: #c4b5fd;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 9px;
}

.info-card p {
    color: #aaa8c5;
    font-size: 13px;
    line-height: 1.7;
}

/* DASHBOARD PANELS */

.panel {
    background: linear-gradient(145deg, #19192f, #101020);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 23px;
    height: 100%;
    box-shadow: 0 12px 32px rgba(0,0,0,0.16);
}

.panel-title {
    color: #f2efff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 17px;
    font-weight: 700;
    margin-bottom: 19px;
}

.model-card {
    background: rgba(45,39,78,0.48);
    border: 1px solid rgba(167,139,250,0.17);
    border-radius: 13px;
    padding: 17px;
    margin-bottom: 13px;
}

.model-name {
    color: #e8e2ff;
    font-size: 13px;
    font-weight: 700;
}

.model-value {
    color: #c4b5fd;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 28px;
    font-weight: 700;
    margin-top: 8px;
}

.model-note {
    color: #a5a0c1;
    font-size: 11px;
    margin-top: 4px;
}

.timeline-item {
    display: flex;
    gap: 13px;
    padding: 13px 0;
    border-bottom: 1px solid rgba(167,139,250,0.12);
}

.timeline-item:last-child {
    border-bottom: none;
}

.timeline-number {
    min-width: 33px;
    height: 33px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: rgba(167,139,250,0.13);
    border: 1px solid rgba(167,139,250,0.25);
    color: #c4b5fd;
    font-weight: 800;
    font-size: 12px;
}

.timeline-name {
    color: #ece9ff;
    font-size: 13px;
    font-weight: 700;
}

.timeline-desc {
    color: #a5a2c3;
    font-size: 11px;
    margin-top: 4px;
}

.status {
    display: inline-block;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.5px;
    margin-top: 7px;
}

.status-complete {
    background: rgba(52,211,153,0.12);
    color: #6ee7b7;
    border: 1px solid rgba(52,211,153,0.23);
}

.status-pending {
    background: rgba(251,191,36,0.1);
    color: #fcd34d;
    border: 1px solid rgba(251,191,36,0.2);
}

.pill {
    display: inline-block;
    padding: 7px 12px;
    border-radius: 20px;
    background: rgba(167,139,250,0.12);
    border: 1px solid rgba(167,139,250,0.22);
    color: #d8ccff;
    font-size: 10px;
    font-weight: 700;
    margin: 4px 5px 0 0;
}

/* BUTTONS AND INPUTS */

div.stButton > button {
    background: linear-gradient(110deg, #7654d9, #9b76f7);
    color: white;
    border: 1px solid rgba(196,181,253,0.3);
    border-radius: 11px;
    min-height: 46px;
    font-weight: 700;
    transition: 0.2s ease;
}

div.stButton > button:hover {
    background: linear-gradient(110deg, #8967ed, #b094ff);
    color: white;
    border-color: #c4b5fd;
    box-shadow: 0 7px 23px rgba(139,92,246,0.23);
    transform: translateY(-2px);
}

[data-testid="stFileUploader"] {
    background: rgba(25,25,48,0.8);
    border: 1px dashed rgba(167,139,250,0.45);
    border-radius: 16px;
    padding: 18px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1b1b35, #111123);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 18px;
}

div[data-testid="stMetricLabel"] {
    color: #aaa6c8;
}

div[data-testid="stMetricValue"] {
    color: #c4b5fd;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 13px;
    overflow: hidden;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

[data-testid="stImage"] img {
    border-radius: 14px;
}

.stTabs [aria-selected="true"] {
    color: #c4b5fd !important;
    border-bottom-color: #a78bfa !important;
}

hr {
    border-color: var(--border);
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif;
    color: var(--text);
}

p, li, label {
    color: #c5c2dc;
}

footer, #MainMenu {
    visibility: hidden;
}

.footer {
    text-align: center;
    color: #777590;
    font-size: 11px;
    line-height: 1.8;
    padding: 22px 0 5px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None, None

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = MarineAnimalMLP(
        num_classes=len(class_names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, class_names


model, class_names = load_model()


# ============================================================
# IMAGE TRANSFORMATION
# ============================================================

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])


# ============================================================
# REUSABLE FUNCTIONS
# ============================================================

def metric_card(title, value):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{title}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def section(title):

    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def page_title(title, subtitle):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


def show_graph(filename, caption):

    graph_path = OUTPUT_PATH / filename

    if graph_path.exists():

        st.image(
            str(graph_path),
            caption=caption,
            use_container_width=True
        )

    else:

        st.info(f"{filename} was not found.")


def footer():

    st.divider()

    st.markdown("""
    <div class="footer">
        MARINE AI · MARINE ANIMAL SPECIES RECOGNITION<br>
        DEEP LEARNING PROJECT · VERSION 4.0<br>
        SDG 14 · LIFE BELOW WATER
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("""
    <div style="padding:12px 0 15px;">
        <div style="font-size:25px;font-weight:800;
                    font-family:'Space Grotesk';
                    color:#c4b5fd;">
            🪼 MARINE AI
        </div>
        <div style="font-size:11px;color:#9995b9;margin-top:5px;">
            SPECIES INTELLIGENCE PLATFORM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Dashboard",
            "Species Recognition",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### PROJECT STATUS")

    st.markdown("""
    <div style="background:#172b29;padding:11px;
                border-left:3px solid #34d399;
                border-radius:9px;margin-bottom:9px;">
        <span style="color:#6ee7b7;font-size:12px;">
            ● Dataset preparation complete
        </span>
    </div>

    <div style="background:#172b29;padding:11px;
                border-left:3px solid #34d399;
                border-radius:9px;margin-bottom:9px;">
        <span style="color:#6ee7b7;font-size:12px;">
            ● MLP training complete
        </span>
    </div>

    <div style="background:#172b29;padding:11px;
                border-left:3px solid #34d399;
                border-radius:9px;margin-bottom:9px;">
        <span style="color:#6ee7b7;font-size:12px;">
            ● CNN training complete
        </span>
    </div>

    <div style="background:#302a1c;padding:11px;
                border-left:3px solid #fbbf24;
                border-radius:9px;margin-bottom:9px;">
        <span style="color:#fcd34d;font-size:12px;">
            ◷ CNN test evaluation not confirmed
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("""
    <div style="color:#9995b9;font-size:10px;line-height:2;">
        CURRENT RELEASE<br>
        <b style="color:#c4b5fd;">V4.0 · CUSTOM CNN</b><br>
        PYTORCH · STREAMLIT
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    page_title(
        "Marine Intelligence",
        "A deep learning workspace for marine biodiversity recognition."
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-label">
            MARINE AI / INTELLIGENCE SYSTEM / V4.0
        </div>

        <h1>
            Explore Beyond<br>
            the Blue Horizon.
        </h1>

        <p>
            Discover marine biodiversity through artificial intelligence.
            Analyze animal images, explore deep learning architectures
            and understand model performance across 23 marine animal classes.
        </p>

        <span class="hero-tag">23 SPECIES CLASSES</span>
        <span class="hero-tag">PYTORCH POWERED</span>
        <span class="hero-tag">DEEP LEARNING</span>
    </div>
    """, unsafe_allow_html=True)

    # STATISTICS

    section("System Overview")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("DATASET IMAGES", "13,711")

    with c2:
        metric_card("SPECIES CATEGORIES", "23")

    with c3:
        metric_card("MLP TEST ACCURACY", "22.41%")

    with c4:
        metric_card("CNN VALIDATION", "39.96%")

    # PROJECT AND MODEL PANELS

    section("Development & Intelligence")

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">
                Project Development Timeline
            </div>

            <div class="timeline-item">
                <div class="timeline-number">01</div>
                <div>
                    <div class="timeline-name">Initial Setup</div>
                    <div class="timeline-desc">
                        Environment and project configuration.
                    </div>
                    <span class="status status-complete">COMPLETED</span>
                </div>
            </div>

            <div class="timeline-item">
                <div class="timeline-number">02</div>
                <div>
                    <div class="timeline-name">Dataset Exploration</div>
                    <div class="timeline-desc">
                        Dataset analysis and image visualization.
                    </div>
                    <span class="status status-complete">COMPLETED</span>
                </div>
            </div>

            <div class="timeline-item">
                <div class="timeline-number">03</div>
                <div>
                    <div class="timeline-name">Data Preprocessing</div>
                    <div class="timeline-desc">
                        Resizing, normalization and DataLoaders.
                    </div>
                    <span class="status status-complete">COMPLETED</span>
                </div>
            </div>

            <div class="timeline-item">
                <div class="timeline-number">04</div>
                <div>
                    <div class="timeline-name">MLP Implementation</div>
                    <div class="timeline-desc">
                        Model training and test evaluation.
                    </div>
                    <span class="status status-complete">COMPLETED</span>
                </div>
            </div>

            <div class="timeline-item">
                <div class="timeline-number">05</div>
                <div>
                    <div class="timeline-name">CNN Implementation</div>
                    <div class="timeline-desc">
                        Custom CNN architecture and five training epochs.
                    </div>
                    <span class="status status-complete">TRAINING COMPLETE</span>
                </div>
            </div>

            <div class="timeline-item">
                <div class="timeline-number">06</div>
                <div>
                    <div class="timeline-name">CNN Test Evaluation</div>
                    <div class="timeline-desc">
                        Final held-out test metrics.
                    </div>
                    <span class="status status-pending">NOT CONFIRMED</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">
                Architecture Overview
            </div>

            <div class="model-card">
                <div class="model-name">
                    Multi-Layer Perceptron
                </div>
                <div class="model-value">22.41%</div>
                <div class="model-note">
                    Test accuracy · Five epochs
                </div>
                <span class="status status-complete">EVALUATED</span>
            </div>

            <div class="model-card">
                <div class="model-name">
                    Custom Convolutional Neural Network
                </div>
                <div class="model-value">39.96%</div>
                <div class="model-note">
                    Best validation accuracy · Five epochs
                </div>
                <span class="status status-complete">TRAINING COMPLETE</span>
            </div>

            <div class="model-card">
                <div class="model-name">
                    Current Project Release
                </div>
                <div class="model-value">V4.0</div>
                <div class="model-note">
                    Custom CNN implementation
                </div>
            </div>

            <div style="color:#aaa6c8;font-size:11px;line-height:1.7;">
                MLP test accuracy and CNN validation accuracy
                are different metrics from different dataset splits.
                They should not be interpreted as a direct comparison.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # DATASET DISTRIBUTION

    section("Dataset Intelligence")

    d1, d2 = st.columns([1, 1], gap="large")

    with d1:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">
                Image Distribution
            </div>
        """, unsafe_allow_html=True)

        split_data = pd.DataFrame({
            "Dataset": ["Training", "Validation", "Testing"],
            "Images": [9597, 2057, 2057]
        })

        st.bar_chart(
            split_data.set_index("Dataset"),
            color="#a78bfa"
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with d2:

        st.markdown("""
        <div class="panel">
            <div class="panel-title">
                Dataset Specifications
            </div>

            <div class="timeline-item">
                <div>
                    <div class="timeline-name">Total Images</div>
                    <div class="timeline-desc">13,711 marine images</div>
                </div>
            </div>

            <div class="timeline-item">
                <div>
                    <div class="timeline-name">Classification Classes</div>
                    <div class="timeline-desc">23 animal categories</div>
                </div>
            </div>

            <div class="timeline-item">
                <div>
                    <div class="timeline-name">Image Resolution</div>
                    <div class="timeline-desc">128 × 128 pixels</div>
                </div>
            </div>

            <div class="timeline-item">
                <div>
                    <div class="timeline-name">Framework</div>
                    <div class="timeline-desc">PyTorch and Torchvision</div>
                </div>
            </div>

            <div class="timeline-item">
                <div>
                    <div class="timeline-name">Hardware</div>
                    <div class="timeline-desc">CPU-based training</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # FINAL BANNER

    st.markdown("""
    <div class="hero" style="margin-top:28px;padding:29px;">
        <div class="hero-label">OUR MISSION / SDG 14</div>
        <h1 style="font-size:27px;">
            Technology for Life Below Water.
        </h1>
        <p>
            Using deep learning to explore marine biodiversity
            and support awareness of underwater ecosystems.
        </p>
    </div>
    """, unsafe_allow_html=True)

    footer()


# ============================================================
# SPECIES RECOGNITION
# ============================================================

elif page == "Species Recognition":

    page_title(
        "Species Recognition",
        "Upload an image and explore the trained MLP classification results."
    )

    st.markdown("""
    <div class="hero" style="padding:25px;">
        <div class="hero-label">AI IMAGE ANALYSIS</div>
        <h1 style="font-size:27px;">
            Identify Marine Species.
        </h1>
        <p>
            Upload a marine animal image to receive the model's
            top predicted categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "This recognition interface currently uses the trained MLP model. "
        "CNN prediction integration is a separate development step."
    )

    if model is None:

        st.error(
            "MLP checkpoint not found. Please check models/mlp_model.pth."
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload Marine Animal Image",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded_file:

            try:
                image = Image.open(uploaded_file).convert("RGB")

                col1, col2 = st.columns(2, gap="large")

                with col1:

                    st.markdown("### Input Image")

                    st.image(
                        image,
                        use_container_width=True
                    )

                with col2:

                    st.markdown("### Recognition Results")

                    if st.button(
                        "Analyze Image",
                        use_container_width=True
                    ):

                        input_tensor = transform(image).unsqueeze(0)

                        with torch.no_grad():

                            outputs = model(input_tensor)

                            probabilities = F.softmax(
                                outputs,
                                dim=1
                            )[0]

                            top_values, top_indices = torch.topk(
                                probabilities,
                                k=min(5, len(class_names))
                            )

                        predicted_class = class_names[
                            top_indices[0].item()
                        ]

                        predicted_score = top_values[0].item() * 100

                        st.success("Prediction generated")

                        st.markdown(f"## {predicted_class}")

                        st.metric(
                            "Model Score",
                            f"{predicted_score:.2f}%"
                        )

                        st.caption(
                            "Experimental MLP prediction. Scores are "
                            "not calibrated probabilities."
                        )

                        result_data = pd.DataFrame({
                            "Species": [
                                class_names[i.item()]
                                for i in top_indices
                            ],
                            "Score (%)": [
                                v.item() * 100
                                for v in top_values
                            ]
                        })

                        st.markdown("### Top 5 Predictions")

                        st.bar_chart(
                            result_data.set_index("Species"),
                            color="#a78bfa"
                        )

            except Exception as error:

                st.error(f"Unable to process the image: {error}")

        else:

            st.info(
                "Upload a JPG, PNG or WEBP image to begin recognition."
            )

        st.warning(
            "The MLP achieved 22.41% test accuracy. "
            "Predictions are experimental and should not be treated "
            "as confirmed species identification."
        )

    footer()


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    page_title(
        "Model Performance",
        "Training metrics, evaluation results and architecture insights."
    )

    section("MLP Performance")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Test Accuracy", "22.41%")

    with c2:
        st.metric("Best Validation Accuracy", "22.85%")

    with c3:
        st.metric("Weighted F1 Score", "0.14")

    col1, col2 = st.columns(2)

    with col1:
        show_graph(
            "mlp_accuracy.png",
            "MLP Training and Validation Accuracy"
        )

    with col2:
        show_graph(
            "mlp_loss.png",
            "MLP Training and Validation Loss"
        )

    show_graph(
        "mlp_confusion_matrix.png",
        "MLP Confusion Matrix"
    )

    st.divider()

    section("CNN Performance")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Training Accuracy", "38.53%")

    with c2:
        st.metric("Best Validation Accuracy", "39.96%")

    with c3:
        st.metric("Training Epochs", "5")

    col1, col2 = st.columns(2)

    with col1:
        show_graph(
            "cnn_accuracy.png",
            "CNN Training and Validation Accuracy"
        )

    with col2:
        show_graph(
            "cnn_loss.png",
            "CNN Training and Validation Loss"
        )

    st.info(
        "CNN architecture and training are complete. "
        "Final held-out test metrics have not yet been confirmed."
    )

    section("CNN Training History")

    cnn_history = pd.DataFrame({
        "Epoch": [1, 2, 3, 4, 5],

        "Training Accuracy (%)": [
            23.22, 29.61, 33.73, 35.41, 38.53
        ],

        "Validation Accuracy (%)": [
            29.56, 33.35, 37.48, 39.09, 39.96
        ],

        "Training Loss": [
            2.6064, 2.3337, 2.1841, 2.0915, 1.9974
        ],

        "Validation Loss": [
            2.3623, 2.1868, 2.0740, 2.0276, 1.9831
        ]
    })

    st.dataframe(
        cnn_history,
        hide_index=True,
        use_container_width=True
    )

    section("CNN Confusion Matrix")

    show_graph(
        "cnn_confusion_matrix.png",
        "CNN Confusion Matrix"
    )

    footer()


# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "About Project":

    page_title(
        "About Marine AI",
        "Understanding marine biodiversity through deep learning."
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-label">PROJECT INFORMATION</div>
        <h1>Artificial Intelligence Meets Marine Biodiversity.</h1>
        <p>
            Marine Animal Species Recognition is a deep learning
            project focused on classifying marine animal images
            into 23 categories using neural network architectures.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section("Project Objective")

    st.write(
        "The project explores image preprocessing, neural network "
        "architectures and classification performance for marine "
        "animal image recognition."
    )

    section("Dataset Information")

    dataset_info = pd.DataFrame({
        "Description": [
            "Total images",
            "Number of classes",
            "Training images",
            "Validation images",
            "Testing images",
            "Image dimensions"
        ],

        "Value": [
            "13,711",
            "23",
            "9,597",
            "2,057",
            "2,057",
            "128 × 128"
        ]
    })

    st.dataframe(
        dataset_info,
        hide_index=True,
        use_container_width=True
    )

    section("Implemented Architectures")

    architectures = [
        (
            "Multi-Layer Perceptron (MLP)",
            "Implemented and trained using flattened image tensors."
        ),
        (
            "Custom Convolutional Neural Network (CNN)",
            "Implemented and trained for five epochs."
        )
    ]

    for name, description in architectures:

        st.markdown(
            f"""
            <div class="info-card">
                <h4>{name}</h4>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    section("Technology Stack")

    technologies = [
        ("Python", "Programming language"),
        ("PyTorch", "Deep learning framework"),
        ("Torchvision", "Image processing"),
        ("NumPy", "Numerical computation"),
        ("Pandas", "Data handling"),
        ("Matplotlib", "Data visualization"),
        ("Scikit-learn", "Data splitting and evaluation"),
        ("Streamlit", "Frontend framework")
    ]

    cols = st.columns(2)

    for index, (name, description) in enumerate(technologies):

        with cols[index % 2]:

            st.markdown(
                f"""
                <div class="info-card">
                    <h4>{name}</h4>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    section("Sustainable Development Goal")

    st.markdown("""
    <div class="hero">
        <div class="hero-label">SUSTAINABLE DEVELOPMENT GOAL 14</div>
        <h1>Life Below Water 🌊</h1>
        <p>
            This project supports awareness of marine biodiversity
            by exploring how artificial intelligence can classify
            marine animal images.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section("Future Development")

    st.write(
        "Future work includes CNN test evaluation, additional deep "
        "learning architectures and a systematic comparison of "
        "classification performance."
    )

    footer()
