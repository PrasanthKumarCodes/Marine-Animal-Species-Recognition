
import streamlit as st
import torch
import torch.nn.functional as F
import pandas as pd

from pathlib import Path
from PIL import Image
from torchvision import transforms

from src.mlp_model import MarineAnimalMLP


# ---------------- PROJECT PATHS ----------------

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "mlp_model.pth"
OUTPUT_PATH = ROOT / "outputs"


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Marine AI | Species Recognition",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- OCEAN BLUE THEME ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --ocean-950: #061525;
    --ocean-900: #081d31;
    --ocean-850: #0b263d;
    --aqua: #35d6df;
    --cyan: #62e5ed;
    --text: #edf8ff;
    --muted: #a5c0d2;
    --line: rgba(115, 193, 220, 0.19);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 82% 0%, rgba(24,119,157,0.19), transparent 34%),
        radial-gradient(ellipse at 5% 30%, rgba(23,91,132,0.14), transparent 30%),
        linear-gradient(145deg, #061525, #071b2c 55%, #09243a);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(6,21,37,0.72);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #09243a, #071a2b);
    border-right: 1px solid var(--line);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: var(--muted);
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--text);
    font-family: 'Manrope', sans-serif;
}

.main-title {
    color: #f1fbff;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(30px, 4vw, 42px);
    font-weight: 800;
    letter-spacing: -1.7px;
    margin-bottom: 8px;
}

.subtitle {
    color: #a9c5d8;
    font-size: 15px;
    margin-bottom: 27px;
}

.hero {
    background:
        radial-gradient(circle at 90% 20%, rgba(83,226,235,0.20), transparent 28%),
        linear-gradient(115deg, #10324d, #0c4964, #087c8a);
    padding: 34px 36px;
    border-radius: 22px;
    border: 1px solid rgba(105,222,235,0.28);
    box-shadow: 0 18px 50px rgba(0,8,20,0.22);
    margin-bottom: 27px;
}

.hero h1 {
    color: white;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(25px,3vw,34px);
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #d0eaf2;
    font-size: 15px;
    line-height: 1.7;
}

.metric-card {
    min-height: 132px;
    height: 100%;
    background: linear-gradient(145deg, #10344d, #092439);
    border: 1px solid var(--line);
    border-radius: 17px;
    padding: 22px;
    box-shadow: 0 12px 30px rgba(0,8,20,0.14);
    transition: 0.2s;
}

.metric-card:hover {
    transform: translateY(-3px);
    border-color: rgba(53,214,223,0.52);
}

.metric-label {
    color: #9bbdd0;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.1px;
}

.metric-value {
    color: var(--cyan);
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    margin-top: 12px;
}

.section-heading {
    color: #eaf8ff;
    font-family: 'Manrope', sans-serif;
    font-size: 22px;
    font-weight: 800;
    margin: 30px 0 16px;
}

.info-card {
    background: linear-gradient(145deg, #0e2d44, #092033);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 21px 22px;
    margin-bottom: 13px;
    min-height: 112px;
}

.info-card h4 {
    color: var(--cyan);
    font-family: 'Manrope', sans-serif;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 8px;
}

.info-card p {
    color: #b4ccdc;
    font-size: 14px;
    line-height: 1.6;
}

div.stButton > button {
    background: linear-gradient(100deg, #087f9b, #12b7bd);
    color: white;
    border: 1px solid rgba(112,240,244,0.25);
    border-radius: 11px;
    font-weight: 700;
    min-height: 46px;
}

div.stButton > button:hover {
    background: linear-gradient(100deg, #0b9db8, #20cbd0);
    color: white;
    border-color: rgba(143,250,250,0.55);
}

[data-testid="stFileUploader"] {
    background: rgba(12,43,65,0.72);
    border: 1px dashed rgba(73,195,216,0.58);
    border-radius: 16px;
    padding: 17px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #0f3149, #081f32);
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 17px 19px;
}

div[data-testid="stMetricLabel"] {
    color: #a9c5d8;
}

div[data-testid="stMetricValue"] {
    color: var(--cyan);
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

hr {
    border-color: var(--line);
}

h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif;
    color: var(--text);
}

p, li, label {
    color: #c1d5e2;
}

footer, #MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL LOADING ----------------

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


# ---------------- IMAGE TRANSFORMATION ----------------

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])


# ---------------- REUSABLE FUNCTIONS ----------------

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

        st.info(f"{filename} has not been generated or was not found.")


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🌊 MARINE AI")

    st.caption("Marine Animal Species Recognition")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Species Recognition",
            "Model Performance",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### PROJECT STATUS")

    st.success("Dataset preparation completed")
    st.success("MLP model trained")
    st.success("CNN training completed")

    st.info("CNN test evaluation pending")
    st.info("Additional architectures planned")

    st.divider()

    st.caption("Deep Learning Project | SDG 14")


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    page_title(
        "Marine Intelligence",
        "Deep Learning based marine animal species recognition system"
    )

    st.markdown("""
    <div class="hero">
        <h1>Explore the Underwater World 🌊</h1>
        <p>
        An intelligent image classification system designed to
        recognize marine animal categories using neural networks.
        Explore the project, view training results and test
        marine animal image recognition.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("DATASET IMAGES", "13,711")

    with c2:
        metric_card("ANIMAL CLASSES", "23")

    with c3:
        metric_card("MLP TEST ACCURACY", "22.41%")

    with c4:
        metric_card("CNN VALIDATION ACCURACY", "39.96%")

    section("Project Overview")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="info-card">
            <h4>01 | Dataset Exploration</h4>
            <p>
            Exploration and analysis of 13,711 marine animal
            images across 23 categories.
            </p>
        </div>

        <div class="info-card">
            <h4>02 | Data Preprocessing</h4>
            <p>
            Image resizing, normalization, augmentation and
            PyTorch DataLoader preparation.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="info-card">
            <h4>03 | MLP Implementation</h4>
            <p>
            Developed and trained a Multi-Layer Perceptron
            with 23 output categories.
            </p>
        </div>

        <div class="info-card">
            <h4>04 | CNN Implementation</h4>
            <p>
            Designed and trained a Convolutional Neural
            Network for marine animal image classification.
            </p>
        </div>
        """, unsafe_allow_html=True)

    section("Development Progress")

    progress_data = pd.DataFrame({
        "Stage": [
            "Initial Setup",
            "Dataset Exploration",
            "Data Preprocessing",
            "MLP Implementation",
            "CNN Architecture",
            "CNN Training",
            "CNN Test Evaluation",
            "Additional Architectures"
        ],
        "Status": [
            "Completed",
            "Completed",
            "Completed",
            "Completed",
            "Completed",
            "Completed",
            "Pending",
            "Planned"
        ]
    })

    st.dataframe(
        progress_data,
        hide_index=True,
        use_container_width=True
    )

    section("CNN Training Summary")

    st.write(
        "The custom CNN completed five training epochs. "
        "Its best validation accuracy was 39.96%."
    )

    st.caption(
        "Validation accuracy is not the same as final test accuracy."
    )


# ---------------- SPECIES RECOGNITION ----------------

elif page == "Species Recognition":

    page_title(
        "Species Recognition",
        "Upload a marine animal image to explore the trained MLP prediction."
    )

    st.info(
        "The current image recognition feature uses the trained MLP. "
        "CNN-based prediction will be integrated after checkpoint "
        "verification and test evaluation."
    )

    if model is None:

        st.error(
            "MLP model not found. Please ensure "
            "models/mlp_model.pth exists."
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload Marine Animal Image",
            type=["jpg", "jpeg", "png", "webp"]
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Uploaded Image")

                st.image(
                    image,
                    use_container_width=True
                )

            with col2:

                st.markdown("### Prediction")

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
                        "Model score",
                        f"{predicted_score:.2f}%"
                    )

                    st.caption(
                        "Experimental MLP prediction. "
                        "Scores are not calibrated probabilities."
                    )

                    chart_data = pd.DataFrame({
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
                        chart_data.set_index("Species")
                    )

        else:

            st.info(
                "Upload an image to begin marine animal recognition."
            )

        st.warning(
            "The current MLP has 22.41% test accuracy. "
            "Predictions are experimental and should not be "
            "treated as confirmed species identification."
        )


# ---------------- MODEL PERFORMANCE ----------------

elif page == "Model Performance":

    page_title(
        "Model Performance",
        "Training and evaluation information for the implemented architectures."
    )

    # MLP RESULTS

    section("MLP Training Results")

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

    section("CNN Training Results")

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
        "CNN training is complete. Test accuracy, precision, "
        "recall, F1-score and confusion matrix will be added "
        "after test-set evaluation."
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


# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    page_title(
        "About the Project",
        "Understanding marine biodiversity through Deep Learning."
    )

    section("Project Objective")

    st.write(
        "Marine Animal Species Recognition aims to classify "
        "marine animal images into 23 categories using Deep "
        "Learning techniques. The project explores image "
        "preprocessing, neural network architectures and "
        "classification performance."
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

    section("Technologies Used")

    technologies = [
        ("Python", "Programming language"),
        ("PyTorch", "Deep Learning framework"),
        ("Torchvision", "Image processing and transformations"),
        ("NumPy", "Numerical computations"),
        ("Pandas", "Data handling"),
        ("Matplotlib", "Data visualization"),
        ("Scikit-learn", "Dataset splitting and model evaluation"),
        ("Streamlit", "Interactive frontend")
    ]

    for name, description in technologies:

        st.markdown(
            f"""
            <div class="info-card">
                <h4>{name}</h4>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    section("SDG Alignment")

    st.markdown("""
    <div class="hero">
        <h1>SDG 14 – Life Below Water 🌊</h1>
        <p>
        This project aligns with the goal of understanding
        marine biodiversity and supporting awareness of
        underwater ecosystems through image classification.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section("Current Project Scope")

    st.write(
        "The current implementation includes dataset exploration, "
        "preprocessing, MLP training and custom CNN training. "
        "CNN test evaluation and additional architectures are "
        "planned as future development."
    )


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#7993a8;padding:15px;">
        MARINE AI · Marine Animal Species Recognition
        <br>
        Deep Learning Project | SDG 14 – Life Below Water
    </div>
    """,
    unsafe_allow_html=True
)
