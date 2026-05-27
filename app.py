"""Streamlit UI for the oral cancer GAN + classifier project."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from models.classifier import build_efficientnet_classifier
from training.gan_utils import compute_directory_metrics
from utils.config import DEVICE
from utils.dataset import OralCancerDataset


APP_TITLE = "Oral Cancer GAN Dashboard"
CHECKPOINT_PATH = Path("outputs/models/best_classifier.pth")
RESULTS_PATH = Path("outputs/plots/classifier_results.json")
BENCHMARK_RESULTS_PATH = Path("outputs/plots/gan_benchmark_results.json")
PLOTS_DIR = Path("outputs/plots")
SAMPLES_DIR = Path("outputs/samples")
GENERATED_DIR = Path("data_augmented/normal_generated")
DATASET_DIR = Path("dataset")
BENCHMARK_PLOT_PATH = PLOTS_DIR / "gan_benchmark_classifier_comparison.png"
GAN_OUTPUT_CANDIDATES = {
    "StyleGAN": [
        Path("data_augmented/stylegan_normal_generated"),
        Path("data_augmented/stylegan_smoke_generated"),
        Path("data_augmented/normal_generated"),
    ],
    "DCGAN": [
        Path("data_augmented/dcgan_normal_generated"),
        Path("data_augmented/dcgan_smoke_generated"),
    ],
    "CycleGAN": [
        Path("data_augmented/cyclegan_normal_generated"),
        Path("data_augmented/cyclegan_smoke_generated"),
    ],
}
GAN_SAMPLE_CANDIDATES = {
    "StyleGAN": [
        Path("outputs/samples/stylegan"),
        Path("outputs/samples/stylegan_smoke"),
        Path("outputs/samples"),
    ],
    "DCGAN": [
        Path("outputs/samples/dcgan"),
        Path("outputs/samples/dcgan_smoke"),
    ],
    "CycleGAN": [
        Path("outputs/samples/cyclegan"),
        Path("outputs/samples/cyclegan_smoke"),
    ],
}
CLASS_LABELS = ["Normal", "Cancer"]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def format_metric_percentage(value: float) -> str:
    """Format ratio metrics for display as whole-number percentages."""
    return f"{value * 100:.0f}%"


def format_percentage_delta(value: float) -> str:
    """Format ratio deltas for display as whole-number percentage changes."""
    return f"{value * 100:+.0f}%"


def initialize_ui_state() -> None:
    """Initialize persistent UI preferences."""
    if "theme_mode" not in st.session_state:
        st.session_state.theme_mode = "dark"


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=":microscope:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles(theme_mode: str) -> None:
    """Apply a premium healthcare UI theme with light/dark support."""
    light_theme = """
            :root {
                --bg-main: #f2f8f8;
                --bg-soft: #e6f1f2;
                --bg-panel: rgba(255, 255, 255, 0.84);
                --bg-panel-strong: rgba(255, 255, 255, 0.96);
                --line-soft: rgba(53, 105, 118, 0.14);
                --line-strong: rgba(32, 87, 100, 0.22);
                --text-main: #102c33;
                --text-muted: #5f7880;
                --accent: #177f83;
                --accent-strong: #0f5c69;
                --accent-soft: rgba(23, 127, 131, 0.10);
                --accent-glow: rgba(23, 127, 131, 0.18);
                --alert: #c76050;
                --success: #2e8f68;
                --warning: #cb8f2d;
                --shadow: 0 20px 48px rgba(17, 60, 67, 0.08);
                --hero-overlay: linear-gradient(135deg, rgba(17, 127, 131, 0.12), rgba(76, 167, 194, 0.08));
            }
    """
    dark_theme = """
            :root {
                --bg-main: #071419;
                --bg-soft: #0f2026;
                --bg-panel: rgba(11, 28, 35, 0.88);
                --bg-panel-strong: rgba(14, 34, 42, 0.96);
                --line-soft: rgba(152, 214, 220, 0.12);
                --line-strong: rgba(152, 214, 220, 0.24);
                --text-main: #e8f6f7;
                --text-muted: #a5c2c7;
                --accent: #4fc1be;
                --accent-strong: #8fe2da;
                --accent-soft: rgba(79, 193, 190, 0.12);
                --accent-glow: rgba(79, 193, 190, 0.18);
                --alert: #ea8c79;
                --success: #62d39d;
                --warning: #e8c173;
                --shadow: 0 22px 54px rgba(0, 0, 0, 0.30);
                --hero-overlay: linear-gradient(135deg, rgba(79, 193, 190, 0.14), rgba(40, 104, 129, 0.16));
            }
    """
    theme_tokens = dark_theme if theme_mode == "dark" else light_theme
    css = """
        <style>
            __THEME_TOKENS__

            .stApp {
                background:
                    radial-gradient(circle at top left, var(--accent-glow), transparent 26%),
                    radial-gradient(circle at top right, rgba(76, 167, 194, 0.10), transparent 28%),
                    linear-gradient(180deg, var(--bg-main) 0%, var(--bg-soft) 54%, var(--bg-main) 100%);
                color: var(--text-main);
            }

            [data-testid="stAppViewContainer"] {
                color: var(--text-main);
            }

            [data-testid="stHeader"] {
                background: color-mix(in srgb, var(--bg-main) 78%, transparent);
                border-bottom: 1px solid var(--line-soft);
                backdrop-filter: blur(10px);
            }

            [data-testid="stDecoration"] {
                display: none;
            }

            [data-testid="stToolbar"] {
                top: 0.55rem;
                right: 0.8rem;
            }

            [data-testid="stSidebar"] {
                background:
                    radial-gradient(circle at top, var(--accent-glow), transparent 30%),
                    linear-gradient(180deg, color-mix(in srgb, var(--bg-main) 92%, transparent), color-mix(in srgb, var(--bg-soft) 92%, transparent));
                border-right: 1px solid var(--line-soft);
            }

            [data-testid="stSidebar"] * {
                color: var(--text-main) !important;
            }

            .block-container {
                padding-top: 3.4rem;
                padding-bottom: 2.4rem;
                max-width: 1220px;
            }

            .hero-card, .info-card, .section-card, .soft-card, .glass-card {
                background: var(--bg-panel);
                border: 1px solid var(--line-soft);
                border-radius: 24px;
                padding: 1.2rem 1.25rem;
                box-shadow: var(--shadow);
                backdrop-filter: blur(12px);
                margin-bottom: 0.95rem;
            }

            .hero-card {
                position: relative;
                overflow: hidden;
                background:
                    radial-gradient(circle at 85% 15%, rgba(76, 167, 194, 0.12), transparent 22%),
                    radial-gradient(circle at 10% 10%, var(--accent-glow), transparent 24%),
                    var(--hero-overlay),
                    var(--bg-panel-strong);
            }

            .hero-card::after {
                content: "";
                position: absolute;
                inset: auto -10% -35% auto;
                width: 260px;
                height: 260px;
                background: radial-gradient(circle, rgba(76, 167, 194, 0.18), transparent 64%);
                pointer-events: none;
            }

            .hero-title {
                font-size: clamp(2rem, 3vw, 3rem);
                font-weight: 850;
                letter-spacing: -0.03em;
                margin-bottom: 0.55rem;
                color: var(--text-main);
                line-height: 1.05;
            }

            .hero-subtitle {
                color: var(--text-muted);
                font-size: 1.02rem;
                line-height: 1.65;
                margin-bottom: 0;
            }

            .section-label {
                display: inline-block;
                color: var(--accent-strong);
                text-transform: uppercase;
                font-size: 0.76rem;
                font-weight: 800;
                letter-spacing: 0.18em;
                margin-bottom: 0.7rem;
            }

            .section-title {
                font-size: 1.35rem;
                font-weight: 780;
                letter-spacing: -0.02em;
                margin-bottom: 0.45rem;
                color: var(--text-main);
            }

            .section-copy {
                color: var(--text-muted);
                line-height: 1.65;
                margin-bottom: 0;
            }

            .recommendation-card {
                background:
                    linear-gradient(135deg, color-mix(in srgb, var(--accent) 9%, transparent), transparent),
                    var(--bg-panel-strong);
                border: 1px solid var(--line-strong);
                border-radius: 24px;
                padding: 1.15rem 1.2rem;
                box-shadow: var(--shadow);
                margin-bottom: 0.95rem;
            }

            .recommendation-badge {
                display: inline-block;
                padding: 0.45rem 0.75rem;
                border-radius: 999px;
                background: linear-gradient(135deg, var(--accent), var(--accent-strong));
                color: white;
                font-size: 0.78rem;
                font-weight: 800;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin-bottom: 0.9rem;
            }

            .hero-grid {
                display: grid;
                grid-template-columns: 1.65fr 1fr;
                gap: 1.15rem;
                align-items: stretch;
            }

            .hero-side {
                display: grid;
                gap: 0.95rem;
            }

            .pill-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.65rem;
                margin-top: 1.05rem;
            }

            .stat-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                padding: 0.5rem 0.8rem;
                border-radius: 999px;
                background: var(--accent-soft);
                border: 1px solid var(--line-soft);
                color: var(--accent-strong);
                font-size: 0.9rem;
                font-weight: 650;
            }

            .prediction-chip {
                display: inline-block;
                padding: 0.55rem 0.95rem;
                border-radius: 999px;
                font-size: 0.95rem;
                font-weight: 800;
                color: white;
                background: linear-gradient(135deg, #25928f, #176b75);
            }

            .warning-chip {
                background: linear-gradient(135deg, #d77445, var(--alert));
            }

            h1, h2, h3, h4, h5, h6, p, label, div, span {
                color: var(--text-main);
            }

            .stCaption, .stMarkdown small {
                color: var(--text-muted);
            }

            [data-testid="stMetric"] {
                background:
                    linear-gradient(180deg, color-mix(in srgb, var(--bg-panel-strong) 100%, transparent), color-mix(in srgb, var(--bg-panel) 88%, transparent));
                border: 1px solid var(--line-soft);
                padding: 0.95rem 1rem;
                border-radius: 18px;
                box-shadow: 0 12px 28px rgba(21, 69, 76, 0.08);
                min-height: 130px;
            }

            [data-testid="stMetricLabel"],
            [data-testid="stMetricValue"],
            [data-testid="stMetricDelta"] {
                color: var(--text-main);
            }

            [data-testid="stMetricDelta"] {
                font-weight: 700;
            }

            .stRadio label,
            .stFileUploader label {
                color: var(--text-main) !important;
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 0.55rem;
                background: color-mix(in srgb, var(--bg-panel-strong) 65%, transparent);
                padding: 0.45rem;
                border: 1px solid var(--line-soft);
                border-radius: 999px;
                margin-bottom: 1.15rem;
                box-shadow: var(--shadow);
            }

            .stTabs {
                margin-top: 0.35rem;
            }

            .stTabs [data-baseweb="tab"] {
                border-radius: 999px;
                padding: 0.65rem 1rem;
                font-weight: 700;
                color: var(--text-muted);
            }

            .stTabs [aria-selected="true"] {
                background: linear-gradient(135deg, var(--accent-soft), rgba(31,140,139,0.04));
                color: var(--accent-strong) !important;
            }

            .stButton > button {
                border-radius: 999px;
                border: 1px solid var(--line-soft);
                background: linear-gradient(180deg, color-mix(in srgb, var(--bg-panel-strong) 100%, transparent), color-mix(in srgb, var(--bg-panel) 96%, transparent));
                color: var(--accent-strong);
                font-weight: 700;
                padding: 0.55rem 1rem;
                box-shadow: 0 10px 22px rgba(16, 54, 60, 0.08);
            }

            .stButton > button:hover {
                border-color: rgba(31,140,139,0.28);
                color: #114a50;
            }

            .stProgress > div > div > div > div {
                background: linear-gradient(90deg, #2d8f68, #1f8c8b);
            }

            .clinical-note {
                border-left: 4px solid var(--accent);
                padding: 0.9rem 1rem;
                border-radius: 0 16px 16px 0;
                background: var(--accent-soft);
                color: var(--text-main);
                line-height: 1.6;
                margin: 0.35rem 0 1rem 0;
            }

            .sidebar-card {
                background: color-mix(in srgb, var(--bg-panel-strong) 90%, transparent);
                border: 1px solid var(--line-soft);
                border-radius: 18px;
                padding: 0.95rem 1rem;
                box-shadow: var(--shadow);
                margin: 0.75rem 0 1rem 0;
            }

            div[data-testid="stToggle"] {
                margin: 0.25rem 0 1rem 0;
            }

            div[data-testid="stToggle"] label {
                background: transparent !important;
            }

            div[data-testid="stToggle"] div[role="switch"] {
                width: 132px !important;
                min-width: 132px !important;
                height: 58px !important;
                border-radius: 999px !important;
                border: 2px solid color-mix(in srgb, var(--accent-strong) 30%, var(--line-soft)) !important;
                background:
                    linear-gradient(135deg, color-mix(in srgb, var(--bg-panel-strong) 96%, transparent), color-mix(in srgb, var(--bg-panel) 92%, transparent)) !important;
                box-shadow: inset 0 1px 2px rgba(255,255,255,0.24), 0 14px 28px rgba(13, 38, 46, 0.12) !important;
                position: relative !important;
                transition: all 0.25s ease !important;
            }

            div[data-testid="stToggle"] div[role="switch"]::before {
                content: "Ã¢Ëœâ‚¬";
                position: absolute;
                left: 24px;
                top: 50%;
                transform: translateY(-50%);
                font-size: 1.35rem;
                color: #b87714;
                opacity: 1;
                z-index: 1;
            }

            div[data-testid="stToggle"] div[role="switch"]::after {
                content: "Ã¢ËœÂ¾";
                position: absolute;
                right: 24px;
                top: 50%;
                transform: translateY(-50%);
                font-size: 1.25rem;
                color: #23363d;
                opacity: 1;
                z-index: 1;
            }

            div[data-testid="stToggle"] div[role="switch"] > div {
                width: 48px !important;
                height: 48px !important;
                margin-top: 4px !important;
                margin-left: 5px !important;
                border-radius: 999px !important;
                background: linear-gradient(180deg, #ffffff, #d7e2e6) !important;
                border: 2px solid rgba(16, 39, 46, 0.22) !important;
                box-shadow: 0 10px 22px rgba(15, 36, 43, 0.22) !important;
                transition: all 0.25s ease !important;
            }

            div[data-testid="stToggle"] input:checked + div[role="switch"] {
                background: linear-gradient(135deg, #1b1f23, #31363d) !important;
                border-color: rgba(255,255,255,0.08) !important;
            }

            div[data-testid="stToggle"] input:checked + div[role="switch"] > div {
                margin-left: 77px !important;
                background: linear-gradient(180deg, #3c434b, #171b20) !important;
                border: 1px solid rgba(255,255,255,0.06) !important;
            }

            div[data-testid="stToggle"] input:checked + div[role="switch"]::before {
                color: rgba(255,255,255,0.22);
            }

            div[data-testid="stToggle"] input:checked + div[role="switch"]::after {
                color: #f8fafc;
            }

            .table-card {
                background: var(--bg-panel);
                border: 1px solid var(--line-soft);
                border-radius: 20px;
                padding: 0.9rem;
                box-shadow: var(--shadow);
                margin: 0.45rem 0 1rem 0;
            }

            div[data-testid="stDataFrame"] {
                border-radius: 18px;
                overflow: hidden;
                border: 1px solid var(--line-soft);
            }

            .winner-card {
                background:
                    radial-gradient(circle at top right, rgba(46, 143, 104, 0.16), transparent 28%),
                    var(--bg-panel-strong);
                border: 1px solid color-mix(in srgb, var(--success) 26%, var(--line-soft));
                border-radius: 24px;
                padding: 1.15rem 1.2rem;
                box-shadow: var(--shadow);
                margin-bottom: 0.95rem;
            }

            .section-stack {
                display: grid;
                gap: 0.95rem;
            }

            h3, .stMarkdown h3 {
                margin-top: 0.35rem;
                margin-bottom: 0.8rem;
            }

            .stImage {
                margin-bottom: 0.9rem;
            }

            @media (max-width: 900px) {
                .hero-grid {
                    grid-template-columns: 1fr;
                }

                .block-container {
                    padding-top: 3rem;
                    padding-bottom: 2rem;
                }
            }
        </style>
        """
    st.markdown(css.replace("__THEME_TOKENS__", theme_tokens), unsafe_allow_html=True)


@st.cache_data
def load_results_summary() -> Dict[str, object] | None:
    """Load the saved classifier metrics summary if available."""
    if not RESULTS_PATH.exists():
        return None
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_benchmark_summary() -> Dict[str, object] | None:
    """Load the saved multi-GAN benchmark summary if available."""
    if not BENCHMARK_RESULTS_PATH.exists():
        return None
    return json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_live_gan_quality_metrics() -> Dict[str, Dict[str, float]]:
    """Compute lightweight quality metrics from detected GAN output folders."""
    artifacts = get_available_gan_artifacts()
    metrics: Dict[str, Dict[str, float]] = {}

    for model_name, artifact in artifacts.items():
        output_dir = artifact["output_dir"]
        if output_dir is None or artifact["generated_count"] == 0:
            continue

        directory_metrics = compute_directory_metrics(output_dir, DATASET_DIR / "normal", limit=100)
        metrics[model_name.lower()] = {
            "sample_count": directory_metrics.sample_count,
            "diversity_score": directory_metrics.diversity_score,
            "sharpness_score": directory_metrics.sharpness_score,
            "reference_gap": directory_metrics.reference_gap,
        }

    return metrics


@st.cache_data
def load_dataset_counts() -> Dict[str, int]:
    """Read dataset counts from disk for the dashboard cards."""
    if not DATASET_DIR.exists():
        return {"normal": 0, "cancer": 0, "total": 0}

    dataset = OralCancerDataset(root_dir=str(DATASET_DIR), transform=None)
    counts = Counter(label for _, label in dataset.samples)
    normal_count = counts.get(0, 0)
    cancer_count = counts.get(1, 0)
    return {
        "normal": normal_count,
        "cancer": cancer_count,
        "total": len(dataset),
    }


@st.cache_resource
def load_classifier():
    """Load the trained classifier checkpoint once per app session."""
    if not CHECKPOINT_PATH.exists():
        return None, None

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model = build_efficientnet_classifier(
        dropout_rate=checkpoint.get("dropout_rate", 0.4),
        pretrained=False,
    ).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def get_prediction_transform(image_size: int) -> transforms.Compose:
    """Return preprocessing that matches the classifier checkpoint."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def predict_image(image: Image.Image) -> Dict[str, float | str]:
    """Run one image through the trained classifier and return probabilities."""
    model, checkpoint = load_classifier()
    if model is None or checkpoint is None:
        raise FileNotFoundError(f"Missing trained classifier checkpoint at {CHECKPOINT_PATH}")

    image_size = checkpoint.get("image_size", 224)
    tensor = get_prediction_transform(image_size)(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    prediction_index = int(torch.tensor(probabilities).argmax().item())
    return {
        "label": CLASS_LABELS[prediction_index],
        "normal_probability": float(probabilities[0]),
        "cancer_probability": float(probabilities[1]),
    }


def list_images(folder: Path, limit: int) -> List[Path]:
    """Return a limited list of image files in a folder."""
    if not folder.exists():
        return []

    valid_suffixes = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    images = [
        path
        for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix.lower() in valid_suffixes
    ]
    return images[:limit]


def resolve_existing_path(candidates: Sequence[Path]) -> Path | None:
    """Return the first existing path from a list of candidates."""
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def get_available_gan_artifacts() -> Dict[str, Dict[str, object]]:
    """Resolve available generated-image and sample directories for each GAN."""
    artifacts: Dict[str, Dict[str, object]] = {}
    for model_name in GAN_OUTPUT_CANDIDATES:
        output_dir = resolve_existing_path(GAN_OUTPUT_CANDIDATES[model_name])
        sample_dir = resolve_existing_path(GAN_SAMPLE_CANDIDATES[model_name])
        artifacts[model_name] = {
            "output_dir": output_dir,
            "sample_dir": sample_dir,
            "generated_count": len(list_images(output_dir, limit=10_000)) if output_dir else 0,
            "sample_count": len(list_images(sample_dir, limit=10_000)) if sample_dir else 0,
        }
    return artifacts


def render_metric_card(title: str, value: str, help_text: str) -> None:
    """Render a styled information card."""
    st.markdown(
        f"""
        <div class="info-card">
            <div class="section-label">{title}</div>
            <div style="font-size: 2rem; font-weight: 800; margin-bottom: 0.35rem;">{value}</div>
            <div style="color: var(--text-muted); line-height: 1.6;">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_intro(label: str, title: str, copy: str) -> None:
    """Render a compact section header card."""
    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-label">{label}</div>
            <div class="section-title">{title}</div>
            <p class="section-copy">{copy}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_comparison_table(rows: List[Dict[str, object]]) -> None:
    """Render a cleaner comparison table."""
    if not rows:
        return

    dataframe = pd.DataFrame(rows)
    st.markdown('<div class="table-card">', unsafe_allow_html=True)
    st.dataframe(dataframe, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_experiment_details(results: Dict[str, object], experiment_key: str) -> None:
    """Render metrics and plots for one experiment selection."""
    experiment = results[experiment_key]
    metrics = experiment["metrics"]
    history = experiment["history"]
    experiment_label = "With GAN" if experiment_key == "with_gan" else "Without GAN"

    st.markdown(f"### {experiment_label} Output")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Accuracy", format_metric_percentage(metrics["accuracy"]))
    metric_columns[1].metric("Precision", format_metric_percentage(metrics["precision"]))
    metric_columns[2].metric("Recall", format_metric_percentage(metrics["recall"]))
    metric_columns[3].metric("F1 Score", format_metric_percentage(metrics["f1_score"]))

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.caption(f"{experiment_label} loss history")
        st.line_chart(
            {
                "Train Loss": history["train_loss"],
                "Validation Loss": history["val_loss"],
            },
            height=280,
        )
    with chart_columns[1]:
        st.caption(f"{experiment_label} accuracy history")
        st.line_chart(
            {
                "Train Accuracy": history["train_accuracy"],
                "Validation Accuracy": history["val_accuracy"],
            },
            height=280,
        )

    saved_plot_columns = st.columns(2)
    loss_plot = PLOTS_DIR / f"loss_curve_{experiment_key}.png"
    accuracy_plot = PLOTS_DIR / f"accuracy_curve_{experiment_key}.png"
    with saved_plot_columns[0]:
        if loss_plot.exists():
            st.image(str(loss_plot), caption=f"{experiment_label} saved loss plot", use_container_width=True)
    with saved_plot_columns[1]:
        if accuracy_plot.exists():
            st.image(str(accuracy_plot), caption=f"{experiment_label} saved accuracy plot", use_container_width=True)


def render_multi_gan_comparison(benchmark_results: Dict[str, object] | None) -> None:
    """Render multi-GAN comparison metrics and artifacts when available."""
    st.subheader("Multi-GAN Benchmark")
    artifacts = get_available_gan_artifacts()
    live_quality_metrics = load_live_gan_quality_metrics()

    status_columns = st.columns(len(artifacts))
    for index, (model_name, artifact) in enumerate(artifacts.items()):
        with status_columns[index]:
            status_label = "Available" if artifact["generated_count"] > 0 or artifact["sample_count"] > 0 else "Missing"
            render_metric_card(
                f"{model_name} Status",
                status_label,
                f"{artifact['generated_count']} generated, {artifact['sample_count']} sample snapshots",
            )

    if not benchmark_results and live_quality_metrics:
        st.markdown("### Available Comparison")
        table_rows = []
        for model_key, metrics in live_quality_metrics.items():
            st.markdown(f"#### {model_key.upper()}")
            metric_columns = st.columns(4)
            metric_columns[0].metric("Generated Samples", str(metrics.get("sample_count", 0)))
            metric_columns[1].metric("Diversity", f"{metrics.get('diversity_score', 0.0):.3f}")
            metric_columns[2].metric("Sharpness", f"{metrics.get('sharpness_score', 0.0):.3f}")
            metric_columns[3].metric("Reference Gap", f"{metrics.get('reference_gap', 0.0):.3f}")
            table_rows.append(
                {
                    "Model": model_key.upper(),
                    "Samples": metrics.get("sample_count", 0),
                    "Diversity": round(metrics.get("diversity_score", 0.0), 3),
                    "Sharpness": round(metrics.get("sharpness_score", 0.0), 3),
                    "Reference Gap": round(metrics.get("reference_gap", 0.0), 3),
                }
            )

        st.markdown("### Comparison Table")
        render_comparison_table(table_rows)

        return

    if not benchmark_results:
        st.info("No benchmark results or generated GAN outputs were found yet.")
        return

    experiment_keys = [key for key in benchmark_results.keys() if key != "image_quality_metrics"]
    available_models = [key for key in experiment_keys if key != "baseline"]

    if "baseline" in benchmark_results:
        baseline_metrics = benchmark_results["baseline"]["metrics"]
        baseline_columns = st.columns(4)
        baseline_columns[0].metric("Baseline Accuracy", format_metric_percentage(baseline_metrics["accuracy"]))
        baseline_columns[1].metric("Baseline Precision", format_metric_percentage(baseline_metrics["precision"]))
        baseline_columns[2].metric("Baseline Recall", format_metric_percentage(baseline_metrics["recall"]))
        baseline_columns[3].metric("Baseline F1", format_metric_percentage(baseline_metrics["f1_score"]))

    if available_models:
        st.markdown("### Classifier Impact By GAN")
        comparison_rows = []
        for model_key in available_models:
            metrics = benchmark_results[model_key]["metrics"]
            delta_accuracy = metrics["accuracy"] - benchmark_results["baseline"]["metrics"]["accuracy"]
            delta_f1 = metrics["f1_score"] - benchmark_results["baseline"]["metrics"]["f1_score"]
            st.markdown(f"#### {model_key.upper()}")
            metric_columns = st.columns(4)
            metric_columns[0].metric("Accuracy", format_metric_percentage(metrics["accuracy"]), delta=format_percentage_delta(delta_accuracy))
            metric_columns[1].metric("Precision", format_metric_percentage(metrics["precision"]))
            metric_columns[2].metric("Recall", format_metric_percentage(metrics["recall"]))
            metric_columns[3].metric("F1 Score", format_metric_percentage(metrics["f1_score"]), delta=format_percentage_delta(delta_f1))
            comparison_rows.append(
                {
                    "Model": model_key.upper(),
                    "Accuracy": format_metric_percentage(metrics["accuracy"]),
                    "Precision": format_metric_percentage(metrics["precision"]),
                    "Recall": format_metric_percentage(metrics["recall"]),
                    "F1": format_metric_percentage(metrics["f1_score"]),
                    "Delta Accuracy": format_percentage_delta(delta_accuracy),
                    "Delta F1": format_percentage_delta(delta_f1),
                }
            )

        st.markdown("### Benchmark Table")
        render_comparison_table(comparison_rows)

    image_quality_metrics = benchmark_results.get("image_quality_metrics", {}) or live_quality_metrics
    if image_quality_metrics:
        st.markdown("### Generated Image Quality Proxies")
        for model_key, metrics in image_quality_metrics.items():
            st.markdown(f"#### {model_key.upper()}")
            metric_columns = st.columns(4)
            metric_columns[0].metric("Generated Samples", str(metrics.get("sample_count", 0)))
            metric_columns[1].metric("Diversity", f"{metrics.get('diversity_score', 0.0):.3f}")
            metric_columns[2].metric("Sharpness", f"{metrics.get('sharpness_score', 0.0):.3f}")
            metric_columns[3].metric("Reference Gap", f"{metrics.get('reference_gap', 0.0):.3f}")

    if BENCHMARK_PLOT_PATH.exists():
        st.image(
            str(BENCHMARK_PLOT_PATH),
            caption="Classifier performance across baseline, StyleGAN, DCGAN, and CycleGAN augmentation",
            use_container_width=True,
        )


def render_overview(
    results: Dict[str, object] | None,
    benchmark_results: Dict[str, object] | None,
    counts: Dict[str, int],
) -> None:
    """Render the dashboard summary view."""
    available_artifacts = get_available_gan_artifacts()
    active_models = sum(1 for artifact in available_artifacts.values() if artifact["generated_count"] > 0)
    total_generated = sum(artifact["generated_count"] for artifact in available_artifacts.values())

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-grid">
                <div>
                    <div class="section-label">Oral Cancer AI Dashboard</div>
                    <div class="hero-title">Oral Cancer Image Analysis With GAN-Augmented Deep Learning</div>
                    <p class="hero-subtitle">
                        Review dataset balance, compare GAN strategies, inspect generated samples, and test the trained classifier.
                    </p>
                    <div class="pill-row">
                        <div class="stat-pill">Normal: {counts["normal"]}</div>
                        <div class="stat-pill">Cancer: {counts["cancer"]}</div>
                        <div class="stat-pill">Detected GAN Families: {active_models}</div>
                        <div class="stat-pill">Generated Images: {total_generated}</div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_intro(
        "Dataset Summary",
        "Data Balance And Augmentation Readiness",
        "These cards summarize the real oral image distribution and the synthetic image volume currently available.",
    )

    card_columns = st.columns(4)
    with card_columns[0]:
        render_metric_card("Normal Images", str(counts["normal"]), "Original normal class samples")
    with card_columns[1]:
        render_metric_card("Cancer Images", str(counts["cancer"]), "Original cancer class samples")
    with card_columns[2]:
        render_metric_card("Dataset Size", str(counts["total"]), "Real samples discovered in dataset/")
    with card_columns[3]:
        generated_count = len(list_images(GENERATED_DIR, limit=10_000))
        render_metric_card("GAN Images", str(generated_count), "Synthetic normal samples available")

    if not results:
        st.warning("No saved training summary was found yet. Run classifier training to unlock charts and comparisons.")
    else:
        render_section_intro(
            "Classifier Comparison",
            "Baseline Versus GAN-Augmented Performance",
            "Saved EfficientNet results with and without GAN augmentation.",
        )

        baseline = results["without_gan"]["metrics"]
        gan = results["with_gan"]["metrics"]

        comparison_columns = st.columns(4)
        comparison_columns[0].metric("Accuracy", format_metric_percentage(gan["accuracy"]), delta=format_percentage_delta(gan["accuracy"] - baseline["accuracy"]))
        comparison_columns[1].metric("Precision", format_metric_percentage(gan["precision"]), delta=format_percentage_delta(gan["precision"] - baseline["precision"]))
        comparison_columns[2].metric("Recall", format_metric_percentage(gan["recall"]), delta=format_percentage_delta(gan["recall"] - baseline["recall"]))
        comparison_columns[3].metric("F1 Score", format_metric_percentage(gan["f1_score"]), delta=format_percentage_delta(gan["f1_score"] - baseline["f1_score"]))

        st.markdown("### Explore Saved Experiment Views")
        button_columns = st.columns(3)
        if "selected_experiment" not in st.session_state:
            st.session_state.selected_experiment = "with_gan"

        with button_columns[0]:
            if st.button("Show With GAN", use_container_width=True):
                st.session_state.selected_experiment = "with_gan"
        with button_columns[1]:
            if st.button("Show Without GAN", use_container_width=True):
                st.session_state.selected_experiment = "without_gan"
        with button_columns[2]:
            if st.button("Show Both", use_container_width=True):
                st.session_state.selected_experiment = "both"

        selected_experiment = st.session_state.selected_experiment
        if selected_experiment == "both":
            render_experiment_details(results, "with_gan")
            st.divider()
            render_experiment_details(results, "without_gan")
        else:
            render_experiment_details(results, selected_experiment)

        plot_columns = st.columns(2)
        comparison_plot = PLOTS_DIR / "gan_vs_without_gan_comparison.png"
        confusion_plot = PLOTS_DIR / "confusion_matrix.png"
        with plot_columns[0]:
            if comparison_plot.exists():
                st.image(str(comparison_plot), caption="GAN vs non-GAN metric comparison", use_container_width=True)
        with plot_columns[1]:
            if confusion_plot.exists():
                st.image(str(confusion_plot), caption="Confusion matrix for the saved best classifier", use_container_width=True)

    st.divider()
    render_section_intro(
        "GAN Benchmark",
        "Cross-Model Comparison For StyleGAN, DCGAN, And CycleGAN",
        "Compare available GAN artifacts and benchmark results.",
    )
    render_multi_gan_comparison(benchmark_results)


def render_predictor() -> None:
    """Render the single-image prediction interface."""
    render_section_intro(
        "Prediction",
        "Single-Image Classification",
        "Upload an oral image to inspect the classifier output.",
    )

    model, _ = load_classifier()
    if model is None:
        st.error("The classifier checkpoint is missing. Train the classifier first to enable prediction.")
        return

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )
    if uploaded_file is None:
        return

    image = Image.open(uploaded_file).convert("RGB")
    preview_column, result_column = st.columns([1.05, 1])

    with preview_column:
        st.image(image, caption="Uploaded image", use_container_width=True)

    with result_column:
        prediction = predict_image(image)
        chip_class = "prediction-chip" if prediction["label"] == "Normal" else "prediction-chip warning-chip"
        st.markdown(
            f'<div class="{chip_class}">Predicted class: {prediction["label"]}</div>',
            unsafe_allow_html=True,
        )
        st.progress(float(prediction["normal_probability"]))
        st.write(f"Normal probability: `{prediction['normal_probability']:.2%}`")
        st.progress(float(prediction["cancer_probability"]))
        st.write(f"Cancer probability: `{prediction['cancer_probability']:.2%}`")
        st.caption("Research output only. Not a clinical diagnosis.")


def render_gallery(title: str, images: Sequence[Path], caption_prefix: str) -> None:
    """Render a simple image gallery using grid columns."""
    st.markdown(f"### {title}")
    if not images:
        st.warning(f"No images were found for {title.lower()}.")
        return

    columns = st.columns(4)
    for index, image_path in enumerate(images):
        with columns[index % 4]:
            st.image(str(image_path), caption=f"{caption_prefix} {image_path.name}", use_container_width=True)


def render_multi_gan_gallery() -> None:
    """Render galleries for generated outputs from each GAN family."""
    render_section_intro(
        "Samples",
        "Generated Samples And Training Snapshots",
        "Compare training snapshots and generated normal images side by side.",
    )
    artifacts = get_available_gan_artifacts()

    summary_columns = st.columns(len(artifacts))
    for index, (model_name, artifact) in enumerate(artifacts.items()):
        with summary_columns[index]:
            render_metric_card(
                f"{model_name} Images",
                str(artifact["generated_count"]),
                (
                    f"Synthetic normal images in {artifact['output_dir'].name}"
                    if artifact["output_dir"]
                    else "No generated directory found yet"
                ),
            )

    for model_name, artifact in artifacts.items():
        if artifact["sample_dir"] is not None:
            render_gallery(
                f"{model_name} Training Snapshots",
                list_images(artifact["sample_dir"], limit=8),
                model_name,
            )

    for model_name, artifact in artifacts.items():
        if artifact["output_dir"] is not None:
            render_gallery(
                f"{model_name} Generated Normals",
                list_images(artifact["output_dir"], limit=8),
                model_name,
            )


def main() -> None:
    """Render the Streamlit application."""
    initialize_ui_state()
    inject_styles(st.session_state.theme_mode)
    results = load_results_summary()
    benchmark_results = load_benchmark_summary()
    dataset_counts = load_dataset_counts()

    with st.sidebar:
        st.title(APP_TITLE)
        st.caption(f"Running on `{DEVICE}`")
        st.caption("Results, samples, and prediction in one view.")
        st.code("streamlit run app.py", language="bash")

    overview_tab, predict_tab, gallery_tab = st.tabs(
        ["Clinical Dashboard", "Prediction Lab", "GAN Sample Review"]
    )

    with overview_tab:
        render_overview(results, benchmark_results, dataset_counts)

    with predict_tab:
        render_predictor()

    with gallery_tab:
        render_gallery(
            "Training Sample Snapshots",
            list_images(SAMPLES_DIR, limit=12),
            "Sample",
        )
        render_gallery(
            "Synthetic Normal Images",
            list_images(GENERATED_DIR, limit=12),
            "Generated",
        )
        render_multi_gan_gallery()


if __name__ == "__main__":
    main()

