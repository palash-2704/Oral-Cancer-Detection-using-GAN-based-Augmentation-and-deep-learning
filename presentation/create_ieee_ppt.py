from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "presentation"
ASSETS_DIR = OUTPUT_DIR / "assets"
PPT_PATH = OUTPUT_DIR / "GAN_Oral_Cancer_IEEE_Style_Presentation.pptx"

RESULTS_PATH = ROOT / "outputs" / "plots" / "classifier_results.json"
PLOTS_DIR = ROOT / "outputs" / "plots"
SAMPLES_DIR = ROOT / "outputs" / "samples"
GENERATED_DIR = ROOT / "data_augmented" / "normal_generated"
DATASET_DIR = ROOT / "dataset"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

NAVY = RGBColor(11, 37, 69)
BLUE = RGBColor(0, 102, 153)
TEAL = RGBColor(0, 140, 149)
GOLD = RGBColor(196, 154, 59)
TEXT = RGBColor(33, 37, 41)
MUTED = RGBColor(99, 110, 114)
BG = RGBColor(248, 249, 251)
WHITE = RGBColor(255, 255, 255)
LIGHT_BLUE = RGBColor(230, 241, 250)
LIGHT_TEAL = RGBColor(227, 245, 243)
LIGHT_GOLD = RGBColor(250, 244, 228)


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def count_images(folder: Path) -> int:
    valid = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sum(1 for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in valid)


def crop_and_resize(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    target_w, target_h = size
    src_w, src_h = image.size
    src_ratio = src_w / src_h
    target_ratio = target_w / target_h
    if src_ratio > target_ratio:
        new_w = int(src_h * target_ratio)
        left = (src_w - new_w) // 2
        image = image.crop((left, 0, left + new_w, src_h))
    else:
        new_h = int(src_w / target_ratio)
        top = (src_h - new_h) // 2
        image = image.crop((0, top, src_w, top + new_h))
    return image.resize(size)


def load_font(size: int, bold: bool = False, mono: bool = False):
    font_candidates = []
    if mono:
        font_candidates += ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf"]
    elif bold:
        font_candidates += [
            "C:/Windows/Fonts/cambriab.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
        ]
    else:
        font_candidates += [
            "C:/Windows/Fonts/cambria.ttc",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
        ]
    for candidate in font_candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if draw.textlength(trial, font=font) <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def create_image_grid(
    image_paths: Iterable[Path],
    output_path: Path,
    cols: int,
    rows: int,
    tile_size: tuple[int, int],
    title: str | None = None,
) -> Path:
    image_paths = list(image_paths)[: cols * rows]
    pad = 18
    title_h = 70 if title else 0
    width = cols * tile_size[0] + (cols + 1) * pad
    height = rows * tile_size[1] + (rows + 1) * pad + title_h
    canvas = Image.new("RGB", (width, height), (249, 250, 252))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((pad, 18), title, fill=(11, 37, 69), font=load_font(28, bold=True))
    y0 = title_h + pad
    for idx, path in enumerate(image_paths):
        with Image.open(path).convert("RGB") as raw:
            tile = crop_and_resize(raw, tile_size)
        col = idx % cols
        row = idx // cols
        x = pad + col * (tile_size[0] + pad)
        y = y0 + row * (tile_size[1] + pad)
        canvas.paste(tile, (x, y))
        draw.rounded_rectangle((x - 2, y - 2, x + tile_size[0] + 2, y + tile_size[1] + 2), 8, outline=(205, 213, 224), width=2)
    canvas.save(output_path)
    return output_path


def render_code_snapshot(source_path: Path, start_line: int, end_line: int, title: str, output_name: str) -> Path:
    lines = source_path.read_text(encoding="utf-8").splitlines()
    snippet = lines[start_line - 1 : end_line]
    code_lines = [f"{line_no:>3}  {line}" for line_no, line in zip(range(start_line, end_line + 1), snippet)]
    width = 1700
    line_height = 34
    pad = 38
    header_h = 78
    height = header_h + pad + len(code_lines) * line_height + pad
    image = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((18, 18, width - 18, height - 18), 18, fill=(15, 23, 42), outline=(57, 73, 104), width=2)
    draw.rectangle((18, 18, width - 18, header_h), fill=(11, 37, 69))
    draw.text((40, 28), title, font=load_font(30, bold=True), fill=(240, 244, 248))
    y = header_h + pad // 2
    for line in code_lines:
        draw.text((pad, y), line.expandtabs(4), font=load_font(22, mono=True), fill=(228, 232, 240))
        y += line_height
    output_path = ASSETS_DIR / output_name
    image.save(output_path)
    return output_path


def render_terminal_snapshot(lines: list[str], title: str, output_name: str) -> Path:
    width = 1500
    line_height = 38
    header_h = 72
    pad = 34
    height = header_h + pad + line_height * len(lines) + pad
    image = Image.new("RGB", (width, height), (10, 15, 12))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((16, 16, width - 16, height - 16), 18, fill=(10, 15, 12), outline=(68, 91, 74), width=2)
    draw.rectangle((16, 16, width - 16, header_h), fill=(18, 34, 23))
    draw.text((36, 24), title, font=load_font(28, bold=True), fill=(230, 245, 232))
    y = header_h + 18
    for line in lines:
        draw.text((34, y), line, font=load_font(23, mono=True), fill=(179, 240, 194))
        y += line_height
    output_path = ASSETS_DIR / output_name
    image.save(output_path)
    return output_path


def render_dataset_chart(normal_count: int, cancer_count: int, gan_count: int, output_name: str) -> Path:
    width, height = 1400, 760
    image = Image.new("RGB", (width, height), (249, 250, 252))
    draw = ImageDraw.Draw(image)
    draw.text((40, 28), "Dataset composition before and after augmentation", fill=(11, 37, 69), font=load_font(34, bold=True))
    chart_x, chart_y = 110, 180
    chart_h = 420
    bar_w = 160
    gap = 110
    max_val = max(cancer_count, normal_count + gan_count)
    scale = chart_h / max_val
    categories = [
        ("Normal", normal_count, (0, 102, 153)),
        ("Cancer", cancer_count, (170, 54, 54)),
        ("Normal + GAN", normal_count + gan_count, (0, 140, 149)),
    ]
    draw.line((chart_x, chart_y, chart_x, chart_y + chart_h), fill=(135, 149, 161), width=3)
    draw.line((chart_x, chart_y + chart_h, chart_x + 3 * (bar_w + gap), chart_y + chart_h), fill=(135, 149, 161), width=3)
    for idx, (label, value, color) in enumerate(categories):
        x = chart_x + gap + idx * (bar_w + gap)
        bar_h = int(value * scale)
        top = chart_y + chart_h - bar_h
        draw.rounded_rectangle((x, top, x + bar_w, chart_y + chart_h), 12, fill=color)
        draw.text((x + 30, top - 42), str(value), fill=color, font=load_font(22, bold=True))
        wrapped = wrap_text(draw, label, load_font(24), bar_w + 30)
        for line_idx, line in enumerate(wrapped):
            draw.text((x - 10, chart_y + chart_h + 24 + line_idx * 28), line, fill=(52, 58, 64), font=load_font(24))
    insight = (
        f"Real dataset: {normal_count} normal and {cancer_count} cancer images. "
        f"The pipeline adds {gan_count} synthetic normal images to reduce minority-class imbalance."
    )
    for idx, line in enumerate(wrap_text(draw, insight, load_font(24), width - 80)):
        draw.text((40, 640 + idx * 30), line, fill=(90, 99, 107), font=load_font(24))
    output_path = ASSETS_DIR / output_name
    image.save(output_path)
    return output_path


def build_assets(results: dict) -> dict[str, Path]:
    normal_count = count_images(DATASET_DIR / "normal")
    cancer_count = count_images(DATASET_DIR / "cancer")
    gan_count = count_images(GENERATED_DIR)
    sample_grid = create_image_grid(
        sorted(SAMPLES_DIR.glob("sample_epoch_*.png"))[:12],
        ASSETS_DIR / "gan_training_grid.png",
        cols=4,
        rows=3,
        tile_size=(280, 180),
        title="Saved generator samples across training checkpoints",
    )
    generated_grid = create_image_grid(
        sorted(GENERATED_DIR.glob("*.jpg"))[:12],
        ASSETS_DIR / "synthetic_normal_grid.png",
        cols=4,
        rows=3,
        tile_size=(250, 180),
        title="Representative synthetic normal images generated by StyleGAN",
    )
    dataset_chart = render_dataset_chart(normal_count, cancer_count, gan_count, "dataset_chart.png")
    code_gan = render_code_snapshot(
        ROOT / "training" / "generate_images.py",
        29,
        55,
        "Code snapshot: synthetic image generation loop",
        "code_generate_images.png",
    )
    code_classifier = render_code_snapshot(
        ROOT / "training" / "train_classifier.py",
        296,
        380,
        "Code snapshot: EfficientNet training experiment and result summary",
        "code_train_classifier.png",
    )
    code_app = render_code_snapshot(
        ROOT / "app.py",
        171,
        213,
        "Code snapshot: inference path used by the Streamlit UI",
        "code_app_predict.png",
    )
    without_metrics = results["without_gan"]["metrics"]
    with_metrics = results["with_gan"]["metrics"]
    terminal_lines = [
        "python main.py",
        f"Real normal images      : {normal_count}",
        f"Real cancer images      : {cancer_count}",
        f"Synthetic normal images : {gan_count}",
        "",
        "Classifier performance",
        f"Without GAN  accuracy={without_metrics['accuracy']:.4f}  f1={without_metrics['f1_score']:.4f}",
        f"With GAN     accuracy={with_metrics['accuracy']:.4f}  f1={with_metrics['f1_score']:.4f}",
        f"Accuracy gain          : {with_metrics['accuracy'] - without_metrics['accuracy']:+.4f}",
        f"Recall gain            : {with_metrics['recall'] - without_metrics['recall']:+.4f}",
    ]
    terminal = render_terminal_snapshot(terminal_lines, "Output snapshot: project summary and final metrics", "output_terminal.png")
    return {
        "sample_grid": sample_grid,
        "generated_grid": generated_grid,
        "dataset_chart": dataset_chart,
        "code_gan": code_gan,
        "code_classifier": code_classifier,
        "code_app": code_app,
        "terminal": terminal,
    }


def add_slide_title(slide, title: str, subtitle: str | None = None) -> None:
    title_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(11.8), Inches(0.65))
    p = title_box.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.name = "Cambria"
    p.font.color.rgb = NAVY
    line = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.6), Inches(0.98), Inches(12.1), Inches(0.05))
    line.fill.solid()
    line.fill.fore_color.rgb = TEAL
    line.line.fill.background()
    if subtitle:
        sub_box = slide.shapes.add_textbox(Inches(0.65), Inches(1.05), Inches(11.3), Inches(0.4))
        p = sub_box.text_frame.paragraphs[0]
        p.text = subtitle
        p.font.size = Pt(11)
        p.font.name = "Arial"
        p.font.color.rgb = MUTED


def add_footer(slide, slide_no: int) -> None:
    footer = slide.shapes.add_textbox(Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.25))
    p = footer.text_frame.paragraphs[0]
    p.text = f"IEEE-style academic presentation | GAN-based oral cancer detection project | Slide {slide_no}"
    p.font.size = Pt(9)
    p.font.name = "Arial"
    p.font.color.rgb = MUTED
    p.alignment = PP_ALIGN.RIGHT


def add_bullets(slide, x: float, y: float, w: float, h: float, bullets: list[str], font_size: int = 18) -> None:
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for idx, bullet in enumerate(bullets):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = bullet
        p.level = 0
        p.bullet = True
        p.font.size = Pt(font_size)
        p.font.name = "Arial"
        p.font.color.rgb = TEXT
        p.space_after = Pt(8)


def add_panel(slide, x: float, y: float, w: float, h: float, fill: RGBColor = WHITE) -> None:
    panel = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    panel.fill.solid()
    panel.fill.fore_color.rgb = fill
    panel.line.color.rgb = RGBColor(215, 222, 230)
    panel.line.width = Pt(1)


def add_image(slide, image_path: Path, x: float, y: float, w: float, h: float) -> None:
    slide.shapes.add_picture(str(image_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_metric_card(slide, x: float, y: float, w: float, h: float, title: str, value: str, accent: RGBColor) -> None:
    card = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = accent
    card.line.width = Pt(1.5)
    title_box = slide.shapes.add_textbox(Inches(x + 0.12), Inches(y + 0.08), Inches(w - 0.2), Inches(0.28))
    p = title_box.text_frame.paragraphs[0]
    p.text = title
    p.font.name = "Arial"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = accent
    p.alignment = PP_ALIGN.CENTER
    value_box = slide.shapes.add_textbox(Inches(x + 0.05), Inches(y + 0.38), Inches(w - 0.1), Inches(0.45))
    p = value_box.text_frame.paragraphs[0]
    p.text = value
    p.font.name = "Cambria"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p.alignment = PP_ALIGN.CENTER


def add_text_block(slide, x: float, y: float, w: float, h: float, text: str, size: int = 17, color: RGBColor = TEXT, bold: bool = False, align: PP_ALIGN = PP_ALIGN.LEFT) -> None:
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.text = text
    p.font.name = "Arial"
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.alignment = align


def create_presentation(results: dict, assets: dict[str, Path]) -> None:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    metrics_without = results["without_gan"]["metrics"]
    metrics_with = results["with_gan"]["metrics"]
    acc_gain = metrics_with["accuracy"] - metrics_without["accuracy"]
    f1_gain = metrics_with["f1_score"] - metrics_without["f1_score"]
    recall_gain = metrics_with["recall"] - metrics_without["recall"]
    slide_no = 1

    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    banner = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.fill.background()
    add_text_block(slide, 0.7, 1.4, 9.2, 1.2, "Deep Learning for Oral Cancer Detection Using GAN-Based Data Augmentation", size=25, color=NAVY, bold=True)
    add_text_block(slide, 0.75, 2.35, 8.2, 0.6, "IEEE-style project presentation", size=15, color=TEAL, bold=True)
    add_text_block(slide, 0.75, 2.9, 7.2, 1.0, "Simplified StyleGAN for minority-class synthesis and EfficientNet-B0 for binary classification", size=18, color=TEXT)
    add_metric_card(slide, 8.95, 1.55, 1.2, 1.0, "Acc.", f"{metrics_with['accuracy']:.3f}", TEAL)
    add_metric_card(slide, 10.25, 1.55, 1.2, 1.0, "F1", f"{metrics_with['f1_score']:.3f}", BLUE)
    add_metric_card(slide, 11.55, 1.55, 1.2, 1.0, "Recall", f"{metrics_with['recall']:.3f}", GOLD)
    add_image(slide, assets["generated_grid"], 7.4, 3.0, 5.35, 3.45)
    add_text_block(slide, 0.75, 4.0, 5.9, 1.7, "Goal: improve oral cancer image classification by compensating for class imbalance with synthetic normal images and comparing baseline vs GAN-augmented training.", size=18)
    add_footer(slide, slide_no)

    slide_no += 1
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_slide_title(slide, "Problem Statement and Objectives", "Project motivation and expected contribution")
    add_panel(slide, 0.6, 1.4, 5.9, 5.2, fill=WHITE)
    add_panel(slide, 6.8, 1.4, 5.9, 5.2, fill=WHITE)
    add_text_block(slide, 0.85, 1.62, 3.0, 0.4, "Problem", size=18, color=NAVY, bold=True)
    add_bullets(slide, 0.9, 2.0, 5.1, 4.2, [
        "Oral cancer screening from images is challenging because datasets are usually limited and imbalanced.",
        "This project has far fewer normal images than cancer images, which can bias the classifier.",
        "The model needs stronger representation of the minority class without discarding real data.",
    ], font_size=18)
    add_text_block(slide, 7.05, 1.62, 3.3, 0.4, "Objectives", size=18, color=NAVY, bold=True)
    add_bullets(slide, 7.1, 2.0, 5.0, 4.2, [
        "Train a StyleGAN on normal oral images and generate realistic synthetic samples.",
        "Train EfficientNet-B0 classifiers with and without GAN augmentation on identical validation/test splits.",
        "Compare accuracy, precision, recall, and F1-score to measure the impact of augmentation.",
        "Provide a Streamlit UI for artifact inspection and single-image inference.",
    ], font_size=18)
    add_footer(slide, slide_no)

    slide_no += 1
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_slide_title(slide, "Dataset and Class Imbalance", "Counts are derived from the current project folders")
    add_image(slide, assets["dataset_chart"], 0.65, 1.45, 7.4, 4.95)
    add_panel(slide, 8.3, 1.5, 4.45, 4.9, fill=WHITE)
    add_text_block(slide, 8.55, 1.78, 3.0, 0.35, "Key observations", size=18, color=NAVY, bold=True)
    add_bullets(slide, 8.55, 2.2, 3.7, 3.0, [
        "Real dataset contains 289 normal and 933 cancer images.",
        "650 synthetic normal images are generated and appended only to the training split.",
        "Validation and test data remain real-only to keep evaluation honest.",
        "The augmented training set improves balance without altering test labels.",
    ], font_size=17)
    add_footer(slide, slide_no)

    slide_no += 1
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_slide_title(slide, "Proposed Workflow", "End-to-end pipeline used in the project")
    steps = [
        ("1. Real dataset", "Normal and cancer images are loaded and cleaned."),
        ("2. StyleGAN training", "Generator and discriminator learn only from normal images."),
        ("3. Synthetic generation", "650 normal samples are generated with truncation sampling."),
        ("4. Classifier training", "EfficientNet-B0 is trained with and without GAN augmentation."),
        ("5. Evaluation", "Metrics and confusion matrix are computed on the held-out real test set."),
    ]
    x_positions = [0.55, 3.0, 5.45, 7.9, 10.35]
    colors = [LIGHT_BLUE, LIGHT_TEAL, LIGHT_GOLD, LIGHT_BLUE, LIGHT_TEAL]
    for idx, ((step_title, step_body), x, fill) in enumerate(zip(steps, x_positions, colors)):
        add_panel(slide, x, 2.25, 2.15, 2.55, fill=fill)
        add_text_block(slide, x + 0.12, 2.45, 1.9, 0.4, step_title, size=16, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
        add_text_block(slide, x + 0.12, 2.95, 1.9, 1.45, step_body, size=15, color=TEXT, align=PP_ALIGN.CENTER)
        if idx < len(steps) - 1:
            arrow = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.CHEVRON, Inches(x + 2.05), Inches(3.05), Inches(0.55), Inches(0.45))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = TEAL
            arrow.line.fill.background()
    add_text_block(slide, 1.1, 5.45, 11.0, 0.7, "The same real validation/test sets are reused in both experiments, so the comparison isolates the effect of GAN augmentation.", size=17, color=MUTED, align=PP_ALIGN.CENTER)
    add_footer(slide, slide_no)

    slide_no += 1
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_slide_title(slide, "StyleGAN Training and Synthetic Generation", "Minority-class augmentation pipeline")
    add_panel(slide, 0.6, 1.45, 5.55, 5.55, fill=WHITE)
    add_image(slide, assets["code_gan"], 0.82, 1.85, 5.1, 2.25)
    add_bullets(slide, 0.95, 4.25, 4.8, 2.0, [
        "Latent dimension = 128, batch size = 16, target synthetic images = 650.",
        "Truncation psi = 0.7 is used at sampling to improve visual stability.",
        "Model checkpoint is loaded from outputs/models/stylegan_generator.pth.",
    ], font_size=16)
    add_panel(slide, 6.45, 1.45, 6.25, 5.55, fill=WHITE)
    add_image(slide, assets["sample_grid"], 6.68, 1.82, 5.8, 2.55)
    add_image(slide, assets["generated_grid"], 6.68, 4.55, 5.8, 1.95)
    add_footer(slide, slide_no)

    slide_no += 1
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_slide_title(slide, "Classifier Training and Evaluation", "EfficientNet-B0 comparison logic")
    add_panel(slide, 0.6, 1.45, 7.1, 5.55, fill=WHITE)
    add_image(slide, assets["code_classifier"], 0.8, 1.78, 6.7, 4.85)
    add_panel(slide, 7.95, 1.45, 4.75, 2.35, fill=WHITE)
    add_text_block(slide, 8.2, 1.7, 3.5, 0.3, "Training settings", size=18, color=NAVY, bold=True)
    add_bullets(slide, 8.2, 2.05, 4.0, 1.5, [
        "Image size 224, batch size 16, epochs up to 25.",
        "Adam optimizer with ReduceLROnPlateau and early stopping.",
        "Metrics: accuracy, precision, recall, F1-score.",
    ], font_size=16)
    add_panel(slide, 7.95, 4.1, 4.75, 2.9, fill=WHITE)
    add_text_block(slide, 8.2, 4.35, 4.0, 0.3, "Why the comparison is fair", size=18, color=NAVY, bold=True)
    add_bullets(slide, 8.2, 4.72, 4.0, 1.8, [
        "Real data is split once using stratified train/validation/test partitions.",
        "GAN images are added only to the training set.",
        "The same held-out test set is evaluated in both runs.",
    ], font_size=16)
    add_footer(slide, slide_no)

    slide_no += 1
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_slide_title(slide, "Results and Quantitative Comparison", "Saved plots from outputs/plots are embedded directly")
    for i, (title, val, color) in enumerate([
        ("Accuracy gain", f"{acc_gain:+.3f}", TEAL),
        ("F1-score gain", f"{f1_gain:+.3f}", BLUE),
        ("Recall gain", f"{recall_gain:+.3f}", GOLD),
    ]):
        add_metric_card(slide, 0.8 + i * 1.75, 1.45, 1.55, 0.95, title, val, color)
    add_image(slide, PLOTS_DIR / "gan_vs_without_gan_comparison.png", 0.72, 2.55, 6.0, 3.6)
    add_image(slide, PLOTS_DIR / "confusion_matrix.png", 6.95, 2.55, 2.6, 3.6)
    add_image(slide, assets["terminal"], 9.75, 2.55, 2.55, 3.6)
    add_footer(slide, slide_no)

    slide_no += 1
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_slide_title(slide, "Experiment Metrics", "Direct comparison of baseline and GAN-augmented test performance")
    add_panel(slide, 0.7, 1.55, 12.0, 4.9, fill=WHITE)
    headers = ["Metric", "Without GAN", "With GAN", "Change"]
    rows = [
        ("Accuracy", f"{metrics_without['accuracy']:.4f}", f"{metrics_with['accuracy']:.4f}", f"{acc_gain:+.4f}"),
        ("Precision", f"{metrics_without['precision']:.4f}", f"{metrics_with['precision']:.4f}", f"{metrics_with['precision'] - metrics_without['precision']:+.4f}"),
        ("Recall", f"{metrics_without['recall']:.4f}", f"{metrics_with['recall']:.4f}", f"{recall_gain:+.4f}"),
        ("F1-score", f"{metrics_without['f1_score']:.4f}", f"{metrics_with['f1_score']:.4f}", f"{f1_gain:+.4f}"),
    ]
    start_x = 1.0
    col_widths = [2.4, 2.7, 2.7, 2.1]
    y = 2.0
    x = start_x
    for idx, header in enumerate(headers):
        add_panel(slide, x, y, col_widths[idx], 0.62, fill=LIGHT_BLUE)
        add_text_block(slide, x + 0.05, y + 0.14, col_widths[idx] - 0.1, 0.3, header, size=16, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
        x += col_widths[idx] + 0.12
    for row_idx, row in enumerate(rows):
        x = start_x
        row_y = 2.75 + row_idx * 0.8
        for col_idx, cell in enumerate(row):
            fill = WHITE if row_idx % 2 == 0 else RGBColor(245, 248, 250)
            add_panel(slide, x, row_y, col_widths[col_idx], 0.62, fill=fill)
            add_text_block(slide, x + 0.05, row_y + 0.14, col_widths[col_idx] - 0.1, 0.3, cell, size=15, color=TEXT, align=PP_ALIGN.CENTER)
            x += col_widths[col_idx] + 0.12
    add_text_block(slide, 1.0, 6.7, 11.0, 0.35, "GAN augmentation improves overall accuracy and gives a stronger boost in recall and F1-score, indicating better cancer detection balance on the held-out test set.", size=16, color=MUTED, align=PP_ALIGN.CENTER)
    add_footer(slide, slide_no)

    slide_no += 1
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_slide_title(slide, "User Interface and Deployment Snapshot", "Streamlit application for artifact review and prediction")
    add_panel(slide, 0.6, 1.45, 7.0, 5.55, fill=WHITE)
    add_image(slide, assets["code_app"], 0.82, 1.8, 6.55, 3.15)
    add_text_block(slide, 0.92, 5.15, 6.2, 1.1, "The app loads the saved EfficientNet checkpoint, preprocesses an uploaded image, computes softmax probabilities, and displays the predicted class with confidence bars.", size=17)
    add_panel(slide, 7.9, 1.45, 4.75, 5.55, fill=WHITE)
    add_text_block(slide, 8.15, 1.8, 3.8, 0.3, "Interface capabilities", size=18, color=NAVY, bold=True)
    add_bullets(slide, 8.15, 2.18, 3.8, 2.6, [
        "Dashboard for dataset counts, metric cards, and comparison plots.",
        "Generated-sample gallery for inspecting GAN quality.",
        "Single-image predictor for research demonstration.",
        "Useful as a lightweight demo during project viva or review.",
    ], font_size=17)
    add_text_block(slide, 8.15, 5.2, 3.6, 0.3, "Run command", size=18, color=NAVY, bold=True)
    add_panel(slide, 8.15, 5.55, 3.6, 0.7, fill=RGBColor(15, 23, 42))
    add_text_block(slide, 8.25, 5.74, 3.35, 0.3, "streamlit run app.py", size=18, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    add_footer(slide, slide_no)

    slide_no += 1
    slide = prs.slides.add_slide(blank)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG
    add_slide_title(slide, "Conclusion and Future Scope", "Project takeaways and next steps")
    add_panel(slide, 0.7, 1.55, 5.85, 4.95, fill=WHITE)
    add_text_block(slide, 0.95, 1.85, 3.1, 0.3, "Conclusion", size=18, color=NAVY, bold=True)
    add_bullets(slide, 0.95, 2.25, 5.0, 3.6, [
        "GAN-based minority augmentation improves classifier accuracy from 0.8913 to 0.9185.",
        "The largest gains appear in recall and F1-score, which matter for medical screening sensitivity.",
        "The project demonstrates an end-to-end workflow from data balancing to deployment-ready inference UI.",
    ], font_size=18)
    add_panel(slide, 6.85, 1.55, 5.85, 4.95, fill=WHITE)
    add_text_block(slide, 7.1, 1.85, 3.4, 0.3, "Future scope", size=18, color=NAVY, bold=True)
    add_bullets(slide, 7.1, 2.25, 4.95, 3.6, [
        "Validate on a larger multi-center oral image dataset.",
        "Explore stronger diffusion or StyleGAN2-based augmentation.",
        "Add explainability methods such as Grad-CAM for clinical interpretability.",
        "Package the app for cloud deployment with secure model serving.",
    ], font_size=18)
    add_footer(slide, slide_no)
    prs.save(PPT_PATH)


def main() -> None:
    ensure_dirs()
    results = read_json(RESULTS_PATH)
    assets = build_assets(results)
    create_presentation(results, assets)
    print(f"Presentation created: {PPT_PATH}")


if __name__ == "__main__":
    main()
