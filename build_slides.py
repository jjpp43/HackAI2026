"""
build_slides.py
---------------
Generates the OSU AI Hackathon presentation as a .pptx file.
Import the resulting file into Google Slides via File → Import slides.

Run with:
    python build_slides.py
Output:
    osu_energy_presentation.pptx
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy

# ---------------------------------------------------------------------------
# OSU brand colours
# ---------------------------------------------------------------------------
OSU_SCARLET = RGBColor(0xBB, 0x00, 0x00)   # #BB0000
OSU_GRAY    = RGBColor(0x66, 0x66, 0x66)   # #666666
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY  = RGBColor(0xF5, 0xF5, 0xF5)
DARK        = RGBColor(0x1A, 0x1A, 0x1A)
GREEN       = RGBColor(0x27, 0xAE, 0x60)
ORANGE      = RGBColor(0xE6, 0x7E, 0x22)
BLUE        = RGBColor(0x34, 0x98, 0xDB)

# Slide dimensions: widescreen 16:9
SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def new_prs():
    prs = Presentation()
    prs.slide_width  = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def blank_slide(prs):
    """Add a completely blank slide."""
    blank_layout = prs.slide_layouts[6]   # index 6 = blank
    return prs.slides.add_slide(blank_layout)


def add_rect(slide, left, top, width, height, fill_color=None, line_color=None, line_width=None):
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    fill = shape.fill
    if fill_color:
        fill.solid()
        fill.fore_color.rgb = fill_color
    else:
        fill.background()

    line = shape.line
    if line_color:
        line.color.rgb = line_color
        if line_width:
            line.width = Pt(line_width)
    else:
        line.fill.background()
    return shape


def add_textbox(slide, left, top, width, height, text,
                font_size=18, bold=False, color=DARK,
                align=PP_ALIGN.LEFT, wrap=True, italic=False,
                line_spacing=None):
    txBox = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = txBox.text_frame
    tf.word_wrap = wrap
    if line_spacing:
        tf.paragraphs[0].line_spacing = line_spacing

    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = "Calibri"
    return txBox


def add_bullet_textbox(slide, left, top, width, height,
                       bullets, font_size=17, color=DARK,
                       bullet_char="▸  ", bold_first=False):
    """Add a textbox where each item in `bullets` is a separate paragraph."""
    txBox = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = txBox.text_frame
    tf.word_wrap = True

    for i, item in enumerate(bullets):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.space_before = Pt(4)
        run = p.add_run()
        run.text = bullet_char + item
        run.font.size = Pt(font_size)
        run.font.color.rgb = color
        run.font.name = "Calibri"
        run.font.bold = (bold_first and i == 0)
    return txBox


def scarlet_header_bar(slide, title_text, subtitle_text=None):
    """Full-width scarlet header bar at top of slide."""
    bar_h = 1.2
    add_rect(slide, 0, 0, 13.33, bar_h, fill_color=OSU_SCARLET)

    # Title in bar
    add_textbox(slide, 0.3, 0.08, 12.5, 0.8,
                title_text, font_size=30, bold=True,
                color=WHITE, align=PP_ALIGN.LEFT)

    # Optional subtitle below bar
    if subtitle_text:
        add_textbox(slide, 0.3, bar_h + 0.05, 12.5, 0.5,
                    subtitle_text, font_size=14, color=OSU_GRAY,
                    italic=True)


def slide_number(slide, n, total=5):
    add_textbox(slide, 12.5, 7.1, 0.8, 0.3,
                f"{n} / {total}", font_size=11,
                color=OSU_GRAY, align=PP_ALIGN.RIGHT)


def bottom_accent(slide):
    """Thin scarlet bar at the very bottom."""
    add_rect(slide, 0, 7.35, 13.33, 0.15, fill_color=OSU_SCARLET)


# ---------------------------------------------------------------------------
# Slide builders
# ---------------------------------------------------------------------------

def build_slide_1(prs):
    """Slide 1 — The Problem (Hook)"""
    slide = blank_slide(prs)

    # Background
    add_rect(slide, 0, 0, 13.33, 7.5, fill_color=WHITE)

    # Left half — scarlet panel
    add_rect(slide, 0, 0, 5.5, 7.5, fill_color=OSU_SCARLET)

    # OSU wordmark area
    add_textbox(slide, 0.3, 0.3, 4.9, 0.6,
                "OSU AI Hackathon 2025", font_size=13,
                color=RGBColor(0xFF, 0xCC, 0xCC), bold=False)

    # Big hook question on left panel
    add_textbox(slide, 0.3, 1.1, 4.7, 3.5,
                "Which buildings\ndeserve your next\nenergy dollar?",
                font_size=34, bold=True, color=WHITE,
                align=PP_ALIGN.LEFT)

    add_textbox(slide, 0.3, 4.8, 4.7, 1.5,
                "A data-driven triage system\nfor campus energy investment.",
                font_size=16, color=RGBColor(0xFF, 0xCC, 0xCC),
                italic=True)

    # Right half — problem statement
    add_textbox(slide, 5.9, 0.5, 7.1, 0.7,
                "The Challenge", font_size=24, bold=True,
                color=OSU_SCARLET)

    bullets = [
        "OSU manages 280+ campus buildings with limited capital",
        "Today: investment decisions made by gut feel, complaints, or anecdote",
        "60 days × 280 buildings × 3 utilities = 1.28 million meter readings",
        "Our tool: let the data surface the shortlist — automatically, fairly, and transparently",
    ]
    add_bullet_textbox(slide, 5.9, 1.3, 7.1, 4.0,
                       bullets, font_size=17, color=DARK)

    # Key stat callout box
    add_rect(slide, 5.9, 5.5, 7.1, 1.5,
             fill_color=LIGHT_GRAY, line_color=OSU_SCARLET, line_width=2)
    add_textbox(slide, 6.1, 5.6, 6.7, 0.5,
                "Goal: Replace guesswork with a ranked, explainable shortlist.",
                font_size=15, bold=True, color=OSU_SCARLET)
    add_textbox(slide, 6.1, 6.1, 6.7, 0.7,
                "Not a diagnosis. Not a retrofit prescription. A data-backed starting point.",
                font_size=13, color=OSU_GRAY, italic=True)

    bottom_accent(slide)
    slide_number(slide, 1)
    return slide


def build_slide_2(prs):
    """Slide 2 — Data & Pipeline"""
    slide = blank_slide(prs)
    add_rect(slide, 0, 0, 13.33, 7.5, fill_color=WHITE)
    scarlet_header_bar(slide,
                       "1.28 Million Readings. 3 Sources. One Pipeline.",
                       "Data Processing & Scale  ·  Rubric Criterion 1 (25%)")

    # Pipeline boxes
    box_tops  = 2.0
    box_h     = 1.4
    boxes = [
        ("📊  Smart Meter Data",    "1.28M readings\nSept–Oct 2025\nELECTRICITY · HEAT · GAS\n286 buildings", OSU_SCARLET),
        ("🌤  Weather Data",         "Hourly conditions\nOSU main campus\nOpen-Meteo API\nTemp · Cloud · Precip", BLUE),
        ("🏛  Building Metadata",    "SIMS database\nGross sq footage\nConstruction year\nBuilding name & location", GREEN),
        ("⚡  5 Investment\nSignals", "Energy intensity\nWeather model residual\nPeer group excess\nVariability · Sensitivity", OSU_GRAY),
    ]
    box_w = 2.8
    gap   = 0.35
    start = 0.3
    arrow_y = box_tops + box_h / 2 - 0.1

    for i, (title, body, color) in enumerate(boxes):
        x = start + i * (box_w + gap)
        add_rect(slide, x, box_tops, box_w, box_h,
                 fill_color=color)
        add_textbox(slide, x + 0.1, box_tops + 0.05, box_w - 0.2, 0.45,
                    title, font_size=14, bold=True, color=WHITE)
        add_textbox(slide, x + 0.1, box_tops + 0.5, box_w - 0.2, box_h - 0.55,
                    body, font_size=11, color=WHITE)

        # Arrow between boxes
        if i < len(boxes) - 1:
            ax = x + box_w + 0.02
            add_textbox(slide, ax, arrow_y, gap, 0.4,
                        "→", font_size=22, bold=True,
                        color=OSU_SCARLET, align=PP_ALIGN.CENTER)

    # Key engineering decisions
    add_textbox(slide, 0.3, 3.65, 12.7, 0.45,
                "Key Engineering Decisions", font_size=16, bold=True, color=OSU_SCARLET)

    decisions = [
        "readingWindowSum used for daily totals (not single-interval readingValue) — correct per data dictionary",
        "simscode cast to str(int(x)) to fix float→string join key mismatch between meter and SIMS tables",
        "Utilities analyzed separately (kWh ≠ kg steam) — no unit mixing without engineering justification",
        "Buildings with >20% missing readings flagged Low-confidence, not excluded — every building is scored",
    ]
    add_bullet_textbox(slide, 0.3, 4.15, 12.7, 3.0,
                       decisions, font_size=14, color=DARK, bullet_char="✓  ")

    bottom_accent(slide)
    slide_number(slide, 2)
    return slide


def build_slide_3(prs):
    """Slide 3 — AI/ML Methods"""
    slide = blank_slide(prs)
    add_rect(slide, 0, 0, 13.33, 7.5, fill_color=WHITE)
    scarlet_header_bar(slide,
                       "Two Models. Five Signals. One Score.",
                       "Analytical Rigor & AI Usage  ·  Rubric Criterion 2 (25%)")

    # Left column — OLS Regression
    add_rect(slide, 0.3, 1.4, 5.9, 5.7, fill_color=LIGHT_GRAY)
    add_textbox(slide, 0.5, 1.5, 5.5, 0.5,
                "Model 1 — Per-Building OLS Regression",
                font_size=15, bold=True, color=OSU_SCARLET)

    add_textbox(slide, 0.5, 2.05, 5.5, 0.55,
                "daily kWh/sqft  ~  temp + apparent_temp\n                      + cloud + precip + vintage_age",
                font_size=12, color=DARK, italic=True)

    reg_bullets = [
        "Fit independently for each building (≥14 days data)",
        "vintage_age as covariate — older buildings expected to use more, so residuals reflect true excess",
        "RMSE of residuals = 'Unexplained Deviation' signal",
        "Positive residual = building used more than weather predicts → inefficiency flag",
        "R² stored → used for confidence tier assignment",
    ]
    add_bullet_textbox(slide, 0.5, 2.7, 5.5, 3.5,
                       reg_bullets, font_size=13, color=DARK)

    add_rect(slide, 0.5, 6.2, 5.5, 0.65,
             fill_color=OSU_SCARLET)
    add_textbox(slide, 0.6, 6.25, 5.3, 0.55,
                "Controls for: size (kWh/sqft), weather, AND building age",
                font_size=13, bold=True, color=WHITE)

    # Right column — KMeans + Scoring
    add_rect(slide, 6.5, 1.4, 6.5, 5.7, fill_color=LIGHT_GRAY)
    add_textbox(slide, 6.7, 1.5, 6.1, 0.5,
                "Model 2 — KMeans Clustering (k=5)",
                font_size=15, bold=True, color=OSU_SCARLET)

    cluster_bullets = [
        "Peer clustering: groups buildings by [size, age] — z-scores energy within peers",
        "Portfolio clustering: groups buildings by all 5 signals — archetypes (e.g. 'High Load + Weather-Driven')",
        "k=5 justified by elbow curve (Methodology page)",
    ]
    add_bullet_textbox(slide, 6.7, 2.05, 6.1, 1.9,
                       cluster_bullets, font_size=13, color=DARK)

    # Scoring formula box
    add_rect(slide, 6.7, 4.05, 6.1, 2.2,
             fill_color=WHITE, line_color=OSU_SCARLET, line_width=1.5)
    add_textbox(slide, 6.9, 4.1, 5.7, 0.4,
                "Composite Priority Score (0–100)", font_size=13, bold=True, color=OSU_SCARLET)

    formula_lines = [
        ("30%", "Energy Intensity (kWh / sqft)",          OSU_SCARLET),
        ("25%", "Unexplained Deviation (RMSE)",            ORANGE),
        ("20%", "Excess vs. Peer Group (z-score)",         BLUE),
        ("15%", "Weather Sensitivity (OLS slope)",         GREEN),
        ("10%", "Load Variability (coeff. of variation)",  OSU_GRAY),
    ]
    for i, (pct, label, col) in enumerate(formula_lines):
        y = 4.6 + i * 0.3
        add_textbox(slide, 6.9,  y, 0.65, 0.3, pct,  font_size=12, bold=True, color=col)
        add_textbox(slide, 7.6,  y, 5.0,  0.3, label, font_size=12, color=DARK)

    add_textbox(slide, 6.9, 6.15, 5.7, 0.3,
                "All signals min-max normalised to [0,1] before weighting",
                font_size=11, color=OSU_GRAY, italic=True)

    bottom_accent(slide)
    slide_number(slide, 3)
    return slide


def build_slide_4(prs):
    """Slide 4 — Results (screenshot placeholder)"""
    slide = blank_slide(prs)
    add_rect(slide, 0, 0, 13.33, 7.5, fill_color=WHITE)
    scarlet_header_bar(slide,
                       "Top Investment Candidates — Ranked by Data",
                       "Explainability & Investment Logic  ·  Rubric Criteria 3 & 4 (35%)")

    # Left: what the app shows
    add_textbox(slide, 0.3, 1.35, 5.5, 0.5,
                "What the tool shows", font_size=16, bold=True, color=OSU_SCARLET)

    app_bullets = [
        "Ranked table: building name, priority score, confidence tier, recommended next step",
        "Infrastructure buildings (substations, chiller plants) auto-excluded from shortlist",
        "'Why this building?' — signal breakdown bar chart per building",
        "Weight sliders — adjust priorities live, rankings update instantly",
        "Building Deep Dive — 60-day actual vs. predicted time-series with weather overlay",
    ]
    add_bullet_textbox(slide, 0.3, 1.9, 5.5, 3.2,
                       app_bullets, font_size=14, color=DARK)

    # Action framing
    add_rect(slide, 0.3, 5.25, 5.5, 1.9,
             fill_color=LIGHT_GRAY, line_color=OSU_SCARLET, line_width=1.5)
    add_textbox(slide, 0.5, 5.3, 5.1, 0.4,
                "Recommended Actions", font_size=14, bold=True, color=OSU_SCARLET)
    action_bullets = [
        "Score ≥ 70  →  Full Energy Audit",
        "Score 50–70  →  Targeted Investigation",
        "Score < 50   →  Monitor & revisit",
    ]
    add_bullet_textbox(slide, 0.5, 5.75, 5.1, 1.3,
                       action_bullets, font_size=13, color=DARK, bullet_char="  ")

    # Right: screenshot placeholder
    add_rect(slide, 6.1, 1.35, 6.9, 5.8,
             fill_color=LIGHT_GRAY, line_color=OSU_SCARLET, line_width=1.5)
    add_textbox(slide, 6.3, 1.55, 6.5, 0.55,
                "[ SCREENSHOT: Building Prioritization Page ]",
                font_size=14, bold=True, color=OSU_SCARLET, align=PP_ALIGN.CENTER)
    add_textbox(slide, 6.3, 2.2, 6.5, 4.5,
                "Insert a screenshot of the Streamlit app here:\n\n"
                "→  Page 2 'Building Prioritization'\n"
                "→  Show top 10 ranked table with scores,\n"
                "    confidence tiers, and Next Step column\n\n"
                "→  Expand one 'Why this building?' section\n"
                "    to show the signal breakdown bar chart\n\n"
                "Tip: run the app, set 'Show top N = 10',\n"
                "check 'Exclude infrastructure', take screenshot.",
                font_size=13, color=OSU_GRAY, italic=True)

    bottom_accent(slide)
    slide_number(slide, 4)
    return slide


def build_slide_5(prs):
    """Slide 5 — Limitations & Future Vision"""
    slide = blank_slide(prs)
    add_rect(slide, 0, 0, 13.33, 7.5, fill_color=WHITE)
    scarlet_header_bar(slide,
                       "Honest About What We Don't Know — and Where This Goes Next",
                       "Validation & Reflection  ·  Rubric Criterion 5 (15%)")

    # Left column — Limitations
    add_rect(slide, 0.3, 1.4, 5.9, 5.5, fill_color=LIGHT_GRAY)
    add_textbox(slide, 0.5, 1.5, 5.5, 0.5,
                "⚠️  Current Limitations", font_size=16, bold=True, color=ORANGE)
    limits = [
        "60-day shoulder-season window — heating/cooling season patterns not captured",
        "No occupancy or schedule data — research labs vs. offices treated the same",
        "Single campus weather station — micro-climate variation not captured",
        "Meter may represent shared building service, not isolated equipment",
        "Confidence tiers flag data quality, but don't eliminate uncertainty",
    ]
    add_bullet_textbox(slide, 0.5, 2.05, 5.5, 4.7,
                       limits, font_size=13, color=DARK)

    # Right column — What's Next
    add_rect(slide, 6.5, 1.4, 6.5, 5.5, fill_color=RGBColor(0xEB, 0xF5, 0xEB))
    add_textbox(slide, 6.7, 1.5, 6.1, 0.5,
                "🚀  How This Grows", font_size=16, bold=True, color=GREEN)
    next_steps = [
        "Full-year data → seasonal efficiency curves, heating & cooling split",
        "Occupancy normalization → fairer comparison of labs, offices, dorms",
        "Multi-campus rollout → cross-institutional benchmarking across the university system",
        "Live meter API → ongoing monitoring, not just retrospective analysis",
        "Equity lens → flag buildings in under-resourced areas that have been overlooked",
    ]
    add_bullet_textbox(slide, 6.7, 2.05, 6.1, 4.7,
                       next_steps, font_size=13, color=DARK)

    # Bottom closing statement
    add_rect(slide, 0, 6.95, 13.33, 0.55, fill_color=OSU_SCARLET)
    add_textbox(slide, 0.5, 6.98, 12.3, 0.45,
                "The framework is data-agnostic. Today it's OSU. Tomorrow it's any campus, any portfolio, any city.",
                font_size=15, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    return slide


def build_title_slide(prs):
    """Title / cover slide (shown before slide 1)."""
    slide = blank_slide(prs)
    add_rect(slide, 0, 0, 13.33, 7.5, fill_color=OSU_SCARLET)

    # White content box
    add_rect(slide, 0.7, 1.2, 11.9, 5.1, fill_color=WHITE)

    add_textbox(slide, 0.9, 1.4, 11.5, 1.0,
                "Strategic Energy Investment Prioritization",
                font_size=34, bold=True, color=OSU_SCARLET, align=PP_ALIGN.CENTER)

    add_textbox(slide, 0.9, 2.5, 11.5, 0.6,
                "A data-driven decision-support tool for campus facilities management",
                font_size=20, color=OSU_GRAY, italic=True, align=PP_ALIGN.CENTER)

    add_textbox(slide, 0.9, 3.3, 11.5, 0.5,
                "OSU AI Hackathon 2025",
                font_size=18, bold=True, color=DARK, align=PP_ALIGN.CENTER)

    # Key stats bar
    add_rect(slide, 0.9, 4.1, 11.5, 1.5, fill_color=LIGHT_GRAY)
    stats = [
        ("1.28M", "meter readings"),
        ("286",   "buildings analyzed"),
        ("60",    "days of data"),
        ("5",     "investment signals"),
    ]
    col_w = 11.5 / len(stats)
    for i, (num, label) in enumerate(stats):
        x = 0.9 + i * col_w
        add_textbox(slide, x, 4.15, col_w, 0.65,
                    num, font_size=30, bold=True, color=OSU_SCARLET, align=PP_ALIGN.CENTER)
        add_textbox(slide, x, 4.8, col_w, 0.65,
                    label, font_size=13, color=OSU_GRAY, align=PP_ALIGN.CENTER)

    add_textbox(slide, 0.7, 6.6, 11.9, 0.5,
                "Built with: Python · pandas · scikit-learn · Streamlit · Plotly",
                font_size=13, color=WHITE, align=PP_ALIGN.CENTER, italic=True)
    return slide


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    prs = new_prs()

    build_title_slide(prs)
    build_slide_1(prs)
    build_slide_2(prs)
    build_slide_3(prs)
    build_slide_4(prs)
    build_slide_5(prs)

    out = "osu_energy_presentation.pptx"
    prs.save(out)
    print(f"✅  Saved: {out}")
    print()
    print("Next steps:")
    print("  1. Open Google Slides → File → Import slides → Upload this file")
    print("  2. On Slide 4 ('Results'), replace the placeholder box with a")
    print("     screenshot of the running Streamlit app (Page 2, top-10 ranking).")
    print("  3. Optional: add your team name / OSU logo to the title slide.")


if __name__ == "__main__":
    main()
