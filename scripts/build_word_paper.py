"""Build a formatted Microsoft Word (.docx) technical paper and presentation guide."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
OUT_FIG_DIR = ROOT / "outputs"
DOCX_PATH = PAPER_DIR / "Technical_Paper_CNC_Bearing_Predictive_Maintenance.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK_TEXT = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x55, 0x55, 0x55)


def set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_heading_styled(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 9)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(13 if level == 1 else 11.5)
    run.font.color.rgb = NAVY


def add_body(doc: Document, text: str, bold_prefix: str = "", italic: bool = False) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
        r_pre.font.name = "Times New Roman"
        r_pre.font.size = Pt(10.5)
        r_pre.font.color.rgb = DARK_TEXT
    r = p.add_run(text)
    r.italic = italic
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK_TEXT


def add_equation(doc: Document, eq_text: str, eq_num: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(5)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{eq_text}      ({eq_num})")
    r.italic = True
    r.font.name = "Cambria Math"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK_TEXT


def add_bullet(doc: Document, bold_lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    if bold_lead:
        rb = p.add_run(bold_lead)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(10.5)
        rb.font.color.rgb = DARK_TEXT
    rt = p.add_run(text)
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(10.5)
    rt.font.color.rgb = DARK_TEXT


def add_styled_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]]) -> None:
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(7)
    p_cap.paragraph_format.space_after = Pt(3)
    p_cap.paragraph_format.keep_with_next = True
    rc = p_cap.add_run(caption)
    rc.bold = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(9.5)
    rc.font.color.rgb = NAVY

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    for c_idx, h in enumerate(headers):
        cell = table.rows[0].cells[c_idx]
        set_cell_shading(cell, "1B365D")
        set_cell_margins(cell, 90, 90, 95, 95)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.0)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row_vals in enumerate(rows):
        bg = "F4F7FA" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = table.rows[r_idx + 1].cells[c_idx]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, 70, 70, 95, 95)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(9.0)
            r.font.color.rgb = DARK_TEXT

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.3) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(7)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(9.0)
    rc.font.color.rgb = MUTED


def build_document() -> Path:
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    # Title
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(6)
    rt = p_title.add_run(
        "Hilbert Envelope Demodulation and Physics-Informed Machine Learning for CNC Spindle "
        "Bearing Fault Diagnosis and Remaining Useful Life Estimation"
    )
    rt.bold = True
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(15.5)
    rt.font.color.rgb = NAVY

    # Author block
    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_after = Pt(10)
    ra = p_auth.add_run(
        "Guru Ragavendren R\n"
        "Department of Mechanical Engineering, Sri Krishna College of Technology\n"
        "Coimbatore, Tamil Nadu, India  |  krjragav@gmail.com"
    )
    ra.font.name = "Times New Roman"
    ra.font.size = Pt(10.5)
    ra.font.color.rgb = MUTED

    # Abstract
    add_heading_styled(doc, "Abstract", level=1)
    add_body(
        doc,
        "Unplanned rolling-element bearing failures in CNC machining centers cause costly spindle downtime, "
        "tool breakage, and part scrap, whereas fixed-interval preventive replacements discard healthy bearing life. "
        "This work presents an end-to-end Industry 4.0 predictive maintenance pipeline uniting analytical bearing "
        "kinematics, bandpass-filtered Hilbert envelope demodulation, a Random Forest multi-class fault classifier, "
        "a trajectory-validated Remaining Useful Life (RUL) regressor, and an MQTT-ready JSON telemetry alert engine. "
        "Evaluated across three industrial bearing geometries (SKF 6205-2RS, Rexnord ZA-2115, and 7008C Angular-Contact) "
        "over spindle speeds from 1200 to 3000 RPM, an ablation study demonstrates that adding Hilbert envelope features "
        "improves held-out classification accuracy from 86.36%–92.73% (time-domain only) to 100.00% (Macro-F1 = 1.0000). "
        "At incipient spall severity 0.10 (0.0817–0.0986 g RMS), Hilbert envelope signal-to-noise ratio (SNR) exceeds 65.0, "
        "achieving a 100.0% fault detection rate. Over 240-hour run-to-failure lifecycles across outer-race, inner-race, "
        "and ball-fault modes, the RUL regressor achieves 24.73–25.38 hours MAE while issuing WARNING alerts 97.22 hours "
        "before failure and CRITICAL alerts 54.68–63.80 hours before failure.",
    )
    add_body(
        doc,
        "Predictive Maintenance, CNC Spindle, Rolling-Element Bearing, Hilbert Envelope Spectrum, "
        "Random Forest, Remaining Useful Life (RUL), Industry 4.0.",
        bold_prefix="Keywords: ",
        italic=True,
    )

    # Section 1
    add_heading_styled(doc, "1. Introduction & Engineering Contributions", level=1)
    add_body(
        doc,
        "High-speed CNC vertical machining centers operate across changing spindle speeds (1200–3000 RPM) and "
        "variable cutting forces. Conventional overall vibration RMS thresholds struggle to detect incipient subsurface "
        "fatigue spalling because early bearing impact energy excites high-frequency structural resonances (3.4–4.2 kHz) "
        "while low-frequency energy is dominated by 1x shaft unbalance and multi-flute cutting harmonics.",
    )
    add_bullet(
        doc,
        "Multi-Geometry Kinematic & Physics Synthesis: ",
        "Models exact BPFO, BPFI, BSF, and FTF frequencies with damped structural resonance impulses, 1x radial load-zone "
        "modulation for inner-race defects, and FTF cage modulation for ball defects.",
    )
    add_bullet(
        doc,
        "Ablation-Verified Hilbert Envelope Pipeline: ",
        "Extracts 26 time-domain, raw FFT, and bandpass-demodulated Hilbert envelope features and proves a +13.64% "
        "accuracy gain over time-only features on SKF 6205-2RS across 1200–3000 RPM.",
    )
    add_bullet(
        doc,
        "Joint Fault Diagnosis, Health Index & RUL Prognostics: ",
        "Pairs a 4-class RandomForestClassifier with a trajectory-validated RandomForestRegressor and a composite "
        "Health Index (0–100%) driving NORMAL, WARNING, and CRITICAL maintenance alerts.",
    )
    add_bullet(
        doc,
        "Interactive Cyber-Physical Dashboard & CSV Diagnostics: ",
        "Delivers a 3-tab Streamlit monitoring app supporting live fault injection, MQTT-ready JSONL telemetry export, "
        "and custom accelerometer CSV inspection.",
    )

    # Section 2
    add_heading_styled(doc, "2. Nomenclature", level=1)
    add_styled_table(
        doc,
        "Table 1. Symbols, Engineering Definitions, and Units",
        ["Symbol", "Engineering Definition", "Units"],
        [
            ["Nb, d, D, α", "Ball count, ball diameter, pitch diameter, contact angle", "—, mm, mm, deg"],
            ["fr", "Shaft rotational frequency (RPM / 60)", "Hz"],
            ["BPFO, BPFI", "Ball Pass Frequency Outer race / Inner race", "Hz"],
            ["BSF, FTF", "Ball Spin Frequency / Fundamental Train (cage) Frequency", "Hz"],
            ["fs, fn, ζ", "Sampling rate (20 kHz), resonance frequency, damping ratio", "Hz, Hz, —"],
            ["RMS, K", "Root-Mean-Square acceleration and Pearson kurtosis", "g, —"],
            ["HI, RUL", "Composite Health Index and Remaining Useful Life", "%, hours"],
        ],
    )

    # Section 3
    add_heading_styled(doc, "3. Mathematical Modeling & Signal Processing", level=1)
    add_body(
        doc,
        "For a rolling-element bearing operating at shaft frequency fr = RPM / 60, the characteristic defect frequencies "
        "are computed analytically from bearing geometry:",
    )
    add_equation(doc, "BPFO = (Nb / 2) · fr · (1 − (d / D) cos α),   BPFI = (Nb / 2) · fr · (1 + (d / D) cos α)", "1")
    add_equation(doc, "BSF = (D / 2d) · fr · [1 − ((d / D) cos α)²],   FTF = (1 / 2) · fr · (1 − (d / D) cos α)", "2")
    add_body(
        doc,
        "Each periodic spall impact excites a damped structural resonance kernel h(τ) = exp(−ζ·ωn·τ)·sin(ωn·τ) with "
        "ζ = 0.045. Inner-race defects rotate through the radial load zone once per revolution and are amplitude-modulated "
        "by [1 + 0.58 cos(2π fr t)], while ball faults are modulated by cage orbital frequency [1 + 0.45 cos(2π FTF t)].",
    )
    add_equation(doc, "z(t) = x_bp(t) + j · H{x_bp(t)},     e(t) = |z(t)|", "3")
    add_body(
        doc,
        "Raw vibration windows are bandpass-filtered across 1.5–7.5 kHz (4th-order zero-phase Butterworth) before applying "
        "the Hilbert transform (Eq. 3). Taking the Hann-windowed FFT of e(t) yields clean spectral peaks at BPFO, BPFI, "
        "2×BSF, FTF, and 1×fr sidebands. A RandomForestClassifier (220 trees) diagnoses fault mode, while a trajectory-split "
        "RandomForestRegressor (200 trees) predicts normalized remaining life r ∈ [0, 1] and Health Index HI:",
    )
    add_equation(doc, "HI = 100 · clip(0.20·P(healthy) + 0.45·min(1, r / 0.65) + 0.35·(1 − RMS_penalty), 0, 1)", "4")

    # Section 4
    add_heading_styled(doc, "4. Bearing Configurations & Experimental Setup", level=1)
    add_styled_table(
        doc,
        "Table 2. Preset Rolling-Element Bearing Geometries Evaluated",
        ["Key", "Bearing Designation", "Nb", "d (mm)", "D (mm)", "α (°)", "fn (Hz)", "BPFO / BPFI @ 1800 RPM"],
        [
            ["skf_6205", "SKF 6205-2RS Deep-Groove", "9", "7.940", "39.040", "0.00", "3400", "107.54 / 162.46 Hz"],
            ["rexnord_za2115", "Rexnord ZA-2115 (IMS)", "16", "8.407", "71.501", "15.17", "3800", "212.76 / 267.24 Hz"],
            ["cnc_7008c", "7008C Angular-Contact", "18", "7.938", "54.000", "15.00", "4200", "231.66 / 308.34 Hz"],
        ],
    )

    # Section 5
    add_heading_styled(doc, "5. Results & Parametric Discussion", level=1)
    add_heading_styled(doc, "5.1 Multi-Bearing Feature Ablation (Study 1)", level=2)
    add_body(
        doc,
        "Evaluating 25% stratified held-out windows (n = 110 per bearing) spanning 1200–3000 RPM shows that time-domain "
        "statistics alone reach 86.36%–92.73% accuracy, whereas adding Hilbert envelope demodulation achieves 100.00% "
        "accuracy (Macro-F1 = 1.0000) across all three bearings (+13.64% gain on SKF 6205-2RS).",
    )
    add_styled_table(
        doc,
        "Table 3. Multi-RPM Classification Accuracy & Macro-F1 Across Feature Sets",
        ["Bearing Geometry", "Time-Domain Only (9)", "Time + Raw FFT (14)", "Time + FFT + Hilbert (26)"],
        [
            ["SKF 6205-2RS", "86.36% (0.8665)", "89.09% (0.8935)", "100.00% (1.0000)"],
            ["Rexnord ZA-2115 (IMS)", "90.91% (0.9109)", "92.73% (0.9280)", "100.00% (1.0000)"],
            ["7008C Angular-Contact CNC", "92.73% (0.9278)", "90.91% (0.9097)", "100.00% (1.0000)"],
        ],
    )
    add_figure(
        doc,
        FIG_DIR / "fig1_ablation_and_bearings.png",
        "Figure 1. Feature engineering ablation across three bearing geometries (1200–3000 RPM).",
    )
    add_figure(
        doc,
        OUT_FIG_DIR / "model_evaluation.png",
        "Figure 2. SKF 6205-2RS held-out confusion matrix (n=110) and top-10 Gini feature importances.",
    )
    add_figure(
        doc,
        OUT_FIG_DIR / "diag_inner_race_fault.png",
        "Figure 3. Inner-race fault diagnostics: 1x load-zone amplitude modulation, FFT resonance band, and Hilbert BPFI + sidebands.",
    )

    add_heading_styled(doc, "5.2 Incipient Spall Sensitivity & SNR Sweep (Study 2)", level=2)
    add_body(
        doc,
        "Across spall severities from 0.10 to 0.95 at 1800 RPM (5 seeds per level), even incipient 0.10 faults "
        "(0.0817–0.0986 g RMS) generate Hilbert envelope fault SNR between 65.05 and 78.69, delivering a 100.0% "
        "detection rate (78.8%–91.8% target probability) before rising above 97.9%–100.0% confidence at 0.20 severity.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig2_severity_sensitivity.png",
        "Figure 4. Hilbert envelope target fault SNR and classifier probability vs. normalized spall severity.",
    )

    add_heading_styled(doc, "5.3 Multi-Fault Run-to-Failure RUL & Lead Time (Study 3)", level=2)
    add_styled_table(
        doc,
        "Table 4. 240-Hour Lifecycle RUL Accuracy and Early-Warning Lead Time",
        ["Fault Mode", "RUL MAE (h)", "RUL RMSE (h)", "First Warning (h)", "Warning Lead (h)", "Critical Lead (h)"],
        [
            ["outer_race_fault", "25.38", "33.96", "142.78", "97.22", "54.68"],
            ["inner_race_fault", "24.73", "33.84", "142.78", "97.22", "63.80"],
            ["ball_fault", "25.30", "33.93", "142.78", "97.22", "60.76"],
        ],
    )
    add_figure(
        doc,
        FIG_DIR / "fig3_rul_multi_fault.png",
        "Figure 5. Multi-fault Condition Health Index and RUL tracking over a 240-hour lifecycle.",
    )

    add_heading_styled(doc, "5.4 Limitations & Future Scope", level=2)
    add_bullet(
        doc,
        "Raw Experimental Validation: ",
        "Current models are trained on physics-based synthetic vibrations; future work will benchmark directly on multi-file "
        "NASA IMS and CWRU raw bearing datasets using the built-in CSV loader.",
    )
    add_bullet(
        doc,
        "Pre-Onset RUL Flatness: ",
        "Before spall initiation (0–140 h), stationary healthy vibration yields flat RUL predictions (~160–190 h); "
        "fusing spindle motor current and cumulative load cycles will improve early-life monotonicity.",
    )

    # Section 6
    add_heading_styled(doc, "6. Conclusion", level=1)
    add_body(
        doc,
        "Combining analytical bearing kinematics with bandpass-filtered Hilbert envelope demodulation and Random Forest "
        "learning delivers speed-invariant CNC bearing fault classification (100.00% across three geometries), 100.0% "
        "incipient defect detection at 0.10 severity, and 24.73–25.38 h RUL MAE with 97.22 hours of actionable warning lead time.",
    )

    # References
    add_heading_styled(doc, "References", level=1)
    refs = [
        "[1] R. B. Randall and J. Antoni, 'Rolling element bearing diagnostics—A tutorial,' MSSP, vol. 25, no. 2, pp. 485–520, 2011.",
        "[2] J. Lee, H. Qiu, G. Yu, and J. Lin, 'Rexnord Technical Services: Bearing Data Set,' NASA Ames Prognostics Repository, 2007.",
        "[3] W. A. Smith and R. B. Randall, 'Rolling element bearing diagnostics using CWRU data,' MSSP, vol. 64–65, pp. 100–131, 2015.",
        "[4] ISO 13373-1:2002, Condition monitoring and diagnostics of machines — Vibration condition monitoring.",
        "[5] L. Breiman, 'Random Forests,' Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.",
    ]
    for r in refs:
        add_body(doc, r)

    # Appendix: Presentation Outline & Viva Q&A
    doc.add_page_break()
    add_heading_styled(doc, "Appendix: 10-Slide Technical Presentation Script & Viva Q&A", level=1)
    slides = [
        ("Slide 1 — Title & Motivation: ", "Guru Ragavendren R (Sri Krishna College of Technology). Unplanned CNC spindle seizure scraps parts; scheduled maintenance wastes bearing life."),
        ("Slide 2 — System Architecture: ", "Kinematics → 20 kHz Accelerometer → Hilbert Envelope + FFT (26 features) → Random Forest Classifier & RUL → MQTT JSON Alerts + Streamlit."),
        ("Slide 3 — Bearing Kinematics: ", "BPFO, BPFI, BSF, FTF equations and identity BPFO + BPFI = Nb·fr for SKF 6205, Rexnord ZA-2115, and 7008C."),
        ("Slide 4 — Why Hilbert Demodulation Matters: ", "Bandpass (1.5–7.5 kHz) + Hilbert collapses resonance carrier onto BPFO (107.5 Hz) and BPFI (162.5 Hz) ± 1x shaft sidebands."),
        ("Slide 5 — Feature Ablation Study: ", "Figure 1 shows 86.36% (Time-only) → 100.00% (Time + FFT + Hilbert) across 1200–3000 RPM."),
        ("Slide 6 — Confusion Matrix & Feature Importance: ", "Figure 2 confirms zero misclassifications and top Gini predictors are physical envelope features (env_bpfi_1x, env_ftf_1x, env_bpfo_snr)."),
        ("Slide 7 — Incipient Spall Sensitivity: ", "Figure 4 shows 100% detection at 0.10 severity (RMS 0.082–0.099 g) via envelope SNR > 65."),
        ("Slide 8 — Run-to-Failure RUL & Lead Time: ", "Figure 5 demonstrates 24.73–25.38 h RUL MAE with 97.22 h WARNING lead time and 54.7–63.8 h CRITICAL lead time."),
        ("Slide 9 — Limitations & Engineering Honesty: ", "Synthetic physics validation vs. raw NASA IMS archives; stationary pre-onset baseline; simulated MQTT telemetry."),
        ("Slide 10 — Conclusion & Future Work: ", "Summary of KPIs + roadmap for live OPC-UA/MQTT edge deployment and NASA IMS validation."),
    ]
    for lead, desc in slides:
        add_bullet(doc, lead, desc)

    add_heading_styled(doc, "Viva / Interview Defense Q&A", level=2)
    add_bullet(
        doc,
        "Q1 (Why Hilbert envelope over raw FFT?): ",
        "Raw spall energy sits inside a 3.4 kHz structural resonance masked by cutting harmonics and shifts with RPM; "
        "Hilbert demodulation extracts exact fault modulation orders (BPFO/BPFI/BSF), boosting SKF 6205 accuracy by +13.64%.",
    )
    add_bullet(
        doc,
        "Q2 (Why is RUL flat before 140 h?): ",
        "Before spall initiation, healthy vibration is stationary; once incipient spalling begins at 142.78 h, RUL tracks closely down to 0 h.",
    )
    add_bullet(
        doc,
        "Q3 (Inner vs. Outer Race physical difference?): ",
        "Inner-race spalls rotate through the radial load zone once per revolution, creating 1x shaft (30 Hz) sidebands around BPFI.",
    )

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_PATH))
    return DOCX_PATH


if __name__ == "__main__":
    out = build_document()
    print(f"Generated Word document: {out}")
