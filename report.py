"""PDF report builder (reportlab) for the Reporting module."""
from __future__ import annotations

import io
from datetime import date

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _table(df: pd.DataFrame, col_widths=None, font=7):
    data = [list(df.columns)] + df.astype(str).values.tolist()
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e3d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f3")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def _wrap(df: pd.DataFrame, styles, cols):
    """Wrap long text cells so they fit the page."""
    out = df.copy()
    small = styles["BodyText"].clone("small")
    small.fontSize = 7
    small.leading = 8
    for c in cols:
        out[c] = out[c].map(lambda s: Paragraph(str(s), small))
    return out


def build_pdf(summary: dict, rules_a: pd.DataFrame, rules_b: pd.DataFrame,
              programs: pd.DataFrame, holdout: dict | None, is_mock: bool, top_rules: int = 15) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title="Freshman Program Advisor - Analytical Report")
    styles = getSampleStyleSheet()
    story = [Paragraph("Freshman Program Recommendation and Student Profile Pattern Mining", styles["Title"]),
             Paragraph(f"Analytical report - generated {date.today().isoformat()}", styles["Normal"]),
             Spacer(1, 0.3 * cm)]
    if is_mock:
        story += [Paragraph("<b>NOTICE:</b> This report was produced from a MOCK (synthetic) dataset used only to "
                            "test the system. It does not describe real ADSSU students.", styles["BodyText"]),
                  Spacer(1, 0.2 * cm)]
    story.append(Paragraph("1. Dataset and settings", styles["Heading2"]))
    for k, v in summary.items():
        story.append(Paragraph(f"<b>{k}:</b> {v}", styles["BodyText"]))
    if holdout:
        story += [Paragraph("2. Hold-out validation (train on earlier cohorts, test on the latest)", styles["Heading2"]),
                  Paragraph(
                      f"Test cohort {holdout['test_year']} (n={holdout['n_test']}). Top-{holdout['top_n']} hit rate: "
                      f"{holdout['hit_rate_all']:.0%}; coverage: {holdout['coverage']:.0%}; "
                      f"baseline (most popular programs): {holdout['baseline_hit_rate']:.0%}.", styles["BodyText"])]
    for title, rules in [("3. Top profile-to-program rules (Type A)", rules_a),
                         ("4. Top program-outcome rules (Type B)", rules_b)]:
        story.append(Paragraph(title, styles["Heading2"]))
        if rules.empty:
            story.append(Paragraph("No rules met the selected thresholds.", styles["BodyText"]))
            continue
        d = rules.head(top_rules)[["antecedents", "consequent", "n_antecedent", "support", "confidence", "lift"]].copy()
        for c in ["support", "confidence", "lift"]:
            d[c] = d[c].map(lambda x: f"{x:.2f}")
        d = _wrap(d, styles, ["antecedents", "consequent"])
        story.append(_table(d, col_widths=[11 * cm, 6 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm]))
    story.append(Paragraph("5. Program outcome summary and flags", styles["Heading2"]))
    p = programs.copy()
    for c in ["good_standing_rate", "at_risk_rate", "retention_rate", "shift_rate", "misaligned_strand_rate"]:
        p[c] = p[c].map(lambda x: f"{x:.0%}")
    p["avg_first_year_gwa"] = p["avg_first_year_gwa"].map(lambda x: f"{x:.2f}")
    p = _wrap(p, styles, ["enrolled_program", "actions"])
    p.columns = ["Program", "Students", "Good", "At risk", "Retained", "Shifted", "Non-aligned", "Avg GWA", "Suggested action"]
    story.append(_table(p, col_widths=[5.5 * cm, 1.6 * cm, 1.4 * cm, 1.4 * cm, 1.6 * cm, 1.6 * cm, 1.8 * cm, 1.6 * cm, 9 * cm]))
    story += [Spacer(1, 0.3 * cm),
              Paragraph("Rules show association, not causation. Recommendations are advisory and support, "
                        "not replace, counselor judgment.", styles["Italic"])]
    doc.build(story)
    return buf.getvalue()
