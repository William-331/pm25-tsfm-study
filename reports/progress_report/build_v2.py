"""Build a ~3-page progress report from the original content.

Keeps: research question, dataset/split, thresholds, data exploration, episode
statistics, naive baselines, status, short timeline and brief risks.
Drops: fixed model matrix, E1-E5 table, formulas, matching protocol, quantile
tail discussion and long risk analysis.
"""
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from pathlib import Path
import re

BASE = Path(__file__).parent
OUT = BASE / "Progress_Report_v2.docx"
doc = Document()

for s in doc.sections:
    s.top_margin = s.bottom_margin = Cm(2.0)
    s.left_margin = s.right_margin = Cm(2.3)

for name, size in [("Normal", 10.5), ("Heading 1", 12.5), ("Heading 2", 11)]:
    st = doc.styles[name]
    st.font.name = "Times New Roman"
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor(0, 0, 0)
    rfonts = st.element.get_or_add_rPr().get_or_add_rFonts()
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rfonts.attrib.pop(qn(attr), None)  # heading styles default to theme fonts (Calibri)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), "Times New Roman")
    if name != "Normal":
        st.font.bold = True
        st.paragraph_format.space_before = Pt(8 if name == "Heading 1" else 5)
        st.paragraph_format.space_after = Pt(3)
doc.styles["Normal"].paragraph_format.space_after = Pt(4)
doc.styles["Normal"].paragraph_format.line_spacing = 1.1


def add_runs(p, text, size=None, italic=False):
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        bold = part.startswith("**")
        r = p.add_run(part[2:-2] if bold else part)
        r.bold, r.italic = bold, italic
        if size:
            r.font.size = Pt(size)


def para(text, italic=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(p, text, italic=italic)
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(1)
        add_runs(p, it)


def caption(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(9)


def table(header, rows, cap, widths):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row_cells in [header] + rows:
        cells = t.rows[0].cells if row_cells is header else t.add_row().cells
        for i, v in enumerate(row_cells):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], f"**{v}**" if row_cells is header else str(v), size=9)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    caption(cap)


def figure(path, cap, width):
    doc.add_picture(str(BASE / path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption(cap)


# ---------- Title ----------
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_runs(t, "AI 3003 Neural Networks and Deep Learning — Course Project Progress Report", size=10)
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_runs(t, "**Do Time-Series Foundation Models Remain Reliable During Extreme PM2.5 Pollution? "
            "A Study on Beijing Hourly Observations**", size=14)
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
add_runs(t, "Group: ____    Members: ____", size=10)

# ---------- Abstract ----------
doc.add_heading("Abstract", level=1)
para("Short-term PM2.5 forecasts matter most during high-concentration episodes, yet overall error metrics may not fully "
     "describe performance during those periods. This project asks whether zero-shot time-series foundation models (TSFMs) "
     "are useful for this task compared with simple baselines and models trained on the target series. Using the Beijing "
     "PM2.5 dataset (hourly, 2010–2014), we have cleaned the data, fixed a chronological split, defined high-concentration "
     "thresholds from the training years, counted episodes in the evaluation years and computed preliminary baselines.")

# ---------- 1. Introduction ----------
doc.add_heading("1. Introduction", level=1)
para("PM2.5 is the air pollutant most closely linked to short-term health risk, and Beijing experienced frequent severe "
     "winter haze during 2010–2014 [1]. For pollution warnings, the forecasts that matter are those made shortly before "
     "concentrations rise sharply. PM2.5 is strongly right-skewed, however, so a model can achieve a low overall error "
     "by tracking ordinary hours well while smoothing over the rare peaks.")
para("Recent time-series foundation models can be applied to a new series without task-specific training. This project "
     "examines whether they are useful during high-concentration PM2.5 periods. Our research question is:")
para("**RQ:** Do zero-shot time-series foundation models remain reliable during high-concentration PM2.5 periods, and "
     "how do their errors differ from those of models trained on the target series?", italic=True)
para("The study is limited to one historical monitoring series. We do not make claims about city-wide pollution or "
     "present-day forecasting performance.")

# ---------- 2. Related works ----------
doc.add_heading("2. Related Works and Existing Techniques", level=1)
para("**Data-driven PM2.5 forecasting.** LSTM and gradient-boosting models are common choices for PM2.5 forecasting. "
     "They can use information from previous time steps and provide practical comparisons with newer methods [2, 3]. "
     "In this project, one or more trained models will be used as a comparison with zero-shot TSFMs.")
para("**Time-series foundation models.** TimesFM [4] and Chronos [5] are examples of models trained on many time series "
     "before being used on a new series. In principle, this allows a forecast to be made without fitting a model from "
     "scratch on the Beijing data. Their performance may depend on the data and forecast horizon, so this project will "
     "test them rather than assume that pretraining is an advantage.")
para("**Foundation models and air quality.** Foundation models have begun to be considered for environmental forecasting. "
     "However, it is not yet clear whether their general performance carries over to rare, high-pollution periods. "
     "This is the part we want to examine using the Beijing series.")

# ---------- 3. Methodology ----------
doc.add_heading("3. Methodology", level=1)
doc.add_heading("3.1 Dataset and split", level=2)
para("We use the Beijing PM2.5 dataset (UCI #381) [1], which contains 43,824 hourly records from 2010 to 2014. "
     "PM2.5 was measured at the US Embassy; meteorological variables come from Beijing Capital International Airport. "
     "PM2.5 is missing for 2,067 hours (4.72%). To avoid look-ahead bias, the data are split chronologically (Table 1).")
table(["Split", "Period", "Hours", "Use"],
      [["Train", "2010–2012", "26,304", "Model fitting; thresholds; scaling statistics"],
       ["Validation", "2013", "8,760", "Model selection and tuning"],
       ["Test", "2014", "8,760", "Final evaluation only"]],
      "Table 1. Chronological data split.", [2.4, 2.4, 2.0, 9.0])

doc.add_heading("3.2 Forecasting setup", level=2)
para("At each forecast origin, a model uses past PM2.5 observations to predict the next 1–24 hours. All models are "
     "evaluated on the same forecast origins and target hours. Missing target hours are excluded from evaluation, and "
     "the series is not interpolated globally, since that would smooth the peaks we study. Scaling statistics come from "
     "the training years only, and lag features use only past values.")
para("We will compare three broad groups: naive baselines, models trained on the target series, and one or two zero-shot "
     "TSFMs. Candidate trained models include LightGBM and an LSTM, but the final choice will depend on what we can "
     "implement and run reliably. The exact model set is not fixed yet.")

doc.add_heading("3.3 High-concentration hours and evaluation", level=2)
para("High-concentration thresholds are the 90th and 95th percentiles of valid PM2.5 in the training years: "
     "**Q90 = 218 µg/m³** (primary) and **Q95 = 274 µg/m³** (sensitivity check). An hour above the threshold is a "
     "high-concentration hour, and consecutive such hours form an episode. We will mainly compare overall forecasting "
     "errors and errors during high-concentration hours. If the implementation is manageable, episode-level results will "
     "also be reported.")

# ---------- 4. Progress ----------
doc.add_heading("4. Progress and Current Status", level=1)
doc.add_heading("4.1 Data exploration", level=2)
figure("figures/fig1_series.png", "Figure 1. Hourly PM2.5, 2010–2014, with the chronological split and training-year thresholds.", 15.5)
para("The figure shows strong seasonal variation and several multi-day high-concentration episodes. The distribution is also "
     "right-skewed, so overall error alone may not describe model performance during pollution peaks.")

doc.add_heading("4.2 Episode statistics", level=2)
table(["Statistic", "2013, Q90", "2013, Q95", "2014, Q90", "2014, Q95"],
      [["High-concentration hours", "974", "594", "883", "543"],
       ["Episodes", "107", "78", "89", "49"],
       ["Longest episode (h)", "53", "43", "87", "77"]],
      "Table 2. High-concentration hours and episodes in the evaluation years (thresholds from 2010–2012).",
      [5.0, 2.7, 2.7, 2.7, 2.7])
para("The evaluation years contain a reasonable number of high-concentration episodes for later comparison. Test-year data "
     "were used only for these counts; no modelling choice has been based on them.")

doc.add_heading("4.3 Preliminary baselines", level=2)
table(["Horizon (h)", "MAE", "RMSE", "MAE on hours > Q90", "Mean bias on hours > Q90"],
      [["1", "13.2", "24.8", "27.9", "−6.5"],
       ["6", "42.6", "69.5", "85.7", "−45.4"],
       ["12", "59.9", "92.9", "121.4", "−80.4"],
       ["24", "76.1", "110.3", "156.8", "−117.0"]],
      "Table 3. Persistence baseline on the 2013 validation year (µg/m³).", [2.4, 2.0, 2.0, 4.2, 4.6])
para("Persistence is strong at short horizons but degrades with lead time. Its error is larger on high-concentration hours, "
     "so it provides a reference point for the later model comparison.")

doc.add_heading("4.4 Summary of status", level=2)
bullets([
    "**Done:** topic and literature review; data cleaning and feature preparation; chronological split; thresholds and episode statistics; naive baselines.",
    "**In progress:** shared evaluation code; environment setup for the foundation models.",
    "**Not started:** training and tuning of LightGBM and LSTM models; zero-shot TSFM runs; final test evaluation.",
])

# ---------- 5. Next steps ----------
doc.add_heading("5. Next Steps and Plan for Completion", level=1)
table(["Week", "Planned work"],
      [["10", "Finish the evaluation code; train LightGBM"],
       ["11", "Train and tune the LSTM on the validation year; run zero-shot TSFMs"],
       ["12", "Evaluate all models once on the 2014 test year; analyse peak errors"],
       ["13–14", "Presentation, final report and code submission"]],
      "Table 4. Plan to completion.", [2.0, 13.8])
para("The main practical risk is the setup or runtime of the foundation models. If this becomes a problem, we will report "
     "the reliable baseline and trained-model results first, while treating weather variables, probabilistic forecasting "
     "and fine-tuning as optional extensions.")

# ---------- References ----------
doc.add_heading("References", level=1)
refs = [
    "[1] X. Liang et al., 'Assessing Beijing's PM2.5 pollution: severity, weather impact, APEC and winter heating,' Proc. R. Soc. A, vol. 471, no. 2182, 2015.",
    "[2] S. Hochreiter and J. Schmidhuber, 'Long short-term memory,' Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.",
    "[3] G. Ke et al., 'LightGBM: A highly efficient gradient boosting decision tree,' in Advances in Neural Information Processing Systems, 2017.",
    "[4] A. Das, W. Kong, R. Sen and Y. Zhou, 'A decoder-only foundation model for time-series forecasting,' in Proc. ICML, 2024.",
    "[5] A. F. Ansari et al., 'Chronos: Learning the language of time series,' Transactions on Machine Learning Research, 2024.",
]
for ref in refs:
    p = doc.add_paragraph(); add_runs(p, ref, size=9)
    p.paragraph_format.left_indent = Cm(0.7); p.paragraph_format.first_line_indent = Cm(-0.7)
    p.paragraph_format.space_after = Pt(2)

doc.save(OUT)
print("saved", OUT)
