"""Build the final report (Word) from saved result tables.

Numbers come from results/tables/*.csv (built by reports/build_final_tables.py);
nothing is typed by hand except the text. Existing progress-report files are
not modified. Run from the project root:
    python reports/final_report/build_final_report.py
"""
from pathlib import Path
import re

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = Path(__file__).parent
ROOT = BASE.parents[1]
TABLES = ROOT / "results" / "tables"
OUT = BASE / "Final_Report.docx"
PROGRESS_FIG = ROOT / "reports" / "progress_report" / "figures" / "fig1_series.png"
MODELS = ["Persistence", "Seasonal Naive", "HistGradientBoosting", "LSTM-MSE", "TimesFM 2.5", "Chronos-2"]

doc = Document()
for s in doc.sections:
    s.top_margin = s.bottom_margin = Cm(2.0)
    s.left_margin = s.right_margin = Cm(2.3)
for name, size in [("Normal", 10.5), ("Heading 1", 12.5), ("Heading 2", 11)]:
    st = doc.styles[name]
    st.font.name, st.font.size, st.font.color.rgb = "Times New Roman", Pt(size), RGBColor(0, 0, 0)
    rfonts = st.element.get_or_add_rPr().get_or_add_rFonts()
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rfonts.attrib.pop(qn(attr), None)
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
        if part:
            bold = part.startswith("**")
            r = p.add_run(part[2:-2] if bold else part)
            r.bold, r.italic = bold, italic
            if size:
                r.font.size = Pt(size)


def para(text, italic=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(p, text, italic=italic)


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
    r.italic, r.font.size = True, Pt(9)


def table(header, rows, cap, widths):
    t = doc.add_table(rows=1, cols=len(header))
    t.style, t.alignment = "Table Grid", WD_TABLE_ALIGNMENT.CENTER
    for cells_text in [header] + rows:
        cells = t.rows[0].cells if cells_text is header else t.add_row().cells
        for i, v in enumerate(cells_text):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], f"**{v}**" if cells_text is header else str(v), size=9)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    caption(cap)


def figure(path, cap, width):
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption(cap)


def pivot(name):
    frame = pd.read_csv(TABLES / name, index_col=0)
    frame.columns = [int(c) for c in frame.columns]
    return frame.loc[MODELS]


def rows_with_best(frame, fmt, lower_is_better=True):
    best = frame.min() if lower_is_better else frame.max()
    rows = []
    for model in MODELS:
        cells = [model]
        for h in frame.columns:
            text = fmt.format(frame.loc[model, h])
            cells.append(f"**{text}**" if frame.loc[model, h] == best[h] else text)
        rows.append(cells)
    return rows


mae = pivot("final_test_overall_mae.csv")
rmse = pivot("final_test_overall_rmse.csv")
q90_mae = pivot("final_test_q90_mae.csv")
q90_csi = pivot("final_test_q90_episode_csi.csv")
q95_csi = pivot("final_test_q95_episode_csi.csv")
metrics = pd.read_csv(TABLES / "final_test_metrics.csv")
q90_bias = metrics.loc[metrics.scope == "Q90"].pivot(index="model", columns="horizon", values="bias").loc[MODELS]
episodes = pd.read_csv(TABLES / "final_test_episode_metrics.csv")
n_q90 = int(episodes.loc[(episodes.scope == "Q90") & (episodes.horizon == 1), "observed_episodes"].iloc[0])
n_q95 = int(episodes.loc[(episodes.scope == "Q95") & (episodes.horizon == 1), "observed_episodes"].iloc[0])
best_mae = {h: mae[h].idxmin() for h in mae.columns}

# ---------- Title ----------
for text, size in [("AI 3003 Neural Networks and Deep Learning — Course Project Final Report", 10),
                   ("**Do Time-Series Foundation Models Remain Reliable During Extreme PM2.5 Pollution? "
                    "A Study on Beijing Hourly Observations**", 14),
                   ("Group 21    Members: ____", 10)]:
    t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(t, text, size=size)

# ---------- Abstract ----------
doc.add_heading("Abstract", level=1)
para("Short-term PM2.5 forecasts matter most during high-concentration episodes, but overall error metrics can hide poor "
     "performance during those hours. We compare two zero-shot time-series foundation models (TimesFM 2.5 and Chronos-2) "
     "with two naive baselines and two models trained on the target series (HistGradientBoosting and an LSTM) on hourly "
     "Beijing PM2.5 data. All models receive the same 72-hour history and forecast 1, 6, 12 and 24 hours ahead. Models "
     "were trained on 2010–2012, selected on 2013 and evaluated on 2014. "
     f"The trained models had the lowest overall error (24-hour MAE {mae.loc['HistGradientBoosting', 24]:.1f} µg/m³ "
     f"versus {mae.loc['Chronos-2', 24]:.1f} for Chronos-2 and {mae.loc['Persistence', 24]:.1f} for persistence). "
     "The overall error of both zero-shot models stayed within 1 µg/m³ of persistence at every horizon. During high-concentration "
     "hours the ranking changed: Chronos-2 detected more episodes than the trained models at 6 and 12 hours, while the "
     "trained models smoothed peaks the most. Every model underestimated peaks at long horizons.")

# ---------- 1. Introduction ----------
doc.add_heading("1. Introduction", level=1)
para("PM2.5 is the air pollutant most closely linked to short-term health risk, and Beijing experienced frequent severe "
     "winter haze during 2010–2014 [1]. For pollution warnings, the forecasts that matter are those made shortly before "
     "concentrations rise sharply. PM2.5 is strongly right-skewed, so a model can achieve a low overall error by tracking "
     "ordinary hours well while smoothing over the rare peaks.")
para("Time-series foundation models are pretrained on many series and can forecast a new series without task-specific "
     "training. This project tests whether that holds during high-concentration PM2.5 periods. Our research question is:")
para("**RQ:** Do zero-shot time-series foundation models remain reliable during high-concentration PM2.5 periods, and "
     "how do their errors differ from those of models trained on the target series?", italic=True)
para("The study uses one historical monitoring series. We make no claims about city-wide pollution or present-day "
     "operational forecasting.")

# ---------- 2. Related works ----------
doc.add_heading("2. Related Works", level=1)
para("**Data-driven PM2.5 forecasting.** Recurrent networks such as the LSTM [2] and gradient-boosted trees [3] are common "
     "choices for air-quality forecasting because they learn from previous time steps. We use one of each as the trained "
     "comparison models.")
para("**Time-series foundation models.** TimesFM [4] is a decoder-only transformer pretrained on a large corpus of real "
     "and synthetic series. Chronos [5] turns a series into tokens and trains a language-model architecture on them; "
     "Chronos-2 [6] extends it with a design that can also handle multiple series and covariates. Both report strong "
     "zero-shot accuracy on general benchmarks.")
para("**Gap.** Benchmark results are averaged over many series and ordinary periods. It is less clear whether the accuracy "
     "carries over to rare, extreme pollution episodes, which is the part of the problem examined here.")

# ---------- 3. Methodology ----------
doc.add_heading("3. Methodology", level=1)
doc.add_heading("3.1 Dataset and split", level=2)
para("We use the Beijing PM2.5 dataset (UCI #381) [1]: 43,824 hourly records from 2010 to 2014, measured at the US "
     "Embassy. PM2.5 is missing for 2,067 hours (4.72%). The data are split by year so that no model sees the future "
     "(Table 1). Only the PM2.5 series is used as model input; weather variables are not used.")
table(["Split", "Period", "Hours", "Use"],
      [["Train", "2010–2012", "26,304", "Model fitting; thresholds; scaling statistics"],
       ["Validation", "2013", "8,760", "Model selection"],
       ["Test", "2014", "8,760", "Final evaluation only"]],
      "Table 1. Chronological data split.", [2.4, 2.4, 2.0, 9.0])
figure(PROGRESS_FIG, "Figure 1. Hourly PM2.5, 2010–2014, with the chronological split and training-year thresholds.", 15.5)

doc.add_heading("3.2 Forecasting setup", level=2)
para("At each forecast origin, a model receives the 72 observed PM2.5 values ending at that hour and predicts the value "
     "1, 6, 12 or 24 hours later. A window with any missing input hour is skipped, and the series is never interpolated, "
     "because interpolation would smooth the peaks we study. Every model receives exactly the same requests, and the "
     "evaluation code attaches the true values only after a model has returned its forecasts. Hours with a missing "
     f"target are excluded from scoring, leaving {int(metrics.loc[(metrics.scope == 'overall') & (metrics.horizon == 1), 'n'].iloc[0]):,} "
     f"(1 h) to {int(metrics.loc[(metrics.scope == 'overall') & (metrics.horizon == 24), 'n'].iloc[0]):,} (24 h) scored "
     "test hours per model.")

doc.add_heading("3.3 Models", level=2)
bullets([
    "**Persistence:** the last observed value. **Seasonal naive:** the value 24 hours before the target time.",
    "**HistGradientBoosting** (scikit-learn [3]): one model per horizon, using the 72 lagged values and rolling "
    "statistics. Two tree sizes (15 or 31 leaves, 150 iterations) were compared on the validation year; 15 leaves was "
    "selected for every horizon.",
    "**LSTM-MSE:** one single-layer LSTM per horizon trained with Adam and mean-squared-error loss for 30 epochs. Inputs "
    "and targets are standardised with the training-year mean and standard deviation. Hidden sizes 32 and 64 were "
    "compared on the validation year; 32 was selected for every horizon.",
    "**TimesFM 2.5** (200M parameters) [4] and **Chronos-2** [6]: official pretrained checkpoints, used zero-shot with no "
    "fine-tuning. We take TimesFM's point forecast and the median of Chronos-2's quantile forecast.",
])

doc.add_heading("3.4 High-concentration hours and evaluation", level=2)
para("High-concentration thresholds are the 90th and 95th percentiles of valid training-year PM2.5: **Q90 = 218 µg/m³** "
     "(primary) and **Q95 = 274 µg/m³** (sensitivity check). An hour strictly above the threshold is a high-concentration "
     "hour, and consecutive such hours form an episode. We report MAE, RMSE and bias over all hours and over "
     "high-concentration hours. At episode level, a forecast episode counts as a hit if it lies within 3 hours of an "
     "observed episode, and the critical success index CSI = hits / (hits + misses + false alarms) summarises detection. "
     f"The test year contains {n_q90} scored Q90 episodes and {n_q95} Q95 episodes.")

# ---------- 4. Results ----------
doc.add_heading("4. Results on the 2014 Test Year", level=1)
header = ["Model", "1 h", "6 h", "12 h", "24 h"]
widths = [4.6, 2.4, 2.4, 2.4, 2.4]

doc.add_heading("4.1 Overall accuracy", level=2)
table(header, rows_with_best(mae, "{:.2f}"),
      "Table 2. Overall MAE (µg/m³) on the 2014 test year. Bold marks the best model at each horizon.", widths)
para(f"Error grows quickly with horizon for every model. The LSTM was most accurate at 1 and 6 hours "
     f"({mae.loc['LSTM-MSE', 1]:.2f} and {mae.loc['LSTM-MSE', 6]:.2f} µg/m³), and HistGradientBoosting at 12 and 24 hours "
     f"({mae.loc['HistGradientBoosting', 12]:.2f} and {mae.loc['HistGradientBoosting', 24]:.2f}). The two zero-shot models "
     "stayed within 1 µg/m³ of persistence at every horizon, so pretraining gave little overall gain over simply repeating "
     f"the last value. At 24 hours the trained models were about 6 µg/m³ better than all other models, and their RMSE "
     f"was also lowest ({rmse.loc['LSTM-MSE', 24]:.1f} and {rmse.loc['HistGradientBoosting', 24]:.1f}, against "
     f"{rmse.loc['Chronos-2', 24]:.1f} for Chronos-2). Seasonal naive was the weakest model; at 24 hours it is identical to "
     "persistence by construction.")
figure(BASE / "figures" / "fig2_test_results.png",
       "Figure 2. Test-year overall MAE (a) and Q90 episode CSI (b) by forecast horizon.", 16.0)

doc.add_heading("4.2 High-concentration hours", level=2)
table(header, rows_with_best(q90_mae, "{:.1f}"),
      "Table 3. MAE (µg/m³) on test hours above Q90 = 218 µg/m³.", widths)
table(header, rows_with_best(q90_csi, "{:.3f}", lower_is_better=False),
      "Table 4. Episode-level CSI for Q90 episodes (higher is better).", widths)
para("The ranking changes once only the high-concentration hours are scored. HistGradientBoosting and the LSTM, the "
     f"most accurate models overall, had the largest errors above Q90 at 12 and 24 hours (24-hour MAE "
     f"{q90_mae.loc['HistGradientBoosting', 24]:.0f} and {q90_mae.loc['LSTM-MSE', 24]:.0f} µg/m³). Chronos-2 had the lowest "
     f"high-concentration error at 6 and 12 hours ({q90_mae.loc['Chronos-2', 6]:.0f} and {q90_mae.loc['Chronos-2', 12]:.0f}) "
     f"and the best Q90 episode CSI at those horizons ({q90_csi.loc['Chronos-2', 6]:.2f} and {q90_csi.loc['Chronos-2', 12]:.2f}). "
     f"Persistence remained hard to beat: it had the best CSI at 1 hour ({q90_csi.loc['Persistence', 1]:.2f}) and at 24 hours "
     f"({q90_csi.loc['Persistence', 24]:.2f}, tied with seasonal naive), and with the stricter Q95 threshold it had the best CSI at 1, 6 and 12 hours. "
     f"The LSTM detected almost no 24-hour episodes (CSI {q90_csi.loc['LSTM-MSE', 24]:.2f}).")
para(f"All models underestimated peaks. At 24 hours the mean bias on Q90 hours ranged from {q90_bias[24].max():.0f} "
     f"µg/m³ (persistence and seasonal naive) to {q90_bias[24].min():.0f} µg/m³ (LSTM). Models trained with a squared-error loss learn to "
     "predict values close to the conditional mean, which pulls forecasts towards ordinary levels when the future is "
     "uncertain. This explains why they win on overall error but lose on peaks.")

doc.add_heading("4.3 Answer to the research question", level=2)
para("Zero-shot foundation models were usable without any training and matched persistence overall, but they did not "
     "beat it by a meaningful margin. During high-concentration periods Chronos-2 was the most reliable model at 6 and "
     "12 hours, while TimesFM 2.5 was somewhat behind persistence. Compared with the trained models, both foundation "
     "models had larger overall error at long horizons but smaller error on high-concentration hours from 6 hours "
     "onwards, and Chronos-2 also detected more episodes at every horizon beyond 1 hour. "
     "No model was reliable for 24-hour warnings: the best Q90 CSI at that horizon was "
     f"{q90_csi[24].max():.2f}.")

# ---------- 5. Limitations and next steps ----------
doc.add_heading("5. Limitations and Next Steps", level=1)
bullets([
    "**Scope.** One monitoring station and one historical period (2010–2014). The results may not transfer to other "
    "sites or to present-day pollution levels.",
    "**Inputs.** All models used PM2.5 history only. Weather forecasts, which drive real haze episodes, were not used.",
    "**Point forecasts.** We scored single values. Chronos-2 also produces quantiles, which could give earlier warnings "
    "if an upper quantile were used.",
    "**Single run.** The LSTM was trained with one random seed, so small differences between models (under about "
    "1 µg/m³ MAE) should not be over-interpreted.",
    "**Thresholds.** Q90 and Q95 are statistical thresholds from the training years, not official air-quality levels.",
    "**Data isolation.** Test labels were kept in a separate file that only the final-evaluation script could open "
    "after the models were fixed. This is enforced by project code, not by operating-system permissions. Episode "
    "counts for 2014 were also inspected during the earlier progress report; no model setting was chosen from them.",
])
para("Natural next steps are to add weather inputs, use quantile forecasts and loss functions that weight peaks more "
     "heavily, and fine-tune the foundation models on the training years.")

# ---------- References ----------
doc.add_heading("References", level=1)
refs = [
    "[1] X. Liang et al., 'Assessing Beijing's PM2.5 pollution: severity, weather impact, APEC and winter heating,' "
    "Proc. R. Soc. A, vol. 471, no. 2182, 2015.",
    "[2] S. Hochreiter and J. Schmidhuber, 'Long short-term memory,' Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.",
    "[3] F. Pedregosa et al., 'Scikit-learn: Machine learning in Python,' Journal of Machine Learning Research, "
    "vol. 12, pp. 2825–2830, 2011.",
    "[4] A. Das, W. Kong, R. Sen and Y. Zhou, 'A decoder-only foundation model for time-series forecasting,' in Proc. ICML, 2024.",
    "[5] A. F. Ansari et al., 'Chronos: Learning the language of time series,' Transactions on Machine Learning Research, 2024.",
    "[6] A. F. Ansari et al., 'Chronos-2: From univariate to universal forecasting,' arXiv:2510.15821, 2025.",
]
for ref in refs:
    p = doc.add_paragraph(); add_runs(p, ref, size=9)
    p.paragraph_format.left_indent = Cm(0.7); p.paragraph_format.first_line_indent = Cm(-0.7)
    p.paragraph_format.space_after = Pt(2)

if OUT.exists():
    raise FileExistsError(f"{OUT} already exists; move it before rebuilding")
doc.save(OUT)
print("saved", OUT)
