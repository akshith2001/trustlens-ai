from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
DOCX_PATH = OUT / "TrustLens_AI_Research_Report.docx"
FIGURE = ROOT / "figures" / "final_test_summary.png"
ROUTING_FIGURE = ROOT / "figures" / "routing_error_capture.png"
CAPACITY_FIGURE = ROOT / "figures" / "capacity_gain.png"
RESULTS = ROOT / "results"


def load_result(name):
    import json

    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


ROUTING = load_result("routing_experiment.json")
CONFIRMATION = load_result("confirmation_study.json")
CAPACITY = load_result("capacity_study.json")
GENERALISATION = load_result("generalisation_study.json")

NAVY = "17365D"
BLUE = "2E74B5"
PALE = "EAF1F8"
LIGHT = "F3F5F7"
GRAY = "5B6573"
WHITE = "FFFFFF"
RED = "9B1C1C"


def shade(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_table_widths(table, widths):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row in table.rows:
        for idx, width in enumerate(widths):
            row.cells[idx].width = Inches(width)
            set_cell_margins(row.cells[idx])
            row.cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def set_repeat_table_header_and_style(table, widths):
    set_table_widths(table, widths)
    set_repeat_header(table.rows[0])
    for cell in table.rows[0].cells:
        shade(cell, NAVY)
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.font.color.rgb = RGBColor(255, 255, 255)
                run.font.bold = True
                run.font.size = Pt(9.5)
    for row in table.rows[1:]:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(9.5)


def set_font(run, name="Calibri", size=None, color=None, bold=None, italic=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def add_para(doc, text="", *, bold_lead=None, italic=False, align=None, after=8):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.25
    if align is not None:
        p.alignment = align
    if bold_lead and text.startswith(bold_lead):
        r1 = p.add_run(bold_lead)
        set_font(r1, bold=True)
        r2 = p.add_run(text[len(bold_lead):])
        set_font(r2, italic=italic)
    else:
        r = p.add_run(text)
        set_font(r, italic=italic)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.2
    p.add_run(text)
    return p


def add_callout(doc, label, text, fill=PALE):
    table = doc.add_table(rows=1, cols=1)
    set_table_widths(table, [6.5])
    cell = table.cell(0, 0)
    shade(cell, fill)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.2
    r = p.add_run(label + " ")
    set_font(r, bold=True, color=NAVY)
    r = p.add_run(text)
    set_font(r)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    p.paragraph_format.keep_with_next = True
    return p


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char1, instr_text, fld_char2])


doc = Document()
sec = doc.sections[0]
sec.page_width = Inches(8.5)
sec.page_height = Inches(11)
sec.top_margin = Inches(0.85)
sec.bottom_margin = Inches(0.8)
sec.left_margin = Inches(1.0)
sec.right_margin = Inches(1.0)
sec.header_distance = Inches(0.45)
sec.footer_distance = Inches(0.45)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Calibri"
normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
normal.font.size = Pt(10.5)
normal.paragraph_format.space_after = Pt(8)
normal.paragraph_format.line_spacing = 1.25
for name, size, before, after, color in (
    ("Title", 27, 0, 8, NAVY),
    ("Subtitle", 13, 0, 8, GRAY),
    ("Heading 1", 16, 16, 8, BLUE),
    ("Heading 2", 13, 12, 6, BLUE),
    ("Heading 3", 11.5, 9, 4, NAVY),
):
    st = styles[name]
    st.font.name = "Calibri"
    st._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    st._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    st.font.size = Pt(size)
    st.font.color.rgb = RGBColor.from_string(color)
    st.font.bold = name != "Subtitle"
    st.paragraph_format.space_before = Pt(before)
    st.paragraph_format.space_after = Pt(after)
    st.paragraph_format.keep_with_next = True

for list_name in ("List Bullet", "List Number"):
    st = styles[list_name]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    st.paragraph_format.left_indent = Inches(0.5)
    st.paragraph_format.first_line_indent = Inches(-0.25)
    st.paragraph_format.space_after = Pt(4)
    st.paragraph_format.line_spacing = 1.2

header = sec.header
hp = header.paragraphs[0]
hp.text = "TRUSTLENS AI  |  RESEARCH REPORT"
hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
for run in hp.runs:
    set_font(run, size=8.5, color=GRAY, bold=True)
footer = sec.footer
fp = footer.paragraphs[0]
add_page_number(fp)
for run in fp.runs:
    set_font(run, size=8.5, color=GRAY)

# Cover
p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(82)
p.paragraph_format.space_after = Pt(10)
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("TRUSTLENS AI")
set_font(r, size=12, color=BLUE, bold=True)
p = doc.add_paragraph(style="Title")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("Human-Governed Machine Learning\nfor Reliability-Aware Risk Classification")
p = doc.add_paragraph(style="Subtitle")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("A reproducible research prototype combining cost-sensitive learning, calibration, drift detection, out-of-distribution screening, explainability and human review")

doc.add_paragraph().paragraph_format.space_after = Pt(24)
meta = doc.add_table(rows=4, cols=2)
set_table_widths(meta, [1.55, 4.95])
meta_data = [
    ("Author", "Akshith Moharampudi"),
    ("Affiliation", "Independent research portfolio; MComp Computer Science, Middlesex University London"),
    ("Project", "github.com/akshith2001/trustlens-ai"),
    ("Version", "Research prototype v0.8.0 | 14 December 2026"),
]
for i, (label, value) in enumerate(meta_data):
    meta.cell(i, 0).text = label
    meta.cell(i, 1).text = value
    shade(meta.cell(i, 0), PALE)
    for run in meta.cell(i, 0).paragraphs[0].runs:
        set_font(run, bold=True, color=NAVY)
    for run in meta.cell(i, 1).paragraphs[0].runs:
        set_font(run)

doc.add_paragraph().paragraph_format.space_after = Pt(18)
add_callout(doc, "Scope statement.", "This is an educational research prototype. It must not be used to make real lending, employment, legal, medical, insurance or eligibility decisions.", LIGHT)

doc.add_page_break()

add_heading(doc, "Abstract", 1)
add_para(doc, "Machine-learning systems can appear confident even when their probabilities are poorly calibrated, the input population has shifted, or an individual record lies outside the model's supported region. TrustLens AI investigates whether a layered, human-governed auditing architecture can expose these reliability failures more effectively than a prediction score alone. The case study uses the 1,000-record UCI South German Credit dataset and follows a locked development/test protocol. Candidate models were compared using stratified cross-validation, asymmetric error costs, class-specific metrics and calibration quality. The selected configuration was a cost-sensitive random forest with sigmoid calibration, two excluded sensitive or ambiguous fields, and a development-selected decision threshold of 0.20. On the one-time 200-record test partition, the model achieved 0.656 balanced accuracy, 0.833 higher-risk recall and 0.407 precision, with a weighted error cost of 123 versus 300 for a majority-class baseline. Post-hoc Wilson intervals and error-slice diagnostics quantify uncertainty and show that failures are unevenly distributed across recorded feature groups. The system also implements population drift detection, individual out-of-distribution screening, exploratory subgroup diagnostics, local sensitivity explanations and explicit pause/review rules. The project then tests its headline research question directly in three studies of human-review routing, two of them preregistered. Blending threshold margin, out-of-distribution and model-disagreement signals into one routing score caught fewer errors than confidence alone in 6 of 9 settings, and never more. A preregistered confirmation on unseen data showed that this depends on the model: confidence is the better routing signal for flexible models, but a learned combination beat it for logistic regression. A preregistered capacity study confirmed that the value of extra signals falls steadily as model capacity rises: a learned router beat confidence in 8 of 9 cells for depth-1 forests and in none for unrestricted forests. A fourth preregistered study replicated this for gradient boosting, identified a calibration-only misfit measure that predicts the effect, and showed that an adaptive routing policy is never worse than confidence. Across all studies, sending out-of-distribution records to review first consistently caught fewer errors. The governance layers provide useful audit evidence, but the historical dataset, low precision, subgroup uncertainty and lack of human-subject evidence prevent operational claims. The project therefore contributes a reproducible prototype, an honest test of its own hypothesis and a transparent account of its limits, rather than a deployable lending system.")

add_heading(doc, "Keywords", 2)
add_para(doc, "Responsible AI; machine-learning governance; probability calibration; cost-sensitive classification; drift detection; out-of-distribution detection; explainability; human-in-the-loop review.")

add_heading(doc, "1. Introduction", 1)
add_para(doc, "A classification score is not a complete decision. Its meaning depends on whether probabilities are calibrated, whether current inputs resemble the data used for development, whether errors have asymmetric consequences and whether escalation rules exist when reliability checks fail. These concerns are especially important in high-stakes domains, where an apparently precise output can conceal uncertainty, sampling limitations or unsupported generalisation.")
add_para(doc, "TrustLens AI was developed as a research portfolio project to study this gap between prediction and governance. It places a deterministic governance layer around a tabular classifier and treats monitoring, review and abstention as first-class outputs. The historical credit-risk task is deliberately framed as an educational case study, not as a present-day lending application.")
add_callout(doc, "Research question.", "Can a human-governed auditing layer combining cost-sensitive evaluation, calibration, drift detection, out-of-distribution screening and explainability identify unreliable machine-learning outputs more effectively than confidence scores alone?")

add_heading(doc, "1.1 Contributions", 2)
for item in (
    "A reproducible development protocol that isolates a stratified 20% final test set before model selection.",
    "Joint reporting of discrimination, calibration, asymmetric error cost and class-specific performance.",
    "Locked governance rules that give drift and individual out-of-distribution signals precedence over model confidence.",
    "Exploratory fairness, feature-ablation and explanation evidence with explicit limits on interpretation.",
    "A one-time final evaluation guard, automated tests, public documentation and an interactive research dashboard.",
    "Post-hoc confidence intervals and supported error-slice diagnostics that report uncertainty without retuning the locked model.",
    "A direct, partly preregistered test of whether governance signals route errors to human review better than confidence, with a negative primary result and a model-dependent refinement.",
    "A three-arm human-factors pilot with a documented fix for an answer leak, an offline survey and an aggregate-only analysis pipeline.",
):
    add_bullet(doc, item)

add_heading(doc, "2. Data and ethical framing", 1)
add_para(doc, "The case study uses the UCI South German Credit dataset, which contains 1,000 records and 20 input variables. The normalised target is 0 for lower risk and 1 for higher risk, with 700 and 300 records respectively. The source records were collected in 1973-1975; higher-risk cases were deliberately oversampled, and the transformation applied to credit amount is not fully documented. These properties materially restrict generalisation.")

data_tbl = doc.add_table(rows=1, cols=3)
data_tbl.style = "Table Grid"
for i, h in enumerate(("Data property", "Value", "Research implication")):
    data_tbl.cell(0, i).text = h
for row in (
    ("Records / predictors", "1,000 / 20", "Small sample; uncertainty must be reported"),
    ("Class distribution", "700 lower / 300 higher risk", "Class imbalance motivates class-specific metrics"),
    ("Collection period", "1973-1975", "Not representative of modern lending populations"),
    ("Sensitive coding", "Personal status and sex combined", "Gender fairness is not assessable"),
    ("Intended use", "Education and research", "No real applicant decisions"),
):
    cells = data_tbl.add_row().cells
    for i, value in enumerate(row):
        cells[i].text = value
set_repeat_table_header_and_style(data_tbl, [1.55, 1.55, 3.4])

add_para(doc, "The project excludes personal_status_sex because its combined encoding prevents a defensible gender interpretation, and excludes foreign_worker from prediction. Age is retained for the governed experiment but audited through broad age bands. Removal of selected features cannot establish fairness, and the available data do not capture all legally or socially relevant groups.")

add_heading(doc, "3. Methodology", 1)
add_heading(doc, "3.1 Experimental protocol", 2)
for item in (
    "Reserve a stratified 20% test partition before model development.",
    "Use stratified five-fold cross-validation on the remaining 80% for candidate comparison.",
    "Choose calibration, feature exclusions and threshold using development evidence only.",
    "Evaluate the locked configuration once on the untouched 200-record partition.",
    "Persist the final metrics to a protected JSON artifact that the evaluation script refuses to overwrite.",
):
    add_bullet(doc, item)

add_heading(doc, "3.2 Models and evaluation", 2)
add_para(doc, "The candidates were a majority-class baseline, logistic regression, cost-sensitive logistic regression, cost-sensitive random forest and cost-sensitive histogram gradient boosting. The principal metrics were balanced accuracy, higher-risk precision, recall and F1, together with Brier score, log loss and expected calibration error. A predefined experimental cost function assigned five units to a false negative and one unit to a false positive. This ratio explores asymmetric consequences; it is not presented as a stakeholder-approved valuation.")

model_tbl = doc.add_table(rows=1, cols=6)
model_tbl.style = "Table Grid"
for i, h in enumerate(("Development model", "Bal. acc.", "Precision", "Recall", "F1", "Cost")):
    model_tbl.cell(0, i).text = h
for row in (
    ("Logistic regression", "0.671", "0.595", "0.487", "0.533", "139.4"),
    ("Cost-sensitive logistic", "0.695", "0.448", "0.825", "0.580", "90.8"),
    ("Cost-sensitive random forest", "0.687", "0.425", "0.896", "0.576", "83.4"),
    ("Cost-sensitive gradient boosting", "0.699", "0.504", "0.692", "0.582", "107.0"),
):
    cells = model_tbl.add_row().cells
    for i, value in enumerate(row):
        cells[i].text = value
set_repeat_table_header_and_style(model_tbl, [2.25, .85, .85, .75, .75, 1.05])
add_para(doc, "Table 1. Five-fold development-set comparison. Values are means across folds; the final model was selected by considering recall, asymmetric cost, calibration and governance requirements together rather than maximising one metric.", italic=True, after=10)

add_heading(doc, "3.3 Calibration and threshold", 2)
add_para(doc, "The governed random forest uses sigmoid probability calibration with three internal folds. On development data, calibration reduced Brier score from 0.239 to 0.163 and expected calibration error from 0.267 to 0.032. A threshold of 0.20 was selected to target high recall under the predefined five-to-one error-cost ratio. Records above the threshold require human review; near-threshold cases are also escalated.")

add_heading(doc, "3.4 Reliability and governance layers", 2)
gov_tbl = doc.add_table(rows=1, cols=3)
gov_tbl.style = "Table Grid"
for i, h in enumerate(("Signal", "Locked condition", "System response")):
    gov_tbl.cell(0, i).text = h
for row in (
    ("Population drift", "Adversarial AUC >= 0.70", "Pause system and investigate"),
    ("Individual OOD", "Record flagged outside support", "Pause for human review"),
    ("Threshold uncertainty", "Probability within +/-0.05", "Human review required"),
    ("Higher-risk warning", "Probability >= 0.20", "Human review required"),
    ("No trigger", "All checks pass", "Continue monitoring and log evidence"),
):
    cells = gov_tbl.add_row().cells
    for i, value in enumerate(row):
        cells[i].text = value
set_repeat_table_header_and_style(gov_tbl, [1.55, 2.35, 2.6])
add_para(doc, "Population drift takes precedence over record-level signals, and OOD status takes precedence over predicted probability. A confident-looking score therefore cannot override a detected reliability failure.")

add_heading(doc, "4. Results", 1)
add_heading(doc, "4.1 Locked final evaluation", 2)
add_para(doc, "The selected restricted cost-sensitive random forest was evaluated once on 200 held-out records: 140 lower-risk and 60 higher-risk examples. The decision threshold remained fixed at 0.20.")

res_tbl = doc.add_table(rows=1, cols=4)
res_tbl.style = "Table Grid"
for i, h in enumerate(("Metric", "Result", "Confusion count", "Result")):
    res_tbl.cell(0, i).text = h
for row in (
    ("Accuracy", "0.585", "True negatives", "67"),
    ("Balanced accuracy", "0.656", "False positives", "73"),
    ("Higher-risk precision", "0.407", "False negatives", "10"),
    ("Higher-risk recall", "0.833", "True positives", "50"),
    ("Higher-risk F1", "0.546", "Weighted error cost", "123"),
    ("Brier score", "0.173", "Expected calibration error", "0.070"),
):
    cells = res_tbl.add_row().cells
    for i, value in enumerate(row):
        cells[i].text = value
set_repeat_table_header_and_style(res_tbl, [1.75, 1.0, 2.5, 1.25])

if FIGURE.exists():
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIGURE), width=Inches(5.8))
    add_para(doc, "Figure 1. Locked final-test summary generated from results/final_test_metrics.json.", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)

add_para(doc, "The majority-class baseline produced 60 false negatives and a weighted error cost of 300. TrustLens reduced this predefined cost by 59%, but generated 73 false positives and a precision of 0.407. These outcomes support the choice to treat the output as a warning for review rather than an automated decision.")

add_heading(doc, "4.2 Statistical uncertainty", 2)
add_para(doc, "Point estimates from a 200-record holdout must not be treated as exact population performance. Two-sided 95% Wilson score intervals were calculated post hoc from the locked confusion matrix. They were not used to select, tune or change the model.")
unc_tbl = doc.add_table(rows=1, cols=3)
unc_tbl.style = "Table Grid"
for i, h in enumerate(("Metric", "Estimate", "95% confidence interval")):
    unc_tbl.cell(0, i).text = h
for row in (
    ("Higher-risk recall", "0.833", "0.720-0.907"),
    ("Higher-risk precision", "0.407", "0.324-0.495"),
    ("Lower-risk specificity", "0.479", "0.398-0.561"),
):
    cells = unc_tbl.add_row().cells
    for i, value in enumerate(row):
        cells[i].text = value
set_repeat_table_header_and_style(unc_tbl, [2.4, 1.4, 2.7])

add_heading(doc, "4.3 Generalisation gap", 2)
add_para(doc, "Performance weakened between development and the locked test set. Higher-risk recall fell from 0.879 to 0.833, balanced accuracy from 0.698 to 0.656, and expected calibration error rose from 0.032 to 0.070. The project reports this gap as evidence of sampling uncertainty and does not retune against the final partition.")

add_heading(doc, "4.4 Post-hoc error analysis", 2)
add_para(doc, "Descriptive slice analysis was performed after the final evaluation. A slice was reported only when it contained at least ten records from the class relevant to the error rate. The highest observed false-negative rate was associated with checking_account_status=4 (8/11, 0.727), while the highest false-positive rate was associated with checking_account_status=1 (30/32, 0.938). Elevated rates also appeared in several property, job, credit-history, housing, purpose, age and duration slices.")
add_para(doc, "The findings indicate uneven reliability and reinforce the need for human review. They do not establish causation, unfairness or present-day behaviour: the data are historical, individual slices remain small and many comparisons were inspected. The findings were not used to retune the locked model.")

add_heading(doc, "4.5 Drift, OOD and review-budget experiments", 2)
rob_tbl = doc.add_table(rows=1, cols=3)
rob_tbl.style = "Table Grid"
for i, h in enumerate(("Experiment", "Observed result", "Interpretation")):
    rob_tbl.cell(0, i).text = h
for row in (
    ("Random-holdout drift", "AUC 0.485", "No material distinguishability detected"),
    ("Controlled synthetic shift", "AUC 0.779", "Pause threshold correctly triggered"),
    ("Normal-holdout OOD", "7.5% flagged", "False-alert burden remains material"),
    ("Synthetic extreme OOD", "74.0% flagged", "Detector responds to controlled extremes"),
    ("20% review budget", "23.0% errors captured", "25.8% potential cost reduction if corrected"),
):
    cells = rob_tbl.add_row().cells
    for i, value in enumerate(row):
        cells[i].text = value
set_repeat_table_header_and_style(rob_tbl, [1.8, 1.55, 3.15])
add_para(doc, "The shifted and extreme samples are synthetic evaluation fixtures rather than deployment events. They verify code paths and governance responses but do not establish real-world monitoring performance.")

add_heading(doc, "4.6 Explainability and subgroup diagnostics", 2)
add_para(doc, "Permutation importance ranked checking-account status as the most influential feature in the development experiment, followed by duration, savings and purpose. Local explanations use controlled feature perturbations to show sensitivity around one record. These methods describe predictive dependence, not causation, valid recourse or financial advice.")
add_para(doc, "Age-band and recorded foreign-worker-code diagnostics report group size, observed warning rate, recall and false-positive rate with Wilson confidence intervals. Small groups produced wide intervals; the source coding prevents a defensible gender analysis. The results are therefore exploratory audit evidence, not proof of fairness or discrimination.")

add_heading(doc, "4.7 Independent credit-domain reference validation", 2)
add_para(doc, "Deterministic five-fold validation on the independent, CC0-licensed FICO HELOC cleaned dataset (OpenML 45554; 9,871 records, 23 features) gave balanced accuracy of 0.730 for logistic regression and 0.731 for random forest, with ROC AUC of 0.800 and 0.801. The source metadata does not document a collection period, so this is reference validation, not temporal or contemporary validation.")

add_heading(doc, "4.8 Does governance routing beat confidence alone?", 2)
add_para(doc, "The research question asks whether governance signals identify unreliable outputs better than confidence scores alone. Section 4.5 used confidence only. The following studies compare routing scores directly. At a fixed review budget, each routing score decides which records a reviewer sees, and the outcome is the share of all model errors sent to review. Each study used three datasets, three conditions (in-distribution, covariate shift and measurement noise) and ten repeated splits. A sigmoid-calibrated random forest was the primary model unless stated otherwise.")

if ROUTING:
    add_heading(doc, "Study 1: primary routing experiment", 3)
    tally = {"better": 0, "worse": 0, "no clear difference": 0}
    for result in ROUTING["results"]:
        low, high = result["comparisons_vs_confidence_only"]["governance_composite"]["error_capture_difference_ci95"]
        tally["better" if low > 0 else "worse" if high < 0 else "no clear difference"] += 1
    add_para(doc, f"An equal-weight composite of threshold margin, Isolation Forest out-of-distribution score and the disagreement of three model families was compared with confidence-only review. Its design was fixed before results were inspected. Across {sum(tally.values())} dataset-condition cells, the composite captured clearly fewer errors than confidence in {tally['worse']}, showed no clear difference in {tally['no clear difference']} and was clearly better in {tally['better']} (95% paired bootstrap intervals).")
    r_tbl = doc.add_table(rows=1, cols=5)
    r_tbl.style = "Table Grid"
    for i, h in enumerate(("Dataset", "Condition", "Confidence", "Composite", "Oracle")):
        r_tbl.cell(0, i).text = h
    for result in ROUTING["results"]:
        sc = result["scores"]
        cells = r_tbl.add_row().cells
        for i, value in enumerate((
            result["dataset"].replace("_", " "),
            result["condition"].replace("_", " "),
            f"{sc['confidence_only']['error_capture_20pct_mean']:.3f}",
            f"{sc['governance_composite']['error_capture_20pct_mean']:.3f}",
            f"{sc['oracle']['error_capture_20pct_mean']:.3f}",
        )):
            cells[i].text = value
    set_repeat_table_header_and_style(r_tbl, [1.9, 1.5, 1.05, 1.05, 1.0])
    add_para(doc, "Table 2. Share of model errors sent to review at a 20% budget. Random review would capture about 0.20.", italic=True, after=10)
    if ROUTING_FIGURE.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(ROUTING_FIGURE), width=Inches(6.3))
        add_para(doc, "Figure 2. Errors routed to review by budget, averaged across datasets.", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    add_para(doc, "Exploratory follow-ups, added after the primary result and labelled as such, found that a router learned on the calibration split matched confidence but never beat it, and that an OOD-first gate mirroring the governance rule order caught fewer errors in 7 of 9 cells. A sensitivity analysis showed that imperfect reviewers reduce the benefit of review but cannot change which router is best, because every router sends the same number of records.")

if CONFIRMATION:
    add_heading(doc, "Study 2: preregistered confirmation on unseen data", 3)
    add_para(doc, "Four hypotheses, three unseen datasets (two synthetic and the real handwritten-digits data), three primary models and the decision rules were committed to version control before the run. Under the preregistered rules no hypothesis was confirmed as stated, but the results split cleanly by primary model (Table 3).")
    eligible = [c for c in CONFIRMATION["cells"] if c["eligible"]]
    c_tbl = doc.add_table(rows=1, cols=4)
    c_tbl.style = "Table Grid"
    for i, h in enumerate(("Primary model", "Composite", "OOD-first gate", "Learned router")):
        c_tbl.cell(0, i).text = h
    names = {"calibrated_forest": "Calibrated random forest", "logistic": "Logistic regression", "uncalibrated_boosting": "Gradient boosting"}
    for model in ("calibrated_forest", "uncalibrated_boosting", "logistic"):
        group = [c for c in eligible if c["primary_model"] == model]
        row = [names[model]]
        for router in ("governance_composite", "ood_gate_then_confidence", "learned_router"):
            verdicts = [c[router]["verdict"] for c in group]
            row.append(f"{verdicts.count('worse')} worse / {verdicts.count('better')} better of {len(group)}")
        cells = c_tbl.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value
    set_repeat_table_header_and_style(c_tbl, [1.9, 1.55, 1.55, 1.5])
    add_para(doc, "Table 3. Eligible cells in which each router was clearly worse or clearly better than confidence (95% interval across repeats).", italic=True, after=10)
    add_para(doc, "For flexible models, confidence remained the best routing signal. For logistic regression, which is misspecified on the nonlinear and digits tasks, a learned router beat confidence in most cells. When a model fits the data poorly its confidence is a weaker error signal, and disagreement with more flexible models carries information that confidence misses. This interpretation was formed after the run.")

if CAPACITY:
    add_heading(doc, "Study 3: preregistered capacity test", 3)
    d = CAPACITY["decisions"]
    add_para(doc, "The model-dependent interpretation from Study 2 was then tested directly. A calibrated random forest was run at maximum depths of 1, 2, 4, 8 and unlimited on two unseen synthetic datasets and the digits data, with new seeds. The hypotheses and decision rules were again committed before the run.")
    k_tbl = doc.add_table(rows=1, cols=3)
    k_tbl.style = "Table Grid"
    for i, h in enumerate(("Hypothesis", "Evidence", "Result")):
        k_tbl.cell(0, i).text = h
    evidence = {
        "C1": f"Negative trend in {d['C1']['negative_rho_groups']} of {d['C1']['valid_groups']} groups (sign test p = {d['C1']['sign_test_p']:.3f})",
        "C2": f"Spearman rho = {d['C2']['spearman_rho']:+.2f} (permutation p = {d['C2']['permutation_p']:.2f})",
        "C3": f"Better in {d['C3']['cells_above_zero']} of {d['C3']['eligible_cells']} depth-1 cells",
        "C4": f"Better in {d['C4']['cells_above_zero']} of {d['C4']['eligible_cells']} unlimited-depth cells",
    }
    for key, text in CAPACITY["hypotheses"].items():
        cells = k_tbl.add_row().cells
        cells[0].text = f"{key}. {text}"
        cells[1].text = evidence[key]
        cells[2].text = "Confirmed" if d[key]["confirmed"] else "Not confirmed"
    set_repeat_table_header_and_style(k_tbl, [2.6, 2.6, 1.3])
    add_para(doc, "Table 4. Preregistered capacity-study verdicts.", italic=True, after=10)
    if CAPACITY_FIGURE.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(CAPACITY_FIGURE), width=Inches(6.3))
        add_para(doc, "Figure 3. Gain of the learned router over confidence-only review by forest depth, with 95% intervals across repeats.", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)
    add_para(doc, "The benefit of extra reliability signals fell steadily as capacity rose, and at unlimited depth the learned router never beat confidence and was clearly worse in two cells. The hypothesis that used raw balanced accuracy as the measure of fit was not confirmed. An exploratory check suggests why: accuracy mixes task difficulty with model fit, and on digits logistic regression is accurate yet still gains the most. Structural capacity relative to the task, not accuracy, appears to be what matters.")

if GENERALISATION:
    add_heading(doc, "Study 4: preregistered generalisation and adaptive policy", 3)
    g = GENERALISATION["decisions"]
    add_para(doc, "A fourth study tested a second model family (a gradient-boosting capacity ladder), a new measure of fit, and a routing policy. The misfit gap is the primary model's Brier score on the calibration split minus the best Brier score among three fixed reference models. The adaptive router uses only the calibration split, halved, to decide whether the learned router or confidence ranking routes more errors, and then applies the winner to the test split.")
    g_tbl = doc.add_table(rows=1, cols=3)
    g_tbl.style = "Table Grid"
    for i, h in enumerate(("Hypothesis", "Evidence", "Result")):
        g_tbl.cell(0, i).text = h
    evidence = {
        "G1": f"Negative trend in {g['G1']['negative_rho_groups']} of {g['G1']['valid_groups']} groups (sign test p = {g['G1']['sign_test_p']:.3f})",
        "G2": f"Spearman rho = {g['G2']['spearman_rho']:+.2f} (permutation p = {g['G2']['permutation_p']:.4f}); positive in every dataset",
        "G3": f"Clearly worse in {g['G3']['worse_cells']} of {g['G3']['eligible_cells']} cells",
        "G4": f"Clearly better in {g['G4']['better_cells']} of {g['G4']['eligible_cells']} cells (bar: 25%)",
    }
    for key, text in GENERALISATION["hypotheses"].items():
        cells = g_tbl.add_row().cells
        cells[0].text = f"{key}. {text}"
        cells[1].text = evidence[key]
        cells[2].text = "Confirmed" if g[key]["confirmed"] else "Not confirmed"
    set_repeat_table_header_and_style(g_tbl, [2.4, 2.8, 1.3])
    add_para(doc, "Table 5. Preregistered generalisation-study verdicts. A credit-domain hypothesis on FICO HELOC data (G5) runs in continuous integration and is reported separately.", italic=True, after=10)
    add_para(doc, "The adaptive router kept 12 of the learned router's 13 clear wins and none of its 7 clear losses. G4 was missed because most cells use flexible models, where no gain is available. Taken together, the studies support a capacity-aware routing policy that can be selected from calibration data alone.")

add_heading(doc, "5. Discussion", 1)
add_heading(doc, "5.1 What the prototype demonstrates", 2)
add_para(doc, "The routing studies give the clearest answer to the research question. Governance signals do not, in general, find errors better than calibrated confidence. Out-of-distribution and disagreement scores measure how unusual a record is, not how likely the model is to be wrong. Their value depends on how well the primary model fits the data. The most robust result is that individual out-of-distribution flags should not consume the review budget. If they are kept, they need a separate justification, such as accountability for unsupported inputs, and separate review capacity. The locked governance rules were not changed, because doing so would require new development evidence.")
add_para(doc, "TrustLens demonstrates that reliability governance can be implemented as executable, testable policy rather than as narrative documentation alone. Calibration changes how probabilities should be interpreted; drift and OOD signals can interrupt otherwise confident predictions; and a review budget makes the operational cost of human oversight visible. The locked test protocol also exposes a generalisation gap that would have been hidden by reporting development results only.")

add_heading(doc, "5.2 What the prototype does not demonstrate", 2)
for item in (
    "It does not establish suitability for modern lending populations or any other real decision domain.",
    "It does not prove that the five-to-one error-cost ratio represents affected stakeholders.",
    "It does not establish fairness, causation, recourse quality or reviewer effectiveness.",
    "It does not validate drift or OOD monitoring under live deployment conditions.",
    "It does not remove the substantial false-positive burden created by the high-recall threshold.",
):
    add_bullet(doc, item)

add_heading(doc, "5.3 Relevance to doctoral research", 2)
add_para(doc, "The project motivates research on governance-aware model selection: choosing models not only for predictive performance but also for calibration, abstention quality, monitoring reliability, subgroup uncertainty and the practical limits of human review. The routing studies sharpen this into a specific question: when does a model's own confidence stop being a sufficient guide to where human attention is needed, and which additional signals recover what it misses? This is especially relevant to regulated settings, which often prefer simple, interpretable models. A doctoral extension could examine these questions on contemporary, multi-institutional data with stakeholder-defined error costs, prospective evaluation and real reviewers.")

add_heading(doc, "6. Limitations and threats to validity", 1)
limits = (
    ("External validity", "The dataset is historical, small and non-representative; no external cohort is available."),
    ("Construct validity", "The binary target and asymmetric cost function simplify a socially complex decision process."),
    ("Statistical uncertainty", "The 200-record final test produces wide confidence intervals and limits precision."),
    ("Multiple slice inspection", "Ranked error slices are descriptive and may surface unstable chance patterns."),
    ("Fairness measurement", "Gender is not assessable, relevant attributes may be missing, and parity metrics cannot establish justice or non-discrimination."),
    ("Monitoring validity", "Synthetic shifts and extremes test implementation behaviour rather than deployment reliability."),
    ("Human factors", "Routing analyses assume reviewers recognise routed errors; a sensitivity analysis varies this, but no reviewer study has yet been run. The pilot materials are ready, and an answer leak in the contract arm was fixed before any data collection."),
    ("Routing evidence", "Routing studies use mostly synthetic data plus packaged real datasets. Credit-domain routing tests, including a preregistered hypothesis on FICO HELOC data, run in continuous integration and are reported from their first run."),
)
lim_tbl = doc.add_table(rows=1, cols=2)
lim_tbl.style = "Table Grid"
lim_tbl.cell(0, 0).text = "Threat"
lim_tbl.cell(0, 1).text = "Consequence"
for a, b in limits:
    cells = lim_tbl.add_row().cells
    cells[0].text = a
    cells[1].text = b
set_repeat_table_header_and_style(lim_tbl, [1.55, 4.95])

add_heading(doc, "7. Future research", 1)
for item in (
    "Repeat the protocol on a recent, independently collected dataset and report temporal and institutional transportability.",
    "Elicit error costs and review thresholds from affected stakeholders rather than fixing them solely as modelling choices.",
    "Test whether learned routing signals help constrained, interpretable models in real credit data, and give out-of-distribution flags separate review capacity in the next locked policy.",
    "Test drift and OOD detectors using realistic temporal, covariate and label shifts with delayed ground truth.",
    "Conduct a human-subject review study measuring error correction, automation bias, workload and explanation usefulness.",
    "Extend the architecture to a second modality, while preserving locked evaluation and governance precedence.",
):
    add_bullet(doc, item)

add_heading(doc, "8. Conclusion", 1)
add_para(doc, "TrustLens AI provides a reproducible demonstration of human-governed machine learning in which calibrated probabilities, population drift, individual support, explanation evidence and escalation rules are evaluated together. The locked final test shows both value and limitation: high recall and lower predefined error cost were achieved, but precision remained low and the generalisation gap was material. Testing the headline research question directly produced a more specific answer than the project began with. Governance signals did not generally find errors better than calibrated confidence, but they did help when the model was constrained, and that benefit fell predictably as capacity rose. The correct conclusion is therefore not that the model is ready for use, but that responsible evaluation requires visible uncertainty, explicit pause conditions, reproducible and preregistered evidence, and honest boundaries around what the data can support.")

add_heading(doc, "References", 1)
refs = [
    "Geifman, Y. and El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. Advances in Neural Information Processing Systems 30.",
    "Liu, F. T., Ting, K. M. and Zhou, Z.-H. (2008). Isolation Forest. Proceedings of the 2008 IEEE International Conference on Data Mining, 413-422. https://doi.org/10.1109/ICDM.2008.17",
    "Mozannar, H. and Sontag, D. (2020). Consistent Estimators for Learning to Defer to an Expert. Proceedings of ICML 2020, PMLR 119.",
    "Nosek, B. A., Ebersole, C. R., DeHaven, A. C. and Mellor, D. T. (2018). The Preregistration Revolution. Proceedings of the National Academy of Sciences, 115(11), 2600-2606. https://doi.org/10.1073/pnas.1708274114",
    "Breiman, L. (2001). Random Forests. Machine Learning, 45, 5-32. https://doi.org/10.1023/A:1010933404324",
    "Dua, D. and Graff, C. (2019). UCI Machine Learning Repository: South German Credit. https://doi.org/10.24432/C5QG88",
    "Niculescu-Mizil, A. and Caruana, R. (2005). Predicting Good Probabilities with Supervised Learning. Proceedings of ICML 2005. https://doi.org/10.1145/1102351.1102430",
    "Platt, J. C. (1999). Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods. In Advances in Large Margin Classifiers.",
    "Ribeiro, M. T., Singh, S. and Guestrin, C. (2016). Why Should I Trust You? Explaining the Predictions of Any Classifier. Proceedings of KDD 2016. https://doi.org/10.1145/2939672.2939778",
    "Sculley, D. et al. (2015). Hidden Technical Debt in Machine Learning Systems. Advances in Neural Information Processing Systems 28.",
]
for ref in sorted(refs):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    p.add_run(ref)

add_heading(doc, "Reproducibility statement", 1)
add_para(doc, "Routing evidence is reproduced with trustlens-routing-experiment, trustlens-confirmation-study and trustlens-capacity-study. Preregistration documents are committed before their results in the repository history.")
add_para(doc, "The public repository contains the validated data loader, modelling and evaluation code, locked JSON results, uncertainty and error-analysis artifacts, figure-generation script, Streamlit dashboard, model card and an automated test suite. GitHub Actions executes the test suite on supported Python versions. Repository: https://github.com/akshith2001/trustlens-ai. Live dashboard: https://trustlens-governance-ai.streamlit.app/.")

doc.core_properties.title = "TrustLens AI: Human-Governed Machine Learning for Reliability-Aware Risk Classification"
doc.core_properties.subject = "Responsible AI research report"
doc.core_properties.author = "Akshith Moharampudi"
doc.core_properties.keywords = "responsible AI, machine learning governance, calibration, drift, OOD, explainability"
doc.save(DOCX_PATH)
print(DOCX_PATH)
