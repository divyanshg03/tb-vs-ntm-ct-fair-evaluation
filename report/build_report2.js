const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType, WidthType, ShadingType, BorderStyle, LevelFormat, VerticalAlign } = require("docx");

const TEAL = "000000", INK = "000000", MUTED = "000000", LIGHT = "F2F2F2", ORANGE = "000000";  // all text black (user request)
const FONT = "Calibri", HEAD = "Cambria", SZ = 19;
const W = 9746;

const run = (t, o = {}) => new TextRun({ text: t, font: FONT, size: SZ, color: INK, ...o });
const para = (children, o = {}) => new Paragraph({ spacing: { after: 70, line: 250 }, ...o, children: Array.isArray(children) ? children : [run(children)] });
const h = (t) => new Paragraph({ spacing: { before: 110, after: 45 }, keepNext: true, children: [new TextRun({ text: t, font: HEAD, size: 23, bold: true, color: TEAL })] });
const bullet = (parts) => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 38, line: 245 }, children: parts });
const num = (parts) => new Paragraph({ numbering: { reference: "n", level: 0 }, spacing: { after: 34, line: 245 }, children: parts });
const B = (t) => run(t, { bold: true });
const caption = (t, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 50 }, ...o, children: [run(t, { size: 16, color: MUTED, italics: true })] });

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
const margins = { top: 14, bottom: 14, left: 90, right: 90 };
// one table cell; text is a string or a list of [text, options] pieces
const cell = (t, w, o = {}) => new TableCell({
  width: { size: w, type: WidthType.DXA }, borders, verticalAlign: VerticalAlign.CENTER, margins,
  shading: o.fill ? { type: ShadingType.CLEAR, fill: o.fill, color: "auto" } : undefined,
  children: [new Paragraph({ alignment: o.align || AlignmentType.LEFT, spacing: { after: 0, line: 228 },
    children: (Array.isArray(t) ? t : [[t, {}]]).map(([s, so]) => run(s, { size: 17, bold: !!o.bold, color: o.color || INK, italics: !!o.italics, ...so })) })],
});
const groupRow = (t) => new TableRow({ children: [new TableCell({ width: { size: W, type: WidthType.DXA }, columnSpan: 3, borders, margins, shading: { type: ShadingType.CLEAR, fill: "EDEDED", color: "auto" }, children: [new Paragraph({ spacing: { after: 0 }, children: [run(t, { size: 16, italics: true, color: MUTED })] })] })] });
const head = { bold: true, fill: "D9D9D9", color: "000000" };

// ---- Table 1: the reference paper and this project side by side
const cmpCols = [1700, 3800, 4246];
const cmp = [
  ["Patients", "1,407 at one hospital (2019 to 2024); test: 105 patients from a second hospital", "1,078 from one scanner of a public dataset: 671 earlier ones to build, 371 later ones to test"],
  ["What the computer reads", "2,264 hand-made texture and shape measures of the whole lung (radiomics)", "The image itself: a ResNet-18 network learns from about 520 small lung squares per patient"],
  ["Lung outline", "Commercial tool, corrected by radiologists", "Free software (TotalSegmentator), fully automatic"],
  ["Model", "85 measures kept (correlation + LASSO); logistic regression after Yeo-Johnson + LDA, best of 5 classical models", "Network score + logistic regression on the clinical data, equal weights; 16 boosting and tree ensembles tried, none better"],
  ["Clinical data", "Not in the model (age and sex only compared)", "Age, sex and 12 symptoms in the model"],
  ["Scan dates", "Not reported for each disease (one scanner type per hospital)", "Measured (date alone: AUC 0.80) and controlled: training and scoring within the same month"],
  ["Test", "Random 70/30 split, then the outside hospital (105 patients, 32 NTM)", "371 later patients (77 NTM), plan written first; 127 of them were also in our first test"],
];
const cmpTable = new Table({
  width: { size: W, type: WidthType.DXA }, columnWidths: cmpCols,
  rows: [
    new TableRow({ tableHeader: true, children: ["", "Reference paper (Zheng et al., 2026)", "This project"].map((t, i) => cell(t, cmpCols[i], head)) }),
    ...cmp.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, cmpCols[i], { fill: ri % 2 ? "F7F7F7" : undefined, bold: i === 0 })) })),
    new TableRow({ cantSplit: true, children: [
      cell("Result: AUC (95% range)", cmpCols[0], { bold: true, fill: LIGHT }),
      cell([["0.823", { bold: true, color: ORANGE }], [" (0.72 to 0.92), image only, ordinary AUC, outside hospital", {}]], cmpCols[1], { fill: LIGHT }),
      cell([["Preliminary: ", { bold: true }], ["0.766", { bold: true, color: ORANGE }], [" (0.66 to 0.86) image + clinical, 0.726 image only; same-month AUC (ordinary AUC 0.70)", {}]], cmpCols[2], { fill: LIGHT }),
    ] }),
  ],
});

// ---- Table 2: which ideas already have papers
const ideaCols = [2650, 3600, 3496];
const Y = (t) => [t, { bold: true, color: TEAL }], N = (t) => [t, { bold: true, color: ORANGE }], P = (t) => [t, {}];
const ideas = [
  ["Texture measures (radiomics) + classical models", [Y("Yes: "), P("Zheng et al., 2026 (0.823, outside hospital); Li et al., 2025 (0.77)")], [P("Its recipe tried in round 1 (below); not our main method")]],
  ["Deep network on the CT image", [Y("Yes: "), P("Wang et al., 2021, 3D network (0.78, outside hospital); our dataset’s own paper, 2025 (0.61 to 0.71)")], [P("2D lung squares, whole slices and attention, trained so the date cannot help")]],
  ["Image + clinical data", [Y("Yes, with blood tests: "), P("Li et al., 2025 (age, IL-6 and two texture measures: 0.86)")], [P("Age, sex and 12 symptoms (no blood tests); the gain of the image measured on a locked test")]],
  ["Comparing many models", [Y("Yes: "), P("4 to 6 classical models per paper (Zheng: 5)")], [P("16 ensembles, boosting chains included, chosen by a rule written in advance")]],
  ["Scan-date shortcut measured and removed", [N("Not found "), P("in the papers we read")], [N("New: "), P("date alone scores 0.80; same-month score")]],
  ["Later patients as test; plan written in advance", [Y("Later patients: yes, "), P("Li et al., 2025 (59). "), N("Written plan: not found")], [N("New: "), P("plan and selection rule fixed first")]],
];
const ideaTable = new Table({
  width: { size: W, type: WidthType.DXA }, columnWidths: ideaCols,
  rows: [
    new TableRow({ tableHeader: true, children: ["Idea", "Published before?", "This project"].map((t, i) => cell(t, ideaCols[i], head)) }),
    ...ideas.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, ideaCols[i], { fill: ri % 2 ? "F7F7F7" : undefined, bold: i === 0 })) })),
  ],
});

// ---- Table 3: the two locked tests
const resCols = [4700, 1500, 3546];
const rows = [
  ["Model (GE scanner)", "Pooled AUC", "Within-month AUC (95% interval)"],
  ["GROUP", "First locked test, 22 November: 127 patients scanned from September 2018; models trained on 279 earlier patients"],
  ["Image program (squares, ResNet-18)", "0.72", "0.75 (0.63 to 0.85)"],
  ["Age, sex and 12 symptoms", "0.71", "0.70 (0.57 to 0.81)"],
  ["Image + age, sex, symptoms", "0.74", "0.75 (0.64 to 0.86)"],
  ["GROUP", "Second locked test, 1 December: all 371 patients scanned from September 2018 (the 127 included); models trained on 671 earlier patients"],
  ["Image program (squares, ResNet-18, two training runs)", "0.67", "0.73 (0.63 to 0.81)"],
  ["Age, sex and 12 symptoms", "0.64", "0.71 (0.61 to 0.80)"],
  ["Image + age, sex, symptoms", "0.70", "0.77 (0.66 to 0.86)"],
];
const table = new Table({
  width: { size: W, type: WidthType.DXA }, columnWidths: resCols,
  rows: rows.map((r, ri) => r[0] === "GROUP" ? groupRow(r[1])
    : new TableRow({ tableHeader: ri === 0, cantSplit: true, children: r.map((t, i) => cell(t, resCols[i], { ...(ri === 0 ? head : { fill: ri % 2 ? undefined : "F7F7F7", bold: i === 2 }), align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER })) })),
});

const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const summary = new Table({
  width: { size: W, type: WidthType.DXA }, columnWidths: [W],
  rows: [new TableRow({ children: [new TableCell({
    width: { size: W, type: WidthType.DXA }, shading: { type: ShadingType.CLEAR, fill: LIGHT, color: "auto" },
    borders: { top: none, bottom: none, left: none, right: none }, margins: { top: 80, bottom: 80, left: 160, right: 160 },
    children: [new Paragraph({ spacing: { after: 0, line: 250 }, children: [
      B("In short. "),
      run("We built a pipeline that reads a chest CT scan and decides between tuberculosis (TB) and its look-alike, NTM lung disease. Unlike the reference paper (Zheng et al., 2026: hand-made texture measures, AUC 0.823 at an outside hospital; 0.5 = guessing, 1.0 = perfect), our program learns from the image itself, adds age, sex and symptoms, and is scored so that a hidden shortcut cannot help: in this dataset "),
      B("the scan date alone predicts the disease (AUC 0.80)"), run(", so each NTM patient is compared only with TB patients scanned in the same month. On "), B("371 later patients"), run(" kept locked until the end, the preliminary result is "), B("0.766 (0.66 to 0.86) for image + clinical data"),
      run(" (image alone 0.73, clinical alone 0.71); the image adds "), B("+0.055 (+0.006 to +0.109)"), run(". Sixteen ensembles, boosting included, did not raise the level."),
    ] })],
  })] })],
});

const fig = fs.readFileSync("fig_report_main.png");
const doc = new Document({
  creator: "BTP project", title: "TB vs NTM on chest CT: progress report",
  styles: { default: { document: { run: { font: FONT, size: SZ } } } },
  numbering: { config: [
    { reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 300, hanging: 200 } } } }] },
    { reference: "n", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 320, hanging: 260 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 850, bottom: 760, left: 1080, right: 1080 } } },
    children: [
      new Paragraph({ spacing: { after: 20 }, children: [new TextRun({ text: "Telling TB from NTM Lung Disease on Chest CT", font: HEAD, size: 38, bold: true, color: TEAL })] }),
      new Paragraph({ spacing: { after: 90 }, children: [new TextRun({ text: "B.Tech project progress report  ·  2 December 2026", font: FONT, size: 19, color: MUTED })] }),
      summary,

      h("1. The task, what is already published, and what is new here"),
      para([run("TB and NTM lung disease look almost the same on CT, yet need different drugs, and a lab culture takes 2 to 6 weeks. Table 1 sets our work against the reference paper; Table 2 shows which of our ideas already have papers. None of the six studies we read in full reports the scan dates of the two diseases.")]),
      cmpTable,
      caption("Table 1. The reference paper and this project side by side. The two results come from different patients and ways of scoring and are not a ranking.", { spacing: { before: 30, after: 60 } }),
      ideaTable,
      caption("Table 2. Which ideas already have papers. “Not found” means not reported in the papers we read.", { spacing: { before: 30, after: 50 } }),
      bullet([B("The paper’s recipe on our data. "), run("In round 1 we applied its selection and model steps (correlation + LASSO, Yeo-Johnson, LDA, the same 5 models) to network features of 324 mixed-scanner patients: ordinary AUC 0.77 to 0.83, close to the paper, but scanner and date inflate that number.")]),
      bullet([B("Not a ranking. "), run("0.766 and 0.823 come from different patients, hospitals and ways of scoring, and the two ranges overlap. A fair head-to-head needs both methods on the same patients, scored the same way.")]),

      h("2. The scan-date shortcut and the fair score"),
      para([run("Scan date alone gives an AUC of 0.80 (Figure 1A; 0.81 over all 1,078 GE scans), all acquisition fields together 0.82, more than any image program. The fair measure is the "), B("within-month AUC"), run(": each NTM patient is compared only with TB patients scanned in the same month, so the calendar cannot help (a calendar-only score gets exactly 0.50; scan settings fall to 0.55). Every network is also trained so that both diseases count equally inside each month.")]),

      h("3. Results on the two locked tests"),
      para([run("The data are split once by date and frozen; each test was opened once, after the models and their combination had been written down. Results are patient-level (36 NTM patients from months without TB scans cannot be scored). The second test includes the first test’s 127 patients; on the 244 new ones the scores are 0.63 (image), 0.56 (clinical) and 0.77 (both), from only 43 same-month comparisons.")]),
      table,
      para([run("Adding the image to age, sex and symptoms gained +0.055 on both tests; on the second, larger test the interval is above zero ("), B("+0.006 to +0.109"), run(", p = 0.03). The image alone is about as good as the clinical data (+0.015, −0.073 to +0.105). Found afterwards: the public archive stores 9 scans twice, once as NTM and once as TB (with different clinical records); without the 10 such test patients the scores are 0.70, 0.72 and 0.76 (gain +0.060, +0.001 to +0.121).")], { spacing: { before: 60, after: 70, line: 250 } }),
      new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { after: 10 }, children: [new ImageRun({ type: "png", data: fig, transformation: { width: 540, height: 252 }, altText: { title: "Calendar shortcut and fair scores", description: "Left: GE scanner scans per month, NTM above the line and TB below; 97 percent of TB scans fall between November 2017 and December 2018. Right: pooled and within-month AUC for five models; within-month scores are 0.55 to 0.72.", name: "main-figure" } })] }),
      caption("Figure 1. A: NTM (orange, up) and TB (teal, down) scans per month; the shaded 14 months hold 811 of 835 TB scans but only 97 of 243 NTM scans. B: score if the date may help (grey) against the fair within-month score (teal, with 95% interval)."),

      h("4. Round 2: new programs and ensembles (671 development patients)"),
      new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 20, after: 8 }, children: [new ImageRun({ type: "png", data: fs.readFileSync("fig_report_round2.png"), transformation: { width: 570, height: 186 }, altText: { title: "Round 2: every new program and ensemble", description: "Within-month AUC with 95 percent intervals on 671 development patients: clinical 0.641, square program 0.648, slice program 0.675, attention program 0.642, XGBoost ensemble 0.687, boosting chain 0.699, clinical plus all three image programs 0.709, chosen clinical plus square program 0.695", name: "round2-figure" } })] }),
      caption("Figure 2. Fair score of every round-2 program and ensemble, scored by cross-validation; the dotted line marks the chosen combination. All intervals overlap."),
      bullet([B("Seeing the whole slice helped a little. "), run("A slice network that sees each slice with its neighbours (so it knows where in the chest the disease sits) was the best single image program (0.675 against 0.648 for squares; attention network 0.642), but on top of squares + clinical it added only +0.011 (−0.018 to +0.039), so the rule written in advance did not select it.")]),
      bullet([B("No ensemble beat a plain average. "), run("Sixteen fitted combiners, among them XGBoost and boosting chains (regression → random forest → CatBoost; decision tree → AdaBoost → gradient boosting → XGBoost), scored 0.64 to 0.70 with the image scores (plain average 0.695) and 0.57 to 0.65 on the clinical data alone (logistic regression 0.641): with 130 NTM patients and 14 mostly yes/no variables, trees learn noise.")]),

      h("5. What we learned and next steps"),
      bullet([B("The honest level is about 0.70 to 0.77, "), run("confirmed on two locked tests, and the image adds about +0.05 to the clinical data. All image programs score 0.64 to 0.68, so the limit is the data, not the network.")]),
      num([B("A second hospital: "), run("both locked tests are used, so a clean test needs new scans; remove the 9 duplicated scans before any retraining.")]),
      num([B("Head-to-head with the reference method: "), run("full radiomics with Yeo-Johnson + LDA on our split, scored by the same-month AUC (development data only).")]),
      num([B("Lesions: "), run("request the doctor-drawn lesion masks from the dataset authors or make them by machine (MEDPSeg), and test lesion-based training; add heat maps and calibration.")]),
    ],
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync("BTP_Progress_Report.docx", b); console.log("written"); });
