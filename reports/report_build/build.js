// Builds the AIML Lab-EL report (.docx) in the format of the RVCE Secure City report template.
// node build.js  ->  out/Uplift_Modelling_AIML_EL_Report.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  HeadingLevel, BorderStyle, ShadingType, Header, Footer, PageNumber, PageBreak, LevelFormat, TabStopType,
  TabStopPosition, VerticalAlign, TableLayoutType, LeaderType,
} = require("docx");

const HERE = __dirname;
const A = (f) => path.join(HERE, "assets", f);
const PROJ = "/Users/chiraanths/Desktop/lockin/aiml EL/uplift-project";
const R = (f) => path.join(PROJ, "reports", f);
const NAVY = "1F3864", BLUE = "2E74B5", HEAD_FILL = "D9E2F3", CAPTION = "555555";
const CONTENT_W = 9360; // DXA, Letter with 1" margins
const TOC_PAGES = fs.existsSync(path.join(HERE, "toc_pages.json")) ? JSON.parse(fs.readFileSync(path.join(HERE, "toc_pages.json"))) : {};

const TITLE = "Uplift Modelling for Targeted Marketing: Causal Machine Learning, Pre-registered Evaluation and a Campaign Planner";
const SHORT_TITLE = "Uplift Modelling for Targeted Marketing";
const STUDENTS = [["Chiraanth S", "1RV24CY011"], ["Chiranth Sudhakar", "1RV24CY012"], ["Meghashyam H Patil", "1RV24CY030"]];
const GUIDE = "Prof. Savitri Kulkarni";
const YEAR = "2026-2027";

// ------------------------------------------------------------------ inline markup: **bold**, *italic*
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const P = (text, opts = {}) => new Paragraph({
  alignment: opts.align ?? AlignmentType.JUSTIFIED,
  spacing: { after: opts.after ?? 120, before: opts.before ?? 0, line: 276 },
  keepNext: opts.keepNext,
  children: runs(text, { size: opts.size ?? 22, ...(opts.run || {}) }),
});
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const H2 = (text) => new Paragraph({ style: "Sub", children: [new TextRun(text)] });
const H3 = (text) => new Paragraph({ style: "Sub3", children: [new TextRun(text)] });
const B = (text, level = 0) => new Paragraph({
  numbering: { reference: "bullets", level }, spacing: { after: 60, line: 252 },
  alignment: AlignmentType.LEFT, children: runs(text, { size: 22 }),
});
const Caption = (text) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 200, before: 40 },
  children: [new TextRun({ text, italics: true, size: 20, color: CAPTION })],
});
const Formula = (text) => new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 120, before: 60 },
  children: [new TextRun({ text, font: "Cambria Math", size: 22 })],
});
const Break = () => new Paragraph({ children: [new PageBreak()] });
const Spacer = (pt = 12) => new Paragraph({ spacing: { after: pt * 20 }, children: [] });

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function Img(file, maxW = 600, maxH = 760) {
  const { w, h } = pngSize(file);
  let width = maxW, height = Math.round((h / w) * maxW);
  if (height > maxH) { height = maxH; width = Math.round((w / h) * maxH); }
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: fs.readFileSync(file), transformation: { width, height },
      altText: { title: path.basename(file), description: path.basename(file), name: path.basename(file) } })],
  });
}
const Figure = (file, caption, maxW, maxH) => [Img(file, maxW, maxH), Caption(caption)];

// ------------------------------------------------------------------ tables (template: grey 999999 borders, D9E2F3 header)
const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };
function cell(text, width, { header = false, align = AlignmentType.LEFT, fill } = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA }, borders, verticalAlign: VerticalAlign.CENTER,
    shading: header ? { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" } : fill ? { fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({
      alignment: header ? AlignmentType.CENTER : align, spacing: { after: 0, line: 240 },
      children: runs(String(text), { size: 19, bold: header || undefined }),
    })],
  });
}
function Tbl(headers, rows, widths, { numeric = [], highlight } = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const w = widths.map((x) => Math.round((x / total) * CONTENT_W));
  w[w.length - 1] += CONTENT_W - w.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: w, layout: TableLayoutType.FIXED,
    alignment: AlignmentType.CENTER,
    rows: [
      new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => cell(h, w[i], { header: true })) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, w[i], {
        align: numeric.includes(i) ? AlignmentType.RIGHT : AlignmentType.LEFT,
        fill: highlight && highlight(r, ri) ? "EAF4EE" : undefined,
      })) })),
    ],
  });
}
const TableTitle = (text) => new Paragraph({ style: "Sub", spacing: { before: 200, after: 80 }, keepNext: true, children: [new TextRun(text)] });
const AfterTable = () => new Paragraph({ spacing: { after: 120 }, children: [] });

// ------------------------------------------------------------------ front matter
function cover() {
  const c = (text, size, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: o.after ?? 120, before: o.before ?? 0, line: 276 },
    children: [new TextRun({ text, size, bold: o.bold, italics: o.italics, color: o.color })] });
  const logo = pngSize(A("rv_logo_round.png"));
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 360, after: 360 }, children: [new ImageRun({ type: "png", data: fs.readFileSync(A("rv_logo_round.png")),
      transformation: { width: 165, height: Math.round((165 * logo.h) / logo.w) }, altText: { title: "RVCE logo", description: "RVCE logo", name: "logo" } })] }),
    c("RV COLLEGE OF ENGINEERING", 22, { bold: true }),
    c("(Autonomous Institution affiliated to VTU, Belagavi)", 22, { italics: true }),
    c("Mysuru Road, RV Vidyaniketan Post, Bengaluru 560059, Karnataka, India", 22),
    c("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING", 24, { bold: true, before: 160, after: 60 }),
    c("AIML LAB-EL REPORT", 24, { bold: true, before: 120 }),
    c(TITLE, 36, { bold: true, color: NAVY, before: 360, after: 480 }),
    c("Submitted by", 22, { italics: true }),
    new Table({
      width: { size: 6000, type: WidthType.DXA }, columnWidths: [3600, 2400], alignment: AlignmentType.CENTER, layout: TableLayoutType.FIXED,
      rows: [["Name", "USN"], ...STUDENTS].map((r, i) => new TableRow({ children: r.map((t, j) => new TableCell({
        width: { size: j ? 2400 : 3600, type: WidthType.DXA }, borders, margins: { top: 50, bottom: 50, left: 100, right: 100 },
        shading: i === 0 ? { fill: HEAD_FILL, type: ShadingType.CLEAR, color: "auto" } : undefined,
        children: [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [new TextRun({ text: t, size: 22, bold: i === 0 })] })],
      })) })),
    }),
    c("Under the guidance of", 22, { italics: true, before: 600 }),
    c(GUIDE, 24, { bold: true, after: 40 }),
    c("Assistant Professor", 22, { after: 40 }),
    c("Department of Computer Science and Engineering", 22),
    c(`Academic Year ${YEAR.replace("-", " - ")}`, 22, { bold: true, before: 600 }),
    Break(),
  ];
}

function banner() {
  const s = pngSize(A("rv_logo_banner.png"));
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new ImageRun({ type: "png", data: fs.readFileSync(A("rv_logo_banner.png")),
    transformation: { width: 420, height: Math.round((420 * s.h) / s.w) }, altText: { title: "RVCE", description: "RVCE logo and address", name: "banner" } })] });
}
const names = STUDENTS.map(([n, u]) => `${n} (${u})`);
const nameList = `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;

function certificate() {
  const line = (t, o = {}) => new Paragraph({ alignment: o.align ?? AlignmentType.LEFT, spacing: { after: o.after ?? 0, before: o.before ?? 0 },
    tabStops: [{ type: TabStopType.RIGHT, position: 9360 }], children: runs(t, { size: 24, bold: o.bold }) });
  return [
    banner(),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240, line: 360 }, children: [new TextRun({ text: "CERTIFICATE", bold: true, size: 36 })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { line: 360, after: 600 }, children: runs(
      `Certified that the project work titled **‘${TITLE}’** is carried out by ${nameList} who are bonafide students of RV College of Engineering, Bengaluru, in partial fulfilment for the award of degree of Bachelor of Engineering in Computer Science and Engineering (CY) of the Visvesvaraya Technological University, Belagavi during the academic year ${YEAR}. It is certified that all corrections/suggestions indicated for the Internal Assessment have been incorporated in the report deposited in the departmental library. The report has been approved as it satisfies the academic requirements in respect of experiential learning work prescribed by the institution for the said degree.`,
      { size: 24 }) }),
    line("Signature of Guide\tSignature of HOD/", { bold: true }),
    line(`(${GUIDE})\tProgram Coordinator`, { after: 900 }),
    line("External Viva", { bold: true, after: 200 }),
    line("Name of Examiners\tSignature with Date", { bold: true, after: 300 }),
    line("1", { after: 400 }),
    line("2"),
    Break(),
  ];
}

function declaration() {
  const first = STUDENTS.map(([n]) => n);
  return [
    banner(),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240, line: 360 }, children: [new TextRun({ text: "DECLARATION", bold: true, size: 32 })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { line: 360, after: 200 }, children: runs(
      `We, ${first.slice(0, -1).join(", ")} and ${first[first.length - 1]}, students of Fifth semester B.E., Department of Computer Science and Engineering, RV College of Engineering, Bengaluru, hereby declare that the Experiential Learning (Lab) titled **‘${TITLE}’** has been carried out by us and submitted in partial fulfilment for the award of degree of Bachelor of Engineering in Computer Science and Engineering (CY) during the academic year ${YEAR}.`, { size: 24 }) }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { line: 360, after: 600 }, children: runs(
      "We also declare that any Intellectual Property Rights generated out of this project carried out at RVCE will be the property of RV College of Engineering®, Bengaluru and we will be one of the authors of the same.", { size: 24 }) }),
    new Paragraph({ spacing: { after: 60 }, children: runs("Place: Bengaluru", { size: 24 }) }),
    new Paragraph({ spacing: { after: 500 }, children: runs("Date: 05-11-2026", { size: 24 }) }),
    new Paragraph({ tabStops: [{ type: TabStopType.RIGHT, position: 9360 }], spacing: { after: 300 }, children: runs("**Name**\t**Signature**", { size: 24 }) }),
    ...STUDENTS.map(([n, u], i) => new Paragraph({ spacing: { after: 400 }, children: runs(`${i + 1}. ${n} (${u})`, { size: 24 }) })),
    Break(),
  ];
}

const SECTIONS = [
  "Abstract", "Introduction and Problem Statement", "Objectives and Scope", "Literature Survey",
  "System / Block Diagram and Description", "Methodology", "Datasets and Experimental Design",
  "Software Flowchart, Tools and Output Screens", "Data and API Architecture", "Algorithms and Models Used",
  "Quantitative Outputs of the Developed Product", "Results and Discussion", "ML System - 10 Design Steps",
  "Advantages, Limitations and Future Enhancements", "Conclusion", "Visuals", "References",
];
function toc() {
  return [
    new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Table of Contents")] }),
    ...SECTIONS.map((s, i) => new Paragraph({
      spacing: { after: 60, line: 276 }, tabStops: [{ type: TabStopType.RIGHT, position: 9360, leader: LeaderType.DOT }],
      children: [new TextRun({ text: `${i + 1}. ${s}`, size: 22 }), new TextRun({ text: `\t${TOC_PAGES[s] ?? ""}`, size: 22 })],
    })),
  ];
}

// ------------------------------------------------------------------ body
function body() {
  const out = [];
  const add = (...x) => out.push(...x.flat());

  // 1 ------------------------------------------------------------
  add(H1("Abstract"),
    P("Most marketing campaigns rank customers by how likely they are to buy or visit. That answers the wrong question: a customer who would have visited anyway is a wasted contact, and some customers react badly to being contacted. **Uplift modelling** instead estimates, for each customer, the *change* in behaviour caused by the campaign, τ(x) = P(visit | e-mail, x) − P(visit | no e-mail, x), using data from a randomised experiment."),
    P("This project builds an end-to-end uplift system on two public randomised experiments: the Hillstrom (MineThatData, 2008) e-mail experiment, split into a men's-e-mail and a women's-e-mail comparison (42,613 and 42,693 customers), and a seeded 30% sample of the Criteo Uplift v2.1 advertising experiment (4,195,302 users). Five uplift methods (T-learner, S-learner, two class-transformation variants and an EconML causal forest) are compared with a naive response model using the Qini coefficient on held-out test data."),
    P("Evaluation is deliberately strict. Every model is re-tuned and retrained on 30 pre-registered random splits; differences from the naive model are tested with the Nadeau–Bengio corrected resampled t-test and corrected for multiple comparisons with Holm–Bonferroni. On the women's e-mail experiment all five uplift models beat the naive model (best: S-learner, ΔQini +0.049, 95% CI [+0.025, +0.073], 30/30 splits, Holm p = 0.0014). On the men's e-mail experiment no model does, and on Criteo the naive model stays ahead in profit. The raw data explain why: the women's e-mail raises visits by +7.3 percentage points (pp) for past women's-wear buyers but only +1.1 pp for others, while the men's e-mail shows no detectable difference between segments."),
    P("A rupee business simulation, with budgets chosen on validation data and scored on test data, shows that targeting pays only when contacts are not nearly free: on the women's e-mail experiment the best uplift plan beats both e-mailing everyone and the naive plan when the all-in cost of a contact is between ₹10 and ₹45, peaking at ₹50,369 per test split at ₹26, while at ₹5 e-mailing everyone is better. Sending a plain e-mail costs very little, so the higher costs are a what-if. The model's uplift estimates were checked against uplift measured on held-out customers (calibration slope 1.00, intercept +0.36 pp). The findings are delivered in two applications: a Streamlit evidence app and a FastAPI + Next.js campaign planner that scores up to 50,000 customers in about 6 seconds, explains each score, and shows the measured held-out result next to every model estimate."),
    P("**Keywords:** uplift modelling, causal machine learning, heterogeneous treatment effects, meta-learners, causal forest, Qini coefficient, corrected resampled t-test, Holm–Bonferroni, isotonic calibration, SHAP, targeted marketing.", { align: AlignmentType.LEFT }),
  );

  // 2 ------------------------------------------------------------
  add(H1("Introduction and Problem Statement"),
    P("Retailers send e-mails, SMS messages and discount offers to millions of customers. Each contact has a cost (sending, design, discounts given away) and a budget limit, so the business question is always *who should we contact?* The standard machine-learning answer is a response model: predict P(buy | customer) and contact the highest scores. This ranks customers by how likely they are to act, not by how much the contact changes what they do."),
    H2("2.1 Four kinds of customer"),
    B("**Persuadables** act only because they were contacted: the only customers a campaign creates value from."),
    B("**Sure things** act anyway. A response model ranks them highest, yet contacting them is wasted spend."),
    B("**Lost causes** do not act either way."),
    B("**Sleeping dogs** act *less* when contacted (annoyed by the message, reminded to cancel)."),
    P("A response model cannot tell persuadables from sure things, because both have a high probability of acting. Telling them apart requires a causal quantity, the conditional average treatment effect (CATE or uplift), which can only be estimated from data where the contact was randomly assigned."),
    H2("2.2 Problem statement"),
    P("Given a randomised marketing experiment, build models that rank customers by the uplift a campaign causes, establish with a pre-specified statistical test whether they rank better than a naive response model, translate the ranking into a rupee plan (who to contact for a given cost per contact and value per response), and deliver it as a usable tool that is honest about what is a model estimate and what was measured."),
    H2("2.3 Motivation"),
    P("Indian retail and quick-commerce businesses run frequent e-mail and app-notification campaigns where the cost per contact is small but not zero. Published uplift studies often report a single train/test split and a single favourable chart. This project instead asks whether the advantage of uplift modelling survives repeated splits and multiple-comparison correction, and at which contact costs it actually pays, and it reports the cases where it does not."),
  );

  // 3 ------------------------------------------------------------
  add(H1("Objectives and Scope"),
    H2("3.1 Objectives"),
    B("Build a reproducible pipeline that downloads, verifies and cleans three randomised experiments and checks that randomisation holds."),
    B("Train a naive response model and five uplift models per dataset and outcome, tuned only on validation data, with no information from test rows."),
    B("Evaluate with Qini, AUUC and uplift@k on held-out test data, and decide model-vs-naive questions with a pre-registered 30-split corrected t-test and Holm correction."),
    B("Price every strategy in rupees with validation-chosen budgets and find the contact-cost range in which uplift targeting beats both blanket contact and the naive plan."),
    B("Explain what drives uplift (SHAP on a surrogate, causal-forest importance) and confirm it with model-free segment analysis of the randomised data."),
    B("Calibrate predicted uplift to uplift measured on held-out customers, and deliver the results in an evidence app and a campaign-planning product."),
    H2("3.2 Scope"),
    B("**In scope:** binary-treatment randomised experiments; outcomes visit (primary), conversion and spend; tabular gradient-boosting and forest models; offline evaluation; a local web application (FastAPI + Next.js) and a Streamlit app; offline operation after build."),
    B("**Out of scope:** multi-treatment or sequential campaigns, observational (non-randomised) data, online A/B deployment, real Indian customer data, and deep-learning uplift models."),
  );

  // 4 ------------------------------------------------------------
  add(H1("Literature Survey"),
    P("**Uplift trees and the Qini curve.** Radcliffe and Surry [3] introduced significance-based uplift trees and popularised the Qini curve, which plots the incremental number of responses gained as more customers are targeted in model order. Rzepakowski and Jaroszewicz [4] proposed decision trees with divergence-based split criteria for single and multiple treatments. These works established that uplift must be modelled and evaluated differently from response."),
    P("**Class transformation.** Jaskowski and Jaroszewicz [5] showed that, with a 50/50 random split, a single classifier on a transformed label z = 1 for treated responders and control non-responders estimates uplift as 2·P(z = 1 | x) − 1. The transformed-outcome version, z = y(t − p)/(p(1 − p)), removes the 50/50 requirement, which matters for Criteo (85% treated)."),
    P("**Meta-learners.** Künzel et al. [6] formalised the S-, T- and X-learners: any supervised learner can estimate uplift by modelling the treated and control response surfaces (T) or one model with the treatment as a feature (S). They showed that no single learner dominates; performance depends on how complex the effect is relative to the base response."),
    P("**Causal forests and double machine learning.** Wager and Athey [7] proved asymptotic normality for honest causal forests, and Athey and Imbens [19] introduced recursive partitioning for heterogeneous effects. Chernozhukov et al. [8] developed double/debiased machine learning, which the EconML library [16] combines with forests in CausalForestDML, the advanced comparator used here."),
    P("**Benchmarks and reviews.** Gutierrez and Gérardy [10] review causal inference for uplift, and Devriendt et al. [9] survey and benchmark uplift methods on several public datasets, finding that rankings of methods vary across datasets. Diemert et al. [2] released the Criteo uplift dataset (about 14 million rows) as a large-scale benchmark."),
    P("**Evaluation methodology.** Nadeau and Bengio [11] showed that the usual t-test over repeated random splits is badly over-confident because the training sets overlap, and proposed a corrected variance. Holm [12] gave a sequentially rejective correction for testing several models at once. Lundberg and Lee [13] introduced SHAP values for model explanation, and Zadrozny and Elkan [15] used isotonic regression to calibrate model scores."),
    H2("4.1 Research gap addressed"),
    P("Uplift studies commonly report one split, compare methods without multiple-comparison correction, stop at Qini curves without translating them into a contact-cost decision, and rarely check whether predicted uplift matches measured uplift. This work combines a pre-registered repeated-split significance test, validation-chosen rupee budgets with a cost-crossover analysis, calibration against held-out measured uplift, and a deployable planner, and reports negative results (Hillstrom A, Criteo) alongside the positive one."),
    TableTitle("Table 4.1: Summary of key literature"),
    Tbl(["Work", "Contribution", "Use in this project"], [
      ["Radcliffe & Surry 2011 [3]", "Significance-based uplift trees; Qini curve", "Qini coefficient is the primary metric"],
      ["Jaskowski & Jaroszewicz 2012 [5]", "Class-transformation uplift", "Two class-transformation models"],
      ["Künzel et al. 2019 [6]", "S-, T-, X-learners", "S- and T-learner with LightGBM"],
      ["Wager & Athey 2018 [7]; Chernozhukov et al. 2018 [8]", "Causal forest; double ML", "EconML CausalForestDML comparator"],
      ["Devriendt et al. 2018 [9]; Diemert et al. 2018 [2]", "Benchmark; Criteo dataset", "Multi-dataset comparison incl. Criteo"],
      ["Nadeau & Bengio 2003 [11]; Holm 1979 [12]", "Corrected resampled t; Holm", "Pre-registered 30-split test"],
      ["Lundberg & Lee 2017 [13]; Zadrozny & Elkan 2002 [15]", "SHAP; isotonic calibration", "Explanations; calibrated planner"],
    ], [3, 3, 3]),
    AfterTable(),
  );

  // 5 ------------------------------------------------------------
  add(H1("System / Block Diagram and Description"),
    ...Figure(A("fig_system.png"), "Figure 5.1 System block diagram: data sources, offline pipeline, artefacts and applications"),
    P("The system has four parts. (1) **Data sources:** the Hillstrom e-mail experiment (64,000 customers in three randomised arms: men's e-mail, women's e-mail, no e-mail) and the Criteo Uplift v2.1 advertising experiment (13.98 million users, of which a seeded 30% sample is used). Both are downloaded, checksum-verified and stored as parquet."),
    P("(2) **Offline pipeline (src/):** Python modules run in a fixed order: data cleaning, exploratory analysis and randomisation checks, stratified splitting for 30 seeds, training of six models per dataset and outcome, evaluation with statistical tests, rupee simulation, explanations, calibration and report generation. Each step reads the previous step's files, so any step can be re-run alone, and every heavy step stops cleanly if free disk space is below 3 GB."),
    P("(3) **Artefacts:** trained models (joblib, one folder per seed), validation and test predictions (parquet), result tables (CSV/JSON) and figures. The README's results section is generated from these tables, so no number is typed by hand."),
    P("(4) **Applications:** a Streamlit evidence app (port 8501) with a five-step walkthrough and analyst pages; a FastAPI service (port 8000) that loads the 30 Hillstrom B seed models once and scores, explains and plans; and a Next.js product UI (port 3000) for marketers. The API and the Streamlit persona pages import the same scoring module, so a customer gets the same score and label in both apps. One script, scripts/dev.sh, starts all three."),
  );

  // 6 ------------------------------------------------------------
  add(H1("Methodology"),
    P("The work follows a standard supervised-learning workflow adapted to causal estimation, with every decision that could leak test information made on validation data only."),
    ...Figure(A("fig_protocol.png"), "Figure 6.1 Evaluation protocol: from 30 pre-registered splits to a verdict per model"),
    H2("Phase 1 - Data acquisition and verification"),
    B("Download Hillstrom (via scikit-uplift) and Criteo (from Criteo's Hugging Face repository); verify the Criteo file's sha256; record every cleaning decision in a generated cleaning log."),
    B("Build Hillstrom A (men's e-mail vs none) and B (women's e-mail vs none) by dropping the other treated arm; draw a seeded Bernoulli 30% Criteo sample in fixed chunks so it is reproducible."),
    H2("Phase 2 - Exploratory analysis and randomisation check"),
    B("Compute the raw average treatment effect (ATE) with 95% intervals for each outcome, and standardised mean differences (SMD) of every feature between arms; |SMD| < 0.1 indicates successful randomisation."),
    H2("Phase 3 - Splitting and leakage control"),
    B("Stratified 60/20/20 train/validation/test split on treatment × visit for each seed; encoders fitted on train rows only; Criteo's exposure flag (decided after treatment) excluded as a leakage risk."),
    H2("Phase 4 - Modelling"),
    B("Naive response model and five uplift models (Section 10), LightGBM base learners tuned by grid search with early stopping on validation; causal forest size chosen by a scaling ladder within time and memory limits."),
    H2("Phase 5 - Evaluation and statistical testing"),
    B("Qini coefficient, AUUC, uplift@10/20/30% and decile tables on test rows; bootstrap bands; Spearman rank overlap with the naive model."),
    B("Pre-registered 30-seed test (seeds 42–71) for Hillstrom: paired ΔQini vs naive, Nadeau–Bengio corrected t (29 df), Holm across the five uplift models; tiers significant / marginal / noise. Criteo stays at 5 seeds because one Criteo seed takes about 25 minutes to train."),
    H2("Phase 6 - Business simulation"),
    B("Profit(k) = incremental outcome × value − contacts × cost for budgets 1–100%; budget (and best uplift model) chosen where validation profit is highest, profit reported on test; cost grids ₹1–₹50 per e-mail (Hillstrom) and ₹0.05–₹2 per impression (Criteo)."),
    H2("Phase 7 - Explanation, segments and personas"),
    B("SHAP on an LGBM surrogate of the S-learner's uplift; causal-forest importance; model-free segment uplift with Cochran's Q heterogeneity test and Holm; persona thresholds from test-set medians."),
    H2("Phase 8 - Calibration and product"),
    B("Isotonic map from predicted to measured uplift on 300 held-out decile points; FastAPI service and Next.js UI with parity-tested plan arithmetic; 92 Python, 19 unit and 13 browser tests."),
  );

  // 7 ------------------------------------------------------------
  add(H1("Datasets and Experimental Design"),
    H2("7.1 Datasets"),
    TableTitle("Table 7.1: Datasets after cleaning"),
    Tbl(["Dataset", "Rows", "Treated share", "Visit rate treated / control", "Conversion rate treated / control"], [
      ["Hillstrom A: Mens e-mail vs no e-mail", "42,613", "50.0%", "18.28% / 10.62%", "1.253% / 0.573%"],
      ["Hillstrom B: Womens e-mail vs no e-mail", "42,693", "50.1%", "15.14% / 10.62%", "0.884% / 0.573%"],
      ["Criteo Uplift v2.1 (30% sample)", "4,195,302", "85.0%", "4.84% / 3.83%", "0.305% / 0.191%"],
    ], [3.2, 1.3, 1.2, 2, 2], { numeric: [1, 2] }),
    AfterTable(),
    H2("7.2 Features"),
    TableTitle("Table 7.2: Model features (Hillstrom); Criteo has 12 anonymised numeric features f0–f11"),
    Tbl(["Feature", "Type", "Meaning"], [
      ["recency", "integer 1–12", "Months since last purchase"],
      ["history", "number (US$)", "Amount spent in the past year (29.99 to 3,345.93)"],
      ["history_segment", "category (7 bands)", "Binned history ($0–100 … $1,000+)"],
      ["mens, womens", "binary", "Bought men's / women's merchandise in the past year"],
      ["newbie", "binary", "New customer in the past twelve months"],
      ["zip_code", "category", "Urban, Suburban (source spelling 'Surburban'), Rural"],
      ["channel", "category", "Phone, Web or Multichannel purchaser"],
      ["treatment", "binary", "Received the e-mail (randomised); outcomes: visit, conversion, spend"],
    ], [2, 2, 5]),
    AfterTable(),
    H2("7.3 Cleaning decisions"),
    B("No missing values in either source. Exact duplicate rows (4,349 in A, 4,438 in B, 187,063 in Criteo) were **kept**: they are distinct customers with coarse identical features, and dropping them would bias the arms."),
    B("The source typo 'Surburban' was kept as a consistent label; the product accepts 'Suburban' and maps it."),
    B("Types downcast (int8 flags, float32 values) so the 4.2-million-row Criteo sample uses 218 MB in memory."),
    H2("7.4 Randomisation check and raw effect"),
    ...Figure(A("eda_smd.png"), "Figure 7.1 Standardised mean differences between arms (Hillstrom B): all features well below 0.1", 560),
    ...Figure(A("eda_ate.png"), "Figure 7.2 Raw treatment effect as % lift over control with 95% CI (Hillstrom B)", 560),
    P("The women's e-mail raises the visit rate from 10.62% to 15.14% (+4.5 pp, about +43% relative). Conversion and spend lifts are larger in relative terms but rest on few buyers (0.57% control conversion), which is why visit is the primary, confirmatory outcome and the other two are exploratory."),
    H2("7.5 Experimental setup"),
    TableTitle("Table 7.3: Experimental configuration"),
    Tbl(["Item", "Setting"], [
      ["Hardware", "Apple MacBook (M4, 16 GB RAM), macOS, Python 3.11.15 (arm64)"],
      ["Splits", "Stratified 60/20/20 on treatment × visit; seeds 42–46 for all data, 42–71 for Hillstrom (pre-registered)"],
      ["Base learner grids", "LightGBM num_leaves {7, 15, 31} × learning_rate {0.03, 0.1} (Criteo: leaves up to 127); up to 2,000 trees, early stopping after 50 rounds on validation"],
      ["Causal forest", "EconML CausalForestDML, 100 trees, min_samples_leaf and model_t tuned on validation; Criteo trained on its full 2.5 M-row train split after a scaling ladder"],
      ["Statistical test", "Nadeau–Bengio corrected resampled t, α = 0.05, Holm across 5 uplift models per dataset/outcome"],
      ["Business assumptions", "₹548 per extra visit (B), ₹504 (A) = control spend per visit × ₹85/$; ₹5 per e-mail; Criteo ₹500 per conversion, ₹0.2 per impression"],
      ["Compute", "2.9 h of logged training/evaluation in total; peak RAM 6.7 GB (limit 10 GB)"],
    ], [2, 7]),
    AfterTable(),
  );

  // 8 ------------------------------------------------------------
  add(H1("Software Flowchart, Tools and Output Screens"),
    ...Figure(A("fig_flow.png"), "Figure 8.1 Software flowchart: offline pipeline (A) and online request flow of the product (B)"),
    H2("8.1 Tools / Software Used and Versions"),
    TableTitle("Table 8.1: Tools and versions"),
    Tbl(["Tool / Library", "Version", "Role"], [
      ["Python", "3.11.15", "Pipeline, models, API"],
      ["LightGBM", "4.7.0", "Base learner for naive, T-, S-learner and class transformation"],
      ["EconML", "0.17.0", "Causal forest (CausalForestDML)"],
      ["scikit-learn", "1.9.1", "Encoding, isotonic regression, metrics"],
      ["scikit-uplift", "0.5.1", "Hillstrom download; metric cross-check"],
      ["SHAP", "0.51.0", "TreeExplainer on the uplift surrogate"],
      ["pandas / NumPy / SciPy", "3.1.0 / 2.4.6 / 1.17.1", "Data handling, statistics"],
      ["Matplotlib / Plotly", "3.11.2 / 7.1.0", "Report figures, interactive charts"],
      ["Streamlit", "1.66.1", "Evidence app"],
      ["FastAPI / Pydantic / Uvicorn", "0.162.0 / 2.14.2 / 0.54.0", "Scoring and planning API"],
      ["Next.js / React / TypeScript", "16.4.4 / 19.3.0 / 5.9.3", "Product UI"],
      ["Tailwind CSS / shadcn/ui / Recharts", "4.3.3 / 4.23.0 / 3.10.1", "UI styling, components, charts"],
      ["pytest / Vitest / Playwright", "9.2.0 / 5.0.5 / 1.58.0", "Python, unit and browser tests"],
    ], [3, 2.4, 3.6]),
    AfterTable(),
    H2("8.2 Output Screens"),
    ...Figure(A("web_plan_kpis.png"), "Figure 8.2 Product UI: campaign plan for the 200 demo customers at ₹5 per e-mail, with KPIs (model estimates) and the measured held-out card", 560, 700),
    ...Figure(path.join(R("screenshots"), "03_story_step3.png"), "Figure 8.3 Streamlit evidence app: walkthrough step 3 (the segment finding)", 560),
  );

  // 9 ------------------------------------------------------------
  add(H1("Data and API Architecture"),
    P("Data moves through files on disk in the offline pipeline and through JSON over HTTP in the product. Every file is written once by one module and read by the next, which keeps each step re-runnable."),
    TableTitle("Table 9.1: Main data artefacts"),
    Tbl(["Artefact", "Written by", "Read by", "Content"], [
      ["data/processed/<dataset>.parquet", "src.data", "all steps", "Cleaned experiment rows"],
      ["data/processed/<dataset>_split_s<seed>.npz", "src.split", "train, evaluate, API", "Train/val/test row indices"],
      ["models/s<seed>/<dataset>/<outcome>/*.joblib", "src.train", "evaluate, explain, API", "Fitted models and encoders"],
      ["data/processed/predictions/s<seed>/*.parquet", "src.evaluate", "simulate, calibration", "Validation and test scores"],
      ["reports/tables/vs_naive_30seed.csv", "src.evaluate", "report, apps", "30-seed verdicts"],
      ["reports/tables/cost_curve_by_seed.csv", "src.simulate", "API measured card", "Profit by cost and split"],
      ["reports/tables/uplift_calibration.csv", "api.calibration", "API, Streamlit", "Decile bins and isotonic map"],
    ], [3.4, 1.6, 2, 2.4]),
    AfterTable(),
    TableTitle("Table 9.2: API endpoints (FastAPI, OpenAPI documentation at /docs)"),
    Tbl(["Endpoint", "Input", "Output"], [
      ["GET /health", "–", "Status and number of models loaded (60)"],
      ["GET /meta", "–", "Feature schema, defaults, persona rules, calibration, measured table, verdicts, disclaimers"],
      ["GET /sample?n=", "n ≤ 8,539", "Demo customers from the seed-42 test split (no outcome columns)"],
      ["GET /template.csv", "–", "CSV template with three example rows"],
      ["POST /score", "JSON list, ≤ 50,000 customers", "Columnar scores, personas, top-500 reasons, row-level validation report"],
      ["POST /score/csv", "CSV file, ≤ 10 MB", "Same as /score"],
      ["POST /reasons", "≤ 500 customers (id + features)", "Three plain-English reasons per customer"],
      ["POST /plan", "Scored rows, budget, cost, value", "KPIs, profit curve, best budget, targeted ids, measured held-out result"],
    ], [2, 3, 4.6]),
    AfterTable(),
    TableTitle("Table 9.3: Fields returned per customer by /score"),
    Tbl(["Field", "Meaning"], [
      ["uplift_raw", "Mean S-learner uplift over the 30 seed models (used for ranking)"],
      ["uplift_calibrated", "uplift_raw through the isotonic map to measured uplift (used for all KPIs)"],
      ["uplift_std", "Standard deviation of the 30 raw uplifts: model disagreement, not a confidence interval"],
      ["baseline / naive_score", "Mean P(visit | no e-mail) / mean naive P(visit)"],
      ["persona", "Persuadable, Persuadable (high base), Sure thing, Lost cause or Sleeping dog"],
      ["reasons, out_of_range", "Top-3 SHAP reasons (best 500 customers); features outside the training range"],
    ], [2.4, 7]),
    AfterTable(),
    P("**Validation rules.** Each uploaded row is checked independently: missing values, non-numeric or non-integer values, unseen categories, impossible values (negative spend), duplicate ids and wrong field counts make a row invalid without blocking the rest; extra columns are ignored with a warning; customers outside the training range (for example recency above 12 months, or buying neither men's nor women's items, which never occurs in the data) are scored but flagged."),
  );

  // 10 -----------------------------------------------------------
  add(H1("Algorithms and Models Used"),
    P("Notation: x = customer features, t ∈ {0, 1} = treatment (e-mail sent), y = outcome (visit), p = treated share. The target is the uplift τ(x) = E[y | x, t = 1] − E[y | x, t = 0]."),
    H2("10.1 Naive response model (baseline)"),
    B("One LightGBM classifier on x, ignoring t; ranks customers by predicted P(visit). This is what a conventional campaign would use."),
    H2("10.2 T-learner (two models)"),
    B("Fit μ₁(x) on treated rows and μ₀(x) on control rows; uplift τ̂(x) = μ₁(x) − μ₀(x)."),
    H2("10.3 S-learner (single model)"),
    B("Fit one model μ(x, t) with the treatment as a feature; τ̂(x) = μ(x, 1) − μ(x, 0). Weakness: if the effect is small, trees may rarely split on t, giving many exact ties."),
    H2("10.4 Class transformation (transformed outcome)"),
    Formula("z = y · (t − p) / (p · (1 − p)),   E[z | x] = τ(x)"),
    B("Regress z on x with LightGBM; valid for any treatment share, so it is the class-transformation model used on Criteo (p = 0.85)."),
    H2("10.5 Class transformation (standard 50/50)"),
    B("Label z = 1 for treated responders and control non-responders; τ̂(x) = 2·P(z = 1 | x) − 1. Unbiased only when p = 0.5, so it is used on Hillstrom only."),
    H2("10.6 Causal forest (EconML CausalForestDML)"),
    B("Residualise y and t on x with cross-fitted nuisance models (double machine learning), then grow honest trees whose splits maximise heterogeneity of the residualised effect."),
    H2("10.7 Qini coefficient"),
    B("Sort test customers by predicted uplift; at each cut k, incremental responses Q(k) = Y_T(k) − Y_C(k) · N_T(k) / N_C(k); the Qini coefficient is the area between the model's Qini curve and the random line, normalised. Ties in score are grouped so a model gains nothing from row order."),
    H2("10.8 Nadeau–Bengio corrected resampled t-test"),
    Formula("t = mean(d) / √( s² · (1/J + n_test / n_train) ),   J = 30,  n_test / n_train = 1/3,  29 df"),
    B("d = per-split ΔQini (model − naive). The n_test/n_train term corrects for the overlapping training sets of repeated random splits and does not shrink with more splits."),
    H2("10.9 Holm–Bonferroni correction"),
    B("Sort the five p-values; multiply the i-th smallest by (5 − i + 1); enforce monotonicity; reject where the adjusted p < 0.05."),
    H2("10.10 Isotonic calibration of uplift"),
    B("For each of the 30 seeds, cut that seed's test customers into deciles of predicted uplift and measure uplift as treated − control visit rate; fit a non-decreasing map predicted → measured on the pooled 300 points (weights = decile size). The planner ranks by raw score and values with the calibrated one."),
    H2("10.11 Campaign plan"),
    B("Order customers by raw uplift (stable); extra visits(k) = cumulative sum of calibrated uplift; profit(k) = visits · value − k · cost for k = round-half-up(p · n / 100), p = 1…100; best budget = first p with the highest profit. Implemented in Python (reference) and TypeScript (browser) and tested equal to 1e-9."),
  );

  // 11 -----------------------------------------------------------
  add(H1("Quantitative Outputs of the Developed Product"),
    TableTitle("Table A: Pre-registered 30-seed test, visit (confirmatory)"),
    Tbl(["Dataset", "Model", "ΔQini vs naive [95% CI]", "Wins", "p raw", "p Holm", "Tier"], [
      ["Hillstrom B", "S-learner", "+0.0490 [+0.0248, +0.0733]", "30/30", "0.00028", "0.0014", "significant"],
      ["Hillstrom B", "T-learner", "+0.0436 [+0.0201, +0.0671]", "30/30", "0.00070", "0.0028", "significant"],
      ["Hillstrom B", "Class transf. (transformed)", "+0.0436 [+0.0184, +0.0688]", "30/30", "0.0014", "0.0033", "significant"],
      ["Hillstrom B", "Causal forest", "+0.0422 [+0.0184, +0.0661]", "29/30", "0.0011", "0.0033", "significant"],
      ["Hillstrom B", "Class transf. (50/50)", "+0.0405 [+0.0153, +0.0656]", "29/30", "0.0026", "0.0033", "significant"],
      ["Hillstrom A", "S-learner", "−0.0127 [−0.0294, +0.0041]", "5/30", "0.132", "0.203", "noise"],
      ["Hillstrom A", "T-learner", "−0.0201 [−0.0431, +0.0030]", "5/30", "0.086", "0.203", "noise"],
      ["Hillstrom A", "Class transf. (50/50)", "−0.0297 [−0.0574, −0.0019]", "3/30", "0.037", "0.185", "marginal (worse)"],
    ], [1.5, 2.3, 2.8, 0.9, 1, 1, 1.5], { numeric: [3, 4, 5], highlight: (r) => r[6] === "significant" }),
    P("Naive Qini: Hillstrom B 0.0171 ± 0.0153, Hillstrom A 0.0277 ± 0.0143. The two remaining Hillstrom A models (transformed-outcome class transformation, causal forest) are also noise.", { size: 20, before: 80 }),
    TableTitle("Table B: Five-seed results, best uplift model per dataset (all datasets)"),
    Tbl(["Dataset / outcome", "Naive Qini", "Best uplift model", "ΔQini [95% CI]", "Wins", "Tier"], [
      ["Hillstrom B / visit", "0.0137", "S-learner 0.0795", "+0.0658 [+0.0257, +0.1060]", "5/5", "marginal (Holm 0.052)"],
      ["Hillstrom A / visit", "0.0168 (naive best)", "T-learner 0.0088", "−0.0081 [−0.0424, +0.0263]", "2/5", "noise"],
      ["Criteo / visit", "0.0821", "S-learner 0.0880", "+0.0059 [+0.0014, +0.0104]", "5/5", "marginal"],
      ["Criteo / conversion", "0.1950 (naive best)", "S-learner 0.1926", "−0.0025 [−0.0147, +0.0097]", "2/5", "noise"],
    ], [2, 1.6, 1.8, 2.6, 0.8, 1.7], { numeric: [4] }),
    AfterTable(),
    TableTitle("Table C: Business simulation, Hillstrom B (₹548 per visit, ₹5 per e-mail; test profit per split of ~8,539 customers, mean of 30)"),
    Tbl(["Strategy", "₹ at 10%", "₹ at 20%", "₹ at 30%", "Validation-chosen budget (median)", "Test ₹ at that budget"], [
      ["Random", "16,983", "33,967", "50,950", "100%", "1,69,813"],
      ["Naive response", "22,767", "47,739", "67,269", "100%", "1,68,066"],
      ["S-learner", "34,231", "62,749", "90,912", "76% (unstable)", "1,65,280"],
      ["T-learner", "30,656", "60,074", "90,981", "90% (unstable)", "1,64,824"],
      ["Causal forest", "31,551", "62,579", "92,919", "82% (unstable)", "1,60,203"],
      ["E-mail everyone", "–", "–", "–", "100%", "1,69,813"],
    ], [2.2, 1.2, 1.2, 1.2, 2.2, 1.8], { numeric: [1, 2, 3, 5] }),
    P("At 10–30% budgets uplift ranking (S-learner) earns 31–50% more than naive ranking; but at ₹5 per e-mail the most profitable plan is to e-mail everyone, which no validation-chosen plan beats on average (S-learner −₹4,532, ahead in 9/30 splits).", { size: 20, before: 80 }),
    TableTitle("Table D: Cost crossover (best uplift plan beats both e-mailing everyone and the naive plan)"),
    Tbl(["Dataset", "Cost grid", "Uplift ahead of both", "Peak advantage (cost, splits ahead)", "Per-split crossover median"], [
      ["Hillstrom B / visit", "₹1–₹50 per e-mail", "₹10–₹45", "₹50,369 at ₹26 (29/30)", "₹9"],
      ["Hillstrom A / visit", "₹1–₹50 per e-mail", "₹41–₹46", "₹3,849 at ₹43 (16/30)", "₹35.5"],
      ["Criteo / visit models", "₹0.05–₹2 per impression", "never", "never ahead (naive stays ahead)", "₹0.05"],
      ["Criteo / conversion models", "₹0.05–₹2 per impression", "₹0.35 only", "₹2,129 at ₹0.35 (4/5)", "₹0.25"],
    ], [2.2, 2, 1.6, 2.6, 1.6]),
    AfterTable(),
    TableTitle("Table E: Calibration of predicted uplift (Hillstrom B / visit, S-learner, 30 splits × 10 deciles, test rows)"),
    Tbl(["Decile", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"], [
      ["Predicted (pp)", "0.08", "0.97", "1.50", "2.01", "3.49", "5.37", "6.06", "6.61", "7.23", "8.70"],
      ["Measured (pp)", "1.21", "0.89", "1.45", "1.12", "3.40", "7.77", "7.35", "6.96", "7.04", "8.23"],
    ], [1.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8], { numeric: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] }),
    P("Weighted fit: measured = 0.996 × predicted + 0.36 pp (per-split slopes 0.72–1.38, p10–p90). The raw model slightly understates the average effect (4.20 pp predicted vs 4.54 pp measured) and the lowest decile (0.08 vs 1.21 pp).", { size: 20, before: 80 }),
    TableTitle("Table F: Segment uplift in the raw randomised data (Hillstrom B / visit, 95% CI)"),
    Tbl(["Segment", "Treated / control customers", "Uplift (pp) [95% CI]", "Heterogeneity (Cochran's Q, Holm p)"], [
      ["Bought women's items = 1", "11,765 / 11,668", "+7.31 [+6.41, +8.22]", "Q = 94.2, p = 2e-21 (differs)"],
      ["Bought women's items = 0", "9,622 / 9,638", "+1.11 [+0.24, +1.97]", ""],
      ["Bought men's items = 0", "9,647 / 9,519", "+7.40 [+6.44, +8.35]", "Q = 64.4, p = 6e-15 (differs)"],
      ["Bought men's items = 1", "11,740 / 11,787", "+2.18 [+1.33, +3.02]", ""],
      ["Channel, history band, newbie, area, recency", "–", "4.0 to 5.0 per level", "Holm p ≥ 0.55 (no difference)"],
    ], [3, 2.2, 2.2, 3]),
    AfterTable(),
    TableTitle("Table G: Product performance and test results"),
    Tbl(["Metric", "Result"], [
      ["Score 50,000 customers (CSV upload)", "5.5–5.8 s at the API; 4.9–5.6 s browser upload to response"],
      ["Response size at 50,000 rows", "5.85 MB (columnar JSON; reasons for top 500, rest on demand)"],
      ["Budget slider step at 50,000 rows", "17.6–24 ms median, 22–32 ms worst (KPIs updated, next frame painted)"],
      ["Plan parity Python vs TypeScript", "15 fixture cases identical within 1e-9, also via POST /plan"],
      ["Model bundle for running without retraining", "5.9 MB, 133 files + sha256 manifest; fresh install reproduces /score and /meta exactly"],
      ["Automated tests", "pytest 92 passed; Vitest 19 passed; Playwright 13 passed (incl. offline and 50k-row tests); Streamlit browser QA 0 failures"],
    ], [3.4, 6]),
    AfterTable(),
    H2("Performance Graphs"),
    ...Figure(A("graph_forest_30seed.png"), "Graph 1 Pre-registered 30-seed ΔQini vs naive with 95% corrected CI (left: Hillstrom A, right: Hillstrom B)"),
    ...Figure(R("figures/qini_bands_hillstrom_b_visit.png"), "Graph 2 Qini curves with bootstrap 95% bands, Hillstrom B / visit (seed-42 test set)", 540),
    ...Figure(R("figures/profit_hillstrom_b_visit.png"), "Graph 3 Test profit vs budget, Hillstrom B (mean of 30 splits, band = 10th–90th percentile)", 560),
    ...Figure(R("figures/cost_crossover_hillstrom_b_visit.png"), "Graph 4 Uplift value vs cost per e-mail: crossover at ₹10, advantage window to ₹45 (Hillstrom B)", 540),
    ...Figure(R("figures/uplift_calibration_hillstrom_b.png"), "Graph 5 Calibration: predicted vs measured uplift and the isotonic map used by the planner", 540),
    ...Figure(R("figures/segment_uplift_hillstrom_b_visit.png"), "Graph 6 Observed uplift per segment with 95% CI, Hillstrom B / visit (no model)", 520),
    ...Figure(R("figures/shap_beeswarm_hillstrom_b.png"), "Graph 7 SHAP on the uplift surrogate of the S-learner (surrogate R² 0.998): womens dominates", 560),
    TableTitle("Comparative Novelty vs Existing Work (✓ = stated contribution of the work; – = not a stated contribution)"),
    Tbl(["Feature", "Radcliffe & Surry 2011", "Devriendt et al. 2018", "Diemert et al. 2018", "This work"], [
      ["Uplift method or methods", "✓ uplift trees", "✓ survey + benchmark", "✓ baselines", "✓ 5 methods vs naive"],
      ["Public randomised datasets", "–", "✓", "✓ Criteo", "✓ Hillstrom A, B, Criteo"],
      ["Pre-registered multi-split significance test with Holm", "–", "–", "–", "✓ 30 splits"],
      ["Cost-aware budget chosen on validation, crossover analysis", "–", "–", "–", "✓ ₹ simulation"],
      ["Predicted uplift calibrated to measured uplift", "–", "–", "–", "✓ isotonic map"],
      ["Deployable planner with explanations", "–", "–", "–", "✓ API + web UI"],
    ], [3.2, 1.6, 1.6, 1.6, 1.8]),
    AfterTable(),
    ...Figure(A("web_plan_chart.png"), "Figure 11.1 The developed product: expected profit at every budget and the persona breakdown (calibrated scores)", 560, 640),
  );

  // 12 -----------------------------------------------------------
  add(H1("Results and Discussion"),
    P("**Uplift modelling works where the effect truly varies.** On the women's e-mail experiment every uplift model ranks customers significantly better than the naive model after Holm correction, and the S-learner wins on all 30 splits. The raw randomised data show why: the effect is +7.3 pp for past women's-wear buyers and +1.1 pp for others, a difference confirmed by Cochran's Q (Holm p = 2e-21). The naive model ranks by baseline visit probability, which is only weakly related to this effect (Spearman ρ = 0.35 with the S-learner, 40% top-10% overlap), so it misses much of the gain. SHAP on the S-learner and the causal forest's own importance both rank womens first (2.52 pp mean |SHAP|; 0.53 importance), corroborating the data."),
    P("**It does not work where the effect is flat.** On the men's e-mail experiment no segment variable shows a different effect after Holm, and no uplift model beats the naive model (one is marginally worse). On Criteo the S-learner's visit ranking is marginally better than naive (5/5 splits, not after Holm), but in profit terms the naive plan is ahead at every cost in the grid; naive and uplift rankings are highly correlated there (ρ = 0.87). These negative results are reported in full, as the pre-registration required."),
    P("**Better ranking is not automatically more profit.** With a visit worth about ₹548 and an e-mail costing ₹5, contacting almost anyone is profitable, so e-mailing everyone wins and the budget chosen on validation is unstable for every uplift model. Sending a plain e-mail costs very little, so for e-mail alone the recommendation is to contact everyone. As a what-if, uplift targeting beats both alternatives only when a contact costs ₹10 to ₹45 all-in (Hillstrom B), with the largest gain, ₹50,369 per test split, at ₹26. The decision therefore depends on the ratio of contact cost to the value of a response, and the product shows the measured result at the user's own ratio."),
    P("**Where contact is limited.** Choosing whom to contact matters when money, staff time or customer patience limits contact. With only 20% of customers contacted on the women's e-mail experiment, the S-learner earns ₹62,749 per test split against ₹47,739 for the naive model (about 31% more), although contacting everyone earns ₹1,69,813. The use cases below are possible applications and were not tested: the experiment covered e-mail only, so each channel needs its own randomised test and a retrained model."),
    TableTitle("Table E: Possible applications where contact is limited"),
    Tbl(["Use case", "What limits contact", "Whom uplift would pick"], [
      ["Telecalling (banks, insurance, ed-tech)", "Calls a team can make in a day", "People a call would change"],
      ["Discounts and coupons", "Every coupon used costs margin", "Those who would not buy without it"],
      ["WhatsApp or SMS campaigns", "Cost per message; too many lead to blocking", "Those a message brings back"],
      ["Customer retention (telecom, subscriptions)", "Limited offer budget", "Those who stay because of the offer"],
      ["E-mail frequency caps", "Only so many e-mails per customer", "Who should get this campaign"],
      ["Printed catalogues", "Printing and postage", "Those whose visit depends on receiving one"],
    ], [2.6, 2.6, 2.6]),
    P("**The model's effect sizes are about right.** Calibration on held-out deciles gives a slope of 0.996 and an intercept of +0.36 pp. Because the lowest decile still measures +1.2 pp, above the ₹5 ÷ ₹548 = 0.91 pp break-even, the calibrated planner recommends e-mailing 97% of the demo customers at ₹5 (measured best: e-mail everyone) and 58% at ₹26 (measured best: the uplift plan at a median 53%, ahead in 29 of 30 splits). Before calibration, the plan compared uplift with naive using the uplift model's own estimates, a circular comparison that always favours uplift; it was replaced by the measured held-out comparison."),
    P("**Threats to validity.** The 30-seed extension was decided after a marginal 5-seed result (disclosed; doubling every Holm p for two looks still leaves all five Hillstrom B models below 0.05). Splits overlap, so profit bands are percentiles, not confidence intervals. Rupee values, the exchange rate and costs are assumptions, and the data are from a US retailer in 2008, so the product's estimates apply only to similar customers."),
  );

  // 13 -----------------------------------------------------------
  const steps = [
    ["1. Purpose & Requirements Specification", "Rank customers by the visit uplift an e-mail causes, decide who to contact for a given cost and value, and state the evidence honestly. Requirements: no test leakage, a pre-specified test, reproducible runs on one laptop, a usable tool."],
    ["2. Data Acquisition & Understanding", "Obtain randomised experiments with treatment, outcome and pre-treatment features (Hillstrom, Criteo); verify checksums; confirm balance between arms (SMD) and measure the raw effect."],
    ["3. Data Preparation", "Build binary-treatment datasets, keep duplicates, exclude post-treatment variables (Criteo exposure), downcast types, and log every decision."],
    ["4. Experimental Design", "Stratified 60/20/20 splits over 30 pre-registered seeds; encoders fitted on train rows; validation reserved for tuning and budget choice; test scored once."],
    ["5. Model Selection", "A naive response baseline plus five uplift estimators covering meta-learners, class transformation and a causal forest, so conclusions do not hinge on one method."],
    ["6. Training & Tuning", "LightGBM grids with early stopping on validation; causal-forest size from a scaling ladder within 2 h and 10 GB; checkpoints make interrupted runs resumable."],
    ["7. Evaluation & Statistical Testing", "Qini, AUUC, uplift@k and deciles; corrected resampled t-test with Holm; rupee simulation with validation-chosen budgets and a cost crossover."],
    ["8. Interpretation & Calibration", "SHAP on a high-fidelity surrogate, causal-forest importance, model-free segment tests, personas, and an isotonic map from predicted to measured uplift."],
    ["9. Deployment & Integration", "FastAPI service with a shared scoring module, Next.js planner with in-browser plan arithmetic, Streamlit evidence app, and a 5.9 MB model bundle for running without retraining."],
    ["10. Testing, Monitoring & Maintenance", "92 Python tests (incl. parity with saved predictions and Streamlit-vs-API label parity), 19 unit tests, 13 browser tests (offline, 50k rows), generated README numbers and a disk guard."],
  ];
  add(H1("ML System - 10 Design Steps"), ...steps.flatMap(([h, t]) => [H3(h), P(t, { after: 80 })]));

  // 14 -----------------------------------------------------------
  add(H1("Advantages, Limitations and Future Enhancements"),
    H2("14.1 Advantages"),
    B("Ranks customers by the change a campaign causes, not by how likely they are to act anyway."),
    B("Conclusions rest on a pre-registered, multiple-comparison-corrected test over 30 splits, with negative results reported."),
    B("Turns rankings into a rupee decision with a cost-crossover analysis; the product shows measured results next to model estimates."),
    B("Explanations are cross-checked by model-free segment tests; scores are calibrated to measured uplift."),
    B("Runs on one laptop, offline after build, from a 5.9 MB model bundle; every number in the README is generated."),
    H2("14.2 Limitations"),
    B("Training data are a US retailer's 2008 experiment; rupee values, exchange rate and costs are assumptions."),
    B("Only e-mail was tested; unsubscribes and annoyance were not measured."),
    B("The calibration map was learned on single-seed scores and is applied to the 30-model mean; it was fitted on the same test rows that produced the evidence."),
    B("Conversion and spend outcomes are too sparse for confirmatory claims; Criteo was evaluated on 5 splits only."),
    B("Reasons explain a surrogate of one seed's model (R² 0.998 for that model, 0.86 against the 30-model mean)."),
    H2("14.3 Future Enhancements"),
    B("Run a controlled test on an Indian retailer's customers and refit the models and calibration on that data."),
    B("Add the X-learner, DR-learner and uplift trees; support multiple treatments (which offer, which channel)."),
    B("Hold out a separate calibration set; add drift monitoring and a periodic re-test of the uplift-vs-naive verdict."),
    B("Optimise budgets under constraints (per-segment caps, fairness) and deploy as a hosted service with authentication."),
  );

  // 15 -----------------------------------------------------------
  add(H1("Conclusion"),
    P("This project built an uplift-modelling system from raw experiment files to a working campaign planner and tested it more strictly than is usual. On the women's e-mail experiment, uplift models rank customers significantly better than a response model on all 30 pre-registered splits, because the e-mail's effect clearly depends on past women's-wear purchases. On the men's e-mail and Criteo experiments they do not, and the report says so."),
    P("Better ranking only becomes more profit when contact is limited or costly: for the women's e-mail, at an all-in cost of ₹10 to ₹45 per contact, or when only part of the list can be contacted. For plain e-mail with no limit, contacting everyone is best. The calibrated planner reproduces this, recommending near-blanket e-mailing at ₹5 and targeting at ₹26, in line with the held-out evidence. The main lesson is that uplift modelling is a decision tool whose value depends on the effect's heterogeneity and on the cost-to-value ratio. Reporting both alongside the measured results is what makes the tool trustworthy."),
  );

  // 16 -----------------------------------------------------------
  const vis = [
    [path.join(R("screenshots/web"), "01_landing.png"), "fig 1. Product UI landing page"],
    [A("web_row_reasons.png"), "fig 2. Ranked customers; an opened row shows the calibrated effect, spread and three reasons"],
    [path.join(R("screenshots/web"), "06_plan_bad_csv.png"), "fig 3. Row-level validation report for an uploaded CSV with errors"],
    [path.join(R("screenshots/web"), "07_customer.png"), "fig 4. Single-customer check: persona, calibrated effect, uplift gauge and reasons"],
    [path.join(R("screenshots/web"), "09_about.png"), "fig 5. How it works: evidence, calibration and honest limits"],
    [path.join(R("screenshots/web"), "10_api_down.png"), "fig 6. Clear error state when the planning service is not running"],
    [path.join(R("screenshots"), "00_landing.png"), "fig 7. Streamlit evidence app: home"],
    [path.join(R("screenshots"), "05_story_step5.png"), "fig 8. Walkthrough step 5: the money (cost crossover)"],
    [A("st_comparison.png"), "fig 9. Analyst page: model comparison with 30-seed Holm verdicts"],
    [A("st_planner_top.png"), "fig 10. Analyst page: campaign planner with test profit by strategy"],
    [A("st_segments.png"), "fig 11. Analyst page: segment insights from the raw experiment"],
    [path.join(R("screenshots"), "11_analyst_persona.png"), "fig 12. Analyst persona page (same scoring as the product API)"],
  ];
  add(H1("Visuals"), ...vis.flatMap(([f, c]) => Figure(f, c, 560, 640)));

  // 17 -----------------------------------------------------------
  const refs = [
    "K. Hillstrom, “The MineThatData E-Mail Analytics and Data Mining Challenge,” MineThatData, 2008.",
    "E. Diemert, A. Betlei, C. Renaudin and M.-R. Amini, “A Large Scale Benchmark for Uplift Modeling,” in Proc. AdKDD & TargetAd Workshop (KDD), 2018.",
    "N. J. Radcliffe and P. D. Surry, “Real-World Uplift Modelling with Significance-Based Uplift Trees,” Stochastic Solutions, White Paper, 2011.",
    "P. Rzepakowski and S. Jaroszewicz, “Decision trees for uplift modeling with single and multiple treatments,” Knowledge and Information Systems, vol. 32, no. 2, pp. 303–327, 2012.",
    "M. Jaskowski and S. Jaroszewicz, “Uplift modeling for clinical trial data,” ICML Workshop on Clinical Data Analysis, 2012.",
    "S. R. Künzel, J. S. Sekhon, P. J. Bickel and B. Yu, “Metalearners for estimating heterogeneous treatment effects using machine learning,” PNAS, vol. 116, no. 10, pp. 4156–4165, 2019.",
    "S. Wager and S. Athey, “Estimation and Inference of Heterogeneous Treatment Effects using Random Forests,” Journal of the American Statistical Association, vol. 113, no. 523, pp. 1228–1242, 2018.",
    "V. Chernozhukov, D. Chetverikov, M. Demirer, E. Duflo, C. Hansen, W. Newey and J. Robins, “Double/debiased machine learning for treatment and structural parameters,” The Econometrics Journal, vol. 21, no. 1, pp. C1–C68, 2018.",
    "F. Devriendt, D. Moldovan and W. Verbeke, “A literature survey and experimental evaluation of the state-of-the-art in uplift modeling: A stepping stone toward the development of prescriptive analytics,” Big Data, vol. 6, no. 1, pp. 13–41, 2018.",
    "P. Gutierrez and J.-Y. Gérardy, “Causal Inference and Uplift Modelling: A Review of the Literature,” in Proc. Machine Learning Research (PAPIs), vol. 67, pp. 1–13, 2017.",
    "C. Nadeau and Y. Bengio, “Inference for the Generalization Error,” Machine Learning, vol. 52, no. 3, pp. 239–281, 2003.",
    "S. Holm, “A Simple Sequentially Rejective Multiple Test Procedure,” Scandinavian Journal of Statistics, vol. 6, no. 2, pp. 65–70, 1979.",
    "S. M. Lundberg and S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” in Advances in Neural Information Processing Systems 30, 2017.",
    "G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye and T.-Y. Liu, “LightGBM: A Highly Efficient Gradient Boosting Decision Tree,” in Advances in Neural Information Processing Systems 30, 2017.",
    "B. Zadrozny and C. Elkan, “Transforming classifier scores into accurate multiclass probability estimates,” in Proc. 8th ACM SIGKDD, pp. 694–699, 2002.",
    "K. Battocchi, E. Dillon, M. Hei, G. Lewis, P. Oka, M. Oprescu and V. Syrgkanis, “EconML: A Python Package for ML-Based Heterogeneous Treatment Effects Estimation,” Microsoft Research, 2019. [Software]",
    "W. G. Cochran, “The combination of estimates from different experiments,” Biometrics, vol. 10, no. 1, pp. 101–129, 1954.",
    "scikit-uplift: uplift modeling in scikit-learn style in Python, version 0.5.1. [Software]",
    "S. Athey and G. Imbens, “Recursive partitioning for heterogeneous causal effects,” PNAS, vol. 113, no. 27, pp. 7353–7360, 2016.",
  ];
  add(H1("References"), ...refs.map((r, i) => new Paragraph({ spacing: { after: 60 }, indent: { left: 440, hanging: 440 },
    children: [new TextRun({ text: `[${i + 1}]\t${r}`, size: 20 })], tabStops: [{ type: TabStopType.LEFT, position: 440 }] })));
  return out;
}

// ------------------------------------------------------------------ document
const footer = new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [
  new TextRun({ text: `RV College of Engineering  |  ${YEAR}  |  Page `, size: 18, color: "666666" }),
  new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "666666" })] })] });
const header = new Header({ children: [new Paragraph({ alignment: AlignmentType.CENTER, border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "BBBBBB", space: 4 } },
  children: [new TextRun({ text: SHORT_TITLE, size: 18, color: "666666", italics: true })] })] });

const doc = new Document({
  creator: STUDENTS.map(([n]) => n).join(", "),
  title: TITLE,
  description: "AIML Lab-EL report, RV College of Engineering",
  styles: {
    default: { document: { run: { font: "Calibri", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: "Calibri", size: 30, bold: true, color: NAVY },
        paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, keepLines: true, outlineLevel: 0,
          border: { bottom: { style: BorderStyle.SINGLE, size: 14, color: BLUE, space: 4 } } } },
      { id: "Sub", name: "Subheading", basedOn: "Normal", next: "Normal",
        run: { font: "Calibri", size: 24, bold: true, color: NAVY },
        paragraph: { spacing: { before: 140, after: 80 }, keepNext: true, keepLines: true } },
      { id: "Sub3", name: "Subheading 3", basedOn: "Normal", next: "Normal",
        run: { font: "Calibri", size: 22, bold: true, color: NAVY },
        paragraph: { spacing: { before: 80, after: 20 }, keepNext: true } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [
    { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
    { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 1080, hanging: 360 } } } }] }] },
  sections: [
    { properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440, header: 708, footer: 708 } } },
      children: [...cover(), ...certificate(), ...declaration(), ...toc()] },
    { properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440, header: 708, footer: 708 } } },
      headers: { default: header }, footers: { default: footer }, children: body() },
  ],
});

fs.mkdirSync(path.join(HERE, "out"), { recursive: true });
Packer.toBuffer(doc).then((buf) => {
  const f = path.join(HERE, "out", "Uplift_Modelling_AIML_EL_Report.docx");
  fs.writeFileSync(f, buf);
  console.log("wrote", f, (buf.length / 1e6).toFixed(1), "MB");
});
