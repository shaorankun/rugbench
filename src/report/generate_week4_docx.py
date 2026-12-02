"""Generate the complete Week 4 Project Report (.docx) strictly following
IS355_Week4_Project_Report_Template.docx and IS355_Week4_Project_Requirements_VIE.docx.

Output:
    docs/Group5_Trunginator_IS355_Week4_Project.docx
"""
import os
from docx import Document
from docx.shared import Cm, Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

OUT_DOCX = os.path.join("docs", "Group5_Trunginator_IS355_Week4_Project.docx")
FIG_DIR = os.path.join("results", "figures")

NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x4B, 0x55, 0x63)


def set_cell_shading(cell, fill_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table, color="B0BEC5"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_cell_margins(cell, top=55, bottom=55, left=85, right=85):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run("IS355 Week 4 Project Report · Group 5 – Trunginator · Page ")
    run.font.name = "Times New Roman"
    run.font.size = Pt(9.5)
    run.font.color.rgb = MUTED
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r2 = p.add_run()
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(9.5)
    r2.font.color.rgb = MUTED
    r2._r.append(fldChar1)
    r2._r.append(instrText)
    r2._r.append(fldChar2)
    r2._r.append(fldChar3)


def configure_doc() -> Document:
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.0)
        sec.right_margin = Cm(2.0)
        sec.different_first_page_header_footer = True
        add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = DARK
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.space_before = Pt(0)

    for level, size, before, after in [(1, 14, 10, 4), (2, 13, 9, 3), (3, 12, 7, 2)]:
        h = doc.styles[f"Heading {level}"]
        h.font.name = "Times New Roman"
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = NAVY
        h.paragraph_format.space_before = Pt(before)
        h.paragraph_format.space_after = Pt(after)
        h.paragraph_format.keep_with_next = True

    return doc


def add_p(doc, text="", bold_prefix=None, italic=False, space_after=4, align=WD_ALIGN_PARAGRAPH.LEFT, size=12):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(size)
    if text:
        r = p.add_run(text)
        r.italic = italic
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
    return p


def add_bullet(doc, bold_prefix, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(2.5)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        r0.bold = True
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(11.5)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    return p


def add_kv_table(doc, rows, col_widths_cm=(4.2, 12.8), header=None, font_size=10.0):
    ncols = len(rows[0]) if rows else len(header)
    total_rows = len(rows) + (1 if header else 0)
    tbl = doc.add_table(rows=total_rows, cols=ncols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    r_idx = 0
    if header:
        hdr_cells = tbl.rows[0].cells
        for i, htxt in enumerate(header):
            hdr_cells[i].text = ""
            p = hdr_cells[i].paragraphs[0]
            p.paragraph_format.line_spacing = 1.08
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(htxt)
            run.bold = True
            run.font.name = "Times New Roman"
            run.font.size = Pt(font_size)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            set_cell_shading(hdr_cells[i], "1B365D")
            set_cell_margins(hdr_cells[i], top=50, bottom=50, left=70, right=70)
            hdr_cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if col_widths_cm:
                hdr_cells[i].width = Cm(col_widths_cm[i])
        r_idx = 1

    for idx, row in enumerate(rows):
        cells = tbl.rows[r_idx + idx].cells
        bg = "F8FAFC" if (header and idx % 2 == 1) else None
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.paragraph_format.line_spacing = 1.08
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(str(val))
            run.font.name = "Times New Roman"
            run.font.size = Pt(font_size)
            if not header and i == 0:
                run.bold = True
                set_cell_shading(cells[i], "EEF3F8")
            elif bg:
                set_cell_shading(cells[i], bg)
            set_cell_margins(cells[i], top=45, bottom=45, left=70, right=70)
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.TOP
            if col_widths_cm:
                cells[i].width = Cm(col_widths_cm[i])

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(3)
    return tbl


def add_figure(doc, img_path, caption, width_cm=16.5):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(img_path, width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(6)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r.font.color.rgb = MUTED


def add_step_card(doc, title, data):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.font.color.rgb = NAVY

    rows = [
        ("Purpose", data["purpose"]),
        ("Input", data["input"]),
        ("Processing", data["processing"]),
        ("Parameters", data["parameters"]),
        ("Libraries / tools", data["tools"]),
        ("Output", data["output"]),
        ("Runs", data["runs"]),
        ("Correctness check", data["check"]),
        ("Errors & edge cases", data["errors"]),
        ("Est. run time", data["time"]),
        ("Improvement", data["improvement"]),
    ]
    add_kv_table(doc, rows, col_widths_cm=(3.5, 13.5), font_size=9.5)


def add_scenario_card(doc, title, data):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.0)
    r.font.color.rgb = NAVY

    rows = [
        ("Objective", data["objective"]),
        ("Preconditions", data["preconditions"]),
        ("Input data", data["input"]),
        ("Steps", data["steps"]),
        ("Expected result", data["expected"]),
        ("Pass / fail criterion", data["criterion"]),
        ("Runs & environment", data["runs"]),
    ]
    add_kv_table(doc, rows, col_widths_cm=(3.5, 13.5), font_size=9.5)


def build_report():
    doc = configure_doc()

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    for txt, sz, bold, sp in [
        ("UNIVERSITY OF INFORMATION TECHNOLOGY – VNU-HCM", 13, True, 2),
        ("FACULTY OF INFORMATION SYSTEMS", 13, True, 24),
        ("IS355 – BLOCKCHAIN TECHNOLOGY", 14, True, 10),
        ("WEEK 4 PROJECT REPORT", 20, True, 6),
        ("Detailed Method & Test Plan", 15, True, 14),
        ("RugBench: A Fair Benchmark of Five Machine Learning Methods\nfor Rug Pull Detection on Public Datasets", 14, True, 28),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(sp)
        r = p.add_run(txt)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(sz)
        if sz >= 14:
            r.font.color.rgb = NAVY

    add_kv_table(
        doc,
        [
            ("Group", "5 – Trunginator"),
            ("Class", "IS355.R11.CTTT.1"),
            ("Project title", "RugBench: A Fair Benchmark of Five Machine Learning Methods for Rug Pull Detection on Public Datasets"),
            ("Repository", "https://github.com/shaorankun/rugbench"),
            ("Submission date", "26/11/2026"),
        ],
        col_widths_cm=(4.2, 12.8),
        font_size=11.0,
    )

    p_city = doc.add_paragraph()
    p_city.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_city.paragraph_format.space_before = Pt(48)
    r = p_city.add_run("Ho Chi Minh City, 2026")
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.bold = True

    doc.add_page_break()

    # =========================================================================
    # PART A. INFORMATION
    # =========================================================================
    doc.add_heading("A. INFORMATION", level=1)
    add_kv_table(
        doc,
        [
            ("Course", "IS355 – Blockchain Technology"),
            ("Project title", "RugBench: A Fair Benchmark of Five Machine Learning Methods for Rug Pull Detection on Public Datasets"),
            ("Group", "5 – Trunginator"),
            ("Class", "IS355.R11.CTTT.1"),
            ("Repository", "https://github.com/shaorankun/rugbench"),
            ("Submission date", "26/11/2026"),
        ],
        col_widths_cm=(4.0, 13.0),
        font_size=10.0,
    )

    add_p(doc, "Members and Week 4 contribution", bold_prefix="", space_after=3, size=11.5).runs[0].bold = True
    add_kv_table(
        doc,
        [
            ("1", "Lu Nguyen Hai Trieu (Leader)", "23521656", "Built Step 3 split pipeline & experiment.yaml; ran ML pilot; wrote Sections 1.2 (Steps 3–5), 1.4, 2.1, 2.4–2.6", "20%"),
            ("2", "Dinh Anh Khoa", "23520733", "Built build_d3_features.py (185 bytecode features); updated Figure 1 & Figure 3; wrote D3 shortcut scenarios (T1-03, T2-02)", "20%"),
            ("3", "Nguyen Dat", "23520256", "Designed Step 6a Python reporter specification; wrote T6 end-to-end scenarios & environment section (1.5)", "20%"),
            ("4", "Nguyen Duc Trung", "23521677", "Built download_d1/d2.py & clean_d1/d2.py; verified D1 columns and D2 non-event-level release; wrote Steps 1–2 & T7", "20%"),
            ("5", "Le Anh Tuan", "23521710", "Implemented Vyper 0.4.3 contracts (MockToken, RugRiskRegistry, GuardedPool); ran Titanoboa pilot gas & tests; wrote Sections 1.3, T3–T5", "20%"),
        ],
        header=("No.", "Full name", "Student ID", "Week 4 tasks", "Share"),
        col_widths_cm=(1.0, 4.3, 2.2, 8.2, 1.3),
        font_size=9.5,
    )

    add_p(doc, "Response to Week 3 feedback", space_after=3, size=11.5).runs[0].bold = True
    add_kv_table(
        doc,
        [
            ("1", "[High] Confirm before Week 5 whether SolRPDS (D2) includes pool event-level logs for pre-removal windows (I2); if absent, switch to fallback.",
             "Verified Hugging Face repo DeFiLab/SolRPDS (14 items total): only 4 yearly pool-aggregate CSV/JSON files (2021–11/2024; 116,304 valid rows, 63,520 unique pools, 33,358 MINTs) exist—no event-level logs. Officially switched I2 to fallback: compare 5 original aggregate features (features_d2_orig.csv) vs. 6 leakage-reduced features excluding all removal and LAST_* columns (features_d2_noleak.csv), plus unseen-MINT evaluation.",
             "Sec. 1.1, 1.2 (Step 2), 2.1 (H2), T1-02"),
            ("2", "[High] Confirm exact number of columns and meaning of W1, Q1–Q4 in TM-RugPull (D1) from author code/repo.",
             "Downloaded dataset.xlsx from official repo mohamadpishdar/RugPull-Defender (commit 6e94a453) and inspected data/README.md. Confirmed 1,000 rows x 27 columns (1 label, 8 ID/leakage cols including project end date, 18 raw features -> 33 numeric features after one-hot encoding). Q1–Q4 are MaxPrice (Quarter 1..4). No column is named W1 in dataset.xlsx (W1/W2/W3 are modality names in the author's Rug-Pull Defender paper; the Excel sheet contains 6 Google-result columns for title, website, and X profile at day 1 and duration/2).",
             "Sec. 1.2 (Steps 1–2)"),
            ("3", "[Medium] Select the 7,000 registry alert threshold on the validation set (with precision/recall); discuss compromised/erroneous reporter risks and consider score TTL.",
             "Added validation-set threshold tuning (maximizing validation MCC on D1's 160-project validation split; pilot shows LightGBM achieves Precision 0.9685, Recall 0.9685 at 7,000 bps and XGBoost achieves Precision 0.9836, Recall 0.9449 at 7,600 bps). Added configurable score_ttl: uint256 (default 604,800 s = 7 days) and is_score_fresh() to RugRiskRegistry.vy. Added dedicated out-of-scope/edge security scenarios T4-05 (compromised/erroneous reporter) and T4-06 (stale score expiry) documenting what blockchain guarantees vs. cannot guarantee.",
             "Sec. 1.2 (Step 6b), 1.3, 1.4, T4-05, T4-06"),
        ],
        header=("#", "Feedback item", "What we changed", "Section"),
        col_widths_cm=(0.8, 4.6, 8.8, 2.8),
        font_size=9.3,
    )

    add_p(doc, "Changes since the Week 3 report", space_after=2, size=11.5).runs[0].bold = True
    add_bullet(doc, "D1 source URL & schema verified: ", "Corrected repository URL from RugPullDefender to mohamadpishdar/RugPull-Defender (commit 6e94a453); confirmed 8 blockchains (1,000 rows x 27 raw cols -> 33 cleaned numeric features).")
    add_bullet(doc, "I2 switched to registered fallback (D2): ", "Confirmed SolRPDS lacks event-level swap/liquidity logs; I2 now evaluates original aggregate features (features_d2_orig.csv) against removal-free features (features_d2_noleak.csv) and documents the 4 trailing UTF-8 BOM rows dropped to recover exactly 63,520 pools.")
    add_bullet(doc, "RugRiskRegistry.vy enhanced with TTL: ", "Added score_ttl: uint256 (default 7 days), set_score_ttl(), and is_score_fresh() so stale scores automatically cease to block pool swaps unless refreshed by a reporter.")
    add_bullet(doc, "Local EVM tool: ", "Adopted Vyper 0.4.3 + Titanoboa for fast deterministic EVM gas profiling and unit/property testing alongside Ape/Anvil and Sepolia testnet for live latency and end-to-end tests.")

    # =========================================================================
    # PART B. CONTENT — 1. DETAILED METHOD
    # =========================================================================
    doc.add_heading("B. CONTENT", level=1)
    doc.add_heading("1. Detailed Method", level=2)

    # 1.1 Updated workflow diagram
    doc.add_heading("1.1. Updated workflow diagram", level=3)
    add_p(doc, "Figure 1 shows the updated RugBench pipeline across Steps 1–7, marking improvements I1–I4, the off-chain/on-chain boundary (Step 6a -> Step 6b), and the exact data artifact passed on every arrow. Step numbering matches Section 1.2 exactly.")
    add_figure(doc, os.path.join(FIG_DIR, "fig1_updated_workflow.png"),
               "Figure 1. Updated end-to-end workflow of RugBench showing off-chain ML benchmarking (Steps 1–6a) and on-chain Vyper contracts (Steps 6b–7) with improvements I1–I4.")
    add_kv_table(
        doc,
        [
            ("Step 2 box updated for I2 fallback & verified D1/D3 counts", "Reflects verified D1 (33 cleaned features), D2 no-leak fallback (5 orig vs. 6 no-leak features across 116,304 rows), and D3 (185 features, 9 conflict rugs excluded)."),
            ("Step 4 & Step 6b updated with validation threshold and 7-day TTL", "Directly addresses Week 3 Medium feedback: decision threshold is tuned on validation set and RugRiskRegistry enforces configurable score_ttl."),
        ],
        header=("Change to the diagram", "Reason"),
        col_widths_cm=(7.0, 10.0),
        font_size=9.5,
    )

    # 1.2 Step-by-step specification
    doc.add_heading("1.2. Step-by-step specification", level=3)
    add_p(doc, "Every step below specifies exact inputs, pseudo-code/formulas, parameters, library versions, outputs, correctness checks, edge-case handling, and measured or estimated run times. Outputs of Step k match the exact file paths and schemas consumed by Step k+1.")

    add_step_card(doc, "Step 1 · Data collection & integrity hashing", {
        "purpose": "Acquire D1, D2, and D3 from authoritative public repositories with cryptographic provenance (commit/revision SHA and SHA-256 checksums) so all downstream experiments are 100% reproducible.",
        "input": "D1: GitHub API/raw URL mohamadpishdar/RugPull-Defender (data/dataset.xlsx, commit 6e94a453). D2: Hugging Face DeFiLab/SolRPDS (dataset/CSV/{2021,2022,2023,Jan_2024-Nov_2024}.csv, 33.56 MB). D3: Figshare artifact e6e7cce0b6574770e7ce (Dataset.zip, 10.71 MB, manually downloaded due to WAF HTTP 202).",
        "processing": "1. Query GitHub / Hugging Face API for latest commit/revision SHA.\n2. Stream each file in 64 KB chunks; update hashlib.sha256() incrementally.\n3. For D3, open Dataset.zip via zipfile.ZipFile and verify Rug-Bytecode.zip & Normal-Bytecode.zip integrity.\n4. Save manifest.json per dataset recording source URL, revision SHA, byte size, and SHA-256 hex digest.",
        "parameters": "chunk_size = 65,536 bytes; HTTP timeout = 120 s (prevents partial downloads on large CSVs).",
        "tools": "Python 3.13.7 (urllib.request, hashlib, zipfile, json).",
        "output": "data/raw/d1_tm_rugpull/dataset.xlsx (558,939 B, SHA-256: 27da51d4…); data/raw/d2_solrpds/*.csv (4 files, 33.56 MB); data/raw/d3_rphunter/Dataset.zip (10.71 MB, SHA-256: 1e176ece…); plus manifest.json in each folder.",
        "runs": "Off-chain: src/data/download_d1.py, src/data/download_d2.py, src/data/verify_d3.py.",
        "check": "Verify non-zero file sizes, valid ZIP structure (no BadZipFile), exact row counts (D1=1,000; D2=116,308 raw incl. 4 BOM rows; D3=645 rug + 1,675 benign = 2,320 files), and stable SHA-256 across re-runs.",
        "errors": "HTTP timeout -> retry up to 3x; Figshare WAF HTTP 202 -> documented manual browser download + automated verify_d3.py SHA-256 verification.",
        "time": "Measured: D1 ~2 s, D2 ~15 s (at ~2.2 MB/s), D3 verify ~0.4 s.",
        "improvement": "–",
    })

    add_step_card(doc, "Step 2 · Data cleaning, feature extraction & leakage/shortcut separation", {
        "purpose": "Transform raw heterogeneous files (Excel, yearly CSVs, hex bytecode) into numeric, leakage-free feature tables while isolating label-defining columns (I2) and compiler-era/clone structures (I3).",
        "input": "Raw files from Step 1 (dataset.xlsx, 4 SolRPDS CSVs, Dataset.zip). Example D3 input: 0xFAE0…29A5.txt containing 8,694 hex chars ('0x6080604052…736f6c634300080f0033').",
        "processing": "D1 (clean_d1.py):\n  1. Strip column whitespace; map class {scam->1, normal->0}; keep start_date as YYYY-MM-DD metadata.\n  2. Drop leakage/ID cols: project end date, Project Title, Sign, Smart Contract links, raw URLs.\n  3. Strip '\\xa0', '\\n', ',' from 6 dirty numeric columns (recovers 66 valid values); coerce 6 invalid tokens ('ROBIN HOOD', datetime, '-') to NaN (no imputation here).\n  4. Apply x' = log1p(x) to all 16 non-negative numeric cols (compresses Total Variance max 3.19e117 -> 269.8).\n  5. Add has_website, has_x_profile; unify FANTOM->FTM; one-hot encode Blockchain (8) & Blockchain Type (7).\nD2 (clean_d2.py, I2):\n  1. Concatenate 4 CSVs with source_year; drop 4 trailing UTF-8 BOM NaN rows -> 116,304 rows (63,520 unique pools, 33,358 MINTs); encode Inactive=1, Active=0.\n  2. Drop LAST_POOL_ACTIVITY_TIMESTAMP, LAST_SWAP_TIMESTAMP, LAST_SWAP_TX_ID.\n  3. Build features_d2_orig.csv (5 log1p aggregate cols) and features_d2_noleak.csv (6 cols: log1p added liq, log1p #adds, log1p avg_added_per_add, first_hour, first_dow, first_month; strictly zero removal cols).\nD3 (build_d3_features.py, I3):\n  1. Strip trailing Solidity CBOR metadata (length in last 2 bytes) -> extract 24 era_* features (bzzr0/bzzr1/ipfs, solc minor/patch, init 6080/6060, PUSH29 dispatcher, SHR/SHL/CHAINID/PUSH0).\n  2. Compute dup_group = id(SHA-256(code_no_meta)); flag 6 label-conflicting clone groups (391 tokens; exclude 9 conflicting rug tokens in d3_features_clean.csv).\n  3. Disassemble code_no_meta skipping PUSH1..32 immediates -> 6 size features, 12 risky 4-byte selector groups (sel_*), and 143 relative opcode frequencies op_k = count(k) / n_instructions.",
        "parameters": "log1p base = e; D3 CBOR metadata length bounds = [10, 256] bytes; 12 risky selector groups covering 72 known 4-byte Keccak-256 signatures.",
        "tools": "Python 3.13.7, pandas 2.3.3, NumPy 2.3.5, openpyxl.",
        "output": "features_d1.csv (1,000 x 36, 33 features) + d1_schema.json; features_d2_orig.csv (116,304 x 12, 5 features) & features_d2_noleak.csv (116,304 x 13, 6 features) + d2_schema.json; d3_features.csv (2,320 x 193, 185 features), d3_features_clean.csv (2,311 x 193) + d3_features_groups.json.",
        "runs": "Off-chain: src/data/clean_d1.py, src/data/clean_d2.py, src/data/build_d3_features.py.",
        "check": "Asserts verify: D1=1,000 rows (599/401), 0 inf, no end_date; D2=63,520 unique pools, zero 'remove'/'ratio'/'last' columns in noleak; D3=2,320 tokens (645/1,675), 1,146 duplicate tokens, 6 conflict groups (391 tokens, 9 excluded rugs).",
        "errors": "Corrupt numeric strings -> coerced to NaN and logged in schema JSON; odd-length hex bytecode -> truncate trailing nibble; negative values before log1p -> assert fails loudly.",
        "time": "Measured: D1 ~1.2 s, D2 ~4.5 s, D3 ~5.8 s (total ~11.5 s).",
        "improvement": "I2 (D2 removal-free feature set vs. original [1]); I3 (D3 metadata stripping, clone grouping, conflict removal, and 24 explicit era_* flags vs. [4]).",
    })

    add_step_card(doc, "Step 3 · Leakage-free splitting & common Optuna protocol", {
        "purpose": "Enforce identical, time- and clone-aware evaluation splits and an equal hyperparameter tuning budget across all five methods so performance differences are attributable to algorithms rather than split or tuning bias (I1).",
        "input": "Processed CSVs and schema/group JSONs from Step 2.",
        "processing": "1. D1: parse start_date via pd.to_datetime; sort ascending by (start_date, row_id). Split: oldest 640 = train (<=2022-11-17), next 160 = val (2022-11-29..2023-09-08), newest 200 = test (2023-09-13..2025-01-18).\n2. D2: forward split: train = ts < 2023-10-01 (12,926), val = 2023-10-01..2023-12-31 (7,946), train_full = 2021–2023 (20,872), test = 2024 (95,432; plus unseen-MINT subset = 54,760). Repro split: train = 2022 (3,694), test = 2021 (1,702). Fair-TabPFN split: stratified 10,000-row subsample of train_full per seed 0..4. Drift split: train 2021–2022 (5,396), test 2023 (15,476) and 2024 (95,432).\n3. D3: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed) grouped by dup_group for seeds 0..4 (25 runs). Repeat on same_era_bzzr0 subset (1,653 tokens: 1,606 benign, 47 rug).\n4. Tuning (Optuna TPE, 50 trials/method): fit SimpleImputer(median) and StandardScaler (LR only) STRICTLY inside training fold; maximize validation MCC.",
        "parameters": "seeds = [0, 1, 2, 3, 4]; Optuna sampler = TPESampler(seed=0); n_trials = 50; fair_sample_size = 10,000 (TabPFN limit).",
        "tools": "Python 3.13.7, scikit-learn 1.8.0, Optuna 4.x, PyYAML 6.x.",
        "output": "artifacts/splits/{d1_splits, d2_splits, d3_splits, split_summary}.json; artifacts/params/{dataset}_{method}_best.json.",
        "runs": "Off-chain: src/benchmark/build_splits.py (implemented & verified) and src/benchmark/tune_models.py.",
        "check": "Asserts verify zero index intersection across train/val/test, strict max(train_date) <= min(val_date) <= min(test_date) on D1, and zero shared dup_group across train/test in every D3 fold.",
        "errors": "String-date lexicographic sort bug -> prevented by mandatory pd.to_datetime() parsing; empty positive class in rare same-era fold -> verified all 5 folds contain positive examples via StratifiedGroupKFold.",
        "time": "Measured: build_splits.py ~2.1 s. Estimated Optuna tuning (50 trials x 4 tuned models): D1 ~1 min, D2 ~4 min, D3 ~4 min.",
        "improvement": "I1 (replaces reverse-time split of [1], untuned single run of [2], and non-grouped split of [4]).",
    })

    add_step_card(doc, "Step 4 · Model training & validation threshold selection", {
        "purpose": "Train all five classifiers under identical folds, class-imbalance handling, and seeds, and select the on-chain risk threshold strictly on the validation set.",
        "input": "Feature matrices from Step 2, split indices and frozen Optuna parameters from Step 3.",
        "processing": "1. For each dataset d in {D1, D2_orig, D2_noleak, D2_10k, D3_all, D3_era, D3_noera, D3_same_era} and seed s in 0..4:\n   a. Fit Pipeline(SimpleImputer('median'), [StandardScaler if LR], Classifier(best_params, seed=s)) on train split.\n   b. Predict probabilities p_val on validation split and p_test on test split.\n2. Threshold selection (addresses Week 3 feedback): grid-search tau in {0.10, 0.11, ..., 0.90} maximizing MCC(y_val, p_val >= tau); record Precision(tau) and Recall(tau). Convert to registry basis points: threshold_bps = round(tau * 10,000).\n3. Serialize winning model to artifacts/models/best_model.pkl and compute model_id = SHA-256(file bytes).",
        "parameters": "Class imbalance: class_weight='balanced' (LR, RF, LGBM) or scale_pos_weight = #neg/#pos (XGB); TabPFN uses default pre-trained weights on Colab T4 GPU. Search spaces listed in Section 1.4.",
        "tools": "scikit-learn 1.8.0, XGBoost 3.x, LightGBM 4.x, TabPFN (Google Colab T4 GPU), joblib, hashlib.",
        "output": "artifacts/models/{dataset}_{method}_seed{s}.pkl, artifacts/models/best_model.pkl, and prediction CSVs (row_id, y_true, p_rug).",
        "runs": "Off-chain: src/benchmark/train_eval.py (CPU local for LR/RF/XGB/LGBM; Colab notebook for TabPFN).",
        "check": "Verify all predicted probabilities satisfy 0.0 <= p_rug <= 1.0 with zero NaNs; verify deterministic reproduction on fixed seed.",
        "errors": "TabPFN >10,000-row OOM -> restricted strictly to D1 (800), D3 (~1,850/fold), and D2 fair 10k split; LR non-convergence -> max_iter=1000 with StandardScaler.",
        "time": "Measured pilot (default params, 4 models across D1–D3): 67.9 s total (~0.01–1.65 s/fit). Full 5-seed tuned suite estimated ~15 min CPU + ~10 min Colab GPU for TabPFN.",
        "improvement": "I1 (equal tuning budget + 10k fair comparison with TabPFN); validation-based threshold selection.",
    })

    add_step_card(doc, "Step 5 · Statistical evaluation, shortcut index (SDI) & SHAP explanation", {
        "purpose": "Compare methods rigorously with confidence intervals and paired hypothesis tests, quantify leakage (I2) and shortcut dependence (I3), and explain top risk drivers via SHAP.",
        "input": "Test probability CSVs from Step 4 and published baseline metrics from [1], [2], [4].",
        "processing": "1. Compute MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)), F1, PR-AUC, ROC-AUC at tau=0.5 (and sensitivity check at tau_val).\n2. D1 & D2 fixed test sets: 1,000-resample stratified bootstrap 95% CI; paired McNemar chi-square test with Holm-Bonferroni correction.\n3. D3 (25 fold-seed runs): Nadeau-Bengio corrected resampled t-test [18]: t = d_bar / sqrt((1/k + n_test/n_train) * s_d^2), k=25, n_test/n_train = 1/4.\n4. Shortcut-Dependence Index (I3): SDI(m) = F1(m, all) - F1(m, same_era_bzzr0).\n5. Compute SHAP TreeExplainer values on top tree model for D1 and D3; export summary bar/beeswarm plots.",
        "parameters": "n_bootstrap = 1,000; alpha = 0.05; multiple-testing correction = Holm-Bonferroni.",
        "tools": "scikit-learn 1.8.0, SciPy 1.16.3, SHAP, Matplotlib 3.10.8.",
        "output": "results/tables/benchmark.csv, results/tables/shortcut.csv, results/tables/stats_tests.csv, results/figures/shap_*.png.",
        "runs": "Off-chain: src/benchmark/evaluate.py.",
        "check": "Verify MCC in [-1, 1]; check bootstrap CI contains point estimate; verify SDI matches manual F1(all) - F1(same_era).",
        "errors": "Zero predicted positives (e.g., RF on same-era D3) -> MCC and F1 safely return 0.0 via zero_division=0 (documented honestly rather than dropped).",
        "time": "Estimated ~2–3 min total (bootstrap 1,000 resamples + SHAP TreeExplainer).",
        "improvement": "I1 (per-dataset statistical testing), I2 (leakage drop quantification), I3 (SDI metric).",
    })

    add_step_card(doc, "Step 6a · Off-chain Python reporter (Off-chain -> On-chain bridge)", {
        "purpose": "Score tokens using the frozen best model, compute cryptographic commitments (feature_hash, model_id), and submit signed transactions to RugRiskRegistry.vy.",
        "input": "best_model.pkl, token address + canonical feature row (JSON), registry contract address, REPORTER_PRIVATE_KEY (loaded strictly from .env).",
        "processing": "1. Load best_model.pkl; assert SHA-256(best_model.pkl) == registered model_id.\n2. Predict p_rug = model.predict_proba(X)[:, 1]; compute score = int(round(p_rug * 10000)) clipped to [0, 10000].\n3. Canonicalize feature dict: json.dumps(row, sort_keys=True, separators=(',',':')) with floats rounded to 6 decimals -> feature_hash = SHA-256(utf8_bytes).\n4. Record t_score = time.time(); send submit_score(token, score, feature_hash, model_id) or submit_batch(items[:50]) via Ape/web3.py.\n5. Wait for 1 confirmation receipt; record t_confirmed, gas_used, tx_hash, latency_s = t_confirmed - t_score.",
        "parameters": "max_batch = 50; tx_timeout = 120 s; max_retries = 3 with 1.2x priority fee bump on replacement.",
        "tools": "Python 3.13.7, Ape / web3.py, python-dotenv, hashlib.",
        "output": "Signed EVM transactions + results/tables/reporter_log.csv (token, score, flagged, feature_hash, model_id, tx_hash, gas_used, latency_s).",
        "runs": "Off-chain: src/reporter/submit_scores.py -> broadcasts to Anvil / Sepolia.",
        "check": "Read back registry.get_record(token) via eth_call; assert on-chain score, feature_hash, and model_id match local log byte-for-byte.",
        "errors": "Missing .env key -> fail fast before RPC call; nonce-too-low / stuck tx -> query pending nonce and resubmit with +20% maxPriorityFeePerGas; RPC rate limit -> exponential backoff (2 s, 4 s, 8 s).",
        "time": "Scoring <0.05 s/batch; Anvil confirmation <0.05 s; Sepolia confirmation estimated median 7–15 s/tx.",
        "improvement": "I4 (verifiable off-chain-to-on-chain bridge; raw features stay off-chain to save gas while SHA-256 guarantees integrity).",
    })

    add_step_card(doc, "Step 6b · RugRiskRegistry.vy (On-chain risk storage)", {
        "purpose": "Maintain a tamper-evident, role-gated, TTL-aware registry of token risk scores readable synchronously by DeFi smart contracts in the same transaction.",
        "input": "Owner admin calls (add_reporter, remove_reporter, register_model, set_threshold, set_score_ttl) and Reporter calls (submit_score, submit_batch).",
        "processing": "1. Validate caller role (owner or reporters[msg.sender]).\n2. Validate bounds: token != 0x0, score <= 10000, feature_hash != 0x0, models[model_id] == True.\n3. Compute flagged = (score >= threshold); write RiskRecord struct to records[token] with block.timestamp and msg.sender; emit RiskScored.\n4. View is_high_risk(token): return False if updated_at == 0 or (score_ttl > 0 and block.timestamp > updated_at + score_ttl); else return score >= threshold.",
        "parameters": "MAX_SCORE = 10,000; MAX_BATCH = 50; initial threshold = validation-tuned bps (pilot default 7,000); initial score_ttl = 604,800 s (7 days).",
        "tools": "Vyper 0.4.3, Titanoboa / Ape, Anvil, Sepolia.",
        "output": "Updated storage slot records[token] and indexed RiskScored event; boolean answers for get_record(), is_score_fresh(), is_high_risk().",
        "runs": "On-chain: contracts/contracts/RugRiskRegistry.vy.",
        "check": "Unit & property tests (T3, T4) verify all asserts, events, batch consistency, and TTL expiry via time_travel(604801).",
        "errors": "Unauthorized call -> revert 'not owner'/'not reporter'; invalid bounds -> revert 'score > 10000'/'unregistered model'/'empty batch'.",
        "time": "Measured pilot gas (Titanoboa): submit_score first write = 158,892 gas; overwrite = 26,904 gas; submit_batch(50) = 6,906,324 gas (138,126.5 gas/token).",
        "improvement": "I4 (makes ML scores composable on-chain with SHA-256 auditability and TTL freshness control).",
    })

    add_step_card(doc, "Step 7 · GuardedPool.vy & rug pull simulation", {
        "purpose": "Demonstrate an AMM DEX pool that enforces on-chain risk checks before every swap and liquidity deposit, and quantify protection and gas overhead.",
        "input": "Immutable registry, token_a (MockToken SCAM), token_b (MockToken mWETH); calls add_liquidity, swap, remove_liquidity.",
        "processing": "1. On add_liquidity / swap: call _check_risk(token, accept_risk) -> staticcall registry.is_high_risk(token).\n   - If True and not accept_risk -> revert 'high-risk token'.\n   - If True and accept_risk -> staticcall registry.records(token), emit RiskWarning(msg.sender, token, score), proceed.\n2. Constant-product swap (0.3% fee): amount_out = (amount_in * 997 * R_out) // (R_in * 1000 + amount_in * 997); assert amount_out >= min_out and amount_out < R_out.\n3. Update reserves and transfer ERC-20 tokens under @nonreentrant lock; emit Swap / LiquidityAdded / LiquidityRemoved.",
        "parameters": "AMM fee = 0.30% (997/1000) following Uniswap V2 [6], [9]; simulation uses 5 victim wallets buying 10 mWETH each.",
        "tools": "Vyper 0.4.3, Titanoboa / Ape, Anvil, Sepolia.",
        "output": "Transaction receipts (success or 'high-risk token' revert), Swap/RiskWarning events, results/tables/gas_report.csv.",
        "runs": "On-chain: contracts/contracts/GuardedPool.vy & MockToken.vy.",
        "check": "Invariant x * y >= k_old after every swap; Run 1 (unflagged) allows 5/5 victim swaps; Run 2 (flagged) blocks 5/5 swaps with accept_risk=False and emits RiskWarning when accept_risk=True.",
        "errors": "Zero amount, invalid token, empty pool, slippage exceeded, insufficient LP shares -> explicit revert messages; reentrancy -> blocked by @nonreentrant.",
        "time": "Measured pilot gas: add_liquidity (first) = 199,120 gas; swap (unflagged) = 57,473 gas; swap (flagged, accept_risk=True) = 61,097 gas (+3,624 gas warning overhead); remove_liquidity = 32,020 gas.",
        "improvement": "I4 (adds synchronous on-chain risk gating absent in standard AMMs [6]).",
    })

    # 1.3 Smart contract specification
    doc.add_heading("1.3. Smart contract specification", level=3)
    add_p(doc, "All three contracts (MockToken.vy, RugRiskRegistry.vy, GuardedPool.vy) are already implemented and compiled cleanly under Vyper 0.4.3 in contracts/contracts/.")

    add_p(doc, "State variables", space_after=2, size=11.0).runs[0].bold = True
    add_kv_table(
        doc,
        [
            ("RugRiskRegistry.owner", "address", "Administrator managing reporters, models, threshold, and TTL", "Set in __init__ (immutable role)"),
            ("RugRiskRegistry.threshold", "uint16", "High-risk cutoff in basis points (0–10,000; validation-tuned, default 7,000)", "owner via set_threshold"),
            ("RugRiskRegistry.score_ttl", "uint256", "Validity duration in seconds (default 604,800 = 7 days; 0 = no expiry)", "owner via set_score_ttl"),
            ("RugRiskRegistry.reporters", "HashMap[address, bool]", "Whitelist of authorized off-chain reporter accounts", "owner via add/remove_reporter"),
            ("RugRiskRegistry.models", "HashMap[bytes32, bool]", "Registered ML model IDs (SHA-256 of serialized model artifact)", "owner via register_model"),
            ("RugRiskRegistry.model_metadata", "HashMap[bytes32, bytes32]", "SHA-256 hash of training config / evaluation metadata per model_id", "owner via register_model"),
            ("RugRiskRegistry.records", "HashMap[address, RiskRecord]", "Latest {score, flagged, feature_hash, model_id, updated_at, reporter} per token", "reporters via submit_score / batch"),
            ("GuardedPool.registry, token_a, token_b", "immutable(IRugRiskRegistry / address)", "Registry contract and token pair addresses", "Set once in __init__"),
            ("GuardedPool.reserve_a, reserve_b, total_shares", "uint256", "Pool token reserves and total LP shares (x * y = k)", "add/remove_liquidity, swap"),
            ("GuardedPool.shares", "HashMap[address, uint256]", "LP share balance of each liquidity provider", "add/remove_liquidity"),
        ],
        header=("Name", "Type (Vyper 0.4.3)", "Meaning", "Who can change it"),
        col_widths_cm=(4.2, 3.6, 5.7, 3.5),
        font_size=9.0,
    )

    add_p(doc, "External functions", space_after=2, size=11.0).runs[0].bold = True
    add_kv_table(
        doc,
        [
            ("add_reporter(_reporter)", "owner", "msg.sender==owner ('not owner'); _reporter!=0 ('zero address'); !reporters[_reporter] ('already reporter')", "reporters[r]=True", "ReporterUpdated", "~45k (pilot: 45,389)"),
            ("remove_reporter(_reporter)", "owner", "msg.sender==owner; reporters[_reporter] ('not a reporter')", "reporters[r]=False", "ReporterUpdated", "~28k"),
            ("register_model(_id, _meta)", "owner", "owner; _id!=0 ('empty model_id'); _meta!=0 ('empty metadata_hash'); !models[_id] ('model already registered')", "models[id]=True; model_metadata[id]=meta", "ModelRegistered", "~68k (pilot: 68,192)"),
            ("set_threshold(_new_thr)", "owner", "owner; _new_thr<=10000 ('threshold > 10000')", "threshold=_new_thr", "ThresholdChanged", "~23k (pilot: 23,042)"),
            ("set_score_ttl(_new_ttl)", "owner", "owner ('not owner')", "score_ttl=_new_ttl", "ScoreTTLChanged", "~23k"),
            ("submit_score(tok, sc, fh, mid)", "reporter", "reporters[sender] ('not reporter'); tok!=0 ('zero token'); sc<=10000 ('score > 10000'); fh!=0 ('empty feature_hash'); models[mid] ('unregistered model')", "records[tok]=RiskRecord(...)", "RiskScored", "158k cold / 27k warm (pilot: 158,892 / 26,904)"),
            ("submit_batch(items[<=50])", "reporter", "reporters[sender]; len(items)>0 ('empty batch'); per-item checks above", "records[tok_i]=RiskRecord(...) for each i", "RiskScored x N", "N=10: 1.40M; N=50: 6.91M (138k/tok)"),
            ("get_record / is_score_fresh / is_high_risk", "anyone (view)", "None (read-only)", "None", "None", "0 off-chain (~2.6k–5k staticcall)"),
            ("add_liquidity(a, b, accept)", "anyone", "a>0 & b>0 ('zero amount'); risk check ('high-risk token'); ERC20 transferFrom; minted>0 ('zero shares'); @nonreentrant", "reserves+=a,b; shares+=minted", "LiquidityAdded (+RiskWarning)", "~199k first (pilot: 199,120)"),
            ("remove_liquidity(shares)", "LP holder", "shares>0 ('zero shares'); balance>=shares ('insufficient shares'); total_shares>0 ('empty pool'); out>0 ('zero output'); @nonreentrant", "reserves-=a,b; shares-=s", "LiquidityRemoved", "~32k (pilot: 32,020)"),
            ("swap(tok_in, amt, min_out, accept)", "anyone", "valid token ('invalid token'); amt>0 ('zero amount'); non-empty pool ('empty pool'); risk check both tokens ('high-risk token'); out>=min_out ('slippage exceeded'); out<res_out ('insufficient liquidity'); @nonreentrant", "res_in+=amt; res_out-=out", "Swap (+RiskWarning)", "57k unflagged / 61k warned (pilot: 57,473 / 61,097)"),
        ],
        header=("Function (params)", "Role", "Checks (assert)", "State change", "Event", "Est. / Pilot gas"),
        col_widths_cm=(3.2, 1.5, 4.7, 2.7, 2.2, 2.7),
        font_size=8.4,
    )

    add_p(doc, "State machine", space_after=2, size=11.0).runs[0].bold = True
    add_p(doc, "Each token tracked by RugRiskRegistry follows a four-state lifecycle (Figure 2), governing whether GuardedPool permits or reverts swaps.")
    add_figure(doc, os.path.join(FIG_DIR, "fig2_contract_state_machine.png"),
               "Figure 2. State machine of a token risk record in RugRiskRegistry.vy and its enforcement in GuardedPool.vy.")
    add_kv_table(
        doc,
        [
            ("UNSCORED", "submit_score / batch", "LOW_RISK_FRESH or HIGH_RISK_FRESH", "Authorized reporter; score <= 10,000; registered model_id"),
            ("LOW_RISK_FRESH", "submit_score / set_threshold", "HIGH_RISK_FRESH", "New score >= threshold or owner lowers threshold <= score"),
            ("HIGH_RISK_FRESH", "submit_score / set_threshold", "LOW_RISK_FRESH", "New score < threshold or owner raises threshold > score"),
            ("LOW_RISK_FRESH / HIGH_RISK_FRESH", "block.timestamp advance", "EXPIRED (STALE)", "score_ttl > 0 and block.timestamp > updated_at + score_ttl"),
            ("EXPIRED (STALE)", "submit_score / batch", "LOW_RISK_FRESH or HIGH_RISK_FRESH", "Reporter submits fresh score; updated_at refreshed"),
            ("Any state", "submit_score by non-reporter / score>10000 / unregistered model", "– FORBIDDEN", "Must revert ('not reporter' / 'score > 10000' / 'unregistered model')"),
            ("HIGH_RISK_FRESH", "GuardedPool.swap(..., accept_risk=False)", "– FORBIDDEN", "Must revert ('high-risk token'); reserves unchanged"),
        ],
        header=("From state", "Trigger / Function", "To state", "Condition / who"),
        col_widths_cm=(3.5, 4.2, 3.6, 5.7),
        font_size=8.8,
    )

    add_p(doc, "Events and off-chain interaction", space_after=2, size=11.0).runs[0].bold = True
    add_kv_table(
        doc,
        [
            ("ReporterUpdated", "reporter*, allowed", "Audit log, dashboard"),
            ("ModelRegistered", "model_id*, metadata_hash", "Python reporter startup check, auditors"),
            ("ThresholdChanged / ScoreTTLChanged", "old_value, new_value", "Dashboard, governance audit"),
            ("RiskScored", "token*, score, flagged, feature_hash, model_id*, reporter*", "Streamlit demo, audit verifier"),
            ("RiskWarning", "user*, token*, score", "Trader alerts, rug pull simulation log"),
            ("Swap / LiquidityAdded / LiquidityRemoved", "trader*/provider*, token_in*/amounts, shares", "Simulation verification, gas/latency logger"),
        ],
        header=("Event", "Fields (* = indexed)", "Read by"),
        col_widths_cm=(4.8, 6.7, 5.5),
        font_size=9.2,
    )
    add_p(doc, "Off-chain <-> on-chain interaction: The Python reporter (src/reporter/submit_scores.py) signs transactions using Ape/web3.py with an EOA loaded exclusively from the REPORTER_PRIVATE_KEY environment variable in a git-ignored .env file (never committed to Git). Before sending, the reporter checks model_id registration via staticcall. If a transaction reverts or times out after 120 s on Sepolia, the reporter logs the error, queries the pending nonce, and retries up to 3 times with a +20% priority fee bump. What blockchain guarantees vs. does not guarantee: RugRiskRegistry guarantees score integrity (SHA-256 feature_hash), provenance (model_id, reporter, timestamp), immutability of historical events, and synchronous enforcement in GuardedPool; it does NOT guarantee that off-chain input features are accurate, that the ML model is infallible, or that a compromised reporter key will not submit false scores (analyzed explicitly in T4-05).")

    # 1.4 Model and algorithm details
    doc.add_heading("1.4. Model and algorithm details", level=3)
    add_kv_table(
        doc,
        [
            ("Algorithm", "Linear L2-regularized classifier", "Bagging of decision trees [14]", "Gradient-boosted trees (level-wise) [12]", "Gradient-boosted trees (leaf-wise) [13]", "Pre-trained tabular transformer [11]", "Boosted decision stumps (SolRPDS baseline [1])"),
            ("Hyperparameters & search space", "C in [1e-3, 1e2] (log); max_iter=1000", "n_estimators in [200,1000]; max_depth in [3,30]; min_samples_leaf in [1,20]", "n_estimators in [200,1000]; lr in [0.01,0.3]; max_depth in [3,10]; subsample, colsample in [0.5,1.0]", "n_estimators in [200,1000]; num_leaves in [15,255]; lr in [0.01,0.3]; feature_fraction in [0.5,1.0]", "Default pre-trained weights (no gradient tuning)", "Default scikit-learn settings (reproduction E1 only)"),
            ("Tuning budget", "Optuna TPE, 50 trials on val MCC", "Optuna TPE, 50 trials on val MCC", "Optuna TPE, 50 trials on val MCC", "Optuna TPE, 50 trials on val MCC", "Zero-shot / in-context (equal 10k sample on D2)", "None (matches [1])"),
            ("Imbalance handling", "class_weight='balanced'", "class_weight='balanced'", "scale_pos_weight = #neg/#pos", "class_weight='balanced'", "Native calibrated probabilities", "Default"),
            ("Decision threshold", "Primary 0.50; validation-tuned tau_val maximizing val MCC reported + mapped to uint16 bps for Registry", "Same", "Same", "Same", "Same", "0.50"),
            ("Leakage prevention", "Temporal split (D1, D2), clone GroupKFold (D3), imputer & scaler fitted inside train fold only", "Same (no scaler needed)", "Same", "Same", "Same (+ 10k stratified train subsample on D2)", "Reproduces [1] reverse split for E1 only"),
        ],
        header=("Item", "Logistic Reg.", "Random Forest", "XGBoost", "LightGBM", "TabPFN", "AdaBoost (Base)"),
        col_widths_cm=(2.4, 2.4, 2.4, 2.7, 2.7, 2.3, 2.1),
        font_size=8.2,
    )

    # 1.5 Implementation environment
    doc.add_heading("1.5. Implementation environment and reproducibility", level=3)
    add_kv_table(
        doc,
        [
            ("Hardware (local)", "Intel Core i5-10300H (4 cores / 8 threads @ 2.50 GHz), 8 GB RAM (7.8 GB usable), NVIDIA GeForce GTX 1650"),
            ("Hardware (GPU cloud)", "Google Colab (NVIDIA T4 16 GB VRAM) dedicated to TabPFN inference"),
            ("OS & Python", "Windows 11 (10.0.26200), Python 3.13.7 (primary ML & Vyper environment)"),
            ("Blockchain tools", "Vyper 0.4.3, Titanoboa (exact local EVM gas & unit testing), Ape / Anvil (local node & scripts), Ethereum Sepolia testnet"),
            ("Key ML libraries", "NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.8.0, XGBoost 3.x, LightGBM 4.x, Optuna 4.x, SciPy 1.16.3, SHAP, Matplotlib 3.10.8, pytest, Hypothesis"),
            ("Networks & RPC", "Local Titanoboa / Anvil (functional tests T3, security T4, gas T5); Ethereum Sepolia via Alchemy/Infura public RPC (confirmation latency T5, E2E T6)"),
            ("Random seeds", "Fixed seeds [0, 1, 2, 3, 4] for all splits, subsamples, and model trainings"),
            ("Repository & run commands", "https://github.com/shaorankun/rugbench\n1) python src/data/clean_d1.py && python src/data/clean_d2.py && python src/data/build_d3_features.py\n2) python src/benchmark/build_splits.py && py -3.13 src/benchmark/run_pilot.py\n3) py -3.13 contracts/scripts/pilot_gas_and_tests.py"),
        ],
        col_widths_cm=(4.0, 13.0),
        font_size=9.5,
    )

    # =========================================================================
    # PART B.2 — TEST PLAN (PRE-REGISTERED)
    # =========================================================================
    doc.add_heading("2. Test Plan", level=2)
    add_p(doc, "This section serves as our pre-registered test plan for Weeks 5–8. All scenarios, repetition counts, and acceptance criteria are fixed prior to running the full tuned benchmark; any later deviation will be documented with justification in the final report.")

    # 2.1 RQs and hypotheses
    doc.add_heading("2.1. Research questions and hypotheses", level=3)
    add_kv_table(
        doc,
        [
            ("RQ1", "H1: Under the unified leakage-free protocol (I1), no single model wins on all three datasets; gradient boosting (XGBoost/LightGBM) or Random Forest outperforms Logistic Regression by >= +0.05 MCC on D1 and D3.", "MCC (plus F1, PR-AUC)", "95% bootstrap CI of paired MCC diff > 0 (D1, D2) and Holm-corrected p < 0.05 (McNemar / Nadeau-Bengio t-test)", "T1-01, T1-04, T2-03"),
            ("RQ2", "H2: Removing label-defining removal columns from SolRPDS (I2 fallback: orig -> noleak) decreases mean test MCC on 2024 data by >= 0.04 across tree models.", "Delta MCC = MCC(orig) - MCC(noleak)", "Paired MCC drop >= 0.04 with 95% CI > 0 across 5 seeds", "T1-02, T2-01"),
            ("RQ2", "H3: Every tabular classifier trained on D3 exhibits severe compiler-era shortcut dependence (I3), with SDI = F1(all) - F1(same_era_bzzr0) >= 0.50.", "SDI (F1 drop)", "SDI >= 0.50 for all 5 methods; corrected t-test p < 0.01", "T1-03, T2-02"),
            ("RQ3", "H4: Temporal distribution shift from 2021–2022 to 2024 degrades D2 no-leak MCC by >= 0.05 compared to 2023 test performance.", "MCC(2023) - MCC(2024)", "Positive drop >= 0.05 MCC across models", "T7-01, T7-02"),
            ("RQ4", "H5: Batching 50 risk scores in RugRiskRegistry.submit_batch reduces per-token gas by >= 10% vs. single submit_score, while GuardedPool's risk check adds <= 10,000 gas per swap and blocks 100% of default victim swaps in the rug pull simulation.", "Gas/token, extra swap gas, % blocked swaps", "Batch-50 saving >= 10%; swap warning overhead <= 10,000 gas; 5/5 victim swaps revert; Sepolia median latency <= 20 s", "T3-*, T4-*, T5-01, T5-02, T6-01, T6-02"),
        ],
        header=("RQ", "Hypothesis (falsifiable)", "Primary metric", "Accepted if", "Scenarios"),
        col_widths_cm=(1.1, 5.7, 2.8, 4.7, 2.7),
        font_size=8.8,
    )

    # 2.2 Test scenario overview
    doc.add_heading("2.2. Test scenario overview", level=3)
    add_kv_table(
        doc,
        [
            ("T1-01", "T1", "Main benchmark on D1 (5 tuned models vs. untuned LROO baseline [2])", "H1, I1", "Python / Colab", "5 seeds"),
            ("T1-02", "T1", "D2 baseline repro (2022->2021) + forward orig vs. no-leak (I2)", "H2, I1, I2", "Python", "5 seeds"),
            ("T1-03", "T1", "D3 clone-grouped 5-fold CV (all, era_only, no_era, same_era) & SDI", "H3, I1, I3", "Python / Colab", "5 folds x 5 seeds (25)"),
            ("T1-04", "T1", "Fair 10,000-row D2 comparison including TabPFN vs. full-data models", "H1, I1", "Python / Colab", "5 seeds"),
            ("T2-01", "T2", "Validation threshold sensitivity on D1 (0.50 vs. 0.70 vs. val-optimal tau)", "I4, Feedback #3", "Python", "5 seeds"),
            ("T2-02", "T2", "D3 conflict-group sensitivity (exclude 9 rugs vs. all 391 conflict tokens)", "I3", "Python", "5 folds x 5 seeds"),
            ("T2-03", "T2", "D2 unseen-MINT & non-quote-token ablation (filtering SOL/USDC/USDT)", "I2", "Python", "5 seeds"),
            ("T3-*", "T3", "Contract functional tests for all 12 external functions (Table 2)", "I4", "Titanoboa/Anvil", "1 determ. each + 200 fuzz"),
            ("T4-01..06", "T4", "Security & abuse: unauthorized, out-of-bounds, unregistered model, reentrancy/slippage, compromised reporter (design limit), TTL expiry", "H5, I4", "Titanoboa/Anvil", "1 determ. + 200 Hypothesis"),
            ("T5-01", "T5", "Gas profiling: submit_score (cold/warm), submit_batch (1/10/50), pool ops", "H5, I4", "Titanoboa/Anvil", "10 calls / config"),
            ("T5-02", "T5", "Confirmation latency & ETH cost on Sepolia testnet (2 time windows)", "H5, I4", "Sepolia", "30 tx / main fn"),
            ("T6-01", "T6", "End-to-end: D1 test tokens -> Reporter -> RugRiskRegistry -> hash verify", "H5, I4", "Anvil & Sepolia", "3 fresh runs"),
            ("T6-02", "T6", "End-to-end rug pull simulation (Run 1 unguarded vs. Run 2 guarded, 5 victims)", "H5, I4", "Anvil & Sepolia", "3 fresh runs"),
            ("T7-01", "T7", "Temporal drift on D2: train 2021–2022 -> test 2023 vs. 2024", "H4", "Python", "5 seeds"),
            ("T7-02", "T7", "Cross-chain & token-subset robustness on D1 (ETH vs. BSC)", "H1, RQ3", "Python", "5 seeds"),
        ],
        header=("ID", "Cat.", "What it tests", "Linked to", "Environment", "Runs"),
        col_widths_cm=(1.7, 1.0, 6.7, 2.1, 2.5, 3.0),
        font_size=8.6,
    )
    add_p(doc, "Table 1. Overview of all pre-registered test scenarios (T1–T7).", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10.0)

    # 2.3 Test scenario details
    doc.add_heading("2.3. Test scenario details", level=3)

    add_scenario_card(doc, "T1-01 · Main benchmark on D1 (TM-RugPull) vs. LROO baseline", {
        "objective": "Compare all 5 tuned methods under the unified temporal protocol (I1) and test H1 against the untuned LROO baseline [2].",
        "preconditions": "features_d1.csv (1,000 x 33) and d1_splits.json frozen at M2; Optuna 50 trials completed on train (640) / val (160).",
        "input": "D1 train_full (800, <=2023-09-08) and temporal test (200, >=2023-09-13; 74.5% rug pull).",
        "steps": "1. Run untuned baseline models (matching LROO [2]) on d1_splits.\n2. Train all 5 tuned methods across seeds 0..4.\n3. Compute MCC, F1, PR-AUC, ROC-AUC, 95% bootstrap CIs (1,000 resamples), and paired McNemar tests.",
        "expected": "Tree/foundation models achieve MCC 0.80–0.88 and F1 0.94–0.97 (vs. LR MCC 0.68–0.73), slightly below [2]'s 0.982 due to strict temporal cutoff and clean features (Section 2.5).",
        "criterion": "Pass if 95% CI of paired MCC difference (top tree model minus LR) excludes 0 and McNemar Holm-adjusted p < 0.05.",
        "runs": "5 seeds x 5 methods on 1 temporal split; Python 3.13 (CPU) + Colab T4 GPU (TabPFN).",
    })

    add_scenario_card(doc, "T1-02 · D2 (SolRPDS) baseline reproduction & removal-feature leakage test (I2)", {
        "objective": "Reproduce [1]'s reverse-time setup (2022->2021) and quantify the performance drop from features_d2_orig to features_d2_noleak on forward 2024 data (H2, I2).",
        "preconditions": "features_d2_orig.csv (5 features), features_d2_noleak.csv (6 features), and d2_splits.json frozen at M2.",
        "input": "Repro split (3,694 train / 1,702 test); Forward split (20,872 train / 95,432 test).",
        "steps": "1. Train AdaBoost, RF, XGB on repro split (2022->2021) and record deviation from [1] Table 4.\n2. Tune and train LR, RF, XGB, LGBM on forward split with orig features and again with noleak features across 5 seeds.\n3. Compute paired Delta MCC = MCC(orig) - MCC(noleak) with 95% bootstrap CI.",
        "expected": "Forward MCC drops from ~0.44–0.47 (orig) to ~0.38–0.40 (noleak) for boosting models (Delta >= +0.05 MCC). Repro 2022->2021 without LAST_* timestamps scores far below [1]'s 0.977 (pilot: 0.16–0.22 MCC), confirming label leakage in [1].",
        "criterion": "H2 accepted if paired Delta MCC >= 0.04 and 95% bootstrap CI > 0 for boosting models.",
        "runs": "5 seeds x 4 full-data methods x 2 feature tables; Python 3.13.",
    })

    add_scenario_card(doc, "T1-03 · D3 (RPHunter) clone-grouped benchmark & Shortcut-Dependence Index (I3)", {
        "objective": "Evaluate all 5 methods with clone-grouped CV across 4 feature settings and compute SDI = F1(all) - F1(same_era_bzzr0) (H3, I3).",
        "preconditions": "d3_features_clean.csv (2,311 tokens, 1,304 clone groups) and d3_splits.json frozen at M2.",
        "input": "Four settings: all (185 f), era_only (24 f), no_era (161 f), same_era_bzzr0 (1,653 tokens, 161 f).",
        "steps": "1. Run 5-fold StratifiedGroupKFold x 5 seeds (25 runs) for all 5 methods in each setting.\n2. Verify zero clone overlap per fold.\n3. Compute SDI per method and Nadeau-Bengio corrected resampled t-tests across 25 runs.",
        "expected": "All, era_only, and no_era reach F1 0.92–0.97 (matching/exceeding RPHunter's 0.945), while same_era_bzzr0 collapses to F1 0.05–0.30, yielding SDI = 0.65–0.95 for every method.",
        "criterion": "H3 accepted if SDI >= 0.50 for all 5 methods with corrected t-test p < 0.01.",
        "runs": "5 folds x 5 seeds (25 runs) x 5 methods x 4 settings; Python 3.13 + Colab GPU.",
    })

    add_scenario_card(doc, "T1-04 · Fair 10,000-row comparison with TabPFN on D2", {
        "objective": "Compare all 5 methods including TabPFN on identical 10,000-row stratified training subsamples of D2 (no-leak) to eliminate sample-size advantage.",
        "preconditions": "d2_splits.json fair_10k_by_seed frozen.",
        "input": "10,000 stratified rows from 2021–2023 per seed; evaluated on full 2024 test set (95,432 rows).",
        "steps": "1. Train all 5 methods on fair_10k_by_seed[s] for s in 0..4.\n2. Compare MCC and training/inference wall-clock time against full-data (20,872-row) models from T1-02.",
        "expected": "All 5 methods achieve MCC 0.37–0.41; TabPFN matches tree models within ±0.02 MCC while requiring 10–30x longer inference time on 95k test rows.",
        "criterion": "Report 95% bootstrap CI and McNemar comparison; document time-accuracy trade-off.",
        "runs": "5 seeds x 5 methods; Python 3.13 + Colab T4 GPU.",
    })

    add_scenario_card(doc, "T2-01 / T2-02 / T2-03 · Ablation & sensitivity scenarios", {
        "objective": "Measure sensitivity to (T2-01) registry alert threshold on D1 validation set, (T2-02) excluding all 391 conflict-group tokens on D3, and (T2-03) filtering unseen MINTs & major quote tokens (SOL/USDC/USDT) on D2.",
        "preconditions": "Frozen models from T1-01..T1-03.",
        "input": "D1 val (160) & test (200); D3 sensitivity subset (1,929 tokens); D2 unseen-MINT (54,760) & non-quote (62,168) test subsets.",
        "steps": "1. Sweep tau in [0.10, 0.90] on D1 validation; compare Precision/Recall/MCC at 0.50, 0.70, and tau_val.\n2. Re-run D3 CV after dropping all 391 conflict tokens.\n3. Re-evaluate D2 no-leak predictions on unseen-MINT and non-quote subsets.",
        "expected": "T2-01: tau_val yields Precision >= 0.96, Recall >= 0.93 on D1 val. T2-02: D3 F1 shifts <= ±0.02. T2-03: D2 unseen-MINT MCC drops to ~0.20–0.28 (pilot: 0.203–0.257), revealing quote-token inflation.",
        "criterion": "All sensitivity deltas logged with 95% CIs; optimal validation threshold selected and frozen for Step 6b.",
        "runs": "5 seeds (T2-01, T2-03) and 5 folds x 5 seeds (T2-02); Python 3.13.",
    })

    add_p(doc, "Functional tests (T3) — Table 2 covers every external function of RugRiskRegistry.vy and GuardedPool.vy:", space_after=2, size=10.5)
    add_kv_table(
        doc,
        [
            ("T3-01", "add_reporter", "owner adds valid addr -> reporters[r]==True, ReporterUpdated", "non-owner -> 'not owner'; zero addr -> 'zero address'; duplicate -> 'already reporter'"),
            ("T3-02", "remove_reporter", "owner revokes active reporter -> reporters[r]==False, event", "non-owner -> 'not owner'; non-reporter -> 'not a reporter'"),
            ("T3-03", "register_model", "owner registers non-zero id & meta -> models[id]==True, event", "non-owner -> 'not owner'; empty id -> 'empty model_id'; duplicate -> 'model already registered'"),
            ("T3-04", "set_threshold", "owner sets 7600 -> threshold==7600, ThresholdChanged", "non-owner -> 'not owner'; 10001 -> 'threshold > 10000'"),
            ("T3-05", "set_score_ttl", "owner sets 86400 -> score_ttl==86400, ScoreTTLChanged", "non-owner -> 'not owner'"),
            ("T3-06", "submit_score", "reporter submits (tok, 8500, fh, mid) -> stored, RiskScored", "non-reporter -> 'not reporter'; score=10001 -> 'score > 10000'; unknown mid -> 'unregistered model'"),
            ("T3-07", "submit_batch", "reporter submits 10 valid items -> all 10 stored, 10 events", "non-reporter -> 'not reporter'; empty list -> 'empty batch'; 1 bad item -> full tx reverts"),
            ("T3-08", "get_record / is_score_fresh / is_high_risk", "returns exact struct & True when score>=thr & fresh", "unscored token -> updated_at==0, is_high_risk==False; expired -> is_score_fresh==False"),
            ("T3-09", "add_liquidity", "unflagged pair, amt>0 -> mints isqrt(a*b) shares, event", "amt==0 -> 'zero amount'; flagged & accept=False -> 'high-risk token'"),
            ("T3-10", "remove_liquidity", "LP burns shares -> receives proportional tokens, event", "shares==0 -> 'zero shares'; shares>balance -> 'insufficient shares'"),
            ("T3-11", "swap (unflagged)", "valid token_in, amt>0, min_out met -> updates reserves, Swap", "bad token -> 'invalid token'; amt==0 -> 'zero amount'; min_out too high -> 'slippage exceeded'"),
            ("T3-12", "swap (flagged)", "flagged token with accept_risk=True -> succeeds + emits RiskWarning", "flagged token with accept_risk=False -> reverts 'high-risk token', reserves unchanged"),
        ],
        header=("ID", "Function", "Valid case -> expected", "Rejected case -> expected revert"),
        col_widths_cm=(1.4, 3.0, 5.8, 6.8),
        font_size=8.6,
    )
    add_p(doc, "Table 2. Functional test matrix (T3) covering all 12 external functions of RugRiskRegistry.vy and GuardedPool.vy.", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10.0)

    add_scenario_card(doc, "T4-01..T4-04 · Core smart contract security & fuzzing tests", {
        "objective": "Verify access control, input boundary enforcement, atomicity of batch writes, and AMM slippage/reentrancy protection.",
        "preconditions": "Contracts deployed on Titanoboa/Anvil; owner, reporter, attacker accounts funded.",
        "input": "T4-01: attacker calls submit_score/set_threshold/add_reporter. T4-02: boundary scores {0, 6999, 7000, 10000, 10001} and zero addresses/hashes. T4-03: batch of 10 items where item #9 has unregistered model_id. T4-04: malicious ERC-20 attempting reentrancy into swap() and extreme swap draining reserve_out.",
        "steps": "1. Execute each deterministic attack vector.\n2. Run Hypothesis property-based suite with 200 random (score, amount_in, reserves) inputs checking conservation x*y >= k and score <= 10000.",
        "expected": "T4-01 reverts 'not reporter'/'not owner'; T4-02 reverts 'score > 10000'/'zero token'; T4-03 reverts atomically leaving items #0–#8 unmodified; T4-04 reverts via @nonreentrant / 'insufficient liquidity'; all 200 Hypothesis cases preserve invariants.",
        "criterion": "100% of deterministic attack cases revert with exact messages and 200/200 fuzz cases pass.",
        "runs": "1 deterministic run per case + 200 Hypothesis cases; Titanoboa / Anvil.",
    })

    add_scenario_card(doc, "T4-05 & T4-06 · Edge-of-design security tests (Compromised reporter & TTL expiry)", {
        "objective": "Test threats at the boundary of our trust model (per Week 3 feedback): (T4-05) compromised/erroneous reporter submitting a false low score (500) for a confirmed rug pull or false high score (9900) for a benign token; (T4-06) stale score exceeding score_ttl (7 days).",
        "preconditions": "Reporter is authorized; SCAM token initially scored 9,200; score_ttl = 604,800 s.",
        "input": "T4-05: compromised reporter calls submit_score(SCAM, 500, fake_hash, model_id). T4-06: advance chain time by 604,801 s without refreshing score.",
        "steps": "1. (T4-05) Submit falsified score 500 -> verify GuardedPool now allows swaps (design limitation!). Demonstrate post-hoc detection via feature_hash mismatch against public off-chain features and mitigation via owner calling remove_reporter(compromised) + re-scoring.\n2. (T4-06) Time-travel +604,801 s -> assert is_score_fresh()==False and is_high_risk()==False -> refresh score -> assert protection restored.",
        "expected": "T4-05: Contract CANNOT prevent an authorized key from writing a valid-range false score (documented architectural boundary), but audit script detects SHA-256 feature_hash mismatch with 100% certainty and owner revocation blocks further writes. T4-06: Stale score expires cleanly at 604,801 s.",
        "criterion": "Audit mismatch detected, revocation reverts subsequent attacker calls ('not reporter'), and TTL expiry behaves deterministically.",
        "runs": "1 deterministic run each; Titanoboa / Anvil.",
    })

    add_scenario_card(doc, "T5-01 & T5-02 · On-chain gas profiling (Anvil) & confirmation latency (Sepolia)", {
        "objective": "Measure exact gas vs. input size and storage state (T5-01) and real-world Sepolia confirmation latency & ETH cost (T5-02) to test H5.",
        "preconditions": "Contracts deployed on Anvil (T5-01) and Sepolia (T5-02) with funded reporter account.",
        "input": "T5-01: submit_score (cold vs. warm overwrite), submit_batch at N in {1, 10, 50}, pool add_liquidity/swap(unflagged & warned)/remove_liquidity (10 distinct calls/config). T5-02: 30 txs per main function (submit_score, submit_batch(10), swap) split across 2 time windows (>=6 hours apart).",
        "steps": "1. Execute T5-01 on Anvil/Titanoboa; record exact gasUsed from receipts.\n2. Execute T5-02 on Sepolia; log t_send, t_confirmed, block_number, effectiveGasPrice, gasUsed; compute median, p95, max latency (never using Anvil for latency).",
        "expected": "T5-01: submit_score cold ~155k–162k gas, warm ~26k–30k gas; submit_batch(50) ~135k–142k gas/token (>=10% saving vs. single); swap warning overhead ~3.5k–4.5k gas. T5-02: Sepolia median 7–15 s (~1 block), p95 24–36 s (2–3 blocks).",
        "criterion": "H5 accepted if batch-50 saving >= 10%, swap overhead <= 10,000 gas, and measured gas within ±20% of EVM schedule estimate.",
        "runs": "T5-01: 10 calls/config (Anvil); T5-02: 30 txs x 3 main functions = 90 txs across 2 windows (Sepolia).",
    })

    add_scenario_card(doc, "T6-01 & T6-02 · End-to-end pipeline & simulated rug pull", {
        "objective": "Verify full off-chain-to-on-chain consistency (T6-01) and real-time trader protection during a simulated rug pull (T6-02).",
        "preconditions": "Fresh deployment of MockToken, RugRiskRegistry, and GuardedPool; frozen best_model.pkl.",
        "input": "T6-01: 10 real test tokens from D1. T6-02: creator deposits 10,000 SCAM + 1,000 mWETH; 5 victim wallets each attempt to swap 10 mWETH for SCAM; creator withdraws all LP shares.",
        "steps": "1. (T6-01) Score 10 tokens with Python reporter -> submit_batch -> query get_record on-chain -> verify 10/10 scores, feature_hashes, and model_ids match reporter_log.csv.\n2. (T6-02) Run 1 (no score): 5 victims buy, creator removes liquidity (victims lose mWETH). Run 2 (reporter flags SCAM >= threshold first): 5 victims attempt swap(accept_risk=False) -> all revert; 1 victim retries with accept_risk=True -> succeeds with RiskWarning.",
        "expected": "T6-01: 100% byte-exact match between off-chain JSON hashes and on-chain records across 3 fresh runs. T6-02: 0/5 blocked in Run 1; 5/5 blocked in Run 2 (accept_risk=False); 1/1 warned when accept_risk=True.",
        "criterion": "All assertions pass across 3 independent fresh deployments.",
        "runs": "3 full fresh runs (Anvil) + 1 final demo run (Sepolia).",
    })

    add_scenario_card(doc, "T7-01 & T7-02 · Temporal drift & cross-chain robustness", {
        "objective": "Quantify performance degradation over time on D2 (H4) and across blockchains (ETH vs. BSC) on D1 (RQ3).",
        "preconditions": "d2_splits.json drift split and D1 test predictions.",
        "input": "T7-01: D2 no-leak trained on 2021–2022 (5,396 rows), tested separately on 2023 (15,476) and 2024 (95,432). T7-02: D1 test set partitioned by chain_eth vs. chain_bsc.",
        "steps": "1. Train 4 full-data models on 2021–2022 across 5 seeds; evaluate MCC on 2023 and 2024.\n2. Stratify D1 test MCC and F1 by chain (ETH vs. BSC).",
        "expected": "T7-01: MCC drops by 0.05–0.12 between 2023 and 2024 due to 2024 Solana meme-coin boom (95k rows vs. 15k in 2023). T7-02: ETH and BSC MCC stay within ±0.08 of each other.",
        "criterion": "H4 accepted if mean MCC(2023) - MCC(2024) >= 0.05 across models.",
        "runs": "5 seeds; Python 3.13.",
    })

    # 2.4 Number of runs and justification
    doc.add_heading("2.4. Number of runs and justification", level=3)
    add_kv_table(
        doc,
        [
            ("T1-01, T1-02, T1-04, T2-01, T2-03, T7", "Training seed", "5 seeds", "Meets minimum; pilot s_MCC <= 0.0197 (RF on D1), 0.0035 (RF on D2). Paired n ≈ (2.8*0.015/0.03)^2 ≈ 2 -> 5 seeds gives >90% power", "mean ± SD, 95% bootstrap CI, McNemar"),
            ("T1-03, T2-02 (D3)", "Fold x seed", "5 folds x 5 seeds (25)", "Small dataset (2,311 tokens); exceeds 5x3 minimum. Pilot fold s_F1 = 0.017; paired s_d ≈ 0.02 -> detecting Delta=0.05 needs n ≈ 3; 25 runs is ample for SDI >= 0.50", "mean ± SD, corrected resampled t-test"),
            ("T3, T4 (Contracts)", "Test case / random input", "1 determ. + 200 Hypothesis", "Deterministic EVM logic needs 1 run/branch; 200 Hypothesis inputs meet minimum for arithmetic/access-control fuzzing", "pass/fail count, revert strings"),
            ("T5-01 (Gas)", "Contract call (distinct data)", "10 calls x 7 configs", "Gas is deterministic per state/size; testing N={1,10,50} and cold vs. warm captures full variance", "exact gas, gas/token, min/max"),
            ("T5-02 (Sepolia latency)", "Confirmed transaction", "30 tx x 3 fns = 90 tx (2 windows)", "Meets minimum 30 tx/fn across 2 time windows for stable median and indicative p95 under 12 s block time", "median, p95, max (seconds), ETH cost"),
            ("T6-01, T6-02 (E2E)", "Fresh end-to-end deployment", "3 runs", "Meets minimum 3 fresh deployments to rule out stale state dependencies", "pass/fail, hash match rate, % blocked"),
        ],
        header=("Scenario", "Unit of repetition", "Runs", "Justification", "Reported as"),
        col_widths_cm=(2.8, 2.3, 2.6, 6.2, 3.1),
        font_size=8.6,
    )
    add_p(doc, "Table 3. Number of runs, unit of repetition, and statistical justification.", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10.0)

    add_p(doc, "Statistical sample-size justification: Using the 95% CI formula x_bar ± t(0.975; n-1) * s / sqrt(n) and paired power formula n ≈ (2.8 * s_d / Delta)^2 (alpha=0.05, power=80%): on D1 our 5-seed pilot yielded s_MCC = 0.0197 for Random Forest (and ~0.000 for deterministic LR/XGB/LGBM on fixed splits); with paired difference s_d <= 0.015 and target effect Delta = 0.05 (H1), n ≈ (2.8 * 0.015 / 0.05)^2 = 0.71 -> rounding up + buffer to 5 seeds is more than sufficient, and on the fixed test sets (200 projects on D1, 95,432 rows on D2) we further compute 1,000-resample bootstrap CIs and paired McNemar tests directly on per-sample errors. On D2, pilot s_MCC <= 0.0035 for RF; detecting Delta = 0.04 (H2) needs n ≈ 1 -> 5 seeds gives high precision. On D3 (2,311 tokens), 5 folds x 5 seeds = 25 runs exceeds the 5x3 minimum for small datasets and easily detects the massive SDI >= 0.50 effect (pilot SDI = 0.70–0.96, s_F1 <= 0.20 -> n ≈ 1.3). For Sepolia latency, 30 transactions per function across 2 windows gives a stable median while keeping testnet ETH consumption well within free faucet limits.")

    add_p(doc, "Compute time and Sepolia ETH budget", space_after=2, size=10.5).runs[0].bold = True
    add_kv_table(
        doc,
        [
            ("Optuna tuning (CPU local)", "50 trials x 4 models x ~0.5 s avg (measured pilot: 0.01–1.65 s/fit) x 3 datasets + D3 CV", "~18 min"),
            ("Full ML experiments (T1, T2, T7)", "5 seeds x 4 CPU models (D1, D2 orig/noleak/10k/drift, D3 4 settings x 5 folds) + SHAP", "~25 min CPU"),
            ("TabPFN (Google Colab T4 GPU)", "D1 (5 seeds) + D2 10k (5 seeds) + D3 (25 runs x 4 settings)", "~20 min GPU"),
            ("Sepolia gas (T5-02 + T6 demo)", "Deploy (3 contracts ~2.2M) + 30x submit_score (~4.8M) + 30x submit_batch(10) (~42.0M) + 30x swap (~1.8M) + E2E (~1.5M) = ~52.3M gas x 2 gwei", "~0.105 SepoliaETH"),
            ("Faucet ETH available", "Alchemy / Google Cloud Web3 Sepolia faucets (0.05–0.10 SepoliaETH/day x 5 team wallets)", ">= 0.50 SepoliaETH (4.7x safety margin)"),
        ],
        header=("Item", "Calculation (based on measured pilot timings & gas)", "Total"),
        col_widths_cm=(4.2, 9.8, 3.0),
        font_size=9.2,
    )

    # 2.5 Expected results and reasoning
    doc.add_heading("2.5. Expected results and reasoning", level=3)
    add_kv_table(
        doc,
        [
            ("H1 (RQ1)", "D1: RF/XGB/LGBM/TabPFN MCC 0.80–0.88 (F1 0.94–0.97) vs. LR 0.68–0.73. D2 (no-leak): MCC 0.38–0.42. D3 (all): RF/XGB/LGBM F1 0.94–0.97 vs. LR 0.92. Different winners across D1–D3.", "LROO [2] (TabPFN F1 0.982), RPHunter [4] (0.945), and our real pilot (D1 RF MCC 0.839, LGBM 0.797, LR 0.689).", "95% CI of paired MCC diff contains 0 or one model strictly dominates all 3 datasets.", "Report honest tie/dominance; analyze via SHAP and training speed."),
            ("H2 (RQ2, I2)", "D2 forward 2024: MCC drops by 0.05–0.08 when moving from orig (0.44–0.47) to no-leak (0.38–0.40) for boosting models; unseen-MINT drops further to 0.20–0.28.", "Pilot run: LGBM MCC 0.4459 -> 0.3871 (-0.0588); XGB 0.4412 -> 0.3831 (-0.0581); mechanism: removal features encode the inactivity label rule.", "Paired MCC drop < 0.04 or 95% CI includes 0.", "Inspect feature importance (SHAP) on remaining add-liquidity features; report negative result."),
            ("H3 (RQ2, I3)", "D3 all & era_only reach F1 0.93–0.97; same_era_bzzr0 collapses to F1 0.05–0.30 -> SDI = 0.65–0.95 across all 5 methods.", "Pilot run: LR era_only F1=0.9638 > all F1=0.9202; SDI measured 0.7018 (LR), 0.9062 (LGBM), 0.9235 (XGB), 0.9637 (RF); mechanism: 95.9% benign vs. 20.9% rug use old metadata.", "Any method achieves SDI < 0.50.", "Inspect which opcode/selector features generalize within one compiler era (positive finding!)."),
            ("H4 (RQ3, T7)", "D2 no-leak trained on 2021–2022 achieves MCC ~0.42–0.48 on 2023 but drops by 0.05–0.12 on 2024.", "Mechanism: 2024 accounts for 82% of D2 rows (95,432 vs. 15,476 in 2023) with high-frequency meme-coin pools shifting liquidity distributions.", "MCC(2023) - MCC(2024) < 0.05.", "Report temporal stability as a positive finding; check per-quarter drift."),
            ("H5 (RQ4, I4)", "submit_score cold: 155k–162k gas; warm: 26k–30k; submit_batch(50): 135k–142k gas/token (12–14% saving); guarded swap: 57k unflagged / 61k warned (+3.6k warning overhead); 5/5 victim swaps blocked; Sepolia median 7–15 s, p95 24–36 s.", "EVM gas schedule calculation below + Titanoboa pilot (158,892 cold; 138,126.5/tok batch-50 = 13.07% saving; swap 57,473 / 61,097); Sepolia 12 s block interval.", "Batch-50 saving < 10%, swap overhead > 10,000 gas, measured gas > 2x estimate, or <5/5 victim swaps blocked.", "Profile storage layout (pack score+flagged+updated_at+reporter into fewer slots to cut SSTORE count)."),
        ],
        header=("Hyp.", "Expected result (labelled expected)", "Basis", "Rejected if", "If rejected, we will"),
        col_widths_cm=(1.5, 4.7, 4.4, 3.1, 3.3),
        font_size=8.4,
    )
    add_p(doc, "Table 4. Expected results, empirical/theoretical basis, and rejection criteria for hypotheses H1–H5.", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10.0)

    add_p(doc, "Detailed reasoning & calculations:", space_after=2, size=11.0).runs[0].bold = True
    add_bullet(doc, "H1 & Baseline Reproduction Deviation (D1, D2): ", "On D1, our pilot Random Forest reaches F1 = 0.9608 (MCC = 0.8389) untuned; Optuna tuning and TabPFN should reach F1 0.95–0.97, slightly lower than LROO [2]'s 0.982 (acceptable deviation ±0.03 because [2] did not publish exact train/test split indices and had table/confusion-matrix discrepancies of 0.982 vs. 0.990). On D2, our pilot reproduction of [1] (train 2022 -> test 2021) using only the 5 numeric liquidity features (excluding LAST_* timestamps) yielded AdaBoost F1 = 0.1778 (MCC = 0.1574) versus [1]'s reported 0.977. This large deviation is explained by two verified facts: (a) 2021.csv contains only 5.29% Inactive pool rows (90/1,702) because active quote tokens (SOL/USDC) dominate pool-pair rows, and (b) [1]'s 0.977 score relied on LAST_POOL_ACTIVITY_TIMESTAMP / LAST_SWAP_TIMESTAMP columns that directly encode the inactivity definition. We will document both with and without LAST_* in T1-02.")
    add_bullet(doc, "H2 & H3 Mechanism (Leakage & Shortcuts): ", "In D2, removing the three removal-related features forces models to predict future rug pulls solely from liquidity addition behavior, explaining the measured -0.058 MCC drop in our pilot. In D3, benign tokens originate from the older TokenScout dataset (95.9% old Swarm metadata) whereas rug pulls come from 2021–2024 incidents (79.1% modern IPFS metadata); thus even a linear model on 24 era_* features reaches F1 = 0.9638, while removing the era shortcut leaves only 47 old-era rug tokens vs. 1,606 benign tokens, collapsing F1 to <= 0.22.")
    add_bullet(doc, "H5 EVM Gas Schedule Calculation: ", "In RugRiskRegistry.vy, RiskRecord holds 6 fields (score, flagged, feature_hash, model_id, updated_at, reporter), occupying 6 distinct 32-byte storage slots in Vyper 0.4. A first write (cold 0 -> non-zero) costs: 21,000 (intrinsic tx) + 6 x 22,100 (SSTORE 20,000 + EIP-2929 cold 2,100 = 132,600) + 1,596 (calldata: 4-byte selector + 4 ABI words) + ~3,700 (SLOADs for reporters/models/threshold + RiskScored LOG4 + execution) = 158,896 gas. Our Titanoboa pilot measured 158,892 gas (within 4 gas of theory!). A warm overwrite updates slots from non-zero -> non-zero (~2,900/slot when value changes) -> measured 26,904 gas. Batching N=50 amortizes the 21,000 intrinsic tx fee (from 21,000 to 420 gas/token) and warms reporters/models/threshold reads -> measured 138,126.5 gas/token (13.07% saving). In GuardedPool.swap, checking registry.is_high_risk() on a flagged token with accept_risk=True emits RiskWarning and reads the score, adding only +3,624 gas over an unflagged swap (61,097 vs. 57,473 gas). On Sepolia (12 s block time), 1-confirmation latency is expected at median 7–15 s and p95 24–36 s.")

    add_p(doc, "Pilot results (actually executed on 26/11/2026)", space_after=2, size=11.0).runs[0].bold = True
    add_kv_table(
        doc,
        [
            ("D1 pilot (4 models, 5 seeds)", "Temporal 800/200, default params, no Optuna", "RF: MCC 0.8389±0.0197 (F1 0.9608); LGBM: 0.7970 (0.9508); XGB: 0.7850 (0.9470); LR: 0.6888 (0.9241). Val threshold: LGBM @ 7000 bps -> P=0.9685, R=0.9685; XGB @ 7600 bps -> P=0.9836, R=0.9449.", "26/11/2026"),
            ("D2 pilot (orig vs. no-leak, 3 seeds)", "Forward 2021–2023 -> 2024 (95,432 rows)", "Orig MCC: LGBM 0.4459, XGB 0.4412, LR 0.4404. No-leak MCC: LGBM 0.3871 (-0.0588), XGB 0.3831 (-0.0581), LR 0.3951 (-0.0453). Unseen-MINT no-leak MCC: 0.203–0.257.", "26/11/2026"),
            ("D3 pilot (shortcut SDI, 5 folds)", "Clone-grouped CV, seed 0, 2,311 clean tokens", "All F1: RF 0.9637, LGBM 0.9562, XGB 0.9502, LR 0.9202. Era-only F1: LR 0.9638! Same-era F1: LR 0.2184, LGBM 0.0500, XGB 0.0267, RF 0.0000 -> SDI = 0.7018–0.9637.", "26/11/2026"),
            ("Vyper 0.4.3 contracts (Titanoboa)", "RugRiskRegistry + GuardedPool + MockToken", "submit_score cold 158,892 / warm 26,904 gas; batch(10) 139,932/tok; batch(50) 138,127/tok (-13.07%); swap unflagged 57,473 / warned 61,097 gas; 5/5 victim swaps blocked; TTL expiry & auth reverts PASS.", "26/11/2026"),
        ],
        header=("What was run (Pilot)", "Setting", "Measured result", "Date"),
        col_widths_cm=(3.5, 3.6, 8.1, 1.8),
        font_size=8.6,
    )

    # 2.6 Test schedule
    doc.add_heading("2.6. Test schedule", level=3)
    add_p(doc, "Table 5 details our Weeks 5–10 schedule with effort calculated from measured pilot times plus setup/coding/analysis overhead, maintaining >20% contingency buffer in Week 8 (6 hours reserved out of ~28 hours of test execution). Figure 3 visualizes the timeline and Milestones M1–M4.")
    add_kv_table(
        doc,
        [
            ("5", "16–22/11", "Finalize Vyper contracts, pytest + Hypothesis suite (T3, T4) on Anvil", "18 test cases x 25 min write + 1 h fuzz setup", "8.5 h", "Tuan", "–", "M1"),
            ("5", "16–22/11", "Implement Optuna pipeline, tune D1–D3 (50 trials), freeze config & thresholds", "18 min compute + 6 h coding/verify", "6.5 h", "Trieu, Khoa", "–", "M2"),
            ("6", "23–29/11", "Execute T1-01..T1-04 & T2-01..T2-03 (5 seeds CPU + Colab TabPFN)", "45 min compute + 5 h logging/checks", "6.0 h", "Trieu, Khoa, Trung", "M2", "Raw ML CSVs"),
            ("6–7", "26/11–02/12", "Execute T7 temporal drift/chain robustness + SHAP analysis", "10 min compute + 4 h plots/checks", "4.5 h", "Trung, Dat", "M2", "Drift & SHAP figs"),
            ("7", "30/11–06/12", "Build Python reporter; run T5-01 (Anvil gas) & T5-02 (90 Sepolia txs, 2 windows)", "4 h code + 25 min Sepolia tx + 1 h analysis", "5.5 h", "Dat, Tuan", "M1, M2", "gas_report.csv, latency"),
            ("7–8", "04–09/12", "Run T6-01 & T6-02 (3 fresh E2E runs + rug pull simulation on Anvil & Sepolia)", "3 runs x 40 min + 2 h verification", "4.0 h", "All", "M1, T5", "M3"),
            ("8", "09–13/12", "20% contingency buffer (re-runs, Sepolia retries, edge-case fixes)", "20% of 35 h testing effort", "7.0 h", "All", "M3", "Verified raw results"),
            ("9", "14–20/12", "Build Streamlit demo page; compare actual vs. expected; draft final report", "6 h demo + 10 h analysis & writing", "16.0 h", "Dat, Trieu, All", "M3", "M4"),
            ("10", "21–27/12", "Polish final report, prepare slides, record demo video & rehearse", "8 h polish + 4 h slides/video", "12.0 h", "All", "M4", "Final submission"),
        ],
        header=("Wk", "Dates", "Task / scenarios", "Duration calculation", "Est.", "Owner", "Depends", "Output"),
        col_widths_cm=(0.9, 1.8, 4.4, 3.8, 1.2, 1.9, 1.3, 1.7),
        font_size=8.3,
    )
    add_p(doc, "Table 5. Weekly test and implementation schedule (Weeks 5–10).", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, size=10.0)

    add_kv_table(
        doc,
        [
            ("M1 · Implementation done", "RugRiskRegistry.vy, GuardedPool.vy, MockToken.vy and off-chain pipeline run on Anvil; 100% of T3 tests pass", "22/11/2026"),
            ("M2 · Configuration frozen", "Code, Optuna hyperparameters, and validation thresholds committed & tagged on GitHub; test sets locked for evaluation only", "23/11/2026"),
            ("M3 · Tests completed", "All T1–T7 executed at pre-registered run counts; raw CSV/JSON logs saved in results/tables/", "09/12/2026"),
            ("M4 · Analysis written", "Actual vs. expected results compared, deviations explained, Streamlit demo working, final report draft ready", "20/12/2026"),
        ],
        header=("Milestone", "Done when", "Planned date"),
        col_widths_cm=(3.8, 10.6, 2.6),
        font_size=9.2,
    )
    add_figure(doc, os.path.join(FIG_DIR, "fig3_test_schedule_gantt.png"),
               "Figure 3. Gantt chart of the RugBench test schedule (Weeks 5–10) with mandatory milestones M1–M4 and Week 8 buffer.")

    # 2.7 Risks and backup plans
    doc.add_heading("2.7. Risks and backup plans", level=3)
    add_kv_table(
        doc,
        [
            ("Sepolia faucet shortage or RPC rate-limiting during T5-02", "Medium", "Delays or reduces 90-tx latency test", "Collect SepoliaETH early across 5 team wallets (>=0.5 ETH); use 2 backup RPC providers (Alchemy + Infura); if still throttled, reduce to 20 tx/fn and document deviation."),
            ("TabPFN GPU runtime/OOM on Google Colab free tier", "Medium", "Slows D3 (100 runs) or D2 10k inference on 95k test rows", "Chunk 95k test inference into 5,000-row batches; cache predictions to Google Drive per seed; if Colab quota exhausts, rotate across team accounts."),
            ("D2 baseline [1] cannot be matched within ±0.03 without LAST_* timestamps", "High (confirmed in pilot)", "Apparent mismatch with Table 4 of [1]", "Run both with and without LAST_* timestamps in T1-02 to prove quantitatively that [1]'s 0.977 stems from temporal/label leakage."),
            ("Severe class imbalance in D3 same-era subset (47 rug vs. 1,606 benign)", "High (confirmed in pilot)", "High fold variance or zero recall at threshold 0.50", "Report PR-AUC and ROC-AUC alongside MCC/F1, and evaluate validation-tuned threshold tau_val in T2-01/T1-03."),
            ("Reporter private key accidentally committed to Git", "Low", "Testnet fund drain & security failure", "Keep .env in .gitignore from Week 4, use dedicated testnet-only key, and verify git status before every commit."),
        ],
        header=("Risk", "Likelihood", "Impact", "Backup plan"),
        col_widths_cm=(4.2, 2.1, 3.6, 7.1),
        font_size=8.8,
    )

    # =========================================================================
    # SECTION 3. NEXT STEPS & REFERENCES
    # =========================================================================
    doc.add_heading("3. Next Steps", level=2)
    add_p(doc, "In Week 5, the group will work in two parallel tracks: (1) finalize the pytest + Hypothesis security/functional test suite (T3, T4) on Anvil to reach Milestone M1, and (2) implement the Optuna 50-trial tuning script and freeze hyperparameters and validation thresholds in a tagged Git commit to reach Milestone M2. All three open questions from Week 3 have now been resolved with empirical evidence (D1's 27 columns and Q1–Q4/W1 confirmed, D2's lack of event-level logs confirmed and switched to fallback, and D2's 63,520 unique pools reconciled after dropping 4 BOM rows). We have no blocking questions for the lecturer at this stage and welcome any feedback on our pre-registered hypotheses (H1–H5) or the 7-day TTL policy in RugRiskRegistry.vy before we freeze Milestone M2.")

    doc.add_heading("References", level=2)
    refs = [
        "[1] A. Alhaidari, B. Kalal, B. Palanisamy, and S. Sural, “SolRPDS: A dataset for analyzing rug pulls in Solana decentralized finance,” in Proc. 15th ACM Conf. Data and Application Security and Privacy (CODASPY ’25), 2025, pp. 293–298, doi: 10.1145/3714393.3726487.",
        "[2] F. Shoaei, M. Pishdar, M. Bag-Mohammadi, and M. Karami, “LROO rug pull detector: A leakage-resistant framework based on on-chain and OSINT signals,” arXiv:2603.11324, 2026, doi: 10.48550/arXiv.2603.11324.",
        "[3] M. Pishdar, F. Shoaei, M. Bag-Mohammadi, M. Karami, and B. Lagaisse, “TM-RugPull: A temporally sound multimodal dataset for early rug-pull detection (Poster),” arXiv:2602.21529v3, May 2026, doi: 10.48550/arXiv.2602.21529.",
        "[4] H. Wu, H. Wang, S. Li, Y. Wu, M. Fan, W. Jin, and T. Liu, “RPHunter: Unveiling rug pull schemes in crypto token via code-and-transaction fusion analysis,” arXiv:2506.18398v3, 2025, doi: 10.48550/arXiv.2506.18398. Artifact: https://figshare.com/s/e6e7cce0b6574770e7ce",
        "[5] D. Sun, W. Ma, L. Nie, and Y. Liu, “SoK: A taxonomic analysis of DeFi rug pulls – Types, dataset, and tool assessment,” in Proc. ACM SIGSOFT ISSTA, 2025, doi: 10.1145/3728900.",
        "[6] J. Xu, K. Paruch, S. Cousaert, and Y. Feng, “SoK: Decentralized exchanges (DEX) with automated market maker (AMM) protocols,” ACM Comput. Surv., vol. 55, no. 11, Art. 238, 2023, doi: 10.1145/3570639.",
        "[7] DeFiLab, “SolRPDS dataset,” Hugging Face. [Online]. Available: https://huggingface.co/datasets/DeFiLab/SolRPDS",
        "[8] M. Pishdar et al., “RugPull-Defender – TM-RugPull dataset,” GitHub (commit 6e94a453). [Online]. Available: https://github.com/mohamadpishdar/RugPull-Defender",
        "[9] H. Adams, N. Zinsmeister, and D. Robinson, “Uniswap v2 Core,” Uniswap whitepaper, Mar. 2020. [Online]. Available: https://uniswap.org/whitepaper.pdf",
        "[10] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, “Optuna: A next-generation hyperparameter optimization framework,” in Proc. ACM SIGKDD, 2019, pp. 2623–2631, doi: 10.1145/3292500.3330701.",
        "[11] N. Hollmann et al., “Accurate predictions on small data with a tabular foundation model,” Nature, vol. 637, pp. 319–326, 2025, doi: 10.1038/s41586-024-08328-6.",
        "[12] T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in Proc. ACM SIGKDD, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.",
        "[13] G. Ke et al., “LightGBM: A highly efficient gradient boosting decision tree,” in NeurIPS, 2017.",
        "[14] L. Breiman, “Random forests,” Machine Learning, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.",
        "[15] S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in NeurIPS, 2017.",
        "[16] D. Chicco and G. Jurman, “The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation,” BMC Genomics, vol. 21, Art. 6, 2020, doi: 10.1186/s12864-019-6413-7.",
        "[17] T. G. Dietterich, “Approximate statistical tests for comparing supervised classification learning algorithms,” Neural Computation, vol. 10, no. 7, pp. 1895–1923, 1998.",
        "[18] C. Nadeau and Y. Bengio, “Inference for the generalization error,” Machine Learning, vol. 52, no. 3, pp. 239–281, 2003, doi: 10.1023/A:1024068626366.",
        "[19] Vyper Team, “Vyper smart contract language (v0.4.3),” [Online]. Available: https://docs.vyperlang.org/",
        "[20] ApeWorX / Vyper Team, “Ape framework & Titanoboa EVM interpreter,” [Online]. Available: https://docs.apeworx.io/ and https://titanoboa.readthedocs.io/",
        "[21] Ethereum Foundation, “EIP-2929: Gas cost increases for state access opcodes,” 2020. [Online]. Available: https://eips.ethereum.org/EIPS/eip-2929",
    ]
    for ref in refs:
        add_p(doc, ref, space_after=2, size=10.0)

    add_kv_table(
        doc,
        [("Academic integrity statement", "We confirm that this report is our group's own work, that every result labelled as a pilot result was actually run on 26/11/2026 using code committed in our repository, that expected results are clearly labelled as expected, that all references exist and are cited correctly, and that we have not copied another group's work.")],
        col_widths_cm=(4.2, 12.8),
        font_size=9.5,
    )

    os.makedirs(os.path.dirname(OUT_DOCX), exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Successfully generated: {OUT_DOCX} ({os.path.getsize(OUT_DOCX):,} bytes)")


if __name__ == "__main__":
    build_report()
