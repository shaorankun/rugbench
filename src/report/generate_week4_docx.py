"""Fill IS355_Week4_Project_Report_Template.docx in-place while preserving 100%
of the template's original styling (Palatino Linotype font, colors #0D172C /
#F48120 / #F2F2F2, borders, margins, headers/footers, and card layouts).

Output:
    docs/Group5_Trunginator_IS355_Week4_Project.docx
"""
import copy
import os
from docx import Document
from docx.shared import Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.table import Table

TEMPLATE_PATH = os.path.join("docs", "IS355_Week4_Project_Report_Template.docx")
OUT_DOCX = os.path.join("docs", "Group5_Trunginator_IS355_Week4_Project.docx")
FIG_DIR = os.path.join("results", "figures")

NAVY_RGB = RGBColor(0x0D, 0x17, 0x2C)
BODY_RGB = RGBColor(0x1F, 0x29, 0x37)


def remove_element(el):
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def copy_run_format(src_run, dst_run, clear_placeholder=True):
    """Preserve template font family and size while removing grey-italic placeholder styling."""
    if src_run is None:
        dst_run.font.name = "Palatino Linotype"
        return
    dst_run.font.name = src_run.font.name or "Palatino Linotype"
    if src_run.font.size is not None:
        dst_run.font.size = src_run.font.size
    if clear_placeholder:
        dst_run.italic = False
        dst_run.font.color.rgb = None
    else:
        dst_run.bold = src_run.bold
        dst_run.italic = src_run.italic
        if src_run.font.color and src_run.font.color.rgb:
            dst_run.font.color.rgb = src_run.font.color.rgb


def set_paragraph_text(p, text: str, clear_placeholder=True, bold=None, italic=None, color_rgb=None):
    """Replace paragraph text while preserving paragraph style and template run font/size."""
    src_run = p.runs[0] if p.runs else None
    font_name = (src_run.font.name if src_run else None) or "Palatino Linotype"
    font_size = src_run.font.size if src_run else None
    orig_bold = src_run.bold if src_run else None
    orig_italic = src_run.italic if src_run else None
    orig_color = src_run.font.color.rgb if (src_run and src_run.font.color and src_run.font.color.rgb) else None

    for r in list(p.runs):
        r._r.getparent().remove(r._r)

    lines = str(text).split("\n")
    for idx, line in enumerate(lines):
        if idx > 0:
            p.runs[-1].add_break()
        r = p.add_run(line)
        r.font.name = font_name
        if font_size is not None:
            r.font.size = font_size
        if clear_placeholder:
            r.bold = bold if bold is not None else (orig_bold if orig_bold else False)
            r.italic = italic if italic is not None else False
            if color_rgb is not None:
                r.font.color.rgb = color_rgb
            elif orig_color and str(orig_color) != "7A7A7A":
                r.font.color.rgb = orig_color
            else:
                r.font.color.rgb = None
        else:
            r.bold = orig_bold if bold is None else bold
            r.italic = orig_italic if italic is None else italic
            if color_rgb is not None:
                r.font.color.rgb = color_rgb
            elif orig_color is not None:
                r.font.color.rgb = orig_color


def set_caption(p, prefix_bold: str, caption_text: str):
    """Format Figure/Table captions matching template style (keep italic, dark/navy text instead of placeholder grey)."""
    src_run = p.runs[0] if p.runs else None
    font_name = (src_run.font.name if src_run else None) or "Palatino Linotype"
    font_size = src_run.font.size if src_run else None
    for r in list(p.runs):
        r._r.getparent().remove(r._r)

    r1 = p.add_run(prefix_bold)
    r1.font.name = font_name
    if font_size:
        r1.font.size = font_size
    r1.bold = True
    r1.italic = True
    r1.font.color.rgb = NAVY_RGB

    r2 = p.add_run(caption_text)
    r2.font.name = font_name
    if font_size:
        r2.font.size = font_size
    r2.italic = True
    r2.font.color.rgb = BODY_RGB


def set_cell_text(cell, text: str, bold=None, italic=False, color_rgb=None, keep_orig_color=False):
    """Replace cell text preserving the cell's original paragraph/run styling from template."""
    # Remove extra paragraphs if cell had >1 paragraphs
    while len(cell.paragraphs) > 1:
        remove_element(cell.paragraphs[-1]._p)
    p = cell.paragraphs[0]
    src_run = p.runs[0] if p.runs else None
    font_name = (src_run.font.name if src_run else None) or "Palatino Linotype"
    font_size = src_run.font.size if src_run else None
    orig_bold = src_run.bold if src_run else None
    orig_color = src_run.font.color.rgb if (src_run and src_run.font.color and src_run.font.color.rgb) else None

    for r in list(p.runs):
        r._r.getparent().remove(r._r)

    lines = str(text).split("\n")
    for idx, line in enumerate(lines):
        if idx > 0:
            p.runs[-1].add_break()
        r = p.add_run(line)
        r.font.name = font_name
        if font_size is not None:
            r.font.size = font_size
        r.bold = orig_bold if bold is None else bold
        r.italic = italic
        if color_rgb is not None:
            r.font.color.rgb = color_rgb
        elif keep_orig_color and orig_color is not None:
            r.font.color.rgb = orig_color
        elif orig_color and str(orig_color) not in ("7A7A7A",):
            r.font.color.rgb = orig_color
        else:
            r.font.color.rgb = None


def fill_header_table(table, data_rows, header_texts=None):
    """Populate a template table with a dark header row (row 0) by cloning row 1's XML for exact formatting."""
    if header_texts is not None:
        for i, htxt in enumerate(header_texts):
            set_cell_text(table.rows[0].cells[i], htxt, bold=True, italic=False, keep_orig_color=True)

    # Keep row 1 as XML prototype for data rows
    proto_tr = copy.deepcopy(table.rows[1]._tr)

    # Remove all existing data rows (index >= 1)
    for row in list(table.rows)[1:]:
        table._tbl.remove(row._tr)

    # Append cleanly formatted rows cloned from prototype
    for row_vals in data_rows:
        new_tr = copy.deepcopy(proto_tr)
        table._tbl.append(new_tr)
        new_row = table.rows[-1]
        for i, val in enumerate(row_vals):
            set_cell_text(new_row.cells[i], val, bold=False, italic=False)


def fill_kv_table(table, value_list):
    """Fill column 1 (values) of a 2-column KV card table while keeping column 0 labels/shading intact."""
    assert len(table.rows) == len(value_list), f"KV row mismatch: {len(table.rows)} vs {len(value_list)}"
    for i, val in enumerate(value_list):
        set_cell_text(table.rows[i].cells[1], val, bold=False, italic=False)


def insert_figure_in_table(table, img_path: str, width_cm=16.0):
    """Insert an image cleanly inside a template's 1x1 figure placeholder table."""
    cell = table.rows[0].cells[0]
    while len(cell.paragraphs) > 1:
        remove_element(cell.paragraphs[-1]._p)
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    p.add_run().add_picture(img_path, width=Cm(width_cm))


def insert_cloned_paragraph_after(anchor_el, proto_p_el, text: str, clear_placeholder=True, bold=None, italic=None, color_rgb=None):
    """Clone a template paragraph element, insert after anchor_el, and populate its text."""
    new_p_el = copy.deepcopy(proto_p_el)
    anchor_el.addnext(new_p_el)
    # Wrap using docx Paragraph
    from docx.text.paragraph import Paragraph
    p = Paragraph(new_p_el, None)
    set_paragraph_text(p, text, clear_placeholder=clear_placeholder, bold=bold, italic=italic, color_rgb=color_rgb)
    return new_p_el


def insert_cloned_card_after(anchor_el, proto_title_p, proto_tbl, proto_spacer_p, title_text: str, values: list):
    """Deep-copy a template card (title paragraph + KV table + spacer paragraph) and insert after anchor_el."""
    new_title_el = copy.deepcopy(proto_title_p._p)
    new_tbl_el = copy.deepcopy(proto_tbl._tbl)
    new_spacer_el = copy.deepcopy(proto_spacer_p._p)

    anchor_el.addnext(new_title_el)
    new_title_el.addnext(new_tbl_el)
    new_tbl_el.addnext(new_spacer_el)

    from docx.text.paragraph import Paragraph
    p_title = Paragraph(new_title_el, None)
    set_paragraph_text(p_title, title_text, clear_placeholder=True, bold=True, color_rgb=NAVY_RGB)

    tbl = Table(new_tbl_el, None)
    fill_kv_table(tbl, values)
    return new_spacer_el


def expand_table_columns(table, new_headers, new_rows, col_widths_dxa):
    """Expand a header table (e.g., T18 from 3 cols to 6 cols) preserving exact template header/data cell styling."""
    tbl_el = table._tbl

    # Rebuild tblGrid to match new column count
    tblGrid = tbl_el.find(qn("w:tblGrid"))
    if tblGrid is not None:
        for gc in list(tblGrid):
            tblGrid.remove(gc)
        for w in col_widths_dxa:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(w))
            tblGrid.append(gc)

    def set_tc_width(tc, w_dxa):
        tcPr = tc.find(qn("w:tcPr"))
        if tcPr is None:
            tcPr = OxmlElement("w:tcPr")
            tc.insert(0, tcPr)
        tcW = tcPr.find(qn("w:tcW"))
        if tcW is None:
            tcW = OxmlElement("w:tcW")
            tcPr.append(tcW)
        tcW.set(qn("w:w"), str(w_dxa))
        tcW.set(qn("w:type"), "dxa")

    # Save header cell prototypes (col 0 and col 1) and data cell prototypes (col 0 and col 1)
    hdr_row_el = table.rows[0]._tr
    hdr_proto_0 = copy.deepcopy(hdr_row_el.findall(qn("w:tc"))[0])
    hdr_proto_n = copy.deepcopy(hdr_row_el.findall(qn("w:tc"))[1])

    data_row_el = table.rows[1]._tr
    data_proto_0 = copy.deepcopy(data_row_el.findall(qn("w:tc"))[0])
    data_proto_n = copy.deepcopy(data_row_el.findall(qn("w:tc"))[1])
    data_tr_proto = copy.deepcopy(data_row_el)

    # Rebuild header row cells
    for tc in list(hdr_row_el.findall(qn("w:tc"))):
        hdr_row_el.remove(tc)
    for i, htxt in enumerate(new_headers):
        tc = copy.deepcopy(hdr_proto_0 if i == 0 else hdr_proto_n)
        set_tc_width(tc, col_widths_dxa[i])
        hdr_row_el.append(tc)
    for i, htxt in enumerate(new_headers):
        set_cell_text(table.rows[0].cells[i], htxt, bold=True, italic=False, keep_orig_color=True)

    # Remove all old data rows
    for row in list(table.rows)[1:]:
        tbl_el.remove(row._tr)

    # Add new data rows
    for r_vals in new_rows:
        tr = copy.deepcopy(data_tr_proto)
        for tc in list(tr.findall(qn("w:tc"))):
            tr.remove(tc)
        for i in range(len(new_headers)):
            tc = copy.deepcopy(data_proto_0 if i == 0 else data_proto_n)
            set_tc_width(tc, col_widths_dxa[i])
            tr.append(tc)
        tbl_el.append(tr)
        row_obj = table.rows[-1]
        for i, val in enumerate(r_vals):
            set_cell_text(row_obj.cells[i], val, bold=(i == 0), italic=False)


def main():
    doc = Document(TEMPLATE_PATH)

    # Capture direct references to every template paragraph & table BEFORE deleting anything
    P = list(doc.paragraphs)
    T = list(doc.tables)

    # =========================================================================
    # 1. COVER PAGE
    # =========================================================================
    set_paragraph_text(
        P[5],
        "RugBench: A Fair Benchmark of Five Machine Learning Methods for Rug Pull Detection on Public Datasets",
        clear_placeholder=True,
        bold=True,
        color_rgb=NAVY_RGB,
    )
    fill_kv_table(T[0], [
        "5 – Trunginator",
        "IS355.R11.CTTT.1",
        "RugBench: A Fair Benchmark of Five Machine Learning Methods for Rug Pull Detection on Public Datasets",
        "26/11/2026",
    ])

    # Mark instruction pages (P8 "HOW TO USE THIS TEMPLATE" through T2 "Grading criteria" and trailing empty P11) for deletion
    # Keep P12 (page break before Part A) so Part A starts cleanly on page 2!
    to_remove = []
    body = doc.element.body
    children = list(body)
    # Inspect indices 9..14 (P8, T1, P9 empty, P10 "Grading criteria", T2, P11 empty)
    idx_start_inst = children.index(P[8]._p)
    idx_pb = children.index(P[12]._p)
    for el in children[idx_start_inst:idx_pb]:
        to_remove.append(el)

    # Also mark all orange guidance boxes (fill=FFF4E7) for deletion: T8, T21, T23, T28, T31
    for tbl_idx in [8, 21, 23, 28, 31]:
        tbl_el = T[tbl_idx]._tbl
        to_remove.append(tbl_el)
        # Also remove the blank spacer paragraph immediately following an orange box if empty
        nxt = tbl_el.getnext()
        if nxt is not None and nxt.tag.endswith("}p") and "".join(nxt.itertext()).strip() == "":
            to_remove.append(nxt)

    # =========================================================================
    # 2. PART A — INFORMATION
    # =========================================================================
    fill_kv_table(T[3], [
        "IS355 – Blockchain Technology",
        "RugBench: A Fair Benchmark of Five Machine Learning Methods for Rug Pull Detection on Public Datasets",
        "5 – Trunginator",
        "IS355.R11.CTTT.1",
        "https://github.com/shaorankun/rugbench",
        "26/11/2026",
    ])

    fill_header_table(T[4], [
        ("1", "Lu Nguyen Hai Trieu (Leader)", "23521656", "Built Step 3 split pipeline & experiment.yaml; ran ML pilot; wrote Sections 1.2 (Steps 3–5), 1.4, 2.1, 2.4–2.6", "20%"),
        ("2", "Dinh Anh Khoa", "23520733", "Built build_d3_features.py (185 bytecode features); created Figures 1–3; wrote D3 shortcut scenarios (T1-03, T2-02)", "20%"),
        ("3", "Nguyen Dat", "23520256", "Designed Step 6a Python reporter specification; wrote T6 end-to-end scenarios & environment section (1.5)", "20%"),
        ("4", "Nguyen Duc Trung", "23521677", "Built download_d1/d2.py & clean_d1/d2.py; verified D1 schema and D2 non-event-level release; wrote Steps 1–2 & T7", "20%"),
        ("5", "Le Anh Tuan", "23521710", "Implemented Vyper 0.4.3 contracts (MockToken, RugRiskRegistry, GuardedPool); ran Titanoboa pilot gas & tests; wrote Sec. 1.3, T3–T5", "20%"),
    ])

    set_paragraph_text(
        P[18],
        "The table below addresses every comment from the lecturer's Week 3 feedback (both [High] and [Medium] priority items) and shows where each change appears in this report.",
    )
    fill_header_table(T[5], [
        ("1",
         "[High] Confirm before Week 5 whether SolRPDS (D2) includes pool event-level logs for pre-removal windows (I2); if absent, switch to fallback.",
         "Inspected Hugging Face repo DeFiLab/SolRPDS (14 items total): only 4 yearly pool-aggregate CSV/JSON files (2021–11/2024; 116,304 valid rows, 63,520 unique pools, 33,358 MINTs) exist—no event-level logs. Switched I2 to our registered fallback: compare 5 original aggregate features (features_d2_orig.csv) vs. 6 removal-free features (features_d2_noleak.csv), plus unseen-MINT ablation.",
         "1.1, 1.2 (Step 2), 2.1 (H2), T1-02"),
        ("2",
         "[High] Confirm exact feature count and meaning of W1, Q1–Q4 in TM-RugPull (D1) from author source code.",
         "Downloaded dataset.xlsx from mohamadpishdar/RugPull-Defender (commit 6e94a453) and verified data/README.md. Confirmed 1,000 rows x 27 raw columns (1 label, 8 ID/leakage cols incl. project end date, 18 raw features -> 33 cleaned numeric features). Q1–Q4 are MaxPrice (Quarter 1..4). No column is named W1 in dataset.xlsx (W1/W2/W3 are modality names in the author's Rug-Pull Defender paper; the sheet contains 6 Google-result columns for title, website, and X profile at day 1 and duration/2).",
         "1.2 (Steps 1–2)"),
        ("3",
         "[Medium] Select the 7,000 registry alert threshold on the validation set (with precision/recall); discuss compromised/erroneous reporter risks and score TTL.",
         "Added validation-set threshold tuning maximizing MCC on D1's 160-project validation split (pilot: LightGBM at 7,000 bps -> P=0.9685, R=0.9685; XGBoost at 7,600 bps -> P=0.9836, R=0.9449). Added score_ttl: uint256 (default 604,800 s = 7 days) and is_score_fresh() to RugRiskRegistry.vy. Added edge security scenarios T4-05 (compromised/erroneous reporter) and T4-06 (TTL expiry) explicitly stating trust boundaries.",
         "1.2 (Step 6b), 1.3, 1.4, T4-05, T4-06"),
    ])

    set_paragraph_text(
        P[21],
        "1) D1 source URL & schema verified: Corrected repo URL to mohamadpishdar/RugPull-Defender (commit 6e94a453); verified 8 blockchains and 27 raw columns -> 33 cleaned numeric features.\n"
        "2) I2 switched to registered fallback on D2: Confirmed SolRPDS has no event-level logs; I2 now compares 5 original aggregate features against 6 removal-free features (excluding all REMOVED/RATIO/LAST_* columns) and drops 4 trailing UTF-8 BOM rows to recover exactly 63,520 unique pools.\n"
        "3) RugRiskRegistry.vy updated with 7-day score TTL: Added score_ttl, set_score_ttl(), and is_score_fresh() so stale scores automatically stop blocking GuardedPool swaps.\n"
        "4) Local EVM testing tool: Added Vyper 0.4.3 + Titanoboa for fast deterministic EVM gas profiling and property testing alongside Ape/Anvil and Sepolia testnet.",
    )

    # =========================================================================
    # 3. SECTION 1.1 — UPDATED WORKFLOW DIAGRAM
    # =========================================================================
    set_paragraph_text(
        P[25],
        "Figure 1 shows the updated RugBench workflow across Steps 1–7, highlighting improvements I1–I4, the off-chain/on-chain boundary (Step 6a -> Step 6b), and the exact data artifacts passed on each arrow. Step numbers match Section 1.2 exactly.",
    )
    insert_figure_in_table(T[6], os.path.join(FIG_DIR, "fig1_updated_workflow.png"), width_cm=16.2)
    set_caption(P[27], "Figure 1. ", "Updated workflow of RugBench showing off-chain ML benchmarking (Steps 1–6a) and on-chain Vyper contracts (Steps 6b–7) with improvements I1–I4.")

    fill_header_table(T[7], [
        ("Step 2 updated for I2 fallback & verified D1/D3 feature counts", "Reflects confirmed D1 schema (33 cleaned features), D2 no-leak fallback (5 orig vs. 6 no-leak features across 116,304 rows), and D3 (185 features, 9 conflict rugs excluded)."),
        ("Steps 4 & 6b updated with validation-tuned threshold and 7-day TTL", "Addresses Week 3 [Medium] feedback: alert threshold is chosen on validation set and RugRiskRegistry enforces configurable score_ttl."),
    ])

    # =========================================================================
    # 4. SECTION 1.2 — STEP-BY-STEP SPECIFICATION (8 STEPS)
    # =========================================================================
    # Step 1 (existing P31 + T9)
    set_paragraph_text(P[31], "Step 1 · Data collection & integrity hashing", clear_placeholder=True, bold=True, color_rgb=NAVY_RGB)
    fill_kv_table(T[9], [
        "Acquire D1, D2, and D3 from authoritative public repositories with cryptographic provenance (commit/revision SHA and SHA-256 digests) so all experiments are 100% reproducible.",
        "D1: GitHub mohamadpishdar/RugPull-Defender (data/dataset.xlsx, commit 6e94a453). D2: Hugging Face DeFiLab/SolRPDS (dataset/CSV/{2021,2022,2023,Jan_2024-Nov_2024}.csv, 33.56 MB). D3: Figshare e6e7cce0b6574770e7ce (Dataset.zip, 10.71 MB, manual browser download due to WAF HTTP 202).",
        "1. Query GitHub / Hugging Face API for latest commit/revision SHA.\n2. Stream each file in 64 KB chunks; compute incremental hashlib.sha256().\n3. For D3, open Dataset.zip via zipfile.ZipFile and verify Rug-Bytecode.zip & Normal-Bytecode.zip.\n4. Save manifest.json per dataset with URL, revision SHA, byte size, and SHA-256 digest.",
        "chunk_size = 65,536 bytes; HTTP timeout = 120 s (prevents truncated CSV downloads).",
        "Python 3.13.7 (urllib.request, hashlib, zipfile, json).",
        "data/raw/d1_tm_rugpull/dataset.xlsx (558,939 B, SHA-256: 27da51d4…); data/raw/d2_solrpds/*.csv (4 files, 33.56 MB); data/raw/d3_rphunter/Dataset.zip (10.71 MB, SHA-256: 1e176ece…); manifest.json per folder.",
        "Off-chain: src/data/download_d1.py, src/data/download_d2.py, src/data/verify_d3.py.",
        "Assert non-zero sizes, valid ZIP archives, exact raw counts (D1=1,000; D2=116,308 raw incl. 4 BOM rows; D3=645 rug + 1,675 benign = 2,320 hex files), and stable SHA-256 across re-runs.",
        "HTTP timeout -> retry up to 3x; Figshare WAF HTTP 202 -> documented manual browser download + automated verify_d3.py SHA-256 check.",
        "Measured: D1 ~2 s, D2 ~15 s (2.2 MB/s), D3 verify ~0.4 s.",
        "–",
    ])

    # Step 2 (existing P33 + T10 + T11 pseudo-code box)
    set_paragraph_text(P[33], "Step 2 · Data cleaning, feature extraction & leakage/shortcut separation", clear_placeholder=True, bold=True, color_rgb=NAVY_RGB)
    fill_kv_table(T[10], [
        "Convert raw heterogeneous files (Excel, yearly CSVs, EVM hex bytecode) into clean numeric tables without label leakage (I2) while isolating compiler-era and clone structures (I3).",
        "Raw files from Step 1 (dataset.xlsx, 4 SolRPDS CSVs, Dataset.zip). Concrete D3 example: 0xFAE0…29A5.txt (8,694 hex chars: '0x6080604052…736f6c634300080f0033').",
        "D1 (clean_d1.py): strip column whitespace; encode scam=1/normal=0; drop project end date & ID/URL cols; strip '\\xa0', '\\n', ',' from 6 dirty numeric cols (recovers 66 values) and coerce 6 corrupt cells to NaN (kept for fold imputation); apply x' = log1p(x) to 16 non-negative numeric cols (compresses Total Variance 3.19e117 -> 269.8); add has_website/has_x_profile; merge FANTOM->FTM; one-hot encode Blockchain (8) & Blockchain Type (7).\n"
        "D2 (clean_d2.py, I2): concat 4 CSVs with source_year; drop 4 trailing UTF-8 BOM NaN rows -> 116,304 rows (63,520 unique pools, 33,358 MINTs); drop LAST_* cols; emit features_d2_orig.csv (5 log1p aggregate cols) and features_d2_noleak.csv (6 cols: log1p added liq, log1p #adds, log1p avg_added_per_add, first_hour, first_dow, first_month; zero removal cols).\n"
        "D3 (build_d3_features.py, I3): strip Solidity CBOR metadata -> 24 era_* features; dup_group = id(SHA-256(code_no_meta)); exclude 9 label-conflicting rug tokens in d3_features_clean.csv; disassemble code_no_meta skipping PUSH1..32 payloads -> 6 size features, 12 risky 4-byte selector groups (sel_*), and 143 relative opcode frequencies op_k = count(k)/n_instructions.",
        "log1p base = e; D3 CBOR metadata length range = [10, 256] bytes; 12 risky selector groups covering 72 Keccak-256 4-byte signatures.",
        "Python 3.13.7, pandas 2.3.3, NumPy 2.3.5, openpyxl.",
        "features_d1.csv (1,000 x 36, 33 features) + d1_schema.json; features_d2_orig.csv (116,304 x 12, 5 features) & features_d2_noleak.csv (116,304 x 13, 6 features) + d2_schema.json; d3_features.csv (2,320 x 193, 185 features), d3_features_clean.csv (2,311 x 193) + d3_features_groups.json.",
        "Off-chain: src/data/clean_d1.py, src/data/clean_d2.py, src/data/build_d3_features.py.",
        "Asserts verify: D1=1,000 rows (599/401), 0 inf, no end_date; D2=63,520 unique pools, zero 'remove'/'ratio'/'last' cols in noleak; D3=2,320 tokens (645/1,675), 1,146 clones, 6 conflict groups (391 tokens, 9 rugs excluded).",
        "Corrupt numeric strings -> coerced to NaN & logged in schema JSON; odd-length hex bytecode -> drop trailing nibble; negative values before log1p -> assert fails immediately.",
        "Measured: D1 1.2 s, D2 4.5 s, D3 5.8 s (total 11.5 s).",
        "I2 (D2 removal-free feature table vs. original [1]); I3 (D3 metadata stripping, clone grouping, conflict removal, and 24 explicit era_* flags vs. [4]).",
    ])

    # Replace T11 example pseudo-code box with real Step 2 pseudo-code
    set_cell_text(
        T[11].rows[0].cells[0],
        "Pseudo-code (Step 2 — D2 Leakage Removal & D3 Bytecode Extraction)\n"
        "1. D2: df <- concat(2021..2024 CSVs); drop 4 BOM rows (MINT is NaN) -> 116,304 rows (63,520 pools)\n"
        "2. D2: drop LAST_POOL_ACTIVITY_TIMESTAMP, LAST_SWAP_TIMESTAMP, LAST_SWAP_TX_ID\n"
        "3. D2: save features_d2_orig.csv (5 log1p cols) and features_d2_noleak.csv (6 cols, 0 removal cols)\n"
        "4. D3: for each (addr, hex_code, label) in {Rug-Bytecode.zip, Normal-Bytecode.zip}:\n"
        "5.       code_no_meta, era_feats <- strip_solidity_cbor_metadata(bytes.fromhex(hex_code))\n"
        "6.       dup_group <- group_id(SHA256(code_no_meta)); op_freq, selectors <- disassemble_skip_push(code_no_meta)\n"
        "7. D3: flag groups with nunique(label) > 1 (6 groups, 391 tokens); drop 9 conflict rugs -> d3_features_clean.csv\n"
        "8. assert all feature columns numeric, finite, and zero forbidden leakage columns remain",
        bold=False,
        italic=False,
    )

    # Step 3 (existing P36 + T12)
    set_paragraph_text(P[36], "Step 3 · Leakage-free splitting & common Optuna protocol", clear_placeholder=True, bold=True, color_rgb=NAVY_RGB)
    fill_kv_table(T[12], [
        "Enforce identical, time- and clone-aware evaluation splits and an equal hyperparameter tuning budget across all five methods so rankings reflect model quality rather than leakage or tuning bias (I1).",
        "Cleaned feature CSVs and schema/group JSONs from Step 2.",
        "1. D1: parse start_date via pd.to_datetime(); sort by (start_date, row_id). Split: oldest 640 = train (<=2022-11-17), next 160 = val (2022-11-29..2023-09-08), newest 200 = test (2023-09-13..2025-01-18).\n"
        "2. D2: forward split: train = ts < 2023-10-01 (12,926), val = 2023-10-01..2023-12-31 (7,946), train_full = 2021–2023 (20,872), test = 2024 (95,432; unseen-MINT = 54,760). Repro split: train = 2022 (3,694), test = 2021 (1,702). Fair-TabPFN split: stratified 10,000-row sample of train_full for seeds 0..4. Drift split: train 2021–2022 (5,396), test 2023 (15,476) & 2024 (95,432).\n"
        "3. D3: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed) grouped by dup_group for seeds 0..4 (25 runs). Repeat on same_era_bzzr0 subset (1,653 tokens: 1,606 benign, 47 rug).\n"
        "4. Tuning (Optuna TPE, 50 trials/method): fit SimpleImputer('median') and StandardScaler (LR only) strictly inside training fold; maximize validation MCC.",
        "seeds = [0, 1, 2, 3, 4]; Optuna TPESampler(seed=0); n_trials = 50; fair_sample_size = 10,000 (TabPFN limit).",
        "Python 3.13.7, scikit-learn 1.8.0, Optuna 4.x, PyYAML 6.x.",
        "artifacts/splits/{d1_splits, d2_splits, d3_splits, split_summary}.json; artifacts/params/{dataset}_{method}_best.json.",
        "Off-chain: src/benchmark/build_splits.py (implemented & verified) and src/benchmark/tune_models.py.",
        "Asserts verify zero index overlap across train/val/test, strict max(train_date) <= min(val_date) <= min(test_date) on D1, and zero shared dup_group across train/test in every D3 fold.",
        "String-date lexicographic sort bug -> prevented by mandatory pd.to_datetime() parsing; rare positive class in same-era D3 -> stratified group folds ensure positive tokens in all 5 folds.",
        "Measured: build_splits.py 2.1 s. Estimated Optuna tuning (50 trials x 4 tuned models): ~18 min CPU total across D1–D3.",
        "I1 (replaces reverse-time split [1], untuned single test run [2], and non-grouped CV [4]).",
    ])

    # Clone P36 + T12 + spacer P37 for Steps 4, 5, 6a, 6b, 7 right before P38 (which we delete)
    extra_steps = [
        ("Step 4 · Model training & validation threshold selection", [
            "Train all five classifiers under identical splits, imbalance weighting, and seeds, and choose the on-chain risk threshold strictly on the validation set.",
            "Cleaned feature tables from Step 2; split JSONs and frozen Optuna hyperparameters from Step 3.",
            "1. For each dataset config in {D1, D2_orig, D2_noleak, D2_10k, D3_all, D3_era, D3_noera, D3_same_era} and seed s in 0..4:\n   a. Fit Pipeline(SimpleImputer('median'), [StandardScaler if LR], Classifier(best_params, seed=s)) on train.\n   b. Output calibrated probabilities p_val (validation) and p_test (test).\n2. Validation threshold selection (Week 3 feedback): grid-search tau in {0.10, 0.11, ..., 0.90} maximizing MCC(y_val, p_val >= tau); record Precision(tau), Recall(tau); map threshold_bps = round(tau * 10,000).\n3. Serialize top EVM model to artifacts/models/best_model.pkl and compute model_id = SHA-256(file bytes).",
            "class_weight='balanced' (LR, RF, LGBM); scale_pos_weight = #neg/#pos (XGB); TabPFN default weights on Colab T4 GPU. Full search spaces in Section 1.4.",
            "scikit-learn 1.8.0, XGBoost 3.x, LightGBM 4.x, TabPFN (Colab GPU), joblib, hashlib.",
            "artifacts/models/{dataset}_{method}_seed{s}.pkl, artifacts/models/best_model.pkl, and prediction CSVs (row_id, y_true, p_rug).",
            "Off-chain: src/benchmark/train_eval.py (CPU local) + Colab notebook (TabPFN).",
            "Assert 0.0 <= p_rug <= 1.0 with zero NaNs; verify deterministic reproduction on fixed seed.",
            "TabPFN >10,000-row OOM -> restricted to D1 (800), D3 (~1,850/fold), and D2 fair 10k sample; LR non-convergence -> max_iter=1000 with StandardScaler.",
            "Measured pilot (4 models, default params, D1–D3): 67.9 s total (0.01–1.65 s/fit). Full tuned 5-seed suite estimated ~25 min CPU + ~20 min Colab GPU.",
            "I1 (equal tuning budget + 10k fair comparison with TabPFN); validation-based threshold selection.",
        ]),
        ("Step 5 · Statistical evaluation, shortcut index (SDI) & SHAP explanation", [
            "Compare methods with confidence intervals and paired tests, quantify leakage (I2) and shortcut dependence (I3), and explain top features via SHAP.",
            "Test probability CSVs from Step 4 and published baseline metrics from [1], [2], [4].",
            "1. Compute MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)), F1, PR-AUC, ROC-AUC at tau=0.50 (plus sensitivity at tau_val).\n2. D1 & D2 fixed test sets: 1,000-resample stratified bootstrap 95% CI; paired McNemar test with Holm-Bonferroni correction.\n3. D3 (25 fold-seed runs): Nadeau-Bengio corrected resampled t-test [18]: t = d_bar / sqrt((1/k + n_test/n_train) * s_d^2), k=25, n_test/n_train=1/4.\n4. Shortcut-Dependence Index (I3): SDI(m) = F1(m, all) - F1(m, same_era_bzzr0).\n5. Compute SHAP TreeExplainer values on best tree model for D1 and D3.",
            "n_bootstrap = 1,000; alpha = 0.05; Holm-Bonferroni correction across method pairs.",
            "scikit-learn 1.8.0, SciPy 1.16.3, SHAP, Matplotlib 3.10.8.",
            "results/tables/benchmark.csv, results/tables/shortcut.csv, results/tables/stats_tests.csv, results/figures/shap_*.png.",
            "Off-chain: src/benchmark/evaluate.py.",
            "Verify MCC in [-1, 1]; check bootstrap 95% CI contains point estimate; verify SDI == F1(all) - F1(same_era_bzzr0).",
            "Zero predicted positives in extreme imbalance (e.g., RF on same-era D3) -> zero_division=0 safely yields MCC=0.0, F1=0.0 (reported honestly).",
            "Estimated ~2–3 min total (bootstrap + SHAP TreeExplainer).",
            "I1 (per-dataset statistical tests), I2 (leakage drop), I3 (SDI metric).",
        ]),
        ("Step 6a · Off-chain Python reporter (Off-chain -> On-chain bridge)", [
            "Turn the frozen best model's predictions into verifiable on-chain records (score, SHA-256 feature_hash, model_id) submitted to RugRiskRegistry.vy.",
            "best_model.pkl, token address + canonical feature row (JSON), registry address, REPORTER_PRIVATE_KEY (loaded strictly from .env).",
            "1. Load best_model.pkl; assert SHA-256(file) == registered model_id on-chain.\n2. Compute score = int(round(p_rug * 10000)) clipped to [0, 10000].\n3. Canonicalize feature dict (sorted keys, 6 decimals, compact JSON) -> feature_hash = SHA-256(utf8_bytes).\n4. Record t_score = time.time(); send submit_score(...) or submit_batch(items[:50]) via Ape/web3.py.\n5. Wait for 1 confirmation receipt; log tx_hash, gas_used, t_confirmed, latency_s = t_confirmed - t_score.",
            "max_batch = 50; tx_timeout = 120 s; max_retries = 3 with +20% priority fee bump on replacement.",
            "Python 3.13.7, Ape / web3.py, python-dotenv, hashlib.",
            "Signed EVM transactions + results/tables/reporter_log.csv (token, score, flagged, feature_hash, model_id, tx_hash, gas_used, latency_s).",
            "Off-chain: src/reporter/submit_scores.py -> broadcasts to Anvil / Sepolia.",
            "Read back registry.get_record(token) via staticcall; assert on-chain score, feature_hash, and model_id match local log byte-for-byte.",
            "Missing .env key -> abort before RPC call; stuck tx / nonce conflict -> query pending nonce and resubmit with +20% tip; RPC rate limit -> exponential backoff (2 s, 4 s, 8 s).",
            "Scoring <0.05 s/batch; Anvil <0.05 s; Sepolia expected median 7–15 s/tx.",
            "I4 (verifiable off-chain-to-on-chain bridge; raw features remain off-chain while SHA-256 preserves auditability).",
        ]),
        ("Step 6b · RugRiskRegistry.vy (On-chain risk registry)", [
            "Store risk scores in a tamper-evident, role-gated, TTL-aware contract readable synchronously by AMM pools in the same transaction.",
            "Admin calls from owner (add/remove_reporter, register_model, set_threshold, set_score_ttl) and score submissions from authorized reporters.",
            "1. Assert caller authorization (owner or reporters[msg.sender]).\n2. Assert bounds: token != 0x0, score <= 10000, feature_hash != 0x0, models[model_id] == True.\n3. Compute flagged = (score >= threshold); store RiskRecord{score, flagged, feature_hash, model_id, block.timestamp, msg.sender} in records[token]; log RiskScored.\n4. View is_high_risk(token): return False if updated_at == 0 or (score_ttl > 0 and block.timestamp > updated_at + score_ttl); else return score >= threshold.",
            "MAX_SCORE = 10,000; MAX_BATCH = 50; threshold = validation-tuned bps (pilot default 7,000); score_ttl = 604,800 s (7 days).",
            "Vyper 0.4.3, Titanoboa / Ape, Anvil, Sepolia.",
            "Updated storage records[token], indexed RiskScored events, and view responses for get_record(), is_score_fresh(), is_high_risk().",
            "On-chain: contracts/contracts/RugRiskRegistry.vy (implemented & compiled).",
            "Unit & fuzz tests (T3, T4) verify every assert message, batch atomicity, and TTL expiration via time_travel(604801).",
            "Unauthorized caller -> 'not owner'/'not reporter'; invalid input -> 'score > 10000'/'unregistered model'/'empty batch'.",
            "Measured pilot gas (Titanoboa): submit_score cold 158,892 gas / warm 26,904 gas; submit_batch(50) 6,906,324 gas (138,126.5 gas/token).",
            "I4 (on-chain composability, SHA-256 integrity, and 7-day freshness TTL).",
        ]),
        ("Step 7 · GuardedPool.vy & rug pull simulation", [
            "Demonstrate an AMM pool enforcing synchronous on-chain risk checks before swaps and liquidity deposits, simulate a rug pull, and measure gas overhead.",
            "Immutable registry, token_a (MockToken SCAM), token_b (MockToken mWETH); calls add_liquidity, swap, remove_liquidity.",
            "1. Before swap or add_liquidity: call _check_risk(token, accept_risk) -> staticcall registry.is_high_risk(token).\n   - If True and not accept_risk -> revert 'high-risk token'.\n   - If True and accept_risk -> staticcall registry.records(token), log RiskWarning(msg.sender, token, score), continue.\n2. Constant-product swap (0.3% fee): amount_out = (amount_in * 997 * R_out) // (R_in * 1000 + amount_in * 997); assert amount_out >= min_out and amount_out < R_out.\n3. Update reserves and transfer ERC-20 tokens under @nonreentrant; log Swap / LiquidityAdded / LiquidityRemoved.",
            "Swap fee = 0.30% (997/1000) per Uniswap V2 [6], [9]; rug pull simulation uses 5 victim wallets buying 10 mWETH each.",
            "Vyper 0.4.3, Titanoboa / Ape, Anvil, Sepolia.",
            "Transaction receipts (success or 'high-risk token' revert), Swap/RiskWarning events, results/tables/gas_report.csv.",
            "On-chain: contracts/contracts/GuardedPool.vy & MockToken.vy (implemented & compiled).",
            "Invariant x * y >= k_old after every swap; Run 1 (unflagged) lets 5/5 victims buy; Run 2 (flagged) blocks 5/5 swaps (accept_risk=False) and warns when accept_risk=True.",
            "Zero amount, invalid token, empty pool, slippage exceeded, insufficient shares -> explicit revert messages; reentrancy -> blocked by @nonreentrant.",
            "Measured pilot gas: add_liquidity (first) 199,120 gas; swap unflagged 57,473 gas; swap flagged+accept_risk 61,097 gas (+3,624 gas); remove_liquidity 32,020 gas.",
            "I4 (synchronous on-chain risk gating absent in standard AMMs [6]).",
        ]),
    ]
    # Anchor right after spacer paragraph P37 (following T12)
    anchor_el = P[37]._p
    for step_title, step_vals in extra_steps:
        anchor_el = insert_cloned_card_after(anchor_el, P[36], T[12], P[37], step_title, step_vals)
    # Remove placeholder "[Add more steps as needed...]" P38
    to_remove.append(P[38]._p)

    # =========================================================================
    # 5. SECTION 1.3 — SMART CONTRACT SPECIFICATION
    # =========================================================================
    fill_header_table(T[13], [
        ("RugRiskRegistry.owner", "address", "Administrator managing reporters, models, threshold, and TTL", "Set in __init__ (immutable role)"),
        ("RugRiskRegistry.threshold", "uint16", "High-risk cutoff in basis points (0–10,000; validation-tuned, default 7,000)", "owner via set_threshold"),
        ("RugRiskRegistry.score_ttl", "uint256", "Score validity window in seconds (default 604,800 = 7 days; 0 = no expiry)", "owner via set_score_ttl"),
        ("RugRiskRegistry.reporters", "HashMap[address, bool]", "Whitelist of authorized off-chain reporter accounts", "owner via add/remove_reporter"),
        ("RugRiskRegistry.models", "HashMap[bytes32, bool]", "Registered ML model IDs (SHA-256 of serialized model file)", "owner via register_model"),
        ("RugRiskRegistry.model_metadata", "HashMap[bytes32, bytes32]", "SHA-256 hash of training config / evaluation metadata per model_id", "owner via register_model"),
        ("RugRiskRegistry.records", "HashMap[address, RiskRecord]", "Latest {score, flagged, feature_hash, model_id, updated_at, reporter} per token", "reporters via submit_score / batch"),
        ("GuardedPool.registry, token_a, token_b", "immutable(IRugRiskRegistry / address)", "Registry contract and AMM token pair addresses", "Set once in __init__"),
        ("GuardedPool.reserve_a, reserve_b, total_shares", "uint256", "Pool token reserves and total LP shares (x * y = k)", "add/remove_liquidity, swap"),
        ("GuardedPool.shares", "HashMap[address, uint256]", "LP share balance per liquidity provider", "add/remove_liquidity"),
    ])

    set_paragraph_text(
        P[43],
        "All 12 external functions across RugRiskRegistry.vy and GuardedPool.vy are listed below with exact Vyper 0.4.3 assert messages and gas values (EVM schedule estimate + Titanoboa pilot measurement).",
    )
    fill_header_table(T[14], [
        ("add_reporter(_reporter)", "owner", "owner ('not owner'); !=0 ('zero address'); !reporters[r] ('already reporter')", "reporters[r]=True", "ReporterUpdated", "~45k (pilot: 45,389)"),
        ("remove_reporter(_reporter)", "owner", "owner; reporters[r] ('not a reporter')", "reporters[r]=False", "ReporterUpdated", "~28k"),
        ("register_model(_id, _meta)", "owner", "owner; _id!=0 ('empty model_id'); _meta!=0 ('empty metadata_hash'); !models[id] ('model already registered')", "models[id]=True; model_metadata[id]=meta", "ModelRegistered", "~68k (pilot: 68,192)"),
        ("set_threshold(_new_thr)", "owner", "owner; <=10000 ('threshold > 10000')", "threshold=_new_thr", "ThresholdChanged", "~23k (pilot: 23,042)"),
        ("set_score_ttl(_new_ttl)", "owner", "owner ('not owner')", "score_ttl=_new_ttl", "ScoreTTLChanged", "~23k"),
        ("submit_score(tok, sc, fh, mid)", "reporter", "reporters[sender] ('not reporter'); tok!=0 ('zero token'); sc<=10000 ('score > 10000'); fh!=0 ('empty feature_hash'); models[mid] ('unregistered model')", "records[tok]=RiskRecord(...)", "RiskScored", "158k cold / 27k warm (pilot: 158,892 / 26,904)"),
        ("submit_batch(items[<=50])", "reporter", "reporters[sender]; len>0 ('empty batch'); per-item checks above", "records[tok_i]=RiskRecord(...) x N", "RiskScored x N", "N=10: 1.40M; N=50: 6.91M (138k/tok)"),
        ("get_record / is_score_fresh / is_high_risk", "anyone (view)", "None (read-only)", "None", "None", "0 off-chain (~2.6k–5k staticcall)"),
        ("add_liquidity(a, b, accept)", "anyone", "a>0 & b>0 ('zero amount'); risk check ('high-risk token'); transferFrom; minted>0 ('zero shares'); @nonreentrant", "reserves+=a,b; shares+=minted", "LiquidityAdded (+RiskWarning)", "~199k first (pilot: 199,120)"),
        ("remove_liquidity(shares)", "LP holder", "shares>0 ('zero shares'); balance>=s ('insufficient shares'); total>0 ('empty pool'); out>0 ('zero output'); @nonreentrant", "reserves-=a,b; shares-=s", "LiquidityRemoved", "~32k (pilot: 32,020)"),
        ("swap(tok_in, amt, min_out, accept)", "anyone", "valid token ('invalid token'); amt>0 ('zero amount'); non-empty ('empty pool'); risk check ('high-risk token'); out>=min_out ('slippage exceeded'); out<res_out ('insufficient liquidity'); @nonreentrant", "res_in+=amt; res_out-=out", "Swap (+RiskWarning)", "57k unflagged / 61k warned (pilot: 57,473 / 61,097)"),
    ])

    set_paragraph_text(
        P[46],
        "Each token in RugRiskRegistry.vy follows a four-state lifecycle (Figure 2) determining whether GuardedPool.vy permits or reverts swaps; forbidden transitions revert atomically.",
    )
    insert_figure_in_table(T[15], os.path.join(FIG_DIR, "fig2_contract_state_machine.png"), width_cm=15.8)
    set_caption(P[48], "Figure 2. ", "State machine of a token risk record in RugRiskRegistry.vy and its enforcement in GuardedPool.vy.")

    fill_header_table(T[16], [
        ("UNSCORED", "submit_score / submit_batch", "LOW_RISK_FRESH or HIGH_RISK_FRESH", "Authorized reporter; score <= 10,000; registered model_id"),
        ("LOW_RISK_FRESH", "submit_score / set_threshold", "HIGH_RISK_FRESH", "New score >= threshold or owner lowers threshold <= score"),
        ("HIGH_RISK_FRESH", "submit_score / set_threshold", "LOW_RISK_FRESH", "New score < threshold or owner raises threshold > score"),
        ("LOW_RISK_FRESH / HIGH_RISK_FRESH", "block.timestamp advance", "EXPIRED (STALE)", "score_ttl > 0 and block.timestamp > updated_at + score_ttl"),
        ("EXPIRED (STALE)", "submit_score / submit_batch", "LOW_RISK_FRESH or HIGH_RISK_FRESH", "Reporter submits fresh score; updated_at refreshed"),
        ("Any state", "non-reporter / score>10000 / unknown model", "– FORBIDDEN", "Must revert ('not reporter' / 'score > 10000' / 'unregistered model')"),
        ("HIGH_RISK_FRESH", "GuardedPool.swap(..., accept_risk=False)", "– FORBIDDEN", "Must revert ('high-risk token'); pool reserves unchanged"),
    ])

    fill_header_table(T[17], [
        ("ReporterUpdated", "reporter*, allowed", "Audit log, dashboard"),
        ("ModelRegistered", "model_id*, metadata_hash", "Python reporter startup check, auditors"),
        ("ThresholdChanged / ScoreTTLChanged", "old_value, new_value", "Dashboard, governance audit"),
        ("RiskScored", "token*, score, flagged, feature_hash, model_id*, reporter*", "Streamlit demo, integrity audit script"),
        ("RiskWarning", "user*, token*, score", "Trader warning UI, rug pull simulation log"),
        ("Swap / LiquidityAdded / LiquidityRemoved", "trader*/provider*, token_in*/amounts, shares", "Simulation verification, gas/latency logger"),
    ])

    set_paragraph_text(
        P[52],
        "Off-chain <-> on-chain interaction: The Python reporter (src/reporter/submit_scores.py) signs transactions via Ape/web3.py using an EOA loaded exclusively from REPORTER_PRIVATE_KEY in a git-ignored .env file. Before submitting, it verifies model_id registration via staticcall. If a transaction reverts or remains pending past 120 s on Sepolia, the reporter logs the failure, queries the pending nonce, and retries up to 3 times with a +20% priority fee bump. Trust boundary (what blockchain guarantees vs. does not guarantee): RugRiskRegistry guarantees score integrity (SHA-256 feature_hash), provenance (model_id, reporter, timestamp), immutable event logs, and synchronous enforcement in GuardedPool; it does NOT guarantee off-chain feature accuracy, ML model perfection, or honesty of a compromised reporter key (explicitly tested in T4-05).",
    )

    # =========================================================================
    # 6. SECTION 1.4 — MODEL AND ALGORITHM DETAILS (Expand T18 to 6 columns)
    # =========================================================================
    set_paragraph_text(
        P[54],
        "Table below details all five benchmarked methods plus the AdaBoost baseline used for SolRPDS [1] reproduction; every tuned model receives an identical 50-trial Optuna budget on validation MCC.",
    )
    # Total width of template page body ~9638 dxa (~17.0 cm)
    expand_table_columns(
        T[18],
        new_headers=["Item", "Logistic Reg.", "Random Forest [14]", "XGBoost [12]", "LightGBM [13]", "TabPFN [11]"],
        new_rows=[
            ("Algorithm / architecture", "L2-regularized linear classifier", "Bagged decision tree ensemble", "Level-wise gradient boosted trees", "Leaf-wise gradient boosted trees", "Pre-trained tabular transformer (in-context)"),
            ("Hyperparameters & search space", "C in [1e-3, 1e2] (log); max_iter=1000", "n_estimators [200,1000]; max_depth [3,30]; min_samples_leaf [1,20]", "n_estimators [200,1000]; lr [0.01,0.3]; max_depth [3,10]; subsample/colsample [0.5,1.0]", "n_estimators [200,1000]; num_leaves [15,255]; lr [0.01,0.3]; feature_fraction [0.5,1.0]", "Default pre-trained weights (no gradient tuning); AdaBoost baseline uses default sklearn settings for E1"),
            ("Tuning method & budget", "Optuna TPE, 50 trials (val MCC)", "Optuna TPE, 50 trials (val MCC)", "Optuna TPE, 50 trials (val MCC)", "Optuna TPE, 50 trials (val MCC)", "Zero-shot (matched on equal 10k D2 subsample)"),
            ("Loss / imbalance handling", "Log-loss; class_weight='balanced'", "Gini; class_weight='balanced'", "Log-loss; scale_pos_weight = #neg/#pos", "Binary log-loss; class_weight='balanced'", "Native calibrated posterior probabilities"),
            ("Decision threshold", "Primary 0.50; validation-tuned tau_val (max val MCC) mapped to uint16 bps for Registry", "Same", "Same", "Same", "Same"),
            ("Leakage prevention", "Temporal split (D1, D2), clone GroupKFold (D3); median imputer & scaler fitted inside train fold only", "Same (no scaler needed)", "Same", "Same", "Same (+ stratified 10k train subsample on D2)"),
        ],
        col_widths_dxa=[1440, 1520, 1660, 1780, 1720, 1518],
    )

    # =========================================================================
    # 7. SECTION 1.5 — IMPLEMENTATION ENVIRONMENT & REPRODUCIBILITY
    # =========================================================================
    fill_kv_table(T[19], [
        "Local: Intel Core i5-10300H (4 cores / 8 threads @ 2.50 GHz), 8 GB RAM (7.8 GB usable), NVIDIA GeForce GTX 1650. Cloud GPU: Google Colab (NVIDIA T4 16 GB VRAM) for TabPFN.",
        "Windows 11 (10.0.26200), Python 3.13.7 (primary ML & Vyper environment).",
        "Vyper 0.4.3, Titanoboa (deterministic local EVM gas & unit tests), Ape / Anvil (local node & scripts), Ethereum Sepolia testnet.",
        "NumPy 2.3.5, pandas 2.3.3, scikit-learn 1.8.0, XGBoost 3.x, LightGBM 4.x, Optuna 4.x, SciPy 1.16.3, SHAP, Matplotlib 3.10.8, pytest, Hypothesis.",
        "Titanoboa / Anvil for functional (T3), security (T4), and gas (T5-01); Ethereum Sepolia via Alchemy/Infura RPC for confirmation latency (T5-02) and end-to-end (T6).",
        "Fixed seeds [0, 1, 2, 3, 4] for all splits, 10k subsamples, Optuna, and model fits.",
        "https://github.com/shaorankun/rugbench\n1) python src/data/clean_d1.py && python src/data/clean_d2.py && python src/data/build_d3_features.py\n2) python src/benchmark/build_splits.py && py -3.13 src/benchmark/run_pilot.py\n3) py -3.13 contracts/scripts/pilot_gas_and_tests.py",
    ])

    # =========================================================================
    # 8. SECTION 2.1 — RESEARCH QUESTIONS & HYPOTHESES
    # =========================================================================
    set_paragraph_text(
        P[60],
        "Each research question (RQ1–RQ4) is formulated below as a falsifiable quantitative hypothesis (H1–H5) with a primary metric, acceptance criterion, and linked test scenarios.",
    )
    fill_header_table(T[20], [
        ("RQ1", "H1: Under the unified leakage-free protocol (I1), no single model wins on all 3 datasets; tree ensembles (RF/XGB/LGBM) beat Logistic Regression by >= +0.05 MCC on D1 and D3.", "MCC (plus F1, PR-AUC)", "95% bootstrap CI of paired MCC diff > 0 & Holm-corrected p < 0.05 (McNemar / corrected t-test)", "T1-01, T1-04, T2-03"),
        ("RQ2", "H2: Removing label-defining removal columns from SolRPDS (I2 fallback: orig -> noleak) decreases 2024 test MCC by >= 0.04 across boosting models.", "Delta MCC = MCC(orig) - MCC(noleak)", "Paired MCC drop >= 0.04 with 95% bootstrap CI > 0 across 5 seeds", "T1-02, T2-01"),
        ("RQ2", "H3: Every tabular classifier on D3 relies heavily on the compiler-era shortcut (I3), exhibiting SDI = F1(all) - F1(same_era_bzzr0) >= 0.50.", "SDI (F1 drop)", "SDI >= 0.50 for all 5 methods; Nadeau-Bengio corrected t-test p < 0.01", "T1-03, T2-02"),
        ("RQ3", "H4: Temporal distribution shift from 2021–2022 to 2024 degrades D2 no-leak MCC by >= 0.05 relative to 2023 test performance.", "MCC(2023) - MCC(2024)", "Mean drop >= 0.05 MCC across full-data models", "T7-01, T7-02"),
        ("RQ4", "H5: Batching 50 scores in RugRiskRegistry.submit_batch reduces per-token gas by >= 10% vs. single submit_score; GuardedPool adds <= 10,000 gas/swap on flagged tokens and blocks 100% of default victim swaps.", "Gas/token, extra swap gas, % blocked swaps", "Batch-50 saving >= 10%; swap warning overhead <= 10,000 gas; 5/5 victim swaps revert; Sepolia median <= 20 s", "T3-*, T4-*, T5-01, T5-02, T6-01, T6-02"),
    ])

    # =========================================================================
    # 9. SECTION 2.2 — TEST SCENARIO OVERVIEW (Table 1)
    # =========================================================================
    fill_header_table(T[22], [
        ("T1-01", "T1", "Main benchmark on D1 (5 tuned models vs. untuned LROO baseline [2])", "H1, I1", "Python / Colab", "5 seeds"),
        ("T1-02", "T1", "D2 baseline repro (2022->2021) + forward orig vs. no-leak (I2)", "H2, I1, I2", "Python", "5 seeds"),
        ("T1-03", "T1", "D3 clone-grouped 5-fold CV (all, era_only, no_era, same_era) & SDI", "H3, I1, I3", "Python / Colab", "5 folds x 5 seeds (25)"),
        ("T1-04", "T1", "Fair 10,000-row D2 comparison (TabPFN vs. 4 models) vs. full data", "H1, I1", "Python / Colab", "5 seeds"),
        ("T2-01", "T2", "Validation threshold sweep on D1 (0.50 vs. 0.70 vs. val-optimal tau)", "I4, Feedback #3", "Python", "5 seeds"),
        ("T2-02", "T2", "D3 conflict-group sensitivity (drop 9 rugs vs. all 391 conflict tokens)", "I3", "Python", "5 folds x 5 seeds"),
        ("T2-03", "T2", "D2 unseen-MINT & non-quote ablation (filtering SOL/USDC/USDT)", "I2", "Python", "5 seeds"),
        ("T3-*", "T3", "Contract functional tests for all 12 external functions (Table 2)", "I4", "Titanoboa / Anvil", "1 determ. each + 200 fuzz"),
        ("T4-01..06", "T4", "Security & abuse: unauthorized, bounds, atomic batch, reentrancy/slippage, compromised reporter (design limit), TTL expiry", "H5, I4", "Titanoboa / Anvil", "1 determ. + 200 Hypothesis"),
        ("T5-01", "T5", "Gas profiling: submit_score (cold/warm), submit_batch (1/10/50), pool ops", "H5, I4", "Titanoboa / Anvil", "10 calls / config"),
        ("T5-02", "T5", "Confirmation latency & ETH cost on Sepolia testnet (2 time windows)", "H5, I4", "Sepolia", "30 tx / main fn (90 tx)"),
        ("T6-01", "T6", "End-to-end: D1 test tokens -> Reporter -> RugRiskRegistry -> hash verify", "H5, I4", "Anvil & Sepolia", "3 fresh runs"),
        ("T6-02", "T6", "End-to-end rug pull simulation (Run 1 unguarded vs. Run 2 guarded, 5 victims)", "H5, I4", "Anvil & Sepolia", "3 fresh runs"),
        ("T7-01", "T7", "Temporal drift on D2: train 2021–2022 -> test 2023 vs. 2024", "H4", "Python", "5 seeds"),
        ("T7-02", "T7", "Cross-chain robustness on D1 (ETH vs. BSC subsets)", "H1, RQ3", "Python", "5 seeds"),
    ])
    set_caption(P[65], "Table 1. ", "Overview of all pre-registered test scenarios (T1–T7).")

    # =========================================================================
    # 10. SECTION 2.3 — TEST SCENARIO DETAILS
    # =========================================================================
    # Fill existing T1-01 (P68 + T24)
    set_paragraph_text(P[68], "T1-01 · Main benchmark on D1 (TM-RugPull) vs. LROO baseline", clear_placeholder=True, bold=True, color_rgb=NAVY_RGB)
    fill_kv_table(T[24], [
        "Compare all 5 tuned methods under the unified temporal protocol (I1) and test H1 against the untuned LROO baseline [2].",
        "features_d1.csv (1,000 x 33) and d1_splits.json frozen at M2; Optuna 50 trials completed on train (640) / val (160).",
        "D1 train_full (800, <=2023-09-08) and temporal test (200, >=2023-09-13; 74.5% rug pull).",
        "1. Run untuned baseline models (matching [2]) on d1_splits.\n2. Train all 5 tuned methods across seeds 0..4.\n3. Compute MCC, F1, PR-AUC, ROC-AUC, 95% bootstrap CIs (1,000 resamples), and paired McNemar tests.",
        "Tree/foundation models achieve MCC 0.80–0.88 and F1 0.94–0.97 (vs. LR MCC 0.68–0.73), within ±0.03 of [2]'s F1 0.982.",
        "H1 supported on D1 if 95% CI of paired MCC diff (top tree model minus LR) > 0 and Holm-adjusted McNemar p < 0.05.",
        "5 seeds x 5 methods on 1 temporal split; Python 3.13 + Colab T4 GPU.",
    ])

    # Insert T1-02, T1-03, T1-04, T2-01..03 right after P69 (spacer after T24)
    t1_t2_cards = [
        ("T1-02 · D2 (SolRPDS) baseline reproduction & removal-feature leakage test (I2)", [
            "Reproduce [1]'s reverse-time setup (2022->2021) and quantify the MCC drop from features_d2_orig to features_d2_noleak on 2024 data (H2, I2).",
            "features_d2_orig.csv (5 features), features_d2_noleak.csv (6 features), and d2_splits.json frozen at M2.",
            "Repro split (3,694 train / 1,702 test); Forward split (20,872 train / 95,432 test).",
            "1. Train AdaBoost, RF, XGB on repro split (both with and without LAST_* timestamps) and document deviation from [1] Table 4.\n2. Tune and train LR, RF, XGB, LGBM on forward split for orig and noleak across 5 seeds.\n3. Compute paired Delta MCC = MCC(orig) - MCC(noleak) with 95% bootstrap CI.",
            "Forward MCC drops from ~0.44–0.47 (orig) to ~0.38–0.40 (noleak) for boosting models (Delta >= +0.05 MCC); repro without LAST_* scores <= 0.25 MCC.",
            "H2 accepted if paired Delta MCC >= 0.04 and 95% bootstrap CI > 0 for boosting models.",
            "5 seeds x 4 full-data methods x 2 feature tables; Python 3.13.",
        ]),
        ("T1-03 · D3 (RPHunter) clone-grouped benchmark & Shortcut-Dependence Index (I3)", [
            "Evaluate all 5 methods with clone-grouped CV across 4 feature settings and compute SDI = F1(all) - F1(same_era_bzzr0) (H3, I3).",
            "d3_features_clean.csv (2,311 tokens, 1,304 clone groups) and d3_splits.json frozen at M2.",
            "Four settings: all (185 f), era_only (24 f), no_era (161 f), same_era_bzzr0 (1,653 tokens, 161 f).",
            "1. Run 5-fold StratifiedGroupKFold x 5 seeds (25 runs) for all 5 methods in each setting.\n2. Assert zero clone group overlap per fold.\n3. Compute SDI per method and Nadeau-Bengio corrected resampled t-tests across 25 runs.",
            "All, era_only, and no_era achieve F1 0.92–0.97 (matching RPHunter's 0.945), while same_era_bzzr0 collapses to F1 0.05–0.30, yielding SDI = 0.65–0.95.",
            "H3 accepted if SDI >= 0.50 for all 5 methods with corrected t-test p < 0.01.",
            "5 folds x 5 seeds (25 runs) x 5 methods x 4 settings; Python 3.13 + Colab GPU.",
        ]),
        ("T1-04 · Fair 10,000-row comparison with TabPFN on D2", [
            "Compare all 5 methods including TabPFN on identical 10,000-row stratified D2 training subsamples to remove sample-size advantage.",
            "d2_splits.json fair_10k_by_seed frozen at M2.",
            "10,000 stratified rows from 2021–2023 per seed; evaluated on full 2024 test set (95,432 rows).",
            "1. Train all 5 methods on fair_10k_by_seed[s] for s in 0..4.\n2. Compare MCC and training/inference wall-clock time vs. full-data (20,872-row) models from T1-02.",
            "All 5 methods achieve MCC 0.37–0.41; TabPFN matches tree models within ±0.02 MCC with 10–30x slower inference on 95k rows.",
            "Report 95% bootstrap CI, paired McNemar p-values, and wall-clock time table.",
            "5 seeds x 5 methods; Python 3.13 + Colab T4 GPU.",
        ]),
        ("T2-01..T2-03 · Ablation & sensitivity scenarios (Threshold, D3 conflicts, D2 unseen-MINT)", [
            "Measure sensitivity to (T2-01) registry alert threshold on D1 validation, (T2-02) dropping all 391 conflict tokens on D3, and (T2-03) filtering unseen MINTs & major quote tokens on D2.",
            "Frozen models from T1-01..T1-03.",
            "D1 val (160) & test (200); D3 sensitivity subset (1,929 tokens); D2 unseen-MINT (54,760) & non-quote (62,168) subsets.",
            "1. Sweep tau in [0.10, 0.90] on D1 validation; compare Precision/Recall/MCC at 0.50, 0.70, and tau_val.\n2. Re-run D3 CV after removing all 391 conflict-group tokens.\n3. Re-evaluate D2 no-leak predictions on unseen-MINT and non-quote test subsets.",
            "T2-01: tau_val yields Precision >= 0.96, Recall >= 0.93 on D1 val. T2-02: D3 F1 shifts <= ±0.02. T2-03: D2 unseen-MINT MCC drops to 0.20–0.28 (pilot: 0.203–0.257).",
            "All sensitivity deltas logged with 95% CIs; optimal tau_val frozen for RugRiskRegistry.vy.",
            "5 seeds (T2-01, T2-03) and 25 runs (T2-02); Python 3.13.",
        ]),
    ]
    anc = P[69]._p
    for ct, cv in t1_t2_cards:
        anc = insert_cloned_card_after(anc, P[68], T[24], P[69], ct, cv)

    # Fill existing T4-01 (P70 + T25) and add T4-05/06 edge security card after P71
    set_paragraph_text(P[70], "T4-01..T4-04 · Core smart contract security & property-based fuzzing", clear_placeholder=True, bold=True, color_rgb=NAVY_RGB)
    fill_kv_table(T[25], [
        "Verify role-based access control, numeric/address boundary checks, batch atomicity, and AMM slippage/reentrancy defenses.",
        "Contracts deployed on Titanoboa/Anvil; owner, reporter, attacker, and LP accounts funded.",
        "T4-01: attacker calls submit_score/set_threshold/add_reporter. T4-02: boundary scores {0, 6999, 7000, 10000, 10001} and zero addresses/hashes. T4-03: batch of 10 where item #9 has unregistered model_id. T4-04: malicious ERC-20 attempting reentrancy into swap() and extreme swap draining reserve_out.",
        "1. Execute all four deterministic attack scenarios and assert exact revert strings and unchanged storage.\n2. Run Hypothesis property tests with 200 random (score, amount_in, reserves) inputs checking conservation x*y >= k and score <= 10000.",
        "T4-01 reverts 'not reporter'/'not owner'; T4-02 reverts 'score > 10000'/'zero token'; T4-03 reverts atomically leaving items #0–#8 untouched; T4-04 reverts via @nonreentrant / 'insufficient liquidity'; 200/200 Hypothesis cases pass.",
        "100% of attack cases revert with exact expected error strings and 200/200 fuzz cases preserve invariants.",
        "1 deterministic run/case + 200 Hypothesis cases; Titanoboa / Anvil.",
    ])

    insert_cloned_card_after(
        P[71]._p, P[70], T[25], P[71],
        "T4-05 & T4-06 · Edge-of-design security tests (Compromised reporter & TTL expiry)",
        [
            "Evaluate threats at the edge of our trust model (Week 3 feedback): (T4-05) compromised/erroneous reporter submitting a false score (500) for a confirmed rug pull; (T4-06) stale score exceeding score_ttl (7 days).",
            "Reporter authorized; SCAM token initially flagged at 9,200; score_ttl = 604,800 s.",
            "T4-05: compromised reporter submits (SCAM, 500, fake_hash, model_id). T4-06: advance chain clock by 604,801 s without refresh.",
            "1. (T4-05) Submit falsified score 500 -> verify GuardedPool allows swaps (design limitation). Run off-chain audit script comparing on-chain feature_hash vs. public features -> detect mismatch -> owner calls remove_reporter(compromised) and re-scores.\n2. (T4-06) Time-travel +604,801 s -> assert is_score_fresh()==False and is_high_risk()==False -> refresh score -> assert protection restored.",
            "T4-05: Contract CANNOT block an authorized key writing a valid-range false score (documented boundary), but SHA-256 audit detects tampering with 100% certainty and revocation blocks subsequent writes ('not reporter'). T4-06: Stale score expires cleanly at 604,801 s.",
            "Audit mismatch caught, revoked reporter reverts on retry, and TTL expiry matches exact timestamp bound.",
            "1 deterministic run each; Titanoboa / Anvil.",
        ],
    )

    # Fill existing T5-01 (P72 + T26) and insert T5-02, T6-01/02, T7-01/02 after P73
    set_paragraph_text(P[72], "T5-01 · On-chain gas profiling by input size & storage state (Anvil)", clear_placeholder=True, bold=True, color_rgb=NAVY_RGB)
    fill_kv_table(T[26], [
        "Measure exact EVM gas for every state-changing function across input sizes and cold/warm storage states to test H5.",
        "MockToken, RugRiskRegistry, and GuardedPool freshly deployed on Titanoboa/Anvil.",
        "submit_score (cold first write vs. warm overwrite); submit_batch at N in {1, 10, 50} (worst-case score >= 7,500); pool add_liquidity, swap (unflagged vs. flagged+accept_risk), remove_liquidity; 10 distinct calls/config.",
        "1. Execute 10 calls per configuration with distinct addresses/hashes.\n2. Record exact gasUsed (execution + 21,000 intrinsic + calldata) and compute gas/token and batch savings.",
        "submit_score cold 155k–162k, warm 26k–30k; submit_batch(50) 135k–142k gas/token (>=10% saving); swap warning overhead 3.5k–4.5k gas.",
        "H5 gas part accepted if batch-50 saving >= 10%, swap overhead <= 10,000 gas, and measured gas within ±20% of EVM estimate.",
        "10 calls per configuration x 7 configurations; Titanoboa / Anvil.",
    ])

    t5_t7_cards = [
        ("T5-02 · Confirmation latency & ETH cost on Sepolia testnet", [
            "Measure real-world transaction confirmation latency and ETH cost on Ethereum Sepolia (never using Anvil for latency) to test H5.",
            "Contracts deployed on Sepolia; reporter funded with >= 0.50 SepoliaETH; Alchemy/Infura RPC configured.",
            "30 transactions per main function: submit_score, submit_batch(10), and GuardedPool.swap (90 txs total), split into 2 time windows >= 6 hours apart.",
            "1. Record t_send immediately before broadcast and t_confirmed upon 1-confirmation receipt.\n2. Log latency_s, block_number, gasUsed, effectiveGasPrice, and cost_ETH.\n3. Report median, p95, and max latency (right-skewed distribution).",
            "Median confirmation latency 7–15 s (~1 Sepolia block); p95 24–36 s (2–3 blocks); total test cost ~0.105 SepoliaETH.",
            "Median latency <= 20 s; >= 95% of transactions confirm within 60 s; full CSV logged.",
            "30 tx x 3 functions = 90 tx across 2 time windows; Ethereum Sepolia.",
        ]),
        ("T6-01 & T6-02 · End-to-end pipeline verification & simulated rug pull", [
            "Verify byte-exact off-chain <-> on-chain consistency (T6-01) and live trader protection during a simulated rug pull (T6-02).",
            "Fresh deployment of all 3 Vyper contracts; frozen best_model.pkl and validation threshold.",
            "T6-01: 10 D1 test tokens scored by Python reporter. T6-02: creator adds 10,000 SCAM + 1,000 mWETH; 5 victim wallets swap 10 mWETH each; creator removes all LP shares.",
            "1. (T6-01) Run reporter -> submit_batch -> read get_record on-chain -> assert 10/10 scores, feature_hashes, and model_ids match reporter_log.csv.\n2. (T6-02) Run 1 (no score): 5 victims buy & lose mWETH when creator pulls liquidity. Run 2 (reporter flags SCAM first): 5 victims call swap(accept_risk=False) -> all revert; 1 retries with accept_risk=True -> succeeds with RiskWarning.",
            "T6-01: 100% byte-exact match across 3 fresh deployments. T6-02: 0/5 blocked in Run 1; 5/5 blocked in Run 2 (accept_risk=False); 1/1 emits RiskWarning when accept_risk=True.",
            "All assertions pass across 3 independent fresh deployments (Anvil) + 1 final demo run (Sepolia).",
            "3 full fresh runs (Anvil) + 1 demo run (Sepolia).",
        ]),
        ("T7-01 & T7-02 · Temporal drift (D2) & cross-chain robustness (D1)", [
            "Measure performance degradation over time on D2 (H4) and stability across Ethereum vs. BSC on D1 (RQ3).",
            "d2_splits.json drift split and frozen D1 test predictions.",
            "T7-01: D2 no-leak trained on 2021–2022 (5,396 rows), tested on 2023 (15,476) vs. 2024 (95,432). T7-02: D1 test set split into ETH vs. BSC projects.",
            "1. Train 4 full-data models on 2021–2022 across 5 seeds; compute MCC on 2023 and 2024.\n2. Stratify D1 test MCC and F1 by chain_eth vs. chain_bsc.",
            "T7-01: MCC drops by 0.05–0.12 between 2023 and 2024 due to 2024 Solana meme-coin shift. T7-02: ETH and BSC MCC remain within ±0.08.",
            "H4 accepted if mean MCC(2023) - MCC(2024) >= 0.05 across models.",
            "5 seeds; Python 3.13.",
        ]),
    ]
    anc5 = P[73]._p
    for ct, cv in t5_t7_cards:
        anc5 = insert_cloned_card_after(anc5, P[72], T[26], P[73], ct, cv)

    # Functional tests Table 2 (T27 + P76)
    fill_header_table(T[27], [
        ("T3-01", "add_reporter", "owner adds valid addr -> reporters[r]==True, ReporterUpdated", "non-owner -> 'not owner'; zero addr -> 'zero address'; dup -> 'already reporter'"),
        ("T3-02", "remove_reporter", "owner revokes active reporter -> reporters[r]==False, event", "non-owner -> 'not owner'; non-reporter -> 'not a reporter'"),
        ("T3-03", "register_model", "owner registers non-zero id & meta -> models[id]==True, event", "non-owner -> 'not owner'; empty id -> 'empty model_id'; dup -> 'model already registered'"),
        ("T3-04", "set_threshold", "owner sets 7600 -> threshold==7600, ThresholdChanged", "non-owner -> 'not owner'; 10001 -> 'threshold > 10000'"),
        ("T3-05", "set_score_ttl", "owner sets 86400 -> score_ttl==86400, ScoreTTLChanged", "non-owner -> 'not owner'"),
        ("T3-06", "submit_score", "reporter submits (tok, 8500, fh, mid) -> stored, RiskScored", "non-reporter -> 'not reporter'; score=10001 -> 'score > 10000'; unknown mid -> 'unregistered model'"),
        ("T3-07", "submit_batch", "reporter submits 10 valid items -> all 10 stored, 10 events", "non-reporter -> 'not reporter'; empty list -> 'empty batch'; 1 bad item -> full revert"),
        ("T3-08", "get_record / is_score_fresh / is_high_risk", "returns exact struct & True when score>=thr & fresh", "unscored -> updated_at==0, is_high_risk==False; expired -> is_score_fresh==False"),
        ("T3-09", "add_liquidity", "unflagged pair, amt>0 -> mints isqrt(a*b) shares, event", "amt==0 -> 'zero amount'; flagged & accept=False -> 'high-risk token'"),
        ("T3-10", "remove_liquidity", "LP burns shares -> receives proportional tokens, event", "shares==0 -> 'zero shares'; shares>balance -> 'insufficient shares'"),
        ("T3-11", "swap (unflagged)", "valid token_in, amt>0, min_out met -> updates reserves, Swap", "bad token -> 'invalid token'; amt==0 -> 'zero amount'; min_out too high -> 'slippage exceeded'"),
        ("T3-12", "swap (flagged)", "flagged token with accept_risk=True -> succeeds + RiskWarning", "flagged token with accept_risk=False -> reverts 'high-risk token', reserves unchanged"),
    ])
    set_caption(P[76], "Table 2. ", "Functional test cases (T3) covering all 12 external functions of RugRiskRegistry.vy and GuardedPool.vy.")

    # =========================================================================
    # 11. SECTION 2.4 — NUMBER OF RUNS & JUSTIFICATION
    # =========================================================================
    fill_header_table(T[29], [
        ("T1-01, T1-02, T1-04, T2-01, T2-03, T7", "Training seed", "5 seeds", "Meets minimum; pilot s_MCC <= 0.0197 (RF on D1), 0.0035 (RF on D2). Paired n ≈ (2.8*0.015/0.05)^2 ≈ 1 -> 5 seeds gives >90% power", "mean ± SD, 95% bootstrap CI, McNemar"),
        ("T1-03, T2-02 (D3)", "Fold x seed", "5 folds x 5 seeds (25)", "Small dataset (2,311 tokens); exceeds 5x3 minimum. Pilot fold s_F1 = 0.017; paired s_d ≈ 0.02 -> 25 runs easily detects Delta>=0.05 & SDI>=0.50", "mean ± SD, corrected resampled t-test"),
        ("T3, T4 (Contracts)", "Case / random input", "1 determ. + 200 Hypothesis", "Deterministic EVM logic needs 1 run/branch; 200 random inputs meet minimum for arithmetic/access-control fuzzing", "pass/fail count, revert strings"),
        ("T5-01 (Gas)", "Contract call (distinct data)", "10 calls x 7 configs", "Gas is deterministic per state/size; testing N={1,10,50} and cold vs. warm captures full variance", "exact gas, gas/token, min/max"),
        ("T5-02 (Sepolia latency)", "Confirmed transaction", "30 tx x 3 fns = 90 tx (2 windows)", "Meets minimum 30 tx/fn across 2 time windows for stable median and indicative p95 under 12 s block time", "median, p95, max (s), ETH cost"),
        ("T6-01, T6-02 (E2E)", "Fresh deployment", "3 runs", "Meets minimum 3 fresh deployments to rule out stale state dependencies", "pass/fail, hash match rate, % blocked"),
    ])
    set_caption(P[80], "Table 3. ", "Number of runs, unit of repetition, and justification for every test scenario.")

    set_paragraph_text(
        P[81],
        "Using the 95% CI formula x_bar ± t(0.975; n-1) * s / sqrt(n) and paired power formula n ≈ (2.8 * s_d / Delta)^2 (alpha = 0.05, power = 80%): on D1 our 5-seed pilot yielded s_MCC = 0.0197 for Random Forest (and ~0.000 for deterministic LR/XGB/LGBM on fixed splits); with paired s_d <= 0.015 and target effect Delta = 0.05 (H1), n ≈ (2.8 x 0.015 / 0.05)^2 = 0.71, so 5 seeds plus 1,000-resample bootstrap CIs and paired McNemar tests on the fixed 200-project test set provide >90% power. On D2, pilot s_MCC <= 0.0035; detecting Delta = 0.04 (H2) requires n ≈ 1, so 5 seeds yields tight CIs across 95,432 test rows. On D3 (2,311 tokens), 5 folds x 5 seeds = 25 runs exceeds the 5x3 minimum for small datasets and easily resolves SDI >= 0.50 (pilot SDI = 0.70–0.96, s_F1 <= 0.20 -> n ≈ 1.3). On Sepolia, 30 transactions per main function across 2 windows provides a reliable median while staying safely within free faucet budgets.",
    )

    fill_header_table(T[30], [
        ("Optuna tuning (local CPU)", "50 trials x 4 models x ~0.5 s avg (measured pilot: 0.01–1.65 s/fit) x 3 datasets + D3 CV", "~18 min"),
        ("Full ML suite (T1, T2, T7)", "5 seeds x 4 CPU models (D1, D2 orig/noleak/10k/drift, D3 4 settings x 5 folds) + SHAP", "~25 min CPU"),
        ("TabPFN (Google Colab T4 GPU)", "D1 (5 seeds) + D2 10k (5 seeds) + D3 (25 runs x 4 settings)", "~20 min GPU"),
        ("Sepolia gas (T5-02 + T6 demo)", "Deploy (~2.2M) + 30x submit_score (~4.8M) + 30x submit_batch(10) (~42.0M) + 30x swap (~1.8M) + E2E (~1.5M) = ~52.3M gas x 2 gwei", "~0.105 SepoliaETH"),
        ("Faucet ETH available", "Alchemy & Google Cloud Web3 Sepolia faucets (0.05–0.10 SepoliaETH/day x 5 team wallets)", ">= 0.50 SepoliaETH (4.7x margin)"),
    ])

    # =========================================================================
    # 12. SECTION 2.5 — EXPECTED RESULTS & REASONING + PILOT RESULTS
    # =========================================================================
    fill_header_table(T[32], [
        ("H1 (RQ1)", "Expected: D1 RF/XGB/LGBM/TabPFN MCC 0.80–0.88 (F1 0.94–0.97) vs. LR 0.68–0.73; D2 no-leak MCC 0.38–0.42; D3 all F1 0.94–0.97 vs. LR 0.92. Different winners across D1–D3.", "LROO [2] (F1 0.982), RPHunter [4] (0.945), and pilot (D1 RF MCC 0.839, LGBM 0.797, LR 0.689).", "95% CI of paired MCC diff contains 0 or one model dominates all 3 datasets.", "Report honest tie/dominance; analyze via SHAP and runtime."),
        ("H2 (RQ2, I2)", "Expected: D2 forward 2024 MCC drops by 0.05–0.08 from orig (0.44–0.47) to no-leak (0.38–0.40) for boosting; unseen-MINT drops to 0.20–0.28.", "Pilot: LGBM MCC 0.4459 -> 0.3871 (-0.0588); XGB 0.4412 -> 0.3831 (-0.0581); removal cols encode label rule.", "Paired MCC drop < 0.04 or 95% CI includes 0.", "Inspect SHAP importance on add-liquidity features; report negative result."),
        ("H3 (RQ2, I3)", "Expected: D3 all & era_only reach F1 0.93–0.97; same_era_bzzr0 drops to F1 0.05–0.30 -> SDI = 0.65–0.95 for all 5 methods.", "Pilot: LR era_only F1=0.9638 > all F1=0.9202; measured SDI 0.7018–0.9637; 95.9% benign vs. 20.9% rug use old metadata.", "Any method achieves SDI < 0.50.", "Investigate which opcodes/selectors generalize within one era (positive finding)."),
        ("H4 (RQ3, T7)", "Expected: D2 no-leak trained on 2021–2022 achieves MCC ~0.42–0.48 on 2023 and drops by 0.05–0.12 on 2024.", "Mechanism: 2024 accounts for 82% of D2 rows (95,432 vs. 15,476 in 2023) with high-frequency meme-coin shift.", "MCC(2023) - MCC(2024) < 0.05.", "Report temporal stability as a positive result; check quarterly drift."),
        ("H5 (RQ4, I4)", "Expected: submit_score cold 155k–162k / warm 26k–30k gas; batch(50) 135k–142k/tok (12–14% saving); guarded swap 57k unflagged / 61k warned (+3.6k); 5/5 victims blocked; Sepolia median 7–15 s, p95 24–36 s.", "EVM gas schedule calculation below + Titanoboa pilot (158,892 cold; 138,126.5/tok batch-50 = -13.07%; swap 57,473/61,097); Sepolia 12 s block time.", "Batch-50 saving < 10%, swap overhead > 10,000 gas, gas > 2x estimate, or <5/5 victims blocked.", "Profile storage layout and pack struct fields into fewer 32-byte slots."),
    ])
    set_caption(P[87], "Table 4. ", "Expected results (labelled expected), empirical/theoretical basis, and rejection conditions for H1–H5.")

    set_paragraph_text(
        P[88],
        "H1 & Baseline Reproduction Deviation: On D1, our untuned pilot RF reached F1 = 0.9608 (MCC = 0.8389); after Optuna tuning we expect F1 0.95–0.97, within an acceptable ±0.03 deviation of LROO [2]'s 0.982 (explained by unpublished exact split indices and [2]'s internal Table 5 vs. Table 6 discrepancy of 0.982 vs. 0.990). On D2, reproducing [1] (train 2022 -> test 2021) with only the 5 liquidity features (excluding LAST_* timestamps) yielded AdaBoost F1 = 0.1778 (MCC = 0.1574) vs. [1]'s 0.977—proving that (a) 2021.csv has only 5.29% Inactive pool rows (90/1,702) due to active SOL/USDC quote rows and (b) [1]'s 0.977 depended heavily on LAST_* timestamp leakage.\n"
        "H2 & H3 Mechanism: Dropping D2's 3 removal-related features removes label-defining post-exit signals, causing the pilot -0.058 MCC drop. On D3, benign tokens come from older TokenScout contracts (95.9% old Swarm metadata) while rug pulls come from 2021–2024 incidents (79.1% modern IPFS metadata); thus 24 era_* features alone let LR reach F1 = 0.9638, whereas restricting to one compiler era leaves 47 rug vs. 1,606 benign tokens and collapses F1 to <= 0.22.\n"
        "H5 EVM Gas Schedule Calculation: RiskRecord stores 6 fields across 6 storage slots in Vyper 0.4.3. First write (cold 0 -> non-zero): 21,000 (intrinsic) + 6 x 22,100 (SSTORE 20,000 + EIP-2929 cold 2,100 = 132,600) + 1,596 (calldata) + ~3,700 (SLOADs + RiskScored LOG4 + execution) = 158,896 gas—matching our Titanoboa pilot (158,892 gas) within 4 gas! Warm overwrite costs 26,904 gas. Batching N=50 amortizes the 21,000 intrinsic tx cost (420 gas/token) and warm admin reads -> 138,126.5 gas/token (13.07% saving). GuardedPool.swap adds only +3,624 gas when emitting RiskWarning on a flagged token (61,097 vs. 57,473 gas). On Sepolia (12 s blocks), 1-confirmation latency is expected at median 7–15 s and p95 24–36 s.",
    )

    fill_header_table(T[33], [
        ("D1 pilot (4 models, 5 seeds)", "Temporal 800/200, default params, no Optuna", "RF: MCC 0.8389±0.0197 (F1 0.9608); LGBM: 0.7970 (0.9508); XGB: 0.7850 (0.9470); LR: 0.6888 (0.9241). Val threshold: LGBM @ 7000 bps -> P=0.9685, R=0.9685; XGB @ 7600 bps -> P=0.9836, R=0.9449.", "26/11/2026"),
        ("D2 pilot (orig vs. no-leak, 3 seeds)", "Forward 2021–2023 -> 2024 (95,432 rows)", "Orig MCC: LGBM 0.4459, XGB 0.4412, LR 0.4404. No-leak MCC: LGBM 0.3871 (-0.0588), XGB 0.3831 (-0.0581), LR 0.3951 (-0.0453). Unseen-MINT no-leak MCC: 0.203–0.257.", "26/11/2026"),
        ("D3 pilot (shortcut SDI, 5 folds)", "Clone-grouped CV, seed 0, 2,311 clean tokens", "All F1: RF 0.9637, LGBM 0.9562, XGB 0.9502, LR 0.9202. Era-only F1: LR 0.9638. Same-era F1: LR 0.2184, LGBM 0.0500, XGB 0.0267, RF 0.0000 -> SDI = 0.7018–0.9637.", "26/11/2026"),
        ("Vyper 0.4.3 contracts (Titanoboa)", "RugRiskRegistry + GuardedPool + MockToken", "submit_score cold 158,892 / warm 26,904 gas; batch(10) 139,932/tok; batch(50) 138,127/tok (-13.07%); swap unflagged 57,473 / warned 61,097 gas; 5/5 victim swaps blocked; TTL & auth reverts PASS.", "26/11/2026"),
    ])

    # =========================================================================
    # 13. SECTION 2.6 — TEST SCHEDULE & MILESTONES & GANTT
    # =========================================================================
    set_paragraph_text(
        P[92],
        "Table 5 presents our Weeks 5–10 test plan with durations calculated from measured pilot timings plus coding/analysis overhead, reserving 20% contingency buffer in Week 8 (7.0 h out of 35 h testing). Figure 3 visualizes the schedule and Milestones M1–M4.",
    )
    fill_header_table(T[34], [
        ("5", "16–22/11", "Finalize Vyper contracts & pytest/Hypothesis suite (T3, T4)", "18 cases x 25 min write + 1 h fuzz setup", "8.5 h", "Tuan", "–", "M1"),
        ("5", "16–22/11", "Implement Optuna pipeline, tune D1–D3 (50 trials), freeze config", "18 min measured-est. compute + 6 h coding", "6.5 h", "Trieu, Khoa", "–", "M2"),
        ("6", "23–29/11", "Execute T1-01..T1-04 & T2-01..T2-03 (5 seeds CPU + Colab TabPFN)", "45 min compute + 5 h logging/checks", "6.0 h", "Trieu, Khoa, Trung", "M2", "Raw ML CSVs"),
        ("6–7", "26/11–02/12", "Execute T7 temporal drift/chain robustness + SHAP analysis", "10 min compute + 4 h plots/checks", "4.5 h", "Trung, Dat", "M2", "Drift & SHAP figs"),
        ("7", "30/11–06/12", "Build Python reporter; run T5-01 (Anvil gas) & T5-02 (90 Sepolia txs)", "4 h code + 25 min Sepolia + 1 h analysis", "5.5 h", "Dat, Tuan", "M1, M2", "gas_report.csv, latency"),
        ("7–8", "04–09/12", "Run T6-01 & T6-02 (3 fresh E2E runs + rug pull sim on Anvil & Sepolia)", "3 runs x 40 min + 2 h verification", "4.0 h", "All", "M1, T5", "M3"),
        ("8", "09–13/12", "20% contingency buffer (re-runs, Sepolia retries, edge-case fixes)", "20% of 35 h testing effort", "7.0 h", "All", "M3", "Verified raw results"),
        ("9", "14–20/12", "Build Streamlit demo; compare actual vs. expected; draft final report", "6 h demo + 10 h analysis & writing", "16.0 h", "Dat, Trieu, All", "M3", "M4"),
        ("10", "21–27/12", "Polish final report, prepare slides, record demo video & rehearse", "8 h polish + 4 h slides/video", "12.0 h", "All", "M4", "Final submission"),
    ])
    set_caption(P[94], "Table 5. ", "Weekly test and implementation schedule (Weeks 5–10) with calculated durations and owners.")

    fill_header_table(T[35], [
        ("M1 · Implementation done", "RugRiskRegistry.vy, GuardedPool.vy, MockToken.vy and off-chain pipeline run on Anvil; 100% of T3 tests pass", "22/11/2026"),
        ("M2 · Configuration frozen", "Code, Optuna hyperparameters, and validation thresholds committed & tagged on GitHub; test sets used for evaluation only from here", "23/11/2026"),
        ("M3 · Tests completed", "All T1–T7 run at pre-registered counts; raw CSV/JSON logs saved in results/tables/", "09/12/2026"),
        ("M4 · Analysis written", "Actual vs. expected results compared, deviations explained, Streamlit demo working, final report draft complete", "20/12/2026"),
    ])

    insert_figure_in_table(T[36], os.path.join(FIG_DIR, "fig3_test_schedule_gantt.png"), width_cm=16.0)
    set_caption(P[97], "Figure 3. ", "Gantt chart of the RugBench test schedule (Weeks 5–10) showing Milestones M1–M4 and Week 8 contingency buffer.")

    # =========================================================================
    # 14. SECTION 2.7 — RISKS & BACKUP PLANS
    # =========================================================================
    fill_header_table(T[37], [
        ("Sepolia faucet shortage or RPC rate-limiting during T5-02", "Medium", "Delays or shrinks 90-tx latency test", "Collect SepoliaETH early across 5 team wallets (>=0.5 ETH); keep 2 RPC providers (Alchemy + Infura); if throttled, reduce to 20 tx/fn and document change."),
        ("TabPFN GPU runtime/OOM on Google Colab free tier", "Medium", "Slows D3 (100 runs) or D2 10k inference on 95k test rows", "Chunk 95k test inference into 5,000-row batches; cache predictions to Google Drive per seed; rotate across team accounts if quota resets."),
        ("D2 baseline [1] deviates > ±0.03 without LAST_* timestamps", "High (confirmed in pilot)", "Apparent mismatch with Table 4 of [1]", "Run both with and without LAST_* timestamps in T1-02 to demonstrate quantitatively that [1]'s 0.977 stems from temporal/label leakage."),
        ("Severe class imbalance in D3 same-era subset (47 rug vs. 1,606 benign)", "High (confirmed in pilot)", "High fold variance or zero recall at threshold 0.50", "Report PR-AUC and ROC-AUC alongside MCC/F1, and evaluate validation-tuned threshold tau_val."),
        ("Reporter private key accidentally committed to Git", "Low", "Testnet fund drain & security breach", "Keep .env in .gitignore from Week 4, use dedicated testnet-only key, and check git status before every commit."),
    ])

    # =========================================================================
    # 15. SECTION 3 — NEXT STEPS & REFERENCES & INTEGRITY
    # =========================================================================
    set_paragraph_text(
        P[101],
        "In Week 5, the group will execute two parallel tracks: (1) finalize the pytest + Hypothesis functional and security test suite (T3, T4) on Anvil to reach Milestone M1, and (2) implement the 50-trial Optuna tuning script and freeze hyperparameters and validation thresholds in a tagged GitHub commit to reach Milestone M2. All three open questions from Week 3 have now been resolved empirically (D1's 27 columns and Q1–Q4/W1 confirmed, D2's lack of event-level logs confirmed and switched to fallback, and D2's 63,520 unique pools reconciled after removing 4 BOM rows). We have no blocking questions for the lecturer and welcome feedback on our pre-registered hypotheses (H1–H5) or the 7-day TTL policy in RugRiskRegistry.vy prior to freezing M2.",
    )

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
    # Remove instruction paragraph P103, fill P104 with ref[0], P105 with ref[1], clone P105 for refs[2:]
    to_remove.append(P[103]._p)
    set_paragraph_text(P[104], refs[0])
    set_paragraph_text(P[105], refs[1])
    ref_anchor = P[105]._p
    for ref_txt in refs[2:]:
        ref_anchor = insert_cloned_paragraph_after(ref_anchor, P[105]._p, ref_txt)

    # Update Academic integrity statement slightly with actual pilot run date while preserving T38 styling
    set_cell_text(
        T[38].rows[0].cells[1],
        "We confirm that this report is our group's own work, that every result labelled as a pilot result was actually run on 26/11/2026 using code in our repository, that expected results are clearly labelled as expected, that all references exist and are cited correctly, and that we have not copied another group's work.",
        bold=False,
        italic=False,
    )

    # =========================================================================
    # 16. FINAL CLEANUP: REMOVE INSTRUCTION PAGES & ORANGE BOXES
    # =========================================================================
    for el in to_remove:
        remove_element(el)

    doc.save(OUT_DOCX)
    print(f"Successfully saved template-preserved report: {OUT_DOCX} ({os.path.getsize(OUT_DOCX):,} bytes)")

    # Verification pass: check for any remaining orange boxes or template bracket placeholders
    vdoc = Document(OUT_DOCX)
    orange_left = 0
    for t in vdoc.tables:
        shd = t.rows[0].cells[0]._tc.find(".//" + qn("w:shd"))
        if shd is not None and shd.get(qn("w:fill")) == "FFF4E7":
            orange_left += 1
    bad_placeholders = []
    for p in vdoc.paragraphs:
        if any(tok in p.text for tok in ["[Project title]", "[e.g.", "[…]", "[Insert figure", "HOW TO USE THIS TEMPLATE", "[List every", "[Rewrite every"]):
            bad_placeholders.append(p.text[:80])
    for t in vdoc.tables:
        for row in t.rows:
            for c in row.cells:
                if any(tok in c.text for tok in ["[e.g.", "[…]", "[dd/mm", "[Full name]", "[Project title]", "[Insert figure"]):
                    bad_placeholders.append(c.text[:80])
    print(f"Verification -> Tables: {len(vdoc.tables)} | Paragraphs: {len(vdoc.paragraphs)} | Orange boxes left: {orange_left} | Placeholders left: {len(bad_placeholders)}")
    if bad_placeholders:
        print("  Remaining placeholders:", bad_placeholders[:10])


if __name__ == "__main__":
    main()
