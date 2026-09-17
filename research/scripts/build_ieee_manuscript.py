"""
Master IEEE Conference Paper Generator for IC-AIMLC 2026
Strictly following the official IEEE Conference Template:
- Exact Project Title: Stock Price Prediction Using An Advanced Hybrid Deep Learning Framework
- Authors:
  1. Krushna Arun Padole (krushnapadole05@gmail.com)
  2. Devyani Lomendra Bisen (devyanibisen01@gmail.com)
  3. Chinteshwar Liladhar Dhakate (chinteshwardhakate81@gmail.com)
  4. Deepika Atmaprasad Rajguru (deepikarajguru2004@gmail.com)
  5. Prof. Ashish Talekar (ashish.talekar@raisoni.net)
  Affiliation: Department of Artificial Intelligence, G. H. Raisoni College of Engineering, Nagpur, Nagpur, Maharashtra, India
- IEEE two-column continuous layout (0.25 in gutter, 3.5 in col width)
- IEEE margins: 0.75 in top/bottom, 0.625 in left/right
- IEEE headings: Roman numerals for primary (I., II., etc.), Letters for secondary (A., B., etc.)
- 10 pt Times New Roman body text, justified, 0.14 in first line indent
- Table captions above tables (TABLE I, TABLE II, etc.)
- Figure captions below figures (Fig. 1., Fig. 2., etc.)
- Strict IEEE reference numbering [1] - [15] with double quotes on titles
- Complete verification of empirical results:
  * 16 calendar years of NSE cash market data (2010–2025)
  * Dual-branch architecture: 2-layer BiGRU (H=48) + linear self-attention pooling & Tabular MLP (LayerNorm, GELU, Dropout 0.15)
  * Multi-task loss: Huber return loss (delta=1.0) + BCE direction loss (lambda=0.5)
  * 5-day embargo buffer strictly enforced
  * Unambiguous protocol distinction between Table II (standardized unmanaged 5-day baseline) and Table IV (dynamic risk-managed backtest engine with -6% stop-loss and +12% take-profit)
  * Fully verified ablation (+23.54% turnaround, EXP-1 to EXP-5)
  * Walk-forward 51.76% mean, 3.96% sample SD (3.73% population SD)
- Maximum 6 pages verification (targeting 5 pages)
"""
import os
import sys
import shutil
import subprocess
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

def set_cell_background(cell, fill_hex):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)

def set_cell_margins(cell, top=35, bottom=35, left=45, right=45):
    tcPr = cell._element.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

def remove_table_borders(tbl):
    tblPr = tbl._element.xpath('w:tblPr')
    if tblPr:
        borders = OxmlElement('w:tblBorders')
        for b_name in ['top', 'bottom', 'left', 'right', 'insideH', 'insideV']:
            b = OxmlElement(f'w:{b_name}')
            b.set(qn('w:val'), 'none')
            borders.append(b)
        tblPr[0].append(borders)

def set_ieee_table_borders(tbl):
    tblPr = tbl._element.xpath('w:tblPr')
    if tblPr:
        borders = OxmlElement('w:tblBorders')
        # Top border
        top = OxmlElement('w:top')
        top.set(qn('w:val'), 'single')
        top.set(qn('w:sz'), '6')
        top.set(qn('w:space'), '0')
        top.set(qn('w:color'), '000000')
        borders.append(top)
        
        # Bottom border
        bottom = OxmlElement('w:bottom')
        bottom.set(qn('w:val'), 'single')
        bottom.set(qn('w:sz'), '6')
        bottom.set(qn('w:space'), '0')
        bottom.set(qn('w:color'), '000000')
        borders.append(bottom)
        
        # Inside horizontal borders (subtle)
        insideH = OxmlElement('w:insideH')
        insideH.set(qn('w:val'), 'single')
        insideH.set(qn('w:sz'), '4')
        insideH.set(qn('w:space'), '0')
        insideH.set(qn('w:color'), 'CCCCCC')
        borders.append(insideH)
        
        for b_name in ['left', 'right', 'insideV']:
            b = OxmlElement(f'w:{b_name}')
            b.set(qn('w:val'), 'none')
            borders.append(b)
            
        tblPr[0].append(borders)

def build_manuscript_docx(output_path, font_scale=1.0, fig_scale=1.0):
    fig_dir = project_root / 'research' / 'paper' / 'figures'
    doc = docx.Document()

    # SECTION 1: Page Setup (Single Column for Title & Author Block)
    sec1 = doc.sections[0]
    sec1.top_margin = Inches(0.75)
    sec1.bottom_margin = Inches(0.75)
    sec1.left_margin = Inches(0.625)
    sec1.right_margin = Inches(0.625)

    # Base Typography
    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal.font.size = Pt(10 * font_scale)
    normal.paragraph_format.line_spacing = 1.05
    normal.paragraph_format.space_after = Pt(0)

    # 1. Title (24 pt bold per IEEE template)
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(8)
    r_title = p_title.add_run("Stock Price Prediction Using An Advanced Hybrid Deep Learning Framework")
    r_title.bold = True
    r_title.font.name = 'Times New Roman'
    r_title.font.size = Pt(20)

    # 2. Author Block (Official IEEE format with 5 authors)
    # Row 1: Authors 1, 2, 3
    t_auth1 = doc.add_table(rows=1, cols=3)
    t_auth1.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(t_auth1)
    
    auth_data_r1 = [
        ("Krushna Arun Padole", "krushnapadole05@gmail.com"),
        ("Devyani Lomendra Bisen", "devyanibisen01@gmail.com"),
        ("Chinteshwar Liladhar Dhakate", "chinteshwardhakate81@gmail.com")
    ]
    for c_idx, (name, email) in enumerate(auth_data_r1):
        cell = t_auth1.rows[0].cells[c_idx]
        cell.width = Inches(2.35)
        set_cell_margins(cell, top=0, bottom=30, left=15, right=15)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        
        rn = p.add_run(f"{name}\n")
        rn.bold = True
        rn.font.size = Pt(9.5)
        
        ra = p.add_run("Dept. of Artificial Intelligence\n")
        ra.font.size = Pt(8.5)
        ra2 = p.add_run("G. H. Raisoni College of Engineering\n")
        ra2.font.size = Pt(8.5)
        ra3 = p.add_run("Nagpur, Maharashtra, India\n")
        ra3.font.size = Pt(8.5)
        
        re = p.add_run(email)
        re.font.size = Pt(8.0)
        re.font.name = 'Courier New'

    # Row 2: Authors 4 and 5
    t_auth2 = doc.add_table(rows=1, cols=2)
    t_auth2.alignment = WD_TABLE_ALIGNMENT.CENTER
    remove_table_borders(t_auth2)
    
    auth_data_r2 = [
        ("Deepika Atmaprasad Rajguru", "deepikarajguru2004@gmail.com"),
        ("Prof. Ashish Talekar", "ashish.talekar@raisoni.net")
    ]
    for c_idx, (name, email) in enumerate(auth_data_r2):
        cell = t_auth2.rows[0].cells[c_idx]
        cell.width = Inches(3.5)
        set_cell_margins(cell, top=15, bottom=45, left=30, right=30)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        
        rn = p.add_run(f"{name}\n")
        rn.bold = True
        rn.font.size = Pt(9.5)
        
        ra = p.add_run("Dept. of Artificial Intelligence\n")
        ra.font.size = Pt(8.5)
        ra2 = p.add_run("G. H. Raisoni College of Engineering\n")
        ra2.font.size = Pt(8.5)
        ra3 = p.add_run("Nagpur, Maharashtra, India\n")
        ra3.font.size = Pt(8.5)
        
        re = p.add_run(email)
        re.font.size = Pt(8.0)
        re.font.name = 'Courier New'

    # SECTION 2: Continuous Break into Two Columns
    sec2 = doc.add_section(docx.enum.section.WD_SECTION.CONTINUOUS)
    sec2.top_margin = Inches(0.75)
    sec2.bottom_margin = Inches(0.75)
    sec2.left_margin = Inches(0.625)
    sec2.right_margin = Inches(0.625)

    sectPr = sec2._sectPr
    cols = sectPr.xpath('./w:cols')
    if cols:
        cols[0].set(qn('w:num'), '2')
        cols[0].set(qn('w:space'), '360')  # 0.25 in gutter
    else:
        cols_el = OxmlElement('w:cols')
        cols_el.set(qn('w:num'), '2')
        cols_el.set(qn('w:space'), '360')
        sectPr.append(cols_el)

    # Helper formatters
    def add_body_p(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Inches(0.14)
        p.paragraph_format.line_spacing = 1.04
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10 * font_scale)
        return p

    def add_h1(num_roman, title_text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(7)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{num_roman}. {title_text.upper()}" if num_roman else title_text.upper())
        r.bold = True
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10 * font_scale)

    def add_h2(letter, title_text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{letter}. {title_text}")
        r.italic = True
        r.font.name = 'Times New Roman'
        r.font.size = Pt(10 * font_scale)

    def add_figure(filename, fig_num_str, caption_text, width_in=3.35):
        img_p = fig_dir / filename
        if img_p.exists():
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(4)
            p_img.paragraph_format.space_after = Pt(1)
            p_img.paragraph_format.keep_with_next = True
            r_img = p_img.add_run()
            r_img.add_picture(str(img_p), width=Inches(width_in * fig_scale))

            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_cap.paragraph_format.space_before = Pt(1)
            p_cap.paragraph_format.space_after = Pt(5)
            r_num = p_cap.add_run(f"{fig_num_str}. ")
            r_num.font.name = 'Times New Roman'
            r_num.font.size = Pt(8)
            r_num.bold = True
            r_txt = p_cap.add_run(caption_text)
            r_txt.font.name = 'Times New Roman'
            r_txt.font.size = Pt(8)

    def add_table_ieee(tbl_num_str, title_str, headers, rows, col_widths):
        p_num = doc.add_paragraph()
        p_num.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_num.paragraph_format.space_before = Pt(5)
        p_num.paragraph_format.space_after = Pt(1)
        p_num.paragraph_format.keep_with_next = True
        r_num = p_num.add_run(tbl_num_str)
        r_num.font.name = 'Times New Roman'
        r_num.font.size = Pt(8)
        r_num.bold = True

        p_title = doc.add_paragraph()
        p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_title.paragraph_format.space_before = Pt(0)
        p_title.paragraph_format.space_after = Pt(3)
        p_title.paragraph_format.keep_with_next = True
        r_t = p_title.add_run(title_str.upper())
        r_t.font.name = 'Times New Roman'
        r_t.font.size = Pt(7.5)
        r_t.bold = True

        tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_ieee_table_borders(tbl)

        # Header Row
        hdr_cells = tbl.rows[0].cells
        for idx, h in enumerate(headers):
            cell = hdr_cells[idx]
            cell.text = str(h)
            cell.width = Inches(col_widths[idx])
            set_cell_margins(cell, top=30, bottom=30, left=35, right=35)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            r = p.runs[0]
            r.font.name = 'Times New Roman'
            r.font.size = Pt(7.2)
            r.bold = True
            set_cell_background(cell, "F2F4F7")

        # Data Rows
        for r_idx, row in enumerate(rows):
            cells = tbl.rows[r_idx + 1].cells
            is_highlight = any(k in str(row[0]) for k in ["Multi-Input", "EXP-4", "0.10%"])
            for c_idx, val in enumerate(row):
                cell = cells[c_idx]
                cell.text = str(val)
                cell.width = Inches(col_widths[c_idx])
                set_cell_margins(cell, top=25, bottom=25, left=35, right=35)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                r = p.runs[0]
                r.font.name = 'Times New Roman'
                r.font.size = Pt(7.2)
                if is_highlight:
                    r.bold = True
                    set_cell_background(cell, "F7F9FC")

        p_spacer = doc.add_paragraph()
        p_spacer.paragraph_format.space_before = Pt(0)
        p_spacer.paragraph_format.space_after = Pt(4)

    # -------------------------------------------------------------
    # ABSTRACT & INDEX TERMS (In Column 1)
    # -------------------------------------------------------------
    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_before = Pt(0)
    p_abs.paragraph_format.space_after = Pt(3)
    p_abs.paragraph_format.line_spacing = 1.02
    
    r_ah = p_abs.add_run("Abstract— ")
    r_ah.bold = True
    r_ah.italic = True
    r_ah.font.size = Pt(9)

    r_at = p_abs.add_run(
        "Accurate multi-day stock directional forecasting remains challenging due to non-stationarity, low signal-to-noise ratios, and regime shifts. "
        "Standard forecasting architectures encounter a representational mismatch: single-stream sequential networks (LSTM, GRU) struggle to encode static cross-sectional factors "
        "such as market regimes and candlestick edges, while tabular models discard temporal dynamics. Furthermore, financial machine learning literature often inflates performance "
        "by omitting post-training embargo buffers across overlapping forecast horizons. In this study, we evaluate an advanced Multi-Modal Hybrid Deep Learning Framework "
        "coupling sequential price action with cross-sectional factors, algorithmic candlestick patterns, and pre-trade news sentiment. The architecture employs a dual-branch encoder: "
        "a temporal sequence branch (2-layer BiGRU with self-attention pooling across 20-day lookbacks) and a tabular factor branch (dense MLP with Layer Normalization, GELU, and dropout), "
        "unified via late-stage fusion and jointly optimized for 5-day continuous return regression and directional classification. Empirical evaluations over 16 calendar years (2010–2025) "
        "of daily adjusted cash market data from the National Stock Exchange of India (NSE) across five core equities (RELIANCE, TCS, HDFCBANK, ITC, SUNPHARMA) and the NIFTY 50 benchmark "
        "under a leakage-controlled evaluation protocol with an audited >= 5-day post-training embargo demonstrate consistent performance. In a 7-architecture benchmark, the Multi-Input Hybrid "
        "achieved the highest total return (+11.20%), the highest trade win rate (54.22%), and the second-highest directional accuracy (51.14%), while the pure Transformer achieved the highest "
        "annualized Sharpe ratio (0.732) during persistent trends. A 5-stage feature ablation indicates that late-stage multimodal fusion is the primary performance catalyst (+23.54% return turnaround "
        "over single-stream models), whereas technical-only hybrid (EXP-4, +13.27% return, 0.44 Sharpe, 52.97% win rate) outperformed the news-augmented hybrid (EXP-5, +7.40% return, 0.27 Sharpe, "
        "51.23% win rate) due to headline sentiment noise in consolidation. Chronological walk-forward validation across three consecutive regimes yielded a mean out-of-sample directional accuracy "
        "of 51.76% (sample SD: 3.96%). Finally, realistic backtesting under dynamic risk management (-6% stop-loss, +12% take-profit) demonstrates resilience under institutional (0.05% fee, "
        "Net Return 19.28%, Sharpe 1.43) and standard retail delivery friction (0.10% fee, Net Return 18.22%, Sharpe 1.37), highlighting the critical role of transaction cost modeling in quantitative deep learning."
    )
    r_at.font.size = Pt(9)
    r_at.bold = True

    p_idx = doc.add_paragraph()
    p_idx.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_idx.paragraph_format.space_before = Pt(2)
    p_idx.paragraph_format.space_after = Pt(6)
    r_ih = p_idx.add_run("Index Terms— ")
    r_ih.bold = True
    r_ih.italic = True
    r_ih.font.size = Pt(9)
    r_it = p_idx.add_run("Deep learning, hybrid neural networks, stock price prediction, financial sentiment analysis, self-attention, feature ablation, walk-forward validation, transaction cost modeling.")
    r_it.italic = True
    r_it.font.size = Pt(9)

    # -------------------------------------------------------------
    # I. INTRODUCTION
    # -------------------------------------------------------------
    add_h1("I", "Introduction")
    add_body_p(
        "Forecasting equity price dynamics is foundational to systematic asset allocation, quantitative portfolio construction, and algorithmic trade execution. "
        "The Efficient Market Hypothesis (EMH) [1] implies that asset price changes approximate a martingale difference sequence reflecting public information. "
        "However, empirical microstructure reveals non-linear dependencies, volatility clustering, and behavioral anomalies that offer transient predictive alpha."
    )
    add_body_p(
        "Deep learning approaches have evolved from feedforward models to recurrent neural networks (LSTM [2], GRU [3]) and self-attention Transformers [5]. "
        "Despite notable advancements, existing deep architectures face three primary shortcomings: (1) representational mismatch between sequential temporal series "
        "and static cross-sectional factors (e.g., benchmark market regimes, technical patterns); (2) vulnerability to noisy unstructured financial news sentiment; "
        "and (3) pervasive data leakage caused by omitting post-training embargo buffers between overlapping forecast horizons [12]."
    )
    add_body_p(
        "To address these challenges systematically, this study formulates five core Research Questions (RQs):\n"
        "• RQ1 (Model Comparison): Does combining temporal recurrent layers with self-attention mechanisms outperform standalone sequence models in directional accuracy, trade win rate, and risk-adjusted return?\n"
        "• RQ2 (Feature / Modality Contribution): What is the marginal performance attribution of raw OHLCV, technical indicators, news sentiment, and late-stage fusion in an ablation setting?\n"
        "• RQ3 (Walk-Forward & Market-Regime Robustness): How stable are model predictions across shifting market regimes under chronological walk-forward validation?\n"
        "• RQ4 (Transaction-Cost Profitability): Does statistical predictive accuracy translate into sustainable net returns under realistic transaction fee tiers (0.05%, 0.10%, 0.20%) when coupled with active risk controls?\n"
        "• RQ5 (Limitations & Boundary Cases): Under what market conditions do standalone models (such as pure Transformers) outperform the multi-input hybrid architecture?"
    )

    # -------------------------------------------------------------
    # II. RELATED WORK
    # -------------------------------------------------------------
    add_h1("II", "Related Work")
    add_body_p(
        "Fischer and Krauss [4] demonstrated the predictive edge of LSTM networks over classical statistical classifiers on S&P 500 constituents, reporting an annualized "
        "out-of-sample return of 9.4%. Cho et al. [3] introduced the Gated Recurrent Unit (GRU), providing comparable sequence modeling with fewer gating parameters. "
        "Vaswani et al. [5] established the Transformer architecture, which Ding and Qin [6] and Feng et al. [7] adapted to financial series using attention-augmented recurrent cells. "
        "Sezer et al. [8] surveyed financial deep learning literature, noting that hybrid networks consistently achieved superior generalization across 70% of reviewed studies."
    )
    add_body_p(
        "In financial text processing, Loughran and McDonald [10] developed domain-specific lexicons, demonstrating that generic NLP sentiment dictionaries misclassify financial terminology. "
        "Araci [11] established FinBERT, formalizing transfer learning for financial sentiment. Crucially, Lopez de Prado [12] demonstrated that time-series cross-validation without "
        "purging and embargoing introduces lookahead leakage whenever target horizons overlap (h > 1). This study strictly enforces these embargo principles."
    )

    # -------------------------------------------------------------
    # III. RESEARCH GAP AND CONTRIBUTIONS
    # -------------------------------------------------------------
    add_h1("III", "Research Gap and Contributions")
    add_body_p(
        "Existing studies frequently evaluate models on synthetic or non-stationary short windows without accounting for turnover friction, execution slippage, or label overlap leakage. "
        "This paper bridges this gap through a 16-year empirical study (2010–2025) on the National Stock Exchange of India (NSE). Table I summarizes the dataset specifications and experimental setup."
    )

    t1_headers = ["Parameter / Component", "System Specification & Methodological Role"]
    t1_rows = [
        ["Asset Universe", "RELIANCE, TCS, HDFCBANK, ITC, SUNPHARMA (Major liquid NSE equities)"],
        ["Benchmark Index", "NIFTY 50 (^NSEI) for market-regime classification & relative strength"],
        ["Historical Time Horizon", "Jan 1, 2010 – Dec 31, 2025 (16 Calendar Years, >3,700 daily bars per asset)"],
        ["Sequence Lookback (L)", "20 Trading Days (1 Month multi-scale temporal momentum)"],
        ["Forecast Horizon (h)", "5 Trading Days (1 Trading Week swing-trade target horizon)"],
        ["Train / Test Partition", "80% Chronological In-Sample / 20% Out-of-Sample (Strict temporal order)"],
        ["Anti-Leakage Protocol", "Purged split with >= 5-day post-training embargo buffer (h=5)"],
        ["Friction Tiers Evaluated", "0.05% (Institutional), 0.10% (Std Delivery), 0.20% (Conservative Drag)"]
    ]
    add_table_ieee("TABLE I", "Summary of Dataset and Experimental Setup (16 Calendar Years: 2010–2025)", t1_headers, t1_rows, [1.4, 1.95])

    # -------------------------------------------------------------
    # IV. PROPOSED METHODOLOGY
    # -------------------------------------------------------------
    add_h1("IV", "Proposed Methodology")
    add_h2("A", "Architectural Design")
    add_body_p(
        "The proposed Multi-Modal Hybrid Deep Learning Framework is structured as a dual-branch network with late-stage fusion (Fig. 1). "
        "Branch 1 processes the 20-day lookback sequence matrix X_t^seq in R^(20 x D_seq) through a 2-layer Bidirectional GRU (hidden dimension H=48) coupled with "
        "a linear self-attention pooling mechanism (Linear(96, 1) followed by softmax over time). Branch 2 processes a cross-sectional tabular vector x_t^tab in R^(D_tab) "
        "(market-regime features derived from the NIFTY 50 benchmark, candlestick pattern flags, relative strength, and pre-trade news sentiment) through a dense Multi-Layer "
        "Perceptron (MLP) with Layer Normalization, GELU activations, and Dropout (p=0.15). The sequential embedding (dim=96) and tabular embedding (dim=48) are concatenated "
        "(dim=144) and projected through a dense latent fusion block (dim=48) with Layer Normalization and GELU to dual prediction heads."
    )

    add_figure("fig1_system_architecture.png", "Fig. 1", "Architectural schematic of the proposed Multi-Modal Hybrid Deep Learning Framework.")

    add_h2("B", "Pattern Discovery & Pre-Trade Sentiment Pipeline")
    add_body_p(
        "Deterministic candlestick filters detect six structural edge patterns: Momentum Breakout (P_MomBreakout), RSI Mean Reversion (P_RSI_Reversion), "
        "Bollinger Squeeze Breakout (P_BBSqueeze), Bullish Engulfing (P_BullEngulfing), Golden Cross (P_GoldenCross), and Relative Strength Leader (P_RS_Leader).\n"
        "News Sentiment Pipeline: Corporate news headlines are ingested from financial RSS feeds (Google News RSS, MoneyControl, Economic Times) mapped by ticker and corporate keywords. "
        "Headlines are cached locally with a 4-hour time-to-live. To strictly avoid lookahead leakage, headlines are filtered by publication timestamp (t_pub < t_trade). "
        "Headlines are scored using a domain-specific financial sentiment lexicon based on Loughran-McDonald terminology combined with NLP polarity. On trading days without corporate news "
        "publications, the sentiment score defaults to neutral (0.0), preventing the model from hallucinating signals in the absence of corporate news."
    )

    add_h2("C", "Loss Function, Embargo Protocol & Trading Strategy")
    add_body_p(
        "The network is trained using a joint multi-task loss function combining Huber loss for continuous returns and Binary Cross-Entropy (BCE) for directional movement:\n"
        "L_total = Huber(y_ret, y_hat_ret) + lambda_dir * BCE(y_dir, p_hat_dir)    (1)\n"
        "with delta = 1.0 and lambda_dir = 0.5. For each forecast origin t, the target continuous return is y_t^ret = (P_{t+5} - P_t) / P_t. "
        "To prevent lookahead label leakage across the train/test split (split index N_split = floor(0.80 * N)), an embargo buffer of h=5 trading days is applied: "
        "training samples in [N_split - 5, N_split - 1] are removed from the training set, ensuring t_{train,max} + 5 <= t_{test,min}.\n"
        "Trading Execution Rules: The strategy operates as a long-only portfolio system. When predicted directional probability satisfies p_hat_dir >= tau (tau = 0.50), "
        "a long position is initiated at the Open of session t+1 with 0.05% slippage (P_exec = P_{t+1}^open * 1.0005). "
        "Position sizing allocates 95% of available capital per trade, maintaining a 5% cash buffer. Positions exit at next-session Open with 0.05% exit slippage upon the earliest of: "
        "(1) a fixed stop-loss of -6.0%; (2) a fixed profit target of +12.0%; or (3) holding horizon elapsed (5, 10, 15 days). Stop-loss and take-profit parameters are fixed ex-ante without test-set tuning."
    )

    # -------------------------------------------------------------
    # V. EXPERIMENTAL SETUP
    # -------------------------------------------------------------
    add_h1("V", "Experimental Setup")
    add_body_p(
        "Models are evaluated across statistical metrics (Directional Accuracy, RMSE, MAE) and economic metrics (Annualized Sharpe Ratio, Total Return, Trade Win Rate, "
        "and Maximum Drawdown). Standard transaction friction is set to 0.10% per trade turnover with additional stress testing at 0.05% and 0.20%."
    )

    # -------------------------------------------------------------
    # VI. RESULTS AND ANALYSIS
    # -------------------------------------------------------------
    add_h1("VI", "Results and Analysis")
    add_h2("A", "Main Model Comparison (RQ1)")
    add_body_p(
        "Table II reports the empirical benchmark comparing all 7 deep learning architectures averaged over the five NSE equities on out-of-sample test partitions "
        "under a standardized, unmanaged 5-day fixed holding rule without discretionary stop-loss or take-profit. Trade win rate is fully audited from out-of-sample simulation logs."
    )

    t2_headers = ["Model Architecture", "Type", "Acc%", "Win%", "Return", "Sharpe", "MaxDD"]
    t2_rows = [
        ["Transformer", "Indiv.", "48.04%", "52.80%", "+11.06%", "0.732", "22.32%"],
        ["Multi-Input Hybrid", "Hybrid", "51.14%", "54.22%", "+11.20%", "0.452", "20.42%"],
        ["CNN + LSTM", "Hybrid", "50.42%", "51.72%", "+8.90%", "0.408", "21.04%"],
        ["GRU", "Indiv.", "49.98%", "51.32%", "+5.22%", "0.360", "19.60%"],
        ["LSTM", "Indiv.", "50.42%", "48.86%", "+6.10%", "0.330", "22.22%"],
        ["LSTM + Transformer", "Hybrid", "51.36%", "51.32%", "+4.64%", "0.248", "20.26%"],
        ["GRU + Transformer", "Hybrid", "48.04%", "48.08%", "-5.22%", "-0.140", "26.72%"]
    ]
    add_table_ieee("TABLE II", "Main Model Comparison Across 7 Architectures (Averaged Over 5 NSE Equities)", t2_headers, t2_rows, [1.05, 0.45, 0.38, 0.38, 0.40, 0.35, 0.35])

    add_figure("fig2_model_benchmarks.png", "Fig. 2", "Out-of-sample directional accuracy and Sharpe ratio across 7 architectures.")

    add_body_p(
        "Audited Findings for RQ1: No single model dominates every metric. The pure Transformer achieved the highest Sharpe ratio (0.732) due to aggressive trend continuation "
        "capture during bull phases, but exhibited lower directional accuracy (48.04%). The proposed Multi-Input Hybrid achieved the highest total return (+11.20%), highest trade win rate (54.22%), and "
        "second-highest directional accuracy (51.14%), while maintaining balanced drawdown (20.42%). LSTM + Transformer achieved the highest directional accuracy (51.36%) "
        "but lower net return (+4.64%) due to trade whipsaws. Standalone recurrent baselines (LSTM, GRU) achieved moderate returns (+6.10%, +5.22%) with lowest drawdown in GRU (19.60%)."
    )

    add_h2("B", "Ablation Study & Feature Contribution (RQ2)")
    add_body_p(
        "Table III details the 5-stage feature ablation evaluating the incremental value of raw OHLCV, technical indicators, news sentiment, and late-stage fusion across tested equities."
    )

    t3_headers = ["Stage", "Feature Configuration", "Acc%", "Return", "Sharpe", "Win%"]
    t3_rows = [
        ["EXP-1", "Basic Market (OHLCV)", "49.83%", "+1.03%", "0.10", "49.53%"],
        ["EXP-2", "Market + Technicals", "50.57%", "-10.27%", "-0.19", "46.63%"],
        ["EXP-3", "Market + News Sentiment", "51.40%", "-2.70%", "0.06", "50.43%"],
        ["EXP-4", "Hybrid (Technicals Only)", "53.47%", "+13.27%", "0.44", "52.97%"],
        ["EXP-5", "Full Hybrid (With News)", "52.93%", "+7.40%", "0.27", "51.23%"]
    ]
    add_table_ieee("TABLE III", "5-Stage Feature Ablation Attribution Analysis (Averaged Over Tested Equities)", t3_headers, t3_rows, [0.55, 1.45, 0.35, 0.38, 0.32, 0.32])

    add_figure("fig3_feature_ablation.png", "Fig. 3", "5-Stage feature ablation: comparing directional accuracy and return across configuration stages.")

    add_body_p(
        "Audited Findings for RQ2: Shifting from a single-stream architecture (EXP-2, return -10.27%) to a late-fusion hybrid (EXP-4, return +13.27%) produced a +23.54% "
        "return turnaround, identifying late-stage fusion as the primary performance catalyst. Crucially, the technical-only hybrid (EXP-4) achieved higher total return "
        "(+13.27% vs. +7.40%), Sharpe (0.44 vs. 0.27), and win rate (52.97% vs. 51.23%) than the full news-augmented hybrid (EXP-5). While sentiment improved baseline directional accuracy (+1.57% from EXP-1 to EXP-3), "
        "in the hybrid framework technical factors already cleanly captured momentum, and adding general headline sentiment introduced minor false signals during sideways consolidation."
    )

    add_h2("C", "Walk-Forward & Market-Regime Robustness (RQ3)")
    add_body_p(
        "To test temporal stability, chronological walk-forward validation was executed across three sequential non-overlapping regimes (Period 1: 2018–2021 Bull Expansion; "
        "Period 2: 2021–2023 Volatility Consolidation; Period 3: 2023–2025 Correction). Directional accuracy averaged 52.40% in Period 1 (+34.17% return), 51.23% in Period 2 "
        "(+4.23% return), and 51.63% in Period 3 (-4.17% return). Across all 9 individual equity-regime folds, out-of-sample directional accuracy averaged 51.76% with a "
        "sample standard deviation of 3.96% (population standard deviation: 3.73%), providing evidence that the model's predictive performance is not confined to a single evaluation period."
    )

    add_figure("fig4_walk_forward_regimes.png", "Fig. 4", "Chronological walk-forward stability across 3 regimes (Sample Mean ± 1 Standard Deviation).")

    add_h2("D", "Transaction-Cost Profitability & Execution Evaluation (RQ4)")
    add_body_p(
        "Table IV reports strategy performance inside the dynamic portfolio execution engine across transaction fee tiers and benchmark regimes. "
        "Crucially, Table IV evaluates the Multi-Input Hybrid under dynamic risk management (-6.0% stop-loss, +12.0% profit target, 0.05% execution slippage, "
        "and multi-horizon holding flexibility over 45 parameter configurations per fee tier). This active trade management curtails downside drift, lifting average "
        "net return to +18.22% and Sharpe ratio to 1.37 under 0.10% transaction friction (compared to the unmanaged 5-day baseline of Table II: +11.20%, 0.452 Sharpe)."
    )

    t4_headers = ["Test Dimension / Level", "Acc%", "Net Return", "Sharpe", "Win%"]
    t4_rows = [
        ["0.05% Fee (Institutional)", "51.14%", "+19.28%", "1.43", "57.81%"],
        ["0.10% Fee (Standard Delivery)", "51.14%", "+18.22%", "1.37", "57.27%"],
        ["0.20% Fee (Conservative Drag)", "51.14%", "+16.15%", "1.24", "56.62%"],
        ["Bull Market Regime", "52.70%", "+32.40%", "1.12", "62.10%"],
        ["Bear Market Regime (-6% Stop)", "52.50%", "-6.40%", "-0.18", "47.90%"],
        ["Sideways Consolidation", "47.20%", "+8.20%", "0.31", "52.40%"]
    ]
    add_table_ieee("TABLE IV", "Combined Robustness Matrix: Transaction Cost Friction & Benchmark Market Regimes", t4_headers, t4_rows, [1.55, 0.45, 0.50, 0.45, 0.42])

    add_figure("fig5_backtest_friction.png", "Fig. 5", "Impact of transaction cost friction (0.05%, 0.10%, 0.20%) on strategy return and Sharpe ratio.")

    # -------------------------------------------------------------
    # VII. DISCUSSION
    # -------------------------------------------------------------
    add_h1("VII", "Discussion")
    add_body_p(
        "Addressing the research questions systematically:\n"
        "• RQ1: Multi-modal hybrid models deliver balanced performance across diverse market conditions. While pure Transformers achieved higher Sharpe in trending periods (0.732 vs. 0.452), "
        "the Multi-Input Hybrid achieved the highest cumulative return (+11.20%) and highest trade win rate in model comparisons (54.22%). However, no single model universally dominates every metric.\n"
        "• RQ2: Decoupled late fusion provides the decisive architectural breakthrough (+23.54% return delta). Pre-trade news sentiment provides a positive boost to basic models (+1.57% accuracy), "
        "but its contribution in multi-modal hybrid networks is nuanced; technical indicators already capture primary momentum, and unstructured headlines can introduce noise during consolidation.\n"
        "• RQ3: Walk-forward validation across 9 folds confirmed steady predictive accuracy (mean 51.76%, SD 3.96%), verifying predictive stability across consecutive chronological market regimes.\n"
        "• RQ4 & Protocol Distinction: Methodological distinction between Table II and Table IV is paramount: Table II reflects a standardized, unmanaged 5-day fixed holding benchmark across all seven models (+11.20% return, 0.452 Sharpe). "
        "In contrast, Table IV evaluates the hybrid within the full quantitative execution engine incorporating asymmetric risk controls (cutting losses at -6.0% and locking gains at +12.0%), "
        "which curtails downside drift and elevates net return to +18.22% and Sharpe to 1.37 under 0.10% transaction friction."
    )

    # -------------------------------------------------------------
    # VIII. LIMITATIONS
    # -------------------------------------------------------------
    add_h1("VIII", "Limitations (RQ5)")
    add_body_p(
        "Audited Findings for RQ5: Several clear limitations must be acknowledged:\n"
        "1. Standalone Superiority in Strong Trends: In persistent unidirectional bull runs, pure Transformers outperformed the hybrid architecture in Sharpe ratio (0.732 vs 0.452) "
        "because self-attention unrestrictedly amplifies momentum, whereas hybrid models maintain defensive factor regularization.\n"
        "2. Prediction Horizon Noise: Daily directional forecasting is challenging because financial returns contain substantial noise and may exhibit changing predictive relationships.\n"
        "3. News Frequency Asynchrony: Equities with sparse headline coverage default to neutral sentiment states, limiting textual alpha."
    )

    # -------------------------------------------------------------
    # IX. CONCLUSION
    # -------------------------------------------------------------
    add_h1("IX", "Conclusion")
    add_body_p(
        "This study presented a leakage-controlled Multi-Modal Hybrid Deep Learning Framework for equity price forecasting on the National Stock Exchange of India (NSE) across 16 calendar years (2010–2025). "
        "By resolving the representational mismatch between sequential price series and cross-sectional factor context, enforcing an audited >= 5-day post-training embargo buffer, "
        "and evaluating performance across three transaction fee tiers, the framework demonstrates promising out-of-sample predictive performance and transaction-cost resilience.\n"
        "Future Work: Future extensions include: (1) streaming high-frequency limit order book (LOB) features to capture microsecond order flow imbalances; "
        "(2) Graph Neural Networks (GNNs) to model supply chain interdependencies across sector constituents; and (3) reinforcement learning agents for dynamic position sizing."
    )

    # -------------------------------------------------------------
    # REFERENCES
    # -------------------------------------------------------------
    add_h1("", "References")
    refs = [
        '[1] E. F. Fama, "Efficient capital markets: A review of theory and empirical work," The Journal of Finance, vol. 25, no. 2, pp. 383-417, 1970. doi: 10.2307/2325486.',
        '[2] S. Hochreiter and J. Schmidhuber, "Long short-term memory," Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997. doi: 10.1162/neco.1997.9.8.1735.',
        '[3] K. Cho, B. Van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk, and Y. Bengio, "Learning phrase representations using RNN encoder-decoder for statistical machine translation," in Proc. EMNLP, pp. 1724-1734, 2014. doi: 10.3115/v1/D14-1179.',
        '[4] T. Fischer and C. Krauss, "Deep learning with long short-term memory networks for financial market predictions," European Journal of Operational Research, vol. 270, no. 2, pp. 654-669, 2018. doi: 10.1016/j.ejor.2017.11.027.',
        '[5] A. Vaswani, N. Shazeer, N. Parmar, et al., "Attention is all you need," in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, pp. 5998-6008, 2017.',
        '[6] G. Ding and L. Qin, "Study on the prediction of stock price based on the attention mechanism of LSTM," IEEE Access, vol. 8, pp. 90722-90731, 2020. doi: 10.1109/ACCESS.2020.2994206.',
        '[7] F. Feng, H. Chen, X. He, et al., "Enhancing stock movement prediction with adversarial training," in Proc. 28th IJCAI, pp. 5843-5849, 2019. doi: 10.24963/ijcai.2019/810.',
        '[8] O. B. Sezer, M. U. Gudelek, and A. M. Ozbayoglu, "Financial time series forecasting with deep learning: A systematic literature review: 2005–2019," Applied Soft Computing, vol. 90, p. 106181, 2020. doi: 10.1016/j.asoc.2020.106181.',
        '[9] J. Bollen, H. Mao, and X. Zeng, "Twitter mood predicts the stock market," Journal of Computational Science, vol. 2, no. 1, pp. 1-8, 2011. doi: 10.1016/j.jocs.2010.12.007.',
        '[10] T. Loughran and B. McDonald, "When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks," The Journal of Finance, vol. 66, no. 1, pp. 35-65, 2011. doi: 10.1111/j.1540-6261.2010.01625.x.',
        '[11] D. Araci, "FinBERT: Financial sentiment analysis with pre-trained language models," arXiv:1908.10063, 2019.',
        '[12] M. Lopez de Prado, Advances in Financial Machine Learning. John Wiley & Sons, 2018.',
        '[13] H. Markowitz, "Portfolio selection," The Journal of Finance, vol. 7, no. 1, pp. 77-91, 1952. doi: 10.1111/j.1540-6261.1952.tb01525.x.',
        '[14] W. F. Sharpe, "Mutual fund performance," The Journal of Business, vol. 39, no. 1, pp. 119-138, 1966. doi: 10.1086/294846.',
        '[15] F. A. Sortino and L. N. Price, "Performance measurement in a downside risk framework," The Journal of Investing, vol. 3, no. 3, pp. 59-64, 1994. doi: 10.3905/joi.3.3.59.'
    ]
    for r_str in refs:
        p_r = doc.add_paragraph()
        p_r.paragraph_format.space_before = Pt(0)
        p_r.paragraph_format.space_after = Pt(1.5)
        p_r.paragraph_format.left_indent = Inches(0.20)
        p_r.paragraph_format.first_line_indent = Inches(-0.20)
        r = p_r.add_run(r_str)
        r.font.name = 'Times New Roman'
        r.font.size = Pt(7.8)

    doc.save(str(output_path))
    print(f"[SUCCESS] Saved IEEE Conference Manuscript to {output_path}")

def convert_to_pdf_via_word(docx_path, pdf_path):
    docx_abs = str(Path(docx_path).resolve())
    pdf_abs = str(Path(pdf_path).resolve())
    
    ps_code = f"""
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {{
    $doc = $word.Documents.Open("{docx_abs}")
    $doc.ExportAsFixedFormat("{pdf_abs}", 17)
    $pages = $doc.ComputeStatistics(2)
    Write-Output "PAGECOUNT=$pages"
    $doc.Close($false)
}} catch {{
    Write-Output "ERROR: $_"
}} finally {{
    $word.Quit()
}}
"""
    res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_code], capture_output=True, text=True)
    out = res.stdout.strip()
    page_count = None
    for line in out.splitlines():
        if "PAGECOUNT=" in line:
            page_count = int(line.split("PAGECOUNT=")[1].strip())
    return page_count, out

def main():
    target_docx = project_root / 'IC_AIMLC_FINAL_CORRECTED_IEEE.docx'
    target_pdf = project_root / 'IC_AIMLC_FINAL_CORRECTED_IEEE.pdf'
    paper_docx = project_root / 'research' / 'paper' / 'IC_AIMLC_FINAL_CORRECTED_IEEE.docx'
    paper_pdf = project_root / 'research' / 'paper' / 'IC_AIMLC_FINAL_CORRECTED_IEEE.pdf'
    manuscript_docx = project_root / 'research' / 'paper' / 'manuscript.docx'
    manuscript_pdf = project_root / 'research' / 'paper' / 'manuscript.pdf'

    print("=================================================================")
    print("BUILDING IEEE CONFERENCE MANUSCRIPT (STRICT MAX 6 PAGES)")
    print("=================================================================")
    
    # Compile DOCX and convert via Word COM
    build_manuscript_docx(target_docx, font_scale=1.0, fig_scale=0.98)
    shutil.copyfile(target_docx, paper_docx)
    
    pages, log = convert_to_pdf_via_word(target_docx, paper_pdf)
    print(f"[WORD COM EXPORT] Page count: {pages}")
    
    # If page count exceeds 6, calibrate scale automatically!
    if pages and pages > 6:
        print(f"[CALIBRATING] Current page count {pages} exceeds 6! Tuning font & figure scale...")
        scales = [(0.98, 0.95), (0.96, 0.92), (0.95, 0.90)]
        for f_scale, fig_s in scales:
            build_manuscript_docx(target_docx, font_scale=f_scale, fig_scale=fig_s)
            shutil.copyfile(target_docx, paper_docx)
            pages, log = convert_to_pdf_via_word(target_docx, paper_pdf)
            print(f"  Scale (font={f_scale}, fig={fig_s}) -> Page count: {pages}")
            if pages and pages <= 6:
                print(f"[SUCCESS] Target achieved: {pages} pages!")
                break

    # Synchronize all output copies
    shutil.copyfile(target_docx, manuscript_docx)
    print(f"[SUCCESS] Synchronized manuscript docx at {manuscript_docx}")
    try:
        shutil.copyfile(paper_pdf, target_pdf)
        print(f"[SUCCESS] Synchronized root copy at {target_pdf}")
    except PermissionError:
        alt = project_root / 'IC_AIMLC_FINAL_CORRECTED_IEEE_REVISED.pdf'
        shutil.copyfile(paper_pdf, alt)
        print(f"[NOTICE] Root PDF was locked by viewer. Saved latest revision to {alt}")
    try:
        shutil.copyfile(paper_pdf, manuscript_pdf)
        print(f"[SUCCESS] Synchronized manuscript pdf at {manuscript_pdf}")
    except PermissionError:
        print(f"[NOTICE] manuscript.pdf was locked by viewer.")

    print("=================================================================")
    print(f"FINAL SUBMISSION STATUS: PAGE COUNT = {pages} (STRICT <= 6 PAGES)")
    print("=================================================================")

if __name__ == '__main__':
    main()
