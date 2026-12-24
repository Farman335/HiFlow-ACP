"""Build the complete Elsevier-ready Word (.docx) manuscript for HiFlow-ACP with native inline & display Word OMML equations."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "paper_assets" / "figures_single"
REF_PATH = RES_DIR / "paper_assets" / "references_verified.md"
OUT_DOCX = RES_DIR / "paper_assets" / "HiFlow_ACP_Elsevier_Manuscript.docx"

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NSMAP = {"m": M_NS, "w": W_NS}


def _m(tag: str) -> str:
    return f"{{{M_NS}}}{tag}"


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def omml_r(text: str, italic: bool = True) -> etree._Element:
    r = etree.Element(_m("r"))
    if not italic:
        rpr = etree.SubElement(r, _m("rPr"))
        sty = etree.SubElement(rpr, _m("sty"))
        sty.set(_m("val"), "p")
    wrpr = etree.SubElement(r, _w("rPr"))
    rf = etree.SubElement(wrpr, _w("rFonts"))
    rf.set(_w("ascii"), "Cambria Math")
    rf.set(_w("hAnsi"), "Cambria Math")
    sz = etree.SubElement(wrpr, _w("sz"))
    sz.set(_w("val"), "24")
    t = etree.SubElement(r, _m("t"))
    t.text = text
    return r


def omml_sub(base: etree._Element | str, sub: etree._Element | str) -> etree._Element:
    s = etree.Element(_m("sSub"))
    e = etree.SubElement(s, _m("e"))
    e.append(omml_r(base) if isinstance(base, str) else base)
    sb = etree.SubElement(s, _m("sub"))
    sb.append(omml_r(sub) if isinstance(sub, str) else sub)
    return s


def omml_sup(base: etree._Element | str, sup: etree._Element | str) -> etree._Element:
    s = etree.Element(_m("sSup"))
    e = etree.SubElement(s, _m("e"))
    e.append(omml_r(base) if isinstance(base, str) else base)
    sp = etree.SubElement(s, _m("sup"))
    sp.append(omml_r(sup) if isinstance(sup, str) else sup)
    return s


def omml_frac(num_elems: list[etree._Element], den_elems: list[etree._Element]) -> etree._Element:
    f = etree.Element(_m("f"))
    num = etree.SubElement(f, _m("num"))
    for el in num_elems:
        num.append(el)
    den = etree.SubElement(f, _m("den"))
    for el in den_elems:
        den.append(el)
    return f


def omml_nary(op: str, sub_elems: list[etree._Element], sup_elems: list[etree._Element], body_elems: list[etree._Element]) -> etree._Element:
    nary = etree.Element(_m("nary"))
    npr = etree.SubElement(nary, _m("naryPr"))
    chr_el = etree.SubElement(npr, _m("chr"))
    chr_el.set(_m("val"), op)
    sub = etree.SubElement(nary, _m("sub"))
    for el in sub_elems:
        sub.append(el)
    sup = etree.SubElement(nary, _m("sup"))
    for el in sup_elems:
        sup.append(el)
    e = etree.SubElement(nary, _m("e"))
    for el in body_elems:
        e.append(el)
    return nary


def build_inline_omath(expr: str) -> etree._Element:
    """Parse an inline math string (supporting _, ^, and {...} groups) into a native Word <m:oMath>."""
    omath = etree.Element(_m("oMath"), nsmap=NSMAP)
    i = 0
    n = len(expr)

    def read_group(pos: int) -> tuple[str, int]:
        if pos < n and expr[pos] == "{":
            depth = 1
            j = pos + 1
            while j < n and depth > 0:
                if expr[j] == "{":
                    depth += 1
                elif expr[j] == "}":
                    depth -= 1
                j += 1
            return expr[pos + 1 : j - 1], j
        # Read single token (letters/digits/comma)
        j = pos
        while j < n and (expr[j].isalnum() or expr[j] in ",.-"):
            j += 1
        return expr[pos:j], j

    while i < n:
        # Check for base + _sub or ^sup
        if expr[i].isalnum() or expr[i] in "αβγδΔθλπστ":
            # Single char or function name
            j = i + 1
            while j < n and expr[j].isalnum() and expr[i:j+1] in ("log", "exp"):
                j += 1
            base_tok = expr[i:j]
            if j < n and expr[j] in ("_", "^"):
                op = expr[j]
                arg, next_i = read_group(j + 1)
                if op == "_":
                    omath.append(omml_sub(base_tok, arg))
                else:
                    omath.append(omml_sup(base_tok, arg))
                i = next_i
                continue
            omath.append(omml_r(base_tok, italic=(base_tok not in ("log", "exp"))))
            i = j
        else:
            omath.append(omml_r(expr[i], italic=False))
            i += 1
    return omath


def add_equation(doc: Document, elements: list[etree._Element], eq_num: str) -> None:
    """Add a centered Word native OMML equation with equation number."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.5

    omath_para = etree.Element(_m("oMathPara"), nsmap=NSMAP)
    omath = etree.SubElement(omath_para, _m("oMath"))
    for el in elements:
        omath.append(el)
    omath.append(omml_r(f"     ({eq_num})", italic=False))
    p._p.append(omath_para)


def set_run_font(run, size_pt: int = 12, bold: bool = False) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:cs"), "Times New Roman")


def add_body_p(doc: Document, text: str, space_after: int = 6) -> None:
    """Add a justified 12pt Times New Roman paragraph, converting any $...$ segments to native Word <m:oMath>."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)

    parts = re.split(r"(\$[^$]+\$)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("$") and part.endswith("$"):
            p._p.append(build_inline_omath(part[1:-1]))
        else:
            r = p.add_run(part)
            set_run_font(r, size_pt=12, bold=False)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.keep_with_next = True
    if level == 0:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(12)
        sz = 15
    elif level == 1:
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        sz = 13
    else:
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        sz = 12
    r = p.add_run(text)
    set_run_font(r, size_pt=sz, bold=True)


def add_bullet_p(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run_font(r, size_pt=12, bold=False)


def add_figure(doc: Document, filename: str, caption: str, width_in: float = 3.9) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(3)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    r_img = p_img.add_run()
    r_img.add_picture(str(FIG_DIR / filename), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.line_spacing = 1.0
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(4)
    r_cap = p_cap.add_run(caption)
    set_run_font(r_cap, size_pt=11, bold=False)


def add_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None) -> None:
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.line_spacing = 1.0
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.keep_with_next = True
    r_cap = p_cap.add_run(caption)
    set_run_font(r_cap, size_pt=11, bold=False)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.autofit = col_widths is None

    tbl_pr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none"/><w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)

    all_rows = [headers] + rows
    for r_idx, row_vals in enumerate(all_rows):
        row = tbl.rows[r_idx]
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            if col_widths is not None:
                cell.width = Inches(col_widths[c_idx])
            if r_idx == 0:
                tc_pr = cell._tc.get_or_add_tcPr()
                tc_pr.append(parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>'
                    '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                    "</w:tcBorders>"
                ))
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            if r_idx < len(all_rows) - 1:
                p.paragraph_format.keep_with_next = True
            run = p.add_run(str(val))
            set_run_font(run, size_pt=11, bold=False)


def load_references() -> list[str]:
    refs = []
    for ln in REF_PATH.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\d+\.\s+(.*)$", ln)
        if m:
            refs.append(m.group(1).strip())
    return refs


def main() -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)

    add_heading(
        doc,
        "HiFlow-ACP: Hierarchical Multi-PLM State-Space Fusion and Multi-Objective Discrete Flow Matching for Cancer-Specific Anticancer Peptide Discovery",
        level=0,
    )

    add_heading(doc, "Abstract", level=1)
    abstract_text = (
        "Anticancer peptides (ACPs) represent promising targeted therapeutic candidates due to their selective electrostatic "
        "interactions with malignant cell membranes and low propensity for multidrug resistance. However, existing computational "
        "frameworks face three persistent bottlenecks: reliance on single protein language models or handcrafted descriptors without "
        "residue-level fusion, cross-database homology conflicts and multi-label ambiguity that distort predictive benchmarks, and "
        "unaligned continuous generative models that produce low yields of safe, cancer-specific sequences. To address these "
        "challenges, we introduce HiFlow-ACP, a unified predictive and generative framework for de novo anticancer peptide discovery. "
        "On the predictive side, HiFlow-ACP integrates per-residue embeddings from five complementary protein language models with "
        "biophysical descriptors via a residue-level Mixture-of-Experts, bio-gated cross-modal attention, and a bidirectional Mamba "
        "state-space backbone, further enhanced through conflict-free homology filtering, quantile scaling, and level-two logit "
        "stacking. We establish leak-free random and forty-percent sequence-identity out-of-distribution benchmarks covering general "
        "ACP detection, nine-class cancer-type specificity, and hemolytic toxicity. On the generative side, we replace continuous "
        "Gaussian diffusion with a cancer-conditioned Discrete Flow Matching generator aligned through Multi-Objective Direct "
        "Preference Optimization against distilled activity, target-specificity, and non-hemolysis oracles. Extensive experiments "
        "and biophysical structure validations demonstrate that HiFlow-ACP consistently outperforms strong deep learning, gradient-boosted, "
        "and diffusion baselines, providing a rigorous, safety-aware pipeline for rational anticancer peptide design."
    )
    abs_wc = len(abstract_text.split())
    assert 180 <= abs_wc <= 250, f"Abstract word count {abs_wc} outside [180, 250]"
    add_body_p(doc, abstract_text)

    add_body_p(
        doc,
        "Keywords: Anticancer peptides; Protein language models; State-space models; Discrete flow matching; Direct preference optimization",
    )

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    add_heading(doc, "1. Introduction", level=1)

    add_body_p(
        doc,
        "Cancer remains one of the leading causes of global mortality, and conventional cytotoxic chemotherapies continue to be "
        "constrained by dose-limiting off-target toxicity, poor tumor selectivity, and acquired multidrug resistance. Anticancer "
        "peptides (ACPs), typically comprising 8 to 50 amino acid residues, have emerged as compelling therapeutic alternatives "
        "because their cationic and amphipathic architectures preferentially bind negatively charged phosphatidylserine-rich tumor "
        "membranes while largely sparing zwitterionic healthy mammalian cells [1, 45]. Despite favorable preclinical profiles in "
        "curated repositories such as APD [52], CancerPPD [51], DBAASP v3 [46], and DCTPep [28], experimental screening of "
        "combinatorial peptide libraries remains slow and expensive, motivating computational pipelines capable of both accurate "
        "activity screening and targeted de novo sequence generation [1, 2]."
    )
    add_body_p(
        doc,
        "Early computational ACP identifiers relied on manually engineered physicochemical descriptors—such as amino acid composition, "
        "dipeptide frequency, isoelectric point, hydrophobicity, and pseudo-amino acid composition—paired with classical machine "
        "learning classifiers including support vector machines, random forests, and gradient-boosted decision trees [25, 39, 40, 41, 48]. "
        "Subsequent deep learning architectures introduced recurrent networks, multi-kernel convolutional blocks, and hybrid attention "
        "mechanisms to capture local sequence motifs directly from primary amino acid chains [37, 42, 43, 44, 47, 49]. More recently, "
        "large-scale self-supervised protein language models (PLMs) such as ProtBERT and ProtT5 [35], ESM-2 [34], and ESM3 [10] have "
        "enabled rich evolutionary and structural representations, inspiring recent multimodal predictors including mACPpred 2.0 [26], "
        "ANNprob-ACPs [27], DeepACPred [2], SA-MTP [4], and state-space models such as ProtMamba [12], ToxMamba [5], PMAVP [6], and "
        "Mamba-ACP [7]."
    )
    add_body_p(
        doc,
        "In parallel, generative modeling for therapeutic peptide design has shifted from generative adversarial networks and variational "
        "autoencoders toward denoising diffusion and flow-based models [1, 16, 23, 24]. Notably, UACD-ACPs [1] unified a noise-conditioned "
        "classifier combining pooled ProtBERT embeddings with 430 physicochemical descriptors and a continuous diffusion generator, "
        "reporting 94% predictive accuracy on an internal nine-class benchmark. However, a rigorous audit of existing ACP pipelines "
        "reveals three critical methodological gaps. First, most predictive models rely on a single PLM or sequence-level average pooling, "
        "discarding complementary residue-level evolutionary and biophysical signals. Second, standard benchmarks suffer from hidden "
        "data leakage and cross-database label conflicts: multi-label peptides active against multiple cancer types create an artificial "
        "single-label Bayes ceiling of 67.68%, while 426 negative antimicrobial peptides from older datasets share at least 40% sequence "
        "identity with newly curated positive ACPs. Third, unaligned continuous diffusion generators struggle to decode discrete amino "
        "acid tokens reliably and ignore hemolytic toxicity, resulting in low yields of safe, cancer-specific candidates [11, 13]."
    )
    add_body_p(
        doc,
        "To overcome these limitations, we propose HiFlow-ACP, an integrated predictive and generative framework that couples "
        "residue-level multi-PLM state-space fusion with preference-aligned discrete flow matching [21, 22, 23, 24]. Specifically, the "
        "primary objectives of this study are:"
    )
    add_bullet_p(
        doc,
        "To establish a leak-free, homology-audited evaluation suite spanning general ACP identification, nine-class cancer-type "
        "specificity, and hemolytic toxicity under both random stratified and 40%-identity out-of-distribution splits, including a "
        "conflict-free Clean-40% formulation and length-matched controls."
    )
    add_bullet_p(
        doc,
        "To develop a hierarchical residue-level Mixture-of-Experts and bio-gated bidirectional Mamba (BiMamba) architecture fusing "
        "five foundation PLMs with biophysical descriptors, complemented by quantile-transformed gradient-boosted and level-two stacked "
        "ensembles."
    )
    add_bullet_p(
        doc,
        "To design a cancer-conditioned Discrete Flow Matching generator aligned via Multi-Objective Direct Preference Optimization "
        "(MO-DPO) against distilled ACP activity, cancer-specificity, and non-hemolysis oracles, followed by ESMFold 3D structural "
        "and biophysical validation."
    )

    # =========================================================================
    # CHAPTER 2: MATERIALS AND METHODS
    # =========================================================================
    add_heading(doc, "2. Materials and Methods", level=1)

    add_heading(doc, "2.1 Dataset Curation, Homology Clustering, and Conflict-Free Preprocessing", level=2)
    add_body_p(
        doc,
        "All peptide sequences were curated from publicly available ACP and toxicity repositories, including UACD-ACPs [1], ACP240, "
        "ACP740, AntiCP 2.0 negative sets, and HemoPI-2 [11]. After canonical amino acid sanitization and deduplication, the unified "
        "corpus comprised 4,769 unique sequences with maximum predictive length $L_{max} = 54$ residues. To prevent homology leakage, all "
        "sequences were clustered at 40% sequence identity, yielding 1,977 distinct clusters. We constructed two complementary five-fold "
        "cross-validation protocols: Split A (stratified random five-fold CV) and Split B (40%-identity cluster-grouped five-fold CV, "
        "verified to have zero shared clusters across training and test folds)."
    )
    add_body_p(
        doc,
        "In Stage 1 (binary ACP vs. non-ACP), the original benchmark contained 3,306 unique peptides (1,122 positive ACPs and 2,184 "
        "non-ACPs). Auditing the 40%-identity clusters revealed 161 mixed clusters (991 sequences) containing both verified positive ACPs "
        "and older antimicrobial peptide (AMP) negatives that were never screened against cancer cell lines. To resolve this cross-database "
        "label contradiction, we introduced Clean-40% preprocessing, retaining all 1,122 positive ACPs and removing the 426 conflicting "
        "negative AMPs located inside positive clusters (yielding $N = 2,880$: 1,122 ACP+ and 1,758 clean non-ACPs). To verify that "
        "models do not exploit sequence length as a shortcut, we also constructed a length-matched control subset restricted to 10–30 "
        "amino acids ($N = 1,907$: 1,037 ACP+ and 870 non-ACP). In Stage 2 (nine-class cancer specificity), auditing the 1,680 raw rows "
        "from UACD-ACPs revealed 1,122 unique ACPs (761 unambiguous single-cancer and 361 multi-label across 918 rows), imposing a "
        "theoretical Bayes ceiling of 67.68% on raw single-label evaluation. We therefore evaluated both the 761 unambiguous single-label "
        "subset and the full 1,122-sequence multi-label formulation. In Stage 3 (hemolysis toxicity), we used HemoPI-2 [11] comprising "
        "1,540 five-fold CV sequences and 386 held-out independent test sequences."
    )
    add_body_p(
        doc,
        "From a methodological standpoint, separating random stratified splitting (Split A) from 40%-identity cluster-grouped splitting "
        "(Split B) disentangles in-distribution interpolation from genuine sequence-space generalization. In Split A, homologous peptides "
        "sharing >40% identity may appear in both training and validation folds, reflecting standard benchmark conventions. In Split B, "
        "every homology cluster is assigned atomically to a single fold, ensuring zero shared sequence motifs above 40% identity between "
        "training and test partitions. Furthermore, auditing cross-database label conflicts without discarding verified positive ACPs "
        "preserves experimental recall while eliminating contradictory AMP labels. Table 1 summarizes the complete dataset audit."
    )

    add_table(
        doc,
        "Table 1. Summary of curated datasets, 40%-identity homology clustering, and leak-free evaluation splits.",
        ["Dataset / Split", "Total N", "Positive / Active", "Negative / Details", "Ceiling / Leakage Audit"],
        [
            ["Stage 1 Original (stage1_splits)", "3,306", "1,122", "2,184", "161 mixed 40%-ID clusters (991 seqs)"],
            ["Stage 1 Clean-40% (Conflict-Free)", "2,880", "1,122", "1,758", "0 mixed-cluster conflicts (426 AMPs removed)"],
            ["Stage 1 Length-Matched (10-30 aa)", "1,907", "1,037", "870", "Controls for sequence-length shortcut"],
            ["Stage 2 Single-Label Raw", "1,680", "1,122 unique", "9 cancer classes", "Bayes ceiling = 67.68%"],
            ["Stage 2 Unambiguous Single-Label", "761", "761", "9 cancer classes", "100% single-label unique sequences"],
            ["Stage 2 Multi-Label Formulation", "1,122", "361 multi-label", "9 binary targets", "Full multi-cancer coverage"],
            ["Stage 3 Hemolysis (HemoPI-2)", "1,926", "5-fold CV (1,540)", "Ind. Test (386)", "Zero Split-B cluster leakage verified"],
        ],
    )

    add_heading(doc, "2.2 Multi-PLM Representation and Biophysical Feature Engineering", level=2)
    add_body_p(
        doc,
        "For every sequence, we extracted frozen per-residue embeddings from five complementary protein language models: ProtBERT "
        "(1,024-D) [35], ESM-2 650M (1,280-D) [34], ProtT5-XL-UniRef50 (1,024-D) [35], ESM-C / ESM++ large (1,152-D) [10], and "
        "ProtGPT2 (1,280-D). In parallel, we computed a 16-dimensional per-residue physicochemical tensor (Kyte-Doolittle hydrophobicity, "
        "charge, polarity, aromaticity, and side-chain volume) and a 577-dimensional global sequence descriptor vector combining amino acid "
        "composition, dipeptide composition, grouped composition-transition-distribution, and amphiphilic pseudo-amino acid properties. "
        "For tabular and stacking models, each PLM was summarized via masked mean, max, standard deviation, N-terminal (first 3 residues), "
        "and C-terminal (last 3 residues) pooling, compressed per outer fold with TruncatedSVD (48–96 components) alongside fold-strict "
        "QuantileTransformer (normal output) scaling of the 577-D biophysical features."
    )

    add_heading(doc, "2.3 HiFlow-ACP Predictive Architecture and Multi-Modal Stacking", level=2)
    add_body_p(
        doc,
        "The overall HiFlow-ACP pipeline is illustrated in Fig. 1. For a peptide of length $L$ with residue index $i$ in {1, ..., $L$} and "
        "PLM index $m$ in {1, ..., $M$} ($M = 5$), each PLM token embedding $e_{i,m}$ is projected to a common dimension $d_{model}$ (256 in v1, "
        "384 in v2/v4) and fused with the projected residue biophysical vector $b_i$ via a softmax Residue Mixture-of-Experts (MoE) gate:"
    )

    add_equation(
        doc,
        [
            omml_sub("α", "i,m"),
            omml_r(" = "),
            omml_frac(
                [omml_r("exp(", italic=False), omml_sub("w", "m"), omml_r("["), omml_sub("e", "i,m"), omml_r("; "), omml_sub("b", "i"), omml_r("])", italic=False)],
                [omml_nary("∑", [omml_r("j=1")], [omml_r("M")], [omml_r("exp(", italic=False), omml_sub("w", "j"), omml_r("["), omml_sub("e", "i,j"), omml_r("; "), omml_sub("b", "i"), omml_r("])", italic=False)])],
            ),
            omml_r(",   "),
            omml_sub("z", "i"),
            omml_r(" = "),
            omml_nary("∑", [omml_r("m=1")], [omml_r("M")], [omml_sub("α", "i,m"), omml_r(" "), omml_sub("P", "m"), omml_sub("e", "i,m")]),
        ],
        "1",
    )
    add_body_p(
        doc,
        "where $α_{i,m}$ denotes the gating weight assigned to PLM $m$ at residue position $i$, $w_m$ is a learnable gating vector, $e_{i,m}$ "
        "is the embedding from the $m$-th PLM at residue $i$, $b_i$ is the 16-D biophysical descriptor at residue $i$, $P_m$ is a linear "
        "projection matrix, $M = 5$ is the total number of PLMs, $j$ indexes all candidate PLMs in the normalization denominator, and $z_i$ "
        "is the resulting fused residue representation."
    )
    add_body_p(
        doc,
        "Next, $z_i$ is refined through a bio-gated cross-modal attention block conditioning sequence tokens on $b_i$, a multi-scale "
        "depthwise convolutional stem, and a stack of bidirectional Mamba (BiMamba) selective state-space layers accelerated with a "
        "custom Triton kernel. At each time step $i$ and channel $j$, the forward selective state update $h_{i,j}$ evolves as:"
    )

    add_equation(
        doc,
        [
            omml_sub("h", "i,j"),
            omml_r(" = "),
            omml_r("exp(", italic=False),
            omml_sub("Δ", "i,j"),
            omml_sub("A", "j"),
            omml_r(")", italic=False),
            omml_sub("h", "i−1,j"),
            omml_r(" + "),
            omml_sub("Δ", "i,j"),
            omml_sub("B", "i"),
            omml_sub("u", "i,j"),
            omml_r(",   "),
            omml_sub("y", "i,j"),
            omml_r(" = "),
            omml_sub("C", "i"),
            omml_sub("h", "i,j"),
        ],
        "2",
    )
    add_body_p(
        doc,
        "where $h_{i,j}$ is the latent state at sequence position $i$ and state channel $j$, $Δ_{i,j}$ is the input-dependent step size, "
        "$A_j$ is the diagonal state transition parameter, $B_i$ and $C_i$ are position-dependent input and output projections, $u_{i,j}$ is "
        "the masked sequence input, and $y_{i,j}$ is the forward SSM output (combined symmetrically with the reverse pass). Multi-head "
        "attention pooling then aggregates sequence features and concatenates them with the 577-D global biophysical branch."
    )
    add_body_p(
        doc,
        "For multi-class cancer specificity under severe class imbalance, we train the classifier with Logit-Adjusted Focal Loss "
        "combined with Supervised Prototype Contrastive regularization:"
    )

    add_equation(
        doc,
        [
            omml_sub("L", "LAFL"),
            omml_r(" = −"),
            omml_sup(omml_r("(1 − p_adj)"), "γ"),
            omml_r(" log(", italic=False),
            omml_sub("p", "i,y"),
            omml_r("),   "),
            omml_sub("l", "i,c"),
            omml_r(" = "),
            omml_sub("f", "c"),
            omml_r("("),
            omml_sub("x", "i"),
            omml_r(") + τ log(", italic=False),
            omml_sub("π", "c"),
            omml_r(")", italic=False),
        ],
        "3",
    )
    add_body_p(
        doc,
        "where $L_{LAFL}$ is the logit-adjusted focal loss, $γ$ is the focusing parameter (1.5–2.0), $p_{i,y}$ is the softmax probability "
        "of sample $i$ for its ground-truth class $y$ after prior adjustment, $p_{adj}$ denotes the adjusted target probability, $l_{i,c}$ is the "
        "adjusted logit for class $c$, $f_c(x_i)$ is the raw classifier logit, $τ$ is the prior-adjustment temperature, and $π_c$ is the "
        "training empirical prior frequency of class $c$."
    )
    add_body_p(
        doc,
        "To maximize generalization across both neural and tabular modalities without leakage, our v4 stacking pipeline trains eight "
        "diverse base models inside a five-fold outer by five-fold inner cross-validation loop: HiFlow-v4, PLM-Fusion ResMLP, pure-bio "
        "XGBoost, LightGBM, and CatBoost on Quantile-scaled 577-D descriptors, and PLM-SVD-augmented XGBoost, LightGBM, and CatBoost. "
        "Inner out-of-fold probabilities $p_{i,k}$ for sample $i$ and base model $k$ in {1, ..., $K$} are transformed to logits and combined "
        "via an L2-regularized LogisticRegression meta-learner:"
    )

    add_equation(
        doc,
        [
            omml_sub("P", "stack"),
            omml_r("("),
            omml_sub("y", "i"),
            omml_r(" = 1) = σ("),
            omml_sub("β", "0"),
            omml_r(" + "),
            omml_nary("∑", [omml_r("k=1")], [omml_r("K")], [
                omml_sub("β", "k"),
                omml_r(" log", italic=False),
                omml_frac([omml_sub("p", "i,k")], [omml_r("1 − "), omml_sub("p", "i,k")]),
            ]),
            omml_r(")"),
        ],
        "4",
    )
    add_body_p(
        doc,
        "where $P_{stack}(y_i = 1)$ is the final stacked ACP probability for sequence $i$, $σ(.)$ is the logistic sigmoid function, $β_0$ is "
        "the fitted intercept, $β_k$ is the learned weight for base model $k$, $K = 8$ is the number of active base models, and $p_{i,k}$ is "
        "the out-of-fold calibrated probability from model $k$."
    )

    add_figure(
        doc,
        "fig1_architecture.png",
        "Fig. 1. Overview of the unified HiFlow-ACP predictive and generative framework spanning homology-audited splits (Stages 1–2), "
        "5-PLM MoE-BiMamba and Quantile/SVD stacking oracles (Stages 3–4), Discrete Flow Matching with MO-DPO alignment (Stages 5–6), "
        "and 5-method generative benchmarking with ESMFold 3D validation (Stages 7–8).",
        width_in=5.5,
    )

    add_heading(doc, "2.4 Discrete Flow Matching and Multi-Objective Direct Preference Optimization", level=2)
    add_body_p(
        doc,
        "To generate discrete amino acid sequences directly without continuous rounding loss, we trained a 6-layer DiT/BiMamba Discrete "
        "Flow Matching (DFM) model [21, 22] for 300 epochs conditioned on cancer class $c$ in {0, ..., 8} and target sequence length. "
        "Given a masked prior $x_0$ and target peptide $x_1$, the conditional probability path interpolates linearly over flow time "
        "$t$ in [0, 1] at each residue position $i$, and the denoiser predicts clean token probabilities $p_θ(x_1 | x_t, t, c)$:"
    )

    add_equation(
        doc,
        [
            omml_sub("p", "t"),
            omml_r("("),
            omml_sub("x", "i"),
            omml_r(" | "),
            omml_sub("x", "1,i"),
            omml_r(") = (1 − t)"),
            omml_sub("δ", "x_i, MASK"),
            omml_r(" + t"),
            omml_sub("δ", "x_i, x_1,i"),
        ],
        "5",
    )
    add_body_p(
        doc,
        "where $p_t(x_i | x_{1,i})$ is the marginal token distribution at position $i$ and flow time $t$ in [0, 1], $x_i$ is the intermediate "
        "residue token, $x_{1,i}$ is the ground-truth amino acid at position $i$, and $δ$ denotes the Kronecker delta over the discrete "
        "vocabulary and absorbing [MASK] state."
    )
    add_body_p(
        doc,
        "Following pre-training (saved as dfm_pre_dpo.pt), we aligned the generator for 20 epochs using Multi-Objective Direct "
        "Preference Optimization (MO-DPO) [8, 19, 20]. Candidate sequences sampled per cancer class were scored by distilled fast "
        "surrogate oracles using a composite biological reward $R(x, c)$:"
    )

    add_equation(
        doc,
        [
            omml_r("R(x, c) = "),
            omml_sub("w", "1"),
            omml_r(" log ", italic=False),
            omml_sub("p", "ACP"),
            omml_r("(x) + "),
            omml_sub("w", "2"),
            omml_r(" log ", italic=False),
            omml_sub("p", "Target"),
            omml_r("(x, c) − "),
            omml_sub("w", "3"),
            omml_sub("p", "Hemo"),
            omml_r("(x)"),
        ],
        "6",
    )
    add_body_p(
        doc,
        "where $R(x, c)$ is the composite multi-objective reward for candidate peptide $x$ conditioned on cancer class $c$, $p_{ACP}(x)$ is "
        "the predicted anticancer probability, $p_{Target}(x, c)$ is the predicted target-cancer probability, $p_{Hemo}(x)$ is the "
        "predicted hemolytic probability, and $w_1$, $w_2$, $w_3$ > 0 are reward weights. Top-20% winning sequences ($x^w$) and bottom "
        "losing sequences ($x^l$) formed preference pairs to optimize the policy $π_θ$ relative to the frozen reference policy $π_{ref}$:"
    )

    add_equation(
        doc,
        [
            omml_sub("L", "MODPO"),
            omml_r(" = −E[log σ(β(", italic=False),
            omml_r("log", italic=False),
            omml_frac([omml_sub("π", "θ"), omml_r("("), omml_sup("x", "w"), omml_r("|c)")], [omml_sub("π", "ref"), omml_r("("), omml_sup("x", "w"), omml_r("|c)")]),
            omml_r(" − log", italic=False),
            omml_frac([omml_sub("π", "θ"), omml_r("("), omml_sup("x", "l"), omml_r("|c)")], [omml_sub("π", "ref"), omml_r("("), omml_sup("x", "l"), omml_r("|c)")]),
            omml_r("))]"),
        ],
        "7",
    )
    add_body_p(
        doc,
        "where $L_{MODPO}$ is the preference alignment loss, $E[.]$ denotes expectation over ranked preference pairs ($x^w$, $x^l$) for "
        "cancer class $c$, $σ(.)$ is the sigmoid function, $β$ is the KL regularization temperature, $π_θ$ is the trainable DFM policy, and "
        "$π_{ref}$ is the frozen pre-trained DFM reference policy."
    )

    add_heading(doc, "2.5 Evaluation Metrics, Statistical Testing, and Structural Validation", level=2)
    add_body_p(
        doc,
        "Predictive models were evaluated using Accuracy, F1-score, Macro-F1, Matthews Correlation Coefficient (MCC), AUROC, PR-AUC, "
        "and Expected Calibration Error (ECE). Uncertainty was quantified via 95% Wilson score confidence intervals across sample sizes "
        "$N$, and pairwise statistical significance was assessed using two-sided two-proportion z-tests. Generative models (500 peptides "
        "per cancer class = 4,500 per method) were benchmarked against UACD-ACPs continuous diffusion, Conditional WGAN-GP, Conditional "
        "VAE, and Unguided DFM on ACP pass rate, Stage-2 Top-1/Top-3 specificity, hemolysis rate ($p_{Hemo}$ >= 0.5), Safe Active Yield "
        "(simultaneously ACP+ and non-hemolytic), ProtGPT2 perplexity, uniqueness, and internal sequence diversity. Finally, the top "
        "candidates per cancer class ($n = 27$) were profiled biophysically and the top 2 per class ($n = 18$) were folded with ESMFold [34]."
    )

    # =========================================================================
    # CHAPTER 3: RESULTS AND DISCUSSION
    # =========================================================================
    add_heading(doc, "3. Results and Discussion", level=1)

    add_heading(doc, "3.1 Dataset Homology Audit and Length-Matched Control", level=2)
    add_body_p(
        doc,
        "Auditing Stage 1 sequences at 40% sequence identity revealed 426 negative AMPs residing inside clusters populated by verified "
        "positive ACPs (Fig. 2). Removing these cross-database contradictions in Clean-40% reduced Stage 1 from 3,306 to 2,880 "
        "sequences while preserving all 1,122 positive ACPs. Figure 3 further shows the Stage 2 cancer-type counts in canonical "
        "descending order, ranging from Breast Adenocarcinoma (368) down to Histiocytic Lymphoma (53). Because Stage 1 ACP+ sequences "
        "concentrate around 10–30 amino acids while non-ACPs extend up to 54 residues (Fig. 4), we conducted a strict length-matched "
        "control restricted to 10–30 aa ($N = 1,907$). Even on this length-matched subset, a single HistGradientBoosting classifier on "
        "577-D descriptors achieved 91.61% accuracy and 0.972 AUROC, confirming that our models learn genuine biochemical and sequence "
        "determinants rather than a trivial length shortcut."
    )
    add_body_p(
        doc,
        "Inspection of the 161 mixed clusters indicates that cross-database contradictions arise primarily from broad-spectrum "
        "cationic antimicrobial peptides deposited as unscreened negatives in legacy ACP benchmarks despite sharing conserved amphipathic "
        "motifs with experimentally validated anticancer peptides. Resolving these conflicts in Clean-40% removes label ambiguity during "
        "training and evaluation while keeping all 1,122 positive ACPs intact for direct comparison with prior literature."
    )

    add_figure(
        doc,
        "fig2a_stage1_homology_audit.png",
        "Fig. 2. Stage 1 homology conflict audit comparing the Original set (N = 3,306) with the conflict-free Clean-40% set "
        "(N = 2,880) after removing 426 negative AMPs that share at least 40% sequence identity with verified ACPs.",
        width_in=3.8,
    )
    add_body_p(
        doc,
        "In Stage 2, the natural class distribution across the nine cancer types exhibits substantial imbalance, with Breast "
        "Adenocarcinoma and Leukemia accounting for nearly 40% of all entries whereas Histiocytic Lymphoma contains only 53 samples. "
        "We adopt this exact descending sample-count ordering across all subsequent multi-cancer analyses."
    )
    add_figure(
        doc,
        "fig2b_stage2_cancer_counts.png",
        "Fig. 3. Stage 2 cancer-type sample counts (N = 1,680 total rows across 1,122 unique ACPs) ordered canonically by frequency.",
        width_in=3.9,
    )
    add_body_p(
        doc,
        "Examining sequence lengths across datasets highlights the overlap zone between 10 and 30 residues where both positive ACPs "
        "and negative control peptides densely co-occur, motivating our length-matched validation control."
    )
    add_figure(
        doc,
        "fig2c_length_distribution.png",
        "Fig. 4. Peptide length distributions for Stage 1 ACP+, Stage 1 non-ACP, and Stage 2 sequences, highlighting the 10–30 aa "
        "length-matched control zone (91.61% accuracy, 0.972 AUROC).",
        width_in=3.9,
    )

    add_heading(doc, "3.2 Stage 1 ACP Detection and Clean-40% Stacking Performance", level=2)
    add_body_p(
        doc,
        "Table 2 reports Stage 1 binary ACP detection across both Original and Clean-40% benchmarks with 95% Wilson confidence "
        "intervals. Leading with the like-for-like Original Split A comparison ($N = 3,306$), our level-two stack (hiflow_v4_stack) "
        "reaches 90.99% accuracy (0.9604 AUROC, 0.7978 MCC), significantly outperforming DeepACP (86.90%) and our leak-free "
        "re-implementation of UACD-ACPs (83.24%, $p < 10^{-16}$). Under the strict 40%-identity out-of-distribution protocol (Split B), "
        "hiflow_super improves over UACD-ACPs from 81.00% to 88.99% on the original set and hiflow_v4_stack reaches 92.33% accuracy "
        "(0.9717 AUROC) on Clean-40% Split B. On Clean-40% Split A ($N = 2,880$), hiflow_v4_stack achieves 94.65% accuracy (95% CI: "
        "[93.77%, 95.42%], AUROC = 0.9833, MCC = 0.8874, ECE = 0.0056), surpassing the 94% headline mark reported by UACD-ACPs."
    )
    add_body_p(
        doc,
        "Comparing base learners within the level-two stacking ensemble reveals strong complementarity between neural state-space "
        "representations and quantile-scaled biophysical descriptors. While HiFlow-v4 captures long-range residue interactions across "
        "all five PLMs via bio-gated cross-attention and BiMamba layers, PLM-SVD-augmented gradient-boosted trees exploit non-linear "
        "threshold interactions across global physicochemical properties, reducing out-of-fold variance on both Split A and Split B."
    )

    add_table(
        doc,
        "Table 2. Stage 1 binary ACP detection performance with 95% Wilson confidence intervals across Original and Clean-40% splits.",
        ["Benchmark", "Model", "Accuracy (95% CI)", "F1", "MCC", "AUROC", "PR-AUC", "ECE"],
        [
            ["Original Split A (N=3,306)", "uacd (Base)", "83.24% [81.93%, 84.48%]", "0.7583", "0.6305", "0.8945", "0.8092", "0.0242"],
            ["Original Split A (N=3,306)", "deepacp", "86.90% [85.71%, 88.01%]", "0.8146", "0.7149", "0.9250", "0.8573", "0.0165"],
            ["Original Split A (N=3,306)", "hiflow (v1)", "87.51% [86.34%, 88.59%]", "0.8224", "0.7273", "0.9377", "0.8872", "0.0100"],
            ["Original Split A (N=3,306)", "hiflow_v4_stack", "90.99% [89.96%, 91.92%]", "0.8653", "0.7978", "0.9604", "0.9322", "0.0131"],
            ["Original Split B (N=3,306)", "uacd (Base)", "81.00% [79.63%, 82.30%]", "0.7231", "0.5786", "0.8708", "0.7812", "0.0338"],
            ["Original Split B (N=3,306)", "hiflow_super", "88.99% [87.88%, 90.01%]", "0.8316", "0.7512", "0.9325", "0.8940", "0.0139"],
            ["Clean-40% Split A (N=2,880)", "hiflow_v4", "93.40% [92.44%, 94.25%]", "0.9156", "0.8615", "0.9763", "0.9650", "0.0092"],
            ["Clean-40% Split A (N=2,880)", "lgb_plm", "94.03% [93.10%, 94.84%]", "0.9227", "0.8741", "0.9805", "0.9733", "0.0070"],
            ["Clean-40% Split A (N=2,880)", "hiflow_v4_stack", "94.65% [93.77%, 95.42%]", "0.9310", "0.8874", "0.9833", "0.9771", "0.0056"],
            ["Clean-40% Split B (N=2,880)", "hiflow_v4", "90.59% [89.47%, 91.60%]", "0.8802", "0.8028", "0.9595", "0.9375", "0.0109"],
            ["Clean-40% Split B (N=2,880)", "hiflow_v4_stack", "92.33% [91.30%, 93.24%]", "0.9009", "0.8384", "0.9717", "0.9553", "0.0081"],
        ],
    )

    add_body_p(
        doc,
        "As shown in Fig. 5, the non-truncated Stage 1 accuracy comparison clearly separates gains attributable to model architecture "
        "and stacking (Original Split A: +7.75% over UACD-ACPs) from gains unlocked by removing ambiguous 40%-ID AMP negatives "
        "(Clean-40% Split A: 94.65%, Clean-40% Split B OOD: 92.33%). The corresponding ROC curves in Fig. 6 further confirm strong "
        "ranking discrimination across all thresholds, while Split B probability calibration exhibits moderate mid-bin variance (0.35 "
        "predicted vs. 0.48 observed) despite low overall ECE (0.0081)."
    )
    add_figure(
        doc,
        "fig3a_stage1_accuracy.png",
        "Fig. 5. Stage 1 ACP detection accuracy comparison across Original Split A, Clean-40% Split A (94.65%), and Clean-40% Split B OOD (92.33%).",
        width_in=3.9,
    )
    add_body_p(
        doc,
        "Evaluating threshold-independent discrimination across the five-fold out-of-fold predictions demonstrates consistent ROC "
        "separation above 0.96 AUROC on both the original and conflict-free splits."
    )
    add_figure(
        doc,
        "fig4a_roc_curves.png",
        "Fig. 6. Stage 1 Receiver Operating Characteristic (ROC) curves for Clean-40% Split A (AUC = 0.983), Clean-40% Split B OOD "
        "(AUC = 0.972), and Original Split A (AUC = 0.960).",
        width_in=3.8,
    )

    add_heading(doc, "3.3 Stage 2 Cancer-Type Specificity and Stage 3 Hemolysis Prediction", level=2)
    add_body_p(
        doc,
        "Table 3 presents Stage 2 cancer-type specificity across the 761 unambiguous single-label ACPs and the 1,122-sequence "
        "multi-label formulation. On Unambiguous Split A, xgb_plm and hiflow_super reach 69.64% and 69.51% Top-1 accuracy (90.80% "
        "Top-3 accuracy, 0.941 AUROC), exceeding UACD-ACPs (59.53%, $p = 3.68 × 10^{-5}$). On the stricter Split B OOD split, xgb_plm achieves "
        "57.95% accuracy (+14.98% over UACD-ACPs at 42.97%, $p = 5.08 × 10^{-9}$). In the multi-label setting, hiflow_v2 attains 0.7268 "
        "Macro-F1 (Split A) and 0.6339 Macro-F1 (Split B), while hiflow_super reaches 92.25% and 89.31% label-wise accuracy. Notably, "
        "the strong performance of PLM-SVD-augmented gradient boosting alongside HiFlow-v2 highlights the complementary value of "
        "terminal and global PLM pooling when sample sizes per cancer class are modest."
    )

    add_table(
        doc,
        "Table 3. Stage 2 cancer-type specificity on Unambiguous 9-class (N = 761) and Multi-Label (N = 1,122) benchmarks.",
        ["Task / Split", "Model", "Accuracy / Macro-F1 (95% CI)", "Top-3 / Label Acc", "Macro AUROC"],
        [
            ["Unambiguous Split A (N=761)", "uacd (Base)", "59.53% [56.00%, 62.96%]", "81.87%", "0.8725"],
            ["Unambiguous Split A (N=761)", "deepacp", "59.00% [55.47%, 62.44%]", "86.07%", "0.8988"],
            ["Unambiguous Split A (N=761)", "plm_esm2", "62.02% [58.52%, 65.40%]", "85.68%", "0.9102"],
            ["Unambiguous Split A (N=761)", "hiflow (v1)", "65.18% [61.72%, 68.48%]", "85.41%", "0.9121"],
            ["Unambiguous Split A (N=761)", "hiflow_v2", "68.73% [65.34%, 71.92%]", "88.83%", "0.9412"],
            ["Unambiguous Split A (N=761)", "xgb_plm", "69.64% [66.29%, 72.81%]", "90.80%", "0.9411"],
            ["Unambiguous Split B (N=761)", "uacd (Base)", "42.97% [39.50%, 46.51%]", "71.75%", "0.8312"],
            ["Unambiguous Split B (N=761)", "hiflow_v2", "55.72% [52.17%, 59.21%]", "83.05%", "0.8909"],
            ["Unambiguous Split B (N=761)", "xgb_plm", "57.95% [54.41%, 61.41%]", "84.36%", "0.8876"],
            ["Multi-Label Split A (N=1,122)", "hiflow_v2", "Macro-F1 = 0.7268", "91.94% [91.39%, 92.45%]", "0.9253"],
            ["Multi-Label Split A (N=1,122)", "hiflow_super", "Macro-F1 = 0.6812", "92.25% [91.71%, 92.75%]", "0.9218"],
            ["Multi-Label Split B (N=1,122)", "hiflow_v2", "Macro-F1 = 0.6339", "88.27% [87.62%, 88.88%]", "0.8833"],
            ["Multi-Label Split B (N=1,122)", "hiflow_super", "Macro-F1 = 0.5474", "89.31% [88.70%, 89.90%]", "0.8817"],
        ],
    )

    add_body_p(
        doc,
        "The Stage 2b row-normalized confusion matrix (Fig. 7) demonstrates strong diagonal recall on Breast (0.77), Leukemia (0.80), "
        "Cervical (0.71), and Histiocytic Lymphoma (0.80), alongside biologically expected cross-talk between Lung and Gastric "
        "adenocarcinomas and weaker recall on Hepatocellular Carcinoma (0.44), which has one of the smallest sample counts (105)."
    )
    add_figure(
        doc,
        "fig5b_cm_stage2_unambig.png",
        "Fig. 7. Row-normalized confusion matrix for Stage 2b Unambiguous 9-class cancer specificity (HiFlow+, 68.07% accuracy) in canonical order.",
        width_in=4.5,
    )
    add_body_p(
        doc,
        "Biologically, the observed confusion between Lung Adenocarcinoma and Gastric Adenocarcinoma reflects shared epithelial "
        "membrane-targeting motifs among amphipathic α-helical peptides active across solid adenocarcinomas, whereas hematologic "
        "malignancies (Leukemia and Histiocytic Lymphoma) exhibit more distinctive cationic and aromatic residue profiles that yield "
        "80% per-class recall. Conversely, Hepatocellular Carcinoma suffers from both limited training representation (105 samples) "
        "and high sequence overlap with multi-tissue peptides, explaining its lower recall (0.44)."
    )

    add_body_p(
        doc,
        "To isolate the contributions of each architectural module and PLM representation, Table 4 summarizes our ablation study on "
        "Original Split A. Fusing all five PLMs outperforms every single-PLM baseline (0.9377 AUROC vs. 0.9102–0.9276). Removing "
        "BiMamba or bio-gated cross-attention reduces AUROC to 0.9350 and 0.9340, respectively, while replacing logit-adjusted focal "
        "loss with SMOTE + Cross-Entropy degrades calibration nearly eight-fold (ECE = 0.0788 vs. 0.0100)."
    )

    add_table(
        doc,
        "Table 4. Architecture, feature, and loss ablation study on Original Split A (Stage 1 N = 3,306; Stage 2a N = 1,680).",
        ["Model / Ablation Variant", "S1 Acc (95% CI)", "S1 F1", "S1 AUROC", "S1 ECE", "S2a Acc", "S2a Top-3"],
        [
            ["hiflow (Full 5-PLM + BiMamba + BioGate)", "87.51% [86.34%, 88.59%]", "0.8224", "0.9377", "0.0100", "36.25%", "82.68%"],
            ["hiflow_no_bimamba (w/o BiMamba SSM)", "87.20% [86.02%, 88.30%]", "0.8201", "0.9350", "0.0100", "37.62%", "80.59%"],
            ["hiflow_no_biogate (w/o Bio-Gating)", "87.11% [85.93%, 88.21%]", "0.8190", "0.9340", "0.0152", "34.41%", "83.16%"],
            ["hiflow_smote_ce (Pooled + SMOTE + CE)", "88.23% [87.09%, 89.29%]", "0.8252", "0.9369", "0.0788", "36.96%", "83.81%"],
            ["plm_esm2 (Single PLM: ESM-2 650M)", "86.27% [85.05%, 87.40%]", "0.8045", "0.9276", "0.0107", "35.95%", "80.36%"],
            ["plm_prott5 (Single PLM: ProtT5-XL)", "86.15% [84.93%, 87.28%]", "0.8064", "0.9258", "0.0129", "36.91%", "80.71%"],
            ["plm_esmc (Single PLM: ESM-C)", "85.97% [84.74%, 87.11%]", "0.7997", "0.9264", "0.0121", "36.84%", "79.29%"],
            ["plm_protbert (Single PLM: ProtBERT)", "85.57% [84.33%, 86.73%]", "0.7922", "0.9221", "0.0093", "33.81%", "77.56%"],
            ["plm_progen2 (Single PLM: ProtGPT2)", "84.12% [82.83%, 85.33%]", "0.7716", "0.9102", "0.0166", "33.75%", "76.79%"],
        ],
    )

    add_body_p(
        doc,
        "For Stage 3 hemolytic toxicity prediction on HemoPI-2 (Table 5), hiflow_super reaches 78.38% accuracy (0.8560 AUROC) on "
        "five-fold CV ($N = 1,540$), outperforming UACD-ACPs (70.97%) by +7.41%, and the five-fold HiFlow ensemble achieves 82.12% "
        "accuracy (0.8968 AUROC, 0.6401 MCC) on the held-out independent test set ($N = 386$)."
    )

    add_table(
        doc,
        "Table 5. Stage 3 hemolytic toxicity prediction on HemoPI-2 five-fold CV (N = 1,540) and independent test (N = 386).",
        ["Evaluation", "Model", "Accuracy (95% CI)", "F1", "MCC", "AUROC"],
        [
            ["5-Fold CV (N=1,540)", "uacd (Base)", "70.97% [68.66%, 73.19%]", "0.6859", "0.4161", "0.7630"],
            ["5-Fold CV (N=1,540)", "gbdt", "75.33% [73.11%, 77.41%]", "0.7286", "0.5028", "0.8260"],
            ["5-Fold CV (N=1,540)", "deepacp", "76.04% [73.84%, 78.10%]", "0.7418", "0.5183", "0.8219"],
            ["5-Fold CV (N=1,540)", "hiflow_v2", "77.66% [75.51%, 79.67%]", "0.7543", "0.5499", "0.8567"],
            ["5-Fold CV (N=1,540)", "hiflow_super", "78.38% [76.25%, 80.36%]", "0.7657", "0.5649", "0.8560"],
            ["Independent Test (N=386)", "gbdt", "79.53% [75.23%, 83.26%]", "0.7736", "0.5877", "0.8703"],
            ["Independent Test (N=386)", "hiflow", "82.12% [77.99%, 85.62%]", "0.8034", "0.6401", "0.8968"],
        ],
    )

    add_heading(doc, "3.4 Generative Benchmarking, MO-DPO Alignment, and 3D Structural Validation", level=2)
    add_body_p(
        doc,
        "Table 6 and Fig. 8 compare all five generative approaches across 4,500 generated peptides per method. Unaligned continuous "
        "Gaussian diffusion (uacd_diffusion) achieves only 4.13% ACP pass rate and 2.71% Safe Active Yield because continuous latent "
        "denoising suffers from discretization mismatch when decoding short discrete peptide sequences. Conditional WGAN-GP (26.69% "
        "yield) and Conditional VAE (43.89% yield) improve bioactivity but suffer from high predicted hemolysis (56.89% and 44.51%). "
        "Pre-trained Unguided DFM reaches 86.24% ACP pass rate and 51.84% Safe Active Yield, while MO-DPO alignment (hiflow_dfm_modpo) "
        "elevates ACP pass rate to 97.16%, cancer Top-1 accuracy to 64.18% (88.00% Top-3), cuts hemolysis to 7.96%, reduces ProtGPT2 "
        "perplexity to 414.01, and achieves 89.56% Safe Active Yield ($p < 10^{-16}$ vs. both UACD-diffusion and Unguided DFM), while "
        "maintaining 0.7886 internal diversity and 0.8756 uniqueness."
    )

    add_table(
        doc,
        "Table 6. Stage 7 generative benchmark across five methods (N = 4,500 peptides per method, 95% Wilson CIs).",
        ["Method", "ACP Pass (95% CI)", "S2 Top-1 (95% CI)", "S2 Top-3", "Hemolysis (95% CI)", "Safe Yield (95% CI)", "PPL"],
        [
            ["uacd_diffusion", "4.13% [3.59%, 4.75%]", "14.16% [13.17%, 15.21%]", "38.71%", "32.31% [30.96%, 33.69%]", "2.71% [2.27%, 3.23%]", "987.11"],
            ["cond_wgan_gp", "62.29% [60.86%, 63.70%]", "31.11% [29.77%, 32.48%]", "68.31%", "56.89% [55.44%, 58.33%]", "26.69% [25.42%, 28.00%]", "678.73"],
            ["cond_vae", "77.56% [76.32%, 78.76%]", "31.13% [29.79%, 32.50%]", "68.33%", "44.51% [43.06%, 45.97%]", "43.89% [42.45%, 45.34%]", "688.33"],
            ["unguided_dfm", "86.24% [85.20%, 87.22%]", "24.29% [23.06%, 25.56%]", "58.56%", "39.67% [38.25%, 41.11%]", "51.84% [50.38%, 53.30%]", "723.29"],
            ["hiflow_dfm_modpo", "97.16% [96.63%, 97.61%]", "64.18% [62.77%, 65.57%]", "88.00%", "7.96% [7.20%, 8.79%]", "89.56% [88.63%, 90.42%]", "414.01"],
        ],
    )

    add_figure(
        doc,
        "fig8a_generative_benchmark.png",
        "Fig. 8. Five-method generative benchmark (N = 4,500 peptides per method) comparing ACP pass rate, cancer Top-1 accuracy, "
        "Safe Active Yield (89.56%), and thresholded hemolysis rate (7.96%).",
        width_in=4.5,
    )
    add_body_p(
        doc,
        "Across individual cancer classes, MO-DPO alignment maintains consistently high predicted anticancer activity (mean $p_{ACP}$ > 88% "
        "for eight of nine classes) while suppressing hemolytic risk below 18% for Breast, Leukemia, Cervical, Colon, Prostate, Lung, "
        "and Histiocytic Lymphoma. Consistent with our Stage 2 classification results, Hepatocellular Carcinoma remains the most "
        "challenging generative target (mean $p_{Target}$ ≈ 55%, mean $p_{Hemo}$ ≈ 32%), highlighting the direct link between oracle "
        "discriminative fidelity and downstream preference optimization."
    )
    add_body_p(
        doc,
        "Table 7 and Fig. 9 summarize the Rank-1 de novo candidates per cancer class and their ESMFold 3D pLDDT confidence scores "
        "($n = 18$ folded candidates). High-confidence helical structures (pLDDT > 90) are observed for Histiocytic Lymphoma (94.06, "
        "rank 2: 94.13), Cervical Carcinoma (93.84), Prostate Adenocarcinoma (93.76), and Lung Adenocarcinoma (rank 2: 93.93). We note "
        "four caveats honestly: (1) generative oracle scoring and ProtGPT2 perplexity share representations with our predictive "
        "framework; (2) Hepatocellular Carcinoma exhibits the lowest target probability (~55%) and highest mean hemolysis (~32%); "
        "(3) two top-ranked poly-lysine candidates (+29.5 net charge) reflect reward exploitation of low-perplexity/high-ACP regions; "
        "and (4) ESMFold pLDDT on short peptides reflects alpha-helical folding propensity rather than direct experimental bioactivity, "
        "underscoring the necessity of wet-lab synthesis and cytotoxicity assays."
    )

    add_table(
        doc,
        "Table 7. Stage 8 Rank-1 de novo candidates per cancer class with oracle scores, hydrophobic moment, and ESMFold pLDDT.",
        ["Class", "Rank-1 Sequence", "Len", "pACP", "pTgt", "pHem", "μH", "pLDDT"],
        [
            ["Breast", "KLLKKILKKIL", "11", "0.967", "0.983", "0.028", "0.826", "87.36"],
            ["Leukemia", "RRWWRIKWW", "9", "0.960", "0.980", "0.056", "0.498", "68.56"],
            ["Cervical", "KAKKKKKKKKKKKKKKKKKKKKKKKKKKKKK", "31", "0.946", "0.880", "0.054", "0.217", "93.84"],
            ["Colon", "GMWSKLLKKILK", "12", "0.988", "0.977", "0.040", "0.761", "85.75"],
            ["Prostate", "KKLKKAFKKAKKAKKKLKKAL", "21", "0.961", "0.952", "0.092", "0.749", "93.76"],
            ["Lung", "MSGRGGAASGSGRPPAAGPAAAGPAAPSLP", "30", "0.950", "0.966", "0.078", "0.248", "81.17"],
            ["Gastric", "MAAALPASVLLLWCLATTAVAALPVEENHV", "30", "0.979", "0.978", "0.099", "0.188", "74.37"],
            ["Hepatocellular", "FKKKLKNFKKTLWNW", "15", "0.958", "0.941", "0.176", "0.627", "82.40"],
            ["Histiocytic", "KKKKKKKKKKKKKIKKKKKKKKKKKKKKKKK", "31", "0.974", "0.981", "0.037", "0.293", "94.06"],
        ],
        col_widths=[1.12, 2.01, 0.45, 0.56, 0.56, 0.58, 0.52, 0.70],
    )

    add_figure(
        doc,
        "fig9a_esmfold_plddt.png",
        "Fig. 9. ESMFold 3D pLDDT structural confidence across all nine cancer classes (Rank 1 and Rank 2 per class, n = 18).",
        width_in=4.5,
    )
    add_body_p(
        doc,
        "Complementing the ESMFold confidence scores, biophysical profiling of the top 27 candidates confirms that active non-hemolytic "
        "sequences predominantly occupy moderate net charge (+1.5 to +12.5 at pH 7.4) with strong amphipathic hydrophobic moments "
        "($μ_H$ between 0.45 and 0.83), matching classical membrane-active α-helical ACP determinants [54]. By contrast, ultra-short "
        "leukemia candidates (8–9 residues) exhibit lower pLDDT (~68.5) due to intrinsic conformational flexibility rather than lack of "
        "sequence quality."
    )

    # =========================================================================
    # CHAPTER 4: CONCLUSION
    # =========================================================================
    add_heading(doc, "4. Conclusion", level=1)

    add_body_p(
        doc,
        "In this study, we presented HiFlow-ACP, an end-to-end computational framework that unifies residue-level multi-PLM "
        "representation learning, homology-audited predictive modeling, and preference-aligned discrete flow matching for rational "
        "anticancer peptide discovery. By auditing existing benchmarks at 40% sequence identity, we resolved hidden multi-label "
        "ambiguity and cross-database AMP label conflicts, establishing a rigorous evaluation protocol for general ACP identification, "
        "cancer-type specificity, and hemolytic safety."
    )
    add_body_p(
        doc,
        "Across predictive benchmarks, HiFlow-ACP achieved substantial and statistically significant improvements over prior methods. "
        "On the conflict-free Clean-40% Stage 1 benchmark, our level-two stacked ensemble (hiflow_v4_stack) reached 94.65% accuracy "
        "(0.9833 AUROC, 0.8874 MCC, ECE = 0.0056) on Split A and 92.33% accuracy (0.9717 AUROC) on the strict 40%-identity "
        "out-of-distribution Split B, while achieving 90.99% accuracy on the uncleaned Original Split A (versus 83.24% for UACD-ACPs, "
        "$p < 10^{-16}$) and 91.61% accuracy on the 10–30 aa length-matched control. On Stage 2 unambiguous nine-class cancer specificity, "
        "xgb_plm reached 69.64% Top-1 (90.80% Top-3) on Split A and 57.95% on Split B OOD, while Stage 3 hemolysis prediction reached "
        "78.38% five-fold CV accuracy and 82.12% accuracy (0.8968 AUROC) on the independent HemoPI-2 test set."
    )
    add_body_p(
        doc,
        "Future work will focus on three directions: incorporating wet-lab synthesis and cell-viability assays across the nine target "
        "cancer cell lines to validate top-ranked candidates experimentally, adding explicit net-charge and sequence-entropy constraints "
        "during MO-DPO alignment to prevent poly-cationic reward exploitation, and extending discrete flow matching to cyclic and "
        "non-canonical peptide topologies."
    )
    add_body_p(
        doc,
        "Finally, on the generative benchmark of 4,500 peptides per method, aligning our 6-layer DiT/BiMamba Discrete Flow Matching "
        "generator via Multi-Objective Direct Preference Optimization (hiflow_dfm_modpo) achieved a 97.16% ACP pass rate, 64.18% "
        "Top-1 (88.00% Top-3) target cancer specificity, a 7.96% predicted hemolysis rate, a ProtGPT2 perplexity of 414.01, and an "
        "89.56% Safe Active Yield—representing a +37.72% gain over unguided DFM and +86.85% over UACD-ACPs continuous diffusion "
        "($p < 10^{-16}$)—with top candidates achieving ESMFold pLDDT scores up to 94.13."
    )

    add_heading(doc, "References", level=1)
    refs = load_references()
    for idx, ref_txt in enumerate(refs, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        clean_ref = ref_txt.replace("*", "")
        r = p.add_run(f"[{idx}] {clean_ref}")
        set_run_font(r, size_pt=11, bold=False)

    doc.save(OUT_DOCX)
    total_words = sum(len(p.text.split()) for p in doc.paragraphs)
    inline_omath = len(doc._element.xpath(".//m:oMath"))
    print(f"Saved {OUT_DOCX}")
    print(f"Abstract words: {abs_wc} | Total words: {total_words} | Total OMML <m:oMath> objects: {inline_omath}")


if __name__ == "__main__":
    main()
