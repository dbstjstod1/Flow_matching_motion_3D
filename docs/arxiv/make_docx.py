"""Build editable Word from canonical main.tex, with current figures and automatic numbering.

Run with the flow_matching Python (python-docx) and installed Pandoc. Intermediate files
live in word_build/. The canonical TeX/PDF are never changed; Word aliases are synchronized.
"""
import re
import subprocess
import sys
import os
import json
import hashlib
from pathlib import Path
import shutil

PANDOC = os.environ.get("PANDOC") or shutil.which("pandoc") or str(
    Path.home() / "anaconda3/envs/texbuild/bin/pandoc"
)


HERE = Path(__file__).resolve().parent
WORK = HERE / "word_build"


def numbering(source):
    """Resolve labels from the current document order, including alias labels."""
    refs, headings, section, subsection = {}, {}, 0, 0
    counters = dict(figure=0, table=0, equation=0, algorithm=0)
    stack = []
    current = ""
    romans = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
    pattern = (r"\\(section|subsection)\{([^}]+)\}"
               r"|\\(begin|end)\{(figure|table|equation|algorithm)\}"
               r"|\\label\{([^}]+)\}")
    for match in re.finditer(pattern, source):
        level, title, action, env, label = match.groups()
        if level:
            if level == "section":
                section += 1
                subsection = 0
                current = romans[section]
                headings[title] = current + "."
            else:
                subsection += 1
                letter = chr(64 + subsection)
                current = romans[section] + "." + letter
                headings[title] = letter + "."
        elif action == "begin":
            counters[env] += 1
            stack.append((env, str(counters[env])))
        elif action == "end":
            assert stack.pop()[0] == env
        else:
            assert label not in refs, f"Duplicate label: {label}"
            refs[label] = stack[-1][1] if stack else current
    assert not stack
    return refs, headings, counters


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    src = (HERE / "main.tex").read_text()
    # Drop TeX comments before deriving labels or handing the source to Pandoc.
    src = re.sub(r"(?<!\\)%[^\n]*", "", src)
    REF, SECNUM, counts = numbering(src)
    WORK.mkdir(exist_ok=True)
    os.chdir(WORK)
    assets = re.findall(r"\\includegraphics\[width=([^\]]+)\]\{([^}]+)\}", src)
    before = {name: digest(HERE / name) for _, name in assets}
    before["main.tex"] = digest(HERE / "main.tex")
    before["main.pdf"] = digest(HERE / "main.pdf")
    for _, name in assets:
        subprocess.run(["pdftoppm", "-singlefile", "-r", "300", "-png",
                        str(HERE / name), str(WORK / Path(name).stem)], check=True)


    # ---- cite map from thebibliography order
    keys = re.findall(r"\\bibitem\{(\w+)\}", src)
    cite_no = {k: i + 1 for i, k in enumerate(keys)}

    def cite(m):
        nums = [str(cite_no[k.strip()]) for k in m.group(1).split(",")]
        return " [" + ",".join(nums) + "]"

    body = src
    body = re.sub(r"~?\\cite\{([^}]+)\}", cite, body)

    def ref(m):
        k = m.group(1)
        assert k in REF, f"\\ref{{{k}}} missing from REF map -- update make_docx.py"
        return REF[k]

    body = re.sub(r"\\ref\{([^}]+)\}", ref, body)
    body = re.sub(r"\\eqref\{([^}]+)\}", lambda m: "(" + ref(m) + ")", body)
    body = body.replace(".pdf}", ".png}")
    # `$^\circ$` (empty-base superscript) renders as a placeholder box in Word; use the
    # plain degree character in text positions.
    body = body.replace("$^\\circ$", "\u00b0")
    body = body.replace("I$^2$SB", "I\\textsuperscript{2}SB")
    # Preserve multiline equations without Word/LibreOffice's alignment-marker artifact.
    body = re.sub(
        r"\\begin\{aligned\}(.*?)\\end\{aligned\}",
        lambda m: r"\begin{gathered}" + m.group(1).replace("&", "") + r"\end{gathered}",
        body, flags=re.S,
    )

    # Number the captions ("Table N: ...", "Figure N: ...") in document order -- pandoc's
    # docx writer emits the caption text alone, while the body cites them by number.
    counters = {"table": 0, "figure": 0}
    pieces, pos = [], 0
    for m in re.finditer(r"\\begin\{(table|figure)\}.*?\\end\{\1\}", body, re.S):
        env = m.group(1)
        counters[env] += 1
        label = ("Table" if env == "table" else "Figure") + f" {counters[env]}: "
        chunk = m.group(0).replace("\\caption{", "\\caption{\\textbf{" + label.rstrip() + "} ", 1)
        pieces.append(body[pos:m.start()])
        pieces.append(chunk)
        pos = m.end()
    pieces.append(body[pos:])
    body = "".join(pieces)

    # ---- algorithm floats -> a bold "Algorithm N" line + a one-column table (pandoc has no
    # algorithmic support; a table keeps the math and the line structure in Word)
    def algo(m):
        block = m.group(0)
        cap = re.search(r"\\caption\{(.*?)\}", block).group(1)
        body_ = re.search(r"\\begin\{algorithmic\}(?:\[\d\])?(.*?)\\end\{algorithmic\}",
                          block, re.S).group(1)
        rows, depth, n = [], 0, 0
        for ln in body_.strip().splitlines():
            ln = ln.strip()
            if not ln:
                continue
            ln = re.sub(r"\\Comment\{(.*?)\}$", r"  \\textit{(\1)}", ln)
            ln = ln.replace(",\\quad", ",\u2002").replace("\\quad", "\u2002")
            if ln.startswith("\\Require"):
                txt = "\\textbf{Input:} " + ln[len("\\Require"):].strip()
            elif ln.startswith("\\EndFor"):
                depth -= 1; txt = "\\textbf{end for}"
            elif ln.startswith("\\For"):
                cond = re.match(r"\\For\{(.*)\}$", ln).group(1)
                txt = "\\textbf{for} " + cond + " \\textbf{do}"
            elif ln.startswith("\\State \\Return"):
                txt = "\\textbf{return} " + ln[len("\\State \\Return"):].strip()
            elif ln.startswith("\\State"):
                txt = ln[len("\\State"):].strip()
            else:
                txt = ln
            if ln.startswith("\\Require"):
                rows.append(txt + " \\\\")
                continue
            n += 1
            rows.append(f"{n}: " + "\u2003" * depth + txt + " \\\\")
            if ln.startswith("\\For"):
                depth += 1
        head = f"\\textbf{{Algorithm 1: {cap}}}\n\n"
        return head + "\\begin{tabular}{l}\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n"

    body = re.sub(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", algo, body, flags=re.S)

    # ---- title block -> plain paragraphs (pandoc drops \maketitle content otherwise)
    title = re.search(r"\\title\{\\bfseries\s*(.*?)\}\n", body, re.S).group(1)
    title = " ".join(title.split())
    body = re.sub(r"\\title\{.*?\n\n", "", body, flags=re.S)
    body = re.sub(r"\\author\{.*?\}\}\n", "", body, flags=re.S)
    body = body.replace("\\date{}", "")
    author_block = (
        "\\begin{center}{\\Large \\textbf{" + title + "}}\\\\[10pt]\n"
        "Sungho Yun and Seungryong Cho\\\\\n"
        "Department of Nuclear and Quantum Engineering,\\\\\n"
        "Korea Advanced Institute of Science and Technology (KAIST), "
        "Daejeon 34141, South Korea\\end{center}\n\n"
        "\\textbf{Abstract}\n"
    )
    body = body.replace("\\maketitle\n", author_block)
    body = body.replace("\\begin{abstract}\n\\noindent\n", "")
    body = body.replace("\\end{abstract}\n", "")

    # ---- literal section numbers (pandoc numbering would restart per style)
    def sec(m):
        name = m.group(2)
        num = SECNUM.get(name, "")
        return f"\\{m.group(1)}{{{num} {name}}}" if num else m.group(0)

    body = re.sub(r"\\(section|subsection)\*?\{([^}]*)\}", sec, body)
    body = re.sub(r"\\label\{[^}]*\}", "", body)

    # ---- bibliography -> plain numbered paragraphs
    bib = re.search(r"\\begin\{thebibliography\}.*\\end\{thebibliography\}", body, re.S)
    items = re.split(r"\\bibitem\{\w+\}", bib.group(0))[1:]
    out = ["\\section*{References}"]
    for i, it in enumerate(items, 1):
        it = it.replace("\\end{thebibliography}", "").strip()
        it = " ".join(it.split())
        out.append(f"[{i}] {it}\n")
    body = body.replace(bib.group(0), "\n\n".join(out))

    open("_docx.tex", "w").write(body)
    subprocess.run([PANDOC, "_docx.tex", "-o", "main_raw.docx",
                    "--resource-path=."], check=True)

    # ---- python-docx post-pass ---------------------------------------------------------
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor

    doc = Document("main_raw.docx")
    for s in doc.sections:
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.top_margin = s.bottom_margin = Inches(1)
        s.left_margin = s.right_margin = Inches(1)

    for st in doc.styles:
        if st.type is not None and getattr(st, "font", None) is not None:
            try:
                st.font.name = "Times New Roman"
            except Exception:
                pass
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.0
    normal.paragraph_format.space_after = Pt(5)
    title_paragraph = doc.paragraphs[0]
    title_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_paragraph.paragraph_format.space_after = Pt(12)
    title_paragraph.paragraph_format.keep_with_next = True
    for run in title_paragraph.runs:
        run.font.size = Pt(16 if run.text == title else 10)
    for st in doc.styles:
        if st.name and st.name.startswith("Heading"):
            st.font.color.rgb = RGBColor(0, 0, 0)
            st.font.name = "Times New Roman"

    # Tables: real grid (the pandoc->Word collapse trap), fixed layout, centred data cells.
    page_in = 6.5
    for tbl in doc.tables:
        ncol = len(tbl.rows[0].cells)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tblPr = tbl._tbl.tblPr
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        tblPr.append(layout)
        for g in tbl._tbl.findall(qn("w:tblGrid")):
            tbl._tbl.remove(g)
        grid = OxmlElement("w:tblGrid")
        first = page_in if ncol == 1 else page_in * (0.48 if ncol == 4 else 0.25 if ncol == 7 else 0.34)
        rest = (page_in - first) / max(ncol - 1, 1)
        for j in range(ncol):
            gc = OxmlElement("w:gridCol")
            w = first if j == 0 else rest
            gc.set(qn("w:w"), str(int(w * 1440)))
            grid.append(gc)
        tbl._tbl.insert(list(tbl._tbl).index(tblPr) + 1, grid)
        tbl.autofit = False
        for row_index, r in enumerate(tbl.rows):
            row_properties = r._tr.get_or_add_trPr()
            if row_properties.find(qn("w:cantSplit")) is None:
                row_properties.append(OxmlElement("w:cantSplit"))
            for j, c in enumerate(r.cells):
                c.width = Inches(first if j == 0 else rest)
                for p in c.paragraphs:
                    # Keep each compact manuscript table together across page breaks.
                    p.paragraph_format.keep_with_next = row_index < len(tbl.rows) - 1
                    p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.space_before = Pt(2)
                    p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if j == 0
                                   else WD_ALIGN_PARAGRAPH.CENTER)
                    for run in p.runs:
                        run.font.size = Pt(10)
                        run.font.name = "Times New Roman"

    # Keep each embedded figure with its caption and size it to the LaTeX width.
    assert len(doc.inline_shapes) == len(assets)
    for shape, (width, _) in zip(doc.inline_shapes, assets):
        factor = float(width.replace("\\textwidth", "") or 1)
        ratio = shape.height / shape.width
        shape.width = Inches(6.5 * factor)
        shape.height = int(shape.width * ratio)
    for p in doc.paragraphs:
        drawing = bool(p._p.xpath(".//w:drawing"))
        if drawing:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
        elif re.match(r"^(Table|Algorithm) \d+:", p.text):
            p.paragraph_format.keep_with_next = True
        elif re.match(r"^Figure \d+:", p.text):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.keep_together = True
            p.paragraph_format.space_after = Pt(8)
        if re.match(r"^(Table|Figure|Algorithm) \d+:", p.text):
            for run in p.runs:
                run.font.size = Pt(10)

    # Keep equation content editable (native OMML), with literal right-side numbers.
    from docx.enum.text import WD_TAB_ALIGNMENT
    equations = [p for p in doc.paragraphs if p._p.xpath("./m:oMathPara")]
    assert len(equations) == counts["equation"], len(equations)
    for number, p in enumerate(equations, 1):
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.tab_stops.add_tab_stop(Inches(3.1), WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
        p.paragraph_format.keep_together = True
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(5)
        para = p._p.xpath("./m:oMathPara")[0]
        math = para.find(qn("m:oMath"))
        position = list(p._p).index(para)
        p._p.remove(para)
        p._p.insert(position, math)
        leading = OxmlElement("w:r")
        leading.append(OxmlElement("w:tab"))
        p._p.insert(position, leading)
        p.add_run("\t(" + str(number) + ")")

    # Page numbers in the Word footer.
    for section in doc.sections:
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        footer._p.append(field)

    # Headings: run-level Times overrides the theme's sans headings font; black, bold.
    hsize = {"Heading 1": 14, "Heading 2": 12.5, "Heading 3": 12}
    for p in doc.paragraphs:
        if p.style.name in hsize:
            for run in p.runs:
                run.font.name = "Times New Roman"
                run.font.size = Pt(hsize[p.style.name])
                run.font.bold = True
                run.font.color.rgb = RGBColor(0, 0, 0)
                rpr = run._element.get_or_add_rPr()
                rf = rpr.find(qn("w:rFonts"))
                if rf is None:
                    rf = OxmlElement("w:rFonts")
                    rpr.append(rf)
                for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                    rf.set(qn(attr), "Times New Roman")

    target = WORK / "main.docx"
    doc.save(target)
    check = Document(target)
    text = "\n".join(p.text for p in check.paragraphs)
    assert len(check.tables) == counts["table"] + counts["algorithm"]
    assert len(check.inline_shapes) == counts["figure"]
    assert "Appendix" not in text and "Denoised-prediction diagnostic" not in text
    for kind in ("Table", "Figure"):
        assert len(re.findall(r"^" + kind + r" \d+:", text, re.M)) == counts[kind.lower()]
    assert not re.search(r"\\(?:ref|cite|label)\{|\?\?", text)
    # Styling must preserve every text run and native equation from Pandoc's conversion.
    raw = Document("main_raw.docx")
    raw_text = "".join(raw._element.xpath(".//w:t/text()"))
    final_text = "".join(check._element.xpath(".//w:t/text()"))
    for number in range(1, counts["equation"] + 1):
        final_text = final_text.replace("(" + str(number) + ")", "", 1)
    assert raw_text == final_text, "Post-processing altered manuscript text"
    from lxml import etree
    assert [etree.tostring(m) for m in raw._element.xpath(".//m:oMath")] == [
        etree.tostring(m) for m in check._element.xpath(".//m:oMath")
    ], "Post-processing altered native equations"
    from zipfile import ZipFile
    with ZipFile(target) as archive:
        embedded = {hashlib.sha256(archive.read(n)).hexdigest()
                    for n in archive.namelist() if n.startswith("word/media/")}
    assert embedded == {digest(WORK / (Path(name).stem + ".png")) for _, name in assets}
    assert all(digest(HERE / name) == value for name, value in before.items())
    metadata = dict(source_sha256=before, references=REF, headings=SECNUM, counts=counts,
                    native_math_count=len(check._element.xpath(".//m:oMath")),
                    bibliography_count=len(keys), content_preserved=True,
                    current_figure_images_verified=True,
                    docx_sha256=digest(target))
    (WORK / "validation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for path in (HERE / "main.docx",
                 HERE / "codex_review/arxiv_by_codex/main_by_codex.docx",
                 HERE / "codex_review/arxiv_by_codex/restructured_draft_20260910/main_restructured.docx"):
        shutil.copy2(target, path)
    print("Built docs/arxiv/main.docx and synchronized both Word aliases.")


if __name__ == "__main__":
    sys.exit(main())
