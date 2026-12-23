"""Helpers for native Word content: styles, captions, tables, OMML equations, charts, shapes."""
import copy, io, re, subprocess, zipfile
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor as PRGB
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
from pptx.util import Pt as PPt

FONT = "Times New Roman"
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
      'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape" '
      'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"')
BLUE, ORANGE, AQUA, GREY = "257DE0", "F47230", "00B894", "8A8A8A"


def omml(latex_list):
    """Convert LaTeX snippets to OMML elements with pandoc."""
    if not latex_list:
        return {}
    md = "\n\n".join(f"${t}$" for t in latex_list)
    blob = subprocess.run(["pandoc", "-f", "markdown", "-t", "docx", "-o", "-"], input=md.encode(),
                          capture_output=True, check=True).stdout
    root = etree.fromstring(zipfile.ZipFile(io.BytesIO(blob)).read("word/document.xml"))
    order = {"dPr": ["begChr", "sepChr", "endChr", "grow", "shp", "ctrlPr"], "rPr": ["lit", "nor", "scr", "sty", "brk", "aln"]}
    for tag, seq in order.items():                      # pandoc emits some children out of schema order
        for e in root.iter(f"{{{M}}}{tag}"):
            e[:] = sorted(e, key=lambda x: seq.index(etree.QName(x).localname))
    got = list(root.iter(f"{{{M}}}oMath"))
    assert len(got) == len(latex_list)
    return dict(zip(latex_list, got))


class Doc:
    def __init__(self, title, author, width_cm=15.92):
        self.d = d = Document(); self.W = width_cm; self.nchart = self.nid = 0; self.math = {}
        s = d.sections[0]
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.54)
        cp = d.core_properties
        cp.title, cp.author, cp.last_modified_by, cp.comments, cp.keywords = title, author, author, "", ""
        def style(name, size, bold=False, italic=False, before=0, after=0, align=None, keep=False):
            st = d.styles[name]; st.font.name, st.font.size = FONT, Pt(size)
            st.font.bold, st.font.italic, st.font.color.rgb = bold, italic, RGBColor(0, 0, 0)
            rf = st.element.get_or_add_rPr().get_or_add_rFonts()
            for a in list(rf.attrib):
                if "Theme" in a: del rf.attrib[a]
            for a in ("ascii", "hAnsi", "eastAsia", "cs"): rf.set(qn(f"w:{a}"), FONT)
            p = st.paragraph_format; p.space_before, p.space_after, p.line_spacing = Pt(before), Pt(after), 1.0
            p.keep_with_next = keep
            if align is not None: p.alignment = align
        style("Normal", 11, after=6, align=AL.JUSTIFY)
        style("Title", 16, bold=True, after=8, align=AL.CENTER)
        pb = d.styles["Title"].element.pPr.find(qn("w:pBdr"))
        if pb is not None: d.styles["Title"].element.pPr.remove(pb)
        style("Heading 1", 13, bold=True, before=12, after=4, align=AL.LEFT, keep=True)
        style("Heading 2", 11, bold=True, before=8, after=3, align=AL.LEFT, keep=True)
        style("Caption", 10, before=4, after=4, align=AL.LEFT)
        f = s.footer.paragraphs[0]; f.alignment = AL.CENTER
        for t, x in (("begin", None), (None, "PAGE"), ("end", None)):
            r = f.add_run()
            if t: e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), t)
            else: e = OxmlElement("w:instrText"); e.text = x
            r._r.append(e)

    # text: **bold**, *italic*, $latex$
    def runs(self, p, text, size=None, bold=None):
        for t in re.split(r"(\$[^$]+\$|\*\*[^*]+\*\*|\*[^*]+\*)", text):
            if not t: continue
            if t[0] == "$":
                p._p.append(copy.deepcopy(self.math[t[1:-1]])); continue
            r = p.add_run(t.strip("*") if t[0] == "*" else t)
            if t.startswith("**"): r.bold = True
            elif t[0] == "*": r.italic = True
            if size: r.font.size = Pt(size)
            if bold: r.bold = True
        return p

    def load_math(self, texts):
        self.math = omml(sorted({m for t in texts for m in re.findall(r"\$([^$]+)\$", t)}))

    def p(self, text, style=None, align=None, after=None, indent=None, keep=False):
        p = self.runs(self.d.add_paragraph(style=style), text)
        if align is not None: p.alignment = align
        if after is not None: p.paragraph_format.space_after = Pt(after)
        if indent: p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(indent), Cm(-indent)
        if keep: p.paragraph_format.keep_with_next = True
        return p

    def h(self, text, level=1): return self.d.add_heading(text, level)

    def eq(self, latex, n):
        """Centred display equation with a right-aligned number, laid out with tab stops."""
        p = self.d.add_paragraph(); p.alignment = AL.LEFT
        t = p.paragraph_format.tab_stops
        from docx.enum.text import WD_TAB_ALIGNMENT as TA
        t.add_tab_stop(Cm(self.W / 2), TA.CENTER); t.add_tab_stop(Cm(self.W), TA.RIGHT)
        p.add_run("\t"); p._p.append(copy.deepcopy(self.math[latex])); p.add_run(f"\t({n})")
        return p

    def caption(self, text, table=False):
        lab, rest = text.split(". ", 1)
        p = self.d.add_paragraph(style="Caption"); r = p.add_run(lab + ". "); r.bold = True
        self.runs(p, rest)
        p.paragraph_format.keep_with_next = table
        p.paragraph_format.space_after = Pt(3 if table else 10)
        p.paragraph_format.space_before = Pt(8 if table else 3)
        return p

    def table(self, head, rows, widths, size=9, note=None, left=1, bold_rows=(), rules=()):
        """Three-line native table. `left` columns are left-aligned, the rest centred."""
        t = self.d.add_table(rows=0, cols=len(head)); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
        tot = sum(widths); widths = [w * self.W / tot for w in widths]
        for g, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths): g.set(qn("w:w"), str(int(w * 567)))
        def border(cell, **k):
            pr = cell._tc.get_or_add_tcPr(); b = OxmlElement("w:tcBorders")
            for side in ("top", "bottom"):
                if side in k:
                    e = OxmlElement(f"w:{side}")
                    for a, v in (("val", "single"), ("sz", str(k[side])), ("space", "0"), ("color", "000000")): e.set(qn(f"w:{a}"), v)
                    b.append(e)
            pr.append(b)
        allr = [head] + rows
        for i, row in enumerate(allr):
            R = t.add_row(); trp = R._tr.get_or_add_trPr(); trp.append(OxmlElement("w:cantSplit"))
            if i == 0: trp.append(OxmlElement("w:tblHeader"))
            for j, v in enumerate(row):
                c = R.cells[j]; c.width = Cm(widths[j]); p = c.paragraphs[0]
                rp = p._p.get_or_add_pPr(); m = OxmlElement("w:rPr"); z = OxmlElement("w:sz")   # empty cells keep the row height
                z.set(qn("w:val"), str(int(2 * size))); m.append(z); rp.append(m)
                self.runs(p, str(v), size, bold=(i == 0 or i - 1 in bold_rows) or None)
                p.alignment = AL.LEFT if j < left else AL.CENTER
                p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.keep_with_next = i < len(allr) - 1 or bool(note)
                k = {}
                if i == 0: k = dict(top=8, bottom=4)
                elif i - 1 in rules: k["top"] = 4
                if i == len(allr) - 1: k["bottom"] = 8
                if k: border(c, **k)
        p = self.d.add_paragraph(); p.paragraph_format.space_after = Pt(8)
        if note: self.runs(p, note, 9)
        else: p.paragraph_format.line_spacing = Pt(4)
        return t

    # native charts -------------------------------------------------------------------------
    def chart(self, specs, height=6.0):
        """Place one or two editable charts on a line. Each keeps its data in an embedded workbook."""
        p = self.d.add_paragraph(); p.alignment = AL.CENTER; p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(0)
        w = (self.W - 0.2 * (len(specs) - 1)) / len(specs)
        for s in specs:
            blob, xlsx = make_chart(w, height, **s)
            self.nchart += 1; k = self.nchart; pkg = self.d.part.package
            cp = Part(PackURI(f"/word/charts/chart{k}.xml"),
                      "application/vnd.openxmlformats-officedocument.drawingml.chart+xml", blob, pkg)
            xp = Part(PackURI(f"/word/embeddings/chart{k}.xlsx"),
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", xlsx, pkg)
            rid = cp.relate_to(xp, RT.PACKAGE)
            cp._blob = blob.replace(b"@@RID@@", rid.encode())
            rid = self.d.part.relate_to(cp, RT.CHART); self.nid += 1
            p.add_run()._r.append(parse_xml(
                f'<w:drawing {NS}><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{int(w*360000)}" cy="{int(height*360000)}"/>'
                f'<wp:docPr id="{100+self.nid}" name="Chart {k}" descr="{s["alt"]}"/><wp:cNvGraphicFramePr/>'
                f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:chart r:id="{rid}"/>'
                f'</a:graphicData></a:graphic></wp:inline></w:drawing>'))

    # native shapes -------------------------------------------------------------------------
    def drawing(self, shapes, w, h, alt):
        """Editable group of shapes. Coordinates in cm on a w x h canvas."""
        E = lambda v: int(round(v * 360000)); out = []
        for i, s in enumerate(shapes):
            k = s["k"]; self.nid += 1; idn = 100 + self.nid
            if k == "line":
                x0, y0, x1, y1 = s["at"]; fl = (' flipV="1"' if y1 < y0 else "") + (' flipH="1"' if x1 < x0 else "")
                end = '<a:tailEnd type="triangle" w="med" len="med"/>' if s.get("arrow") else ""
                dash = '<a:prstDash val="dash"/>' if s.get("dash") else ""
                out.append(f'<wps:wsp><wps:cNvPr id="{idn}" name="Line {i}"/><wps:cNvCnPr/><wps:spPr><a:xfrm{fl}><a:off x="{E(min(x0,x1))}" y="{E(min(y0,y1))}"/>'
                           f'<a:ext cx="{E(abs(x1-x0))}" cy="{E(abs(y1-y0))}"/></a:xfrm><a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
                           f'<a:ln w="{s.get("w",9525)}"><a:solidFill><a:srgbClr val="{s.get("c","404040")}"/></a:solidFill>{dash}{end}</a:ln></wps:spPr><wps:bodyPr/></wps:wsp>')
                continue
            x, y, bw, bh = s["at"]; geom = {"box": "roundRect", "rect": "rect", "dot": "ellipse", "text": "rect"}[k]
            fill = f'<a:solidFill><a:srgbClr val="{s["fill"]}"/></a:solidFill>' if s.get("fill") else "<a:noFill/>"
            ln = "<a:ln><a:noFill/></a:ln>" if k == "text" or s.get("noline") else f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{s.get("c","404040")}"/></a:solidFill></a:ln>'
            av = '<a:avLst><a:gd name="adj" fmla="val 8000"/></a:avLst>' if k == "box" else "<a:avLst/>"
            paras = ""
            for q, line in enumerate(s.get("t", [])):
                b = "<w:b/>" if (q == 0 and s.get("b", k == "box")) else ""; z = int(2 * s.get("size", 8.5))
                paras += (f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="{s.get("al","center")}"/></w:pPr>'
                          f'<w:r><w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:cs="{FONT}"/>{b}<w:sz w:val="{z}"/></w:rPr><w:t xml:space="preserve">{line}</w:t></w:r></w:p>')
            tx = f"<wps:txbx><w:txbxContent>{paras}</w:txbxContent></wps:txbx>" if paras else ""
            out.append(f'<wps:wsp><wps:cNvPr id="{idn}" name="Shape {i}"/><wps:cNvSpPr/><wps:spPr><a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(bw)}" cy="{E(bh)}"/></a:xfrm>'
                       f'<a:prstGeom prst="{geom}">{av}</a:prstGeom>{fill}{ln}</wps:spPr>{tx}<wps:bodyPr lIns="36000" tIns="18000" rIns="36000" bIns="18000" anchor="ctr"/></wps:wsp>')
        self.nid += 1
        p = self.d.add_paragraph(); p.alignment = AL.CENTER; p.paragraph_format.keep_with_next = True; p.paragraph_format.space_after = Pt(0)
        p.add_run()._r.append(parse_xml(
            f'<w:drawing {NS}><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{E(w)}" cy="{E(h)}"/><wp:docPr id="{100+self.nid}" name="Diagram {self.nid}" descr="{alt}"/>'
            f'<wp:cNvGraphicFramePr/><a:graphic><a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"><wpg:wgp><wpg:cNvGrpSpPr/>'
            f'<wpg:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{E(w)}" cy="{E(h)}"/><a:chOff x="0" y="0"/><a:chExt cx="{E(w)}" cy="{E(h)}"/></a:xfrm></wpg:grpSpPr>'
            f'{"".join(out)}</wpg:wgp></a:graphicData></a:graphic></wp:inline></w:drawing>'))

    def save(self, path):
        z = self.d.settings.element.find(qn("w:zoom"))
        if z is not None: z.set(qn("w:percent"), "100")
        self.d.save(path)


def make_chart(w, h, kind, cats, series, ytitle, xtitle=None, title=None, ymin=None, ymax=None, step=None,
               fmt="0.00", target=None, errors=None, alt="", label_every=1, legend=True, labels=False):
    """series: list of (name, values, hex colour). errors: {name: values}. target: (name, value) reference line."""
    prs = Presentation(); sl = prs.slides.add_slide(prs.slide_layouts[6])
    cd = CategoryChartData(number_format=fmt); cd.categories = cats
    ser = list(series) + ([(target[0], [target[1]] * len(cats), "404040")] if target else [])
    for n, v, _ in ser: cd.add_series(n, [None if x != x else float(x) for x in v])
    typ = XL_CHART_TYPE.COLUMN_CLUSTERED if kind == "bar" else XL_CHART_TYPE.LINE_MARKERS
    from pptx.util import Cm as PCm
    ch = sl.shapes.add_chart(typ, 0, 0, PCm(w), PCm(h), cd).chart
    ch.font.name, ch.font.size, ch.font.color.rgb = FONT, PPt(9), PRGB.from_string("191919")
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title; r = ch.chart_title.text_frame.paragraphs[0].runs[0].font
        r.size, r.bold, r.name = PPt(9), True, FONT; ch.chart_title.include_in_layout = False
    ch.has_legend = legend
    if legend: ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
    va, ca = ch.value_axis, ch.category_axis
    if ymin is not None: va.minimum_scale = ymin
    if ymax is not None: va.maximum_scale = ymax
    if step: va.major_unit = step
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = fmt, False
    va.major_gridlines.format.line.color.rgb = PRGB.from_string("DDDDDD"); va.major_gridlines.format.line.width = PPt(0.5)
    va.format.line.fill.background(); ca.format.line.color.rgb = PRGB.from_string("8A8A8A")
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    for ax, t in ((va, ytitle), (ca, xtitle)):
        if t:
            ax.has_title = True; ax.axis_title.text_frame.text = t; f = ax.axis_title.text_frame.paragraphs[0].runs[0].font
            f.size, f.bold, f.name = PPt(9), False, FONT
    marks = [XL_MARKER_STYLE.CIRCLE, XL_MARKER_STYLE.SQUARE, XL_MARKER_STYLE.TRIANGLE, XL_MARKER_STYLE.DIAMOND]
    pl = ch.plots[0]
    if kind == "bar":
        pl.gap_width, pl.overlap = 60, -8
        if labels:
            pl.has_data_labels = True; pl.data_labels.number_format, pl.data_labels.number_format_is_linked = fmt, False
            pl.data_labels.number_format = "0.000"; pl.data_labels.font.size = PPt(8)
            from pptx.enum.chart import XL_LABEL_POSITION as LP
            pl.data_labels.position = LP.OUTSIDE_END
    for i, (s, (n, v, c)) in enumerate(zip(pl.series, ser)):
        if kind == "bar":
            s.format.fill.solid(); s.format.fill.fore_color.rgb = PRGB.from_string(c)
        else:
            s.smooth = False; s.format.line.color.rgb = PRGB.from_string(c)
            ref = target and n == target[0]
            s.format.line.width = PPt(1 if ref else 1.75)
            if ref:
                from pptx.enum.dml import MSO_LINE
                s.format.line.dash_style = MSO_LINE.DASH; s.marker.style = XL_MARKER_STYLE.NONE
            else:
                s.marker.style, s.marker.size = marks[i % 4], 6 if len(cats) <= 12 else 4
                s.marker.format.fill.solid(); s.marker.format.fill.fore_color.rgb = PRGB.from_string(c)
                s.marker.format.line.color.rgb = PRGB.from_string("FFFFFF")
        if errors and n in errors:
            pts = lambda t: f'<c:{t}><c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{len(cats)}"/>' + "".join(
                f'<c:pt idx="{k}"><c:v>{e}</c:v></c:pt>' for k, e in enumerate(errors[n])) + f"</c:numLit></c:{t}>"
            eb = etree.fromstring(f'<c:errBars {NS}><c:errBarType val="both"/><c:errValType val="cust"/><c:noEndCap val="0"/>{pts("plus")}{pts("minus")}'
                                  f'<c:spPr><a:ln w="9525"><a:solidFill><a:srgbClr val="404040"/></a:solidFill></a:ln></c:spPr></c:errBars>')
            s._element.find(qn("c:cat")).addprevious(eb)
    if label_every > 1:
        e = OxmlElement("c:tickLblSkip"); e.set("val", str(label_every))
        ca._element.find(qn("c:noMultiLvlLbl")).addprevious(e)
    part = ch.part; xlsx = part.chart_workbook.xlsx_part.blob; root = copy.deepcopy(part._element)
    root.find(qn("c:chart")).addnext(etree.fromstring(
        f'<c:spPr {NS}><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:ln><a:noFill/></a:ln></c:spPr>'))
    ext = root.find(qn("c:externalData")); ext.set(qn("r:id"), "@@RID@@")
    for e in root.iter(qn("c:axId"), qn("c:crossAx")):
        e.set("val", e.get("val").lstrip("-"))
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True), xlsx
