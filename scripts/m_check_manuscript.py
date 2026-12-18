"""
m_check_manuscript.py  --  quality-control checks of the manuscript and its supplement
=====================================================================================
Run AFTER building papers/ms_manuscript.pdf and papers/ms_supplement.pdf (pdflatex,
bibtex, pdflatex x2, for the supplement first and then the manuscript, twice).  The
checks follow the project's manuscript guidelines and the Royal Society's author
guidelines (abstract at most 200 words, 3-10 keywords, British English, every figure
and table cited and explained, references with DOIs, no "data on request").

Checks (stop with a clear error on failure; warnings are printed but do not stop)
  Q1 both PDFs exist and are newer than their .tex sources;
  Q2 no unresolved reference or citation in either PDF ("??" or "[?]");
  Q3 the abstract has at most 200 words and contains no citation;
  Q4 there are 3-10 keywords;
  Q5 every figure and table label in the manuscript is referred to in the text;
  Q6 every reference cited has a DOI, except the FluNet data record (a web resource);
  Q7 no forbidden phrase: "available on request", "upon request", "not read in full";
  Q8 every \\input table file and every \\includegraphics file exists;
  Q11 the whole manuscript, references and table cells included, has at most 8000 words;
  Q10 theorem, proposition and corollary numbers agree between manuscript and supplement;
  Q9 the media summary (papers/ms_media_summary.txt) has at most 100 words, and the
     cover letter (papers/ms_cover_letter.pdf) is built and up to date;
  W1 (warning) placeholders still to be completed by the author are listed;
  W2 (warning) American spellings are listed (the journal uses British English);
  W3 (warning) hard-coded decimal numbers in the manuscript text are listed for review
     (numbers should come from the macro files written by scripts).
Also prints the main-text word count (abstract to conclusion, from the PDF text).
Run from the project root:  python scripts/m_check_manuscript.py
"""
import os
import re
import sys
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAP = os.path.join(ROOT, "papers")
DOCS = ["ms_manuscript", "ms_supplement"]


def pdftext(name):
    """Text of a PDF: pdftotext if installed, else pypdfium2 or pypdf if importable."""
    pdf = os.path.join(PAP, name + ".pdf")
    if shutil.which("pdftotext"):
        # encoding="utf-8": pdftotext writes UTF-8; without this, Windows decodes with cp1252 and fails
        out = subprocess.run(["pdftotext", "-enc", "UTF-8", "-layout", pdf, "-"], capture_output=True,
                             text=True, encoding="utf-8", errors="replace")
        if out.returncode != 0 or not out.stdout:
            sys.exit(f"STOP: pdftotext could not read {name}.pdf: {out.stderr.strip()[:200]}")
        return out.stdout
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(pdf)
        return "\n".join(doc[i].get_textpage().get_text_range() for i in range(len(doc)))
    except ImportError:
        pass
    try:
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(pdf).pages)
    except ImportError:
        sys.exit("STOP: need pdftotext, pypdfium2 or pypdf to read the PDFs (pip install pypdf)")


src = {d: open(os.path.join(PAP, d + ".tex"), encoding="utf-8").read() for d in DOCS}
src_nc = {d: re.sub(r"(?<!\\)%.*", "", s) for d, s in src.items()}          # without comments

# Q1
for d in DOCS:
    pdf, tex = os.path.join(PAP, d + ".pdf"), os.path.join(PAP, d + ".tex")
    if not os.path.isfile(pdf) or os.path.getmtime(pdf) < os.path.getmtime(tex):
        sys.exit(f"STOP Q1: {d}.pdf is missing or older than {d}.tex; build it first")
txt = {d: pdftext(d) for d in DOCS}
print("Q1 passed: both PDFs are built and up to date")

# Q2
for d in DOCS:
    if "??" in txt[d] or "[?]" in txt[d]:
        sys.exit(f"STOP Q2: unresolved reference or citation in {d}.pdf")
print("Q2 passed: no unresolved references or citations")

# Q3
abs_src = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", src_nc["ms_manuscript"], re.S).group(1)
if "\\cite" in abs_src:
    sys.exit("STOP Q3: the abstract contains a citation")
m = re.search(r"Abstract\s*(.*?)\s*Keywords", txt["ms_manuscript"], re.S)
# a word broken at a line end is "regress-" + newline + indentation + "ing" in layout mode: join it
abstract_words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-]*", re.sub(r"-\n\s*", "", m.group(1))))
if abstract_words > 200:
    sys.exit(f"STOP Q3: abstract has {abstract_words} words (limit 200)")
print(f"Q3 passed: abstract has {abstract_words} words (limit 200), no citations")

# Q4
kw = re.search(r"\\textbf\{Keywords:\}(.*?)\n\n", src_nc["ms_manuscript"], re.S).group(1)
n_kw = len([k for k in kw.split(";") if k.strip()])
if not 3 <= n_kw <= 10:
    sys.exit(f"STOP Q4: {n_kw} keywords (need 3-10)")
print(f"Q4 passed: {n_kw} keywords")

# Q5
ms = src_nc["ms_manuscript"]
for lab in re.findall(r"\\label\{((?:fig|tab):[^}]+)\}", ms):
    if len(re.findall(r"\\ref\{" + re.escape(lab) + r"\}", ms)) < 1:
        sys.exit(f"STOP Q5: {lab} is never referred to in the text")
print("Q5 passed: every figure and table of the manuscript is referred to in the text")

# Q6
bib = open(os.path.join(PAP, "ms_references.bib"), encoding="utf-8").read()
entries = {k: body for k, body in re.findall(r"@\w+\{(\w+),(.*?)\}\s*(?=@|\Z)", bib, re.S)}
cited = set()
for d in DOCS:
    for grp in re.findall(r"\\cite[pt]?\{([^}]+)\}", src_nc[d]):
        cited |= {c.strip() for c in grp.split(",")}
missing = sorted(c for c in cited if c not in entries)
if missing:
    sys.exit(f"STOP Q6: cited but not in the bibliography: {missing}")
nodoi = sorted(c for c in cited if "doi" not in entries[c].lower() and c != "FluNet")
if nodoi:
    sys.exit(f"STOP Q6: cited without a DOI: {nodoi}")
print(f"Q6 passed: {len(cited)} references cited, all with DOIs except the FluNet web resource")

# Q7
for d in DOCS:
    for bad in ["available on request", "upon request", "not read in full"]:
        if bad in src_nc[d].lower():
            sys.exit(f"STOP Q7: '{bad}' appears in {d}.tex")
if "not read in full" in bib.lower():
    sys.exit("STOP Q7: 'not read in full' appears in the bibliography")
print("Q7 passed: no forbidden phrases")

# Q8
for d in DOCS:
    for f in re.findall(r"\\input\{(tables/[^}]+)\}", src_nc[d]):
        if not os.path.isfile(os.path.join(PAP, f if f.endswith(".tex") else f + ".tex")):
            sys.exit(f"STOP Q8: {d} inputs a missing table file {f}")
    for f in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", src_nc[d]):
        if not os.path.isfile(os.path.join(ROOT, "images", f)):
            sys.exit(f"STOP Q8: {d} includes a missing image {f}")
print("Q8 passed: every table and figure file exists")

# Q9 -- the media summary and cover letter are submission files kept privately; a public copy
# of the repository does not have them, so the check runs only where they are present
_media_path = os.path.join(PAP, "ms_media_summary.txt")
cl_pdf, cl_tex = os.path.join(PAP, "ms_cover_letter.pdf"), os.path.join(PAP, "ms_cover_letter.tex")
if os.path.isfile(_media_path) and os.path.isfile(cl_tex):
    media = open(_media_path, encoding="utf-8").read()
    n_media = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", media))
    if n_media > 100:
        sys.exit(f"STOP Q9: media summary has {n_media} words (limit 100)")
    if not os.path.isfile(cl_pdf) or os.path.getmtime(cl_pdf) < os.path.getmtime(cl_tex):
        sys.exit("STOP Q9: ms_cover_letter.pdf is missing or older than its .tex; build it first")
    _cl_log = os.path.join(PAP, "ms_cover_letter.log")
    if os.path.exists(_cl_log) and re.search(r"^! ", open(_cl_log, encoding="utf-8", errors="ignore").read(), re.M):
        sys.exit("STOP Q9: the cover letter's last build reported a LaTeX error (see ms_cover_letter.log)")
    print(f"Q9 passed: media summary has {n_media} words (limit 100); cover letter built")
else:
    print("Q9 skipped: media summary and cover letter are not in this copy (kept privately)")

# W1
for d in DOCS + (["ms_cover_letter"] if os.path.isfile(cl_tex) else []):
    if d not in src_nc:
        src_nc[d] = re.sub(r"(?<!\\)%.*", "", open(os.path.join(PAP, d + ".tex"), encoding="utf-8").read())
    for ph in re.findall(r"\[(?:To be|to be|Suggested|date of)[^\]]*\]", src_nc[d]):
        print(f"W1 placeholder in {d}: {ph[:90]}{'...' if len(ph) > 90 else ''}")

# W2
us = r"(?<!\\)\b(analyz\w*|modeling|modeled|color\w*|behavior\w*|center\w*|favor\w*|labeled|neighbor\w*|catalog|defense|fulfill)\b"
for d in DOCS:
    hits = sorted(set(re.findall(us, re.sub(r"\\(?:cite|ref|label|url|input|includegraphics)\{[^}]*\}", "", src_nc[d]), re.I)))
    if hits:
        print(f"W2 American spellings in {d}: {hits}")

# W3
body = ms.split("\\begin{document}")[1]
body = re.sub(r"\\(?:cite|ref|label|url|input|includegraphics|eqref)\{[^}]*\}", "", body)
body = re.sub(r"\$[^$]*\$", "", body)                                   # maths: model constants
for num in sorted(set(re.findall(r"(?<![\w.])\d+\.\d+", body))):
    print(f"W3 hard-coded number in manuscript text: {num}")

words = len(re.findall(r"[A-Za-z]+", re.split(r"\n\s*Ethics\s*\n", txt["ms_manuscript"])[0]))
print(f"main text (title to conclusion) about {words} words")
# Q11 whole-article length.  J R Soc Interface research articles: 2500-8000 words including the
#     cover page, references and acknowledgements, "strictly enforced" (journal instructions as
#     copied in 2022; confirm on the journal's site before submission).  Counted here on the whole
#     PDF, table cells included, which over-counts slightly.
all_words = len(re.findall(r"[A-Za-z0-9]+(?:[.'-][A-Za-z0-9]+)*", txt["ms_manuscript"]))
if all_words > 8000:
    sys.exit(f"STOP Q11: the whole manuscript has about {all_words} words (limit 8000)")
print(f"Q11 passed: whole manuscript about {all_words} words, table cells included (limit 8000)")
# Q10 every theorem, proposition and corollary has the same number in the manuscript and the
#     supplement, so that "Proposition 3" means the same result in both documents
def numbered(aux):
    out = {}
    for m in re.finditer(r"\\newlabel\{((?:thm|prop|cor):[^}]+)\}\{\{(\d+)\}", open(aux, encoding="utf-8", errors="replace").read()):
        out[m.group(1).replace(":s-", ":")] = m.group(2)
    return out
NM = numbered(os.path.join(PAP, "ms_manuscript.aux"))
NS = numbered(os.path.join(PAP, "ms_supplement.aux"))
PAIRS = {"thm:one": "thm:one", "prop:below": "prop:below", "prop:channels": "prop:channels",
         "cor:corrected": "cor:corrected", "thm:two": "thm:two", "cor:decomp": "cor:decomp",
         "prop:imports": "prop:imports", "prop:G": "prop:G"}
for a, b in PAIRS.items():
    if a not in NM or b not in NS:
        sys.exit(f"STOP Q10: result {a} missing from the manuscript or the supplement")
    if NM[a] != NS[b]:
        sys.exit(f"STOP Q10: {a} is number {NM[a]} in the manuscript but {NS[b]} in the supplement")
print(f"Q10 passed: {len(PAIRS)} numbered results agree between manuscript and supplement")
print("ALL CHECKS PASSED")
