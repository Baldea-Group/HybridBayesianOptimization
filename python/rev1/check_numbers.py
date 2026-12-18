"""
Check that the numbers in the manuscript trace to the generated reports
(run from python/ after regenerating the reports):

    python rev1/check_numbers.py [--tex FILE ...] [--all]       # writes rev1/number_check.md

Matching a number against *all* report values is meaningless: with ~9,000
report values, 30-100% of random numbers would "match" (tested). Tracing is
therefore explicit. In the .tex, a line (one paragraph per line in these
files) declares its sources in a LaTeX comment:

    ... wins on 7 of 13 problems ... 1.5 decades ...  % src: paper_stats.md "Wins / ties / losses: 7"

    % src: paper_stats.md "### T3 BoTorch LogCEI"; paper_stats.md "| Rosen-Suzuki | 4 |"
    <the next non-comment line is checked against these anchors>

Each anchor is a report file (in rev1/, or ../results_parallel/ for the
solver-benchmark JSONs) and a quoted text that must occur on exactly one
line of that file. Every number on the .tex line must equal a number on one
of the anchored report lines within the combined rounding precision of the
two (percentages may also match a fraction). For tables, put

    % src-table: paper_tables_si.tex "Table: final regret at best xi"

anywhere before the tabular: each table row is then checked against the row
of that generated block that starts with the same first cell. Report
integers are exact; manuscript integers may round a report decimal (+-0.5).

Status per line: traced (all numbers matched), STALE (a number does not
match its anchors, or an anchor is missing or ambiguous; exit code 1), or
untraced (numbers but no src). Not checked: citations, references, labels,
URLs, graphics options, lengths, the title/author block, bibliography,
TikZ, Notation and Declarations, the SI problem definitions, the number
after Section/Table/Figure/Remark/..., integers below 20 outside table rows
(unless --all),
and lines containing "% nocheck".
"""

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[2] / 'Report' / '02_AIChE' / '2026-12-10_rev1'
DEFAULT_TEX = [REPORT / 'main_V3_mb.tex', REPORT / 'mainv2_SI.tex']
OUT = HERE / 'number_check.md'

NUM = re.compile(r'(?<![A-Za-z_\\])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?')
SKIP_CMDS = re.compile(r'\\(?:cite|ref|eqref|label|url|href|includegraphics|bibitem|externaldocument|'
                       r'usepackage|documentclass|cmidrule|setlength|vspace|hspace|resizebox|'
                       r'definecolor|multicolumn|begin|end)\*?(?:\[[^\]]*\])?\{[^}]*\}')
LENGTH = re.compile(r'[-+]?\d*\.?\d+(?:\s*\\(?:textwidth|linewidth|columnwidth)|(?:pt|cm|mm|in|em|ex)\b)')
AFTER_WORD = re.compile(r'(?:Section|Sections|Table|Tables|Figure|Figures|Remark|Assumption|Proposition|'
                        r'Algorithm|Eq\.|Eqs\.|Step|Phase|Contribution|claim)[~ ]+[A-Z]?\d+(?:\.\d+)*')
SRC = re.compile(r'%\s*src:\s*(.*)$')
SRC_TABLE = re.compile(r'%\s*src-table:\s*(\S+)\s+"([^"]+)"')
ANCHOR = re.compile(r'(\S+)\s+"([^"]+)"')


def sig_tol(token, int_tol=0.0):
    """Half a unit in the last significant place of a numeric token.

    Integer tokens get int_tol: 0 for report values (an integer such as "2"
    in "2-4D" must not absorb nearby values), 0.5 for manuscript values (so a
    manuscript "51" may round a report median of 50.5, while two different
    integers never match).
    """
    t = token.lower().lstrip('+-')
    if '.' not in t and 'e' not in t:
        return int_tol
    mant, _, exp = t.partition('e')
    exp = int(exp) if exp else 0
    dec = len(mant.split('.')[1]) if '.' in mant else 0
    return 0.5 * 10.0 ** max(min(exp - dec, 300), -300)


def numbers(text, int_tol=0.0):
    """(value, tolerance, token, is_percent) for each number in normalized text."""
    out = []
    for m in NUM.finditer(text):
        tok = m.group(0)
        try:
            v = abs(float(tok))
        except ValueError:
            continue
        pct = text[m.end():m.end() + 2] == '\\%' or text[m.end():m.end() + 1] == '%'
        out.append((v, sig_tol(tok, int_tol), tok, pct))
    return out


def normalize(s):
    s = s.replace('{,}', '')
    s = re.sub(r'(?<=\d),(?=\d{3})', '', s)
    s = re.sub(r'(\d+\.?\d*)\s*\\times\s*10\^\{?([-+]?\d+)\}?', r'\1e\2', s)
    s = re.sub(r'(?<![\d.e])10\^\{?([-+]?\d+)\}?', r'1e\1', s)
    s = SKIP_CMDS.sub(' ', s)
    s = LENGTH.sub(' ', s)
    s = AFTER_WORD.sub(' ', s)
    return s


class Reports:
    def __init__(self):
        self.cache = {}

    def lines(self, name):
        if name not in self.cache:
            f = (HERE / name) if (HERE / name).exists() else (HERE.parent / 'results_parallel' / name)
            self.cache[name] = f.read_text(encoding='ascii', errors='replace').splitlines() if f.exists() else None
        return self.cache[name]

    def anchor(self, name, text):
        L = self.lines(name)
        if L is None:
            return None, f"report {name} not found"
        hits = [l for l in L if text in l]
        if len(hits) != 1:
            return None, f'anchor "{text}" occurs {len(hits)} times in {name}'
        return hits[0], None

    def block(self, name, title):
        L = self.lines(name)
        if L is None:
            return None, f"report {name} not found"
        idx = [i for i, l in enumerate(L) if l.startswith('%% ----') and title in l]
        if len(idx) != 1:
            return None, f'table block "{title}" occurs {len(idx)} times in {name}'
        rows = []
        for l in L[idx[0] + 1:]:
            if not l.strip() or l.startswith('%% ----'):
                break
            rows.append(l)
        return rows, None


def agrees(tex_num, src_nums):
    v, t, _, pct = tex_num
    for c, ct in [(v, t)] + ([(v / 100.0, t / 100.0)] if pct else []):
        for s in src_nums:
            if abs(s[0] - c) <= ct + s[1] + 1e-12 * max(1.0, c):
                return True
    return False


def skipped_lines(lines):
    skip, stack = set(), []
    abstract = next((i for i, l in enumerate(lines) if '\\begin{abstract}' in l), None)
    if abstract is not None:
        skip.update(range(0, abstract))
    else:
        d = next((i for i, l in enumerate(lines) if '\\begin{document}' in l), -1)
        skip.update(range(0, d + 1))
    for i, l in enumerate(lines):
        for env in ('thebibliography', 'tikzpicture'):
            if f'\\begin{{{env}}}' in l:
                stack.append(i)
            if f'\\end{{{env}}}' in l and stack:
                skip.update(range(stack.pop(), i + 1))
    sec = [(i, l) for i, l in enumerate(lines) if l.startswith('\\section')]
    for k, (i, l) in enumerate(sec):
        if any(w in l for w in ('Test Problem Definitions', 'Notation', 'Declarations')):
            skip.update(range(i, sec[k + 1][0] if k + 1 < len(sec) else len(lines)))
    return skip


def check_file(tex, reps, include_small):
    lines = tex.read_text(encoding='ascii', errors='replace').splitlines()
    skip = skipped_lines(lines)
    results, pending, table = [], None, None
    for i, raw in enumerate(lines):
        if '\\end{tabular}' in raw:
            table = None
        mt = SRC_TABLE.search(raw)
        if mt:
            rows, err = reps.block(mt.group(1), mt.group(2))
            table = (rows, err, f'{mt.group(1)} "{mt.group(2)}"')
        ms = SRC.search(raw)
        code = re.sub(r'(?<!\\)%.*', '', raw)
        if ms and not code.strip():  # comment-only line: applies to the next line with numbers
            pending = ms.group(1)
            continue
        if i in skip or '% nocheck' in raw or r'\definecolor' in raw or not code.strip():
            continue
        in_table_row = table is not None and '&' in code
        nums = [n for n in numbers(normalize(code), int_tol=0.5)
                if include_small or in_table_row
                or not (n[0] == int(n[0]) and n[0] < 20 and 'e' not in n[2].lower())]
        if not nums:
            continue
        spec = ms.group(1) if ms else pending
        pending = None
        if in_table_row:
            rows, err, label = table
            if err:
                results.append((tex.name, i + 1, 'STALE', err, nums))
                continue
            first = code.split('&')[0].strip()
            row = next((r for r in rows if r.split('&')[0].strip() == first), None)
            if row is None:
                results.append((tex.name, i + 1, 'STALE', f'no row "{first}" in {label}', nums))
                continue
            src_nums = numbers(normalize(row))  # compare cell by cell, in order
            if len(src_nums) != len(nums):
                bad = [f"{len(nums)} numbers in row vs {len(src_nums)} in report row"]
            else:
                bad = [n[2] for n, s in zip(nums, src_nums) if not agrees(n, [s])]
            results.append((tex.name, i + 1, 'STALE' if bad else 'traced',
                            (f"mismatch {bad} vs " if bad else '') + label, nums))
            continue
        if spec is None:
            results.append((tex.name, i + 1, 'untraced', '', nums))
            continue
        src_nums, errs = [], []
        for name, text in ANCHOR.findall(spec):
            line, err = reps.anchor(name, text)
            if err:
                errs.append(err)
            else:
                src_nums += numbers(normalize(line))
        bad = [n[2] for n in nums if not agrees(n, src_nums)]
        if errs or bad:
            results.append((tex.name, i + 1, 'STALE', '; '.join(errs + ([f"no match for {bad}"] if bad else [])), nums))
        else:
            results.append((tex.name, i + 1, 'traced', spec, nums))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tex', nargs='+', default=[str(p) for p in DEFAULT_TEX])
    ap.add_argument('--all', action='store_true', help='also check integers below 20')
    a = ap.parse_args()
    reps = Reports()
    res = []
    for t in a.tex:
        res += check_file(Path(t), reps, a.all)
    count = {s: sum(r[2] == s for r in res) for s in ('traced', 'STALE', 'untraced')}
    nnum = {s: sum(len(r[4]) for r in res if r[2] == s) for s in count}
    out = ["# Number check", "",
           f"Generated by `python rev1/check_numbers.py`. Lines with numbers: {len(res)}; traced {count['traced']} "
           f"({nnum['traced']} numbers), STALE {count['STALE']} ({nnum['STALE']}), untraced {count['untraced']} "
           f"({nnum['untraced']}).", ""]
    for status in ('STALE', 'untraced', 'traced'):
        out += [f"## {status}", "", "| file | line | numbers | detail |", "|---|---|---|---|"]
        out += [f"| {f} | {ln} | {' '.join(n[2] for n in nums)[:120]} | {det.replace('|', '/')[:160]} |"
                for f, ln, st, det, nums in res if st == status]
        out.append("")
    OUT.write_text('\n'.join(out) + '\n', encoding='ascii', errors='replace')
    print(f"{len(res)} lines with numbers: traced {count['traced']}, STALE {count['STALE']}, "
          f"untraced {count['untraced']} -> {OUT}")
    sys.exit(1 if count['STALE'] else 0)


if __name__ == '__main__':
    main()
