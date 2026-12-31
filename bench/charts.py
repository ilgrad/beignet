"""Draws the charts of the documentation (docs/images/*.svg, light and dark) and writes its tables.

    python charts.py
The numbers are measurements of one laptop, see docs/performance.md.
"""

import pathlib
import re
from collections import Counter
from html import escape

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"

# speed.py, G operations/s, best of three runs: LLVM 14 version, this version
OPS = [
    ("rotate", "`rotate` of `uint`", 1.221, 13.79),
    ("ulong / ulong", "`ulong / ulong`", 0.0425, 0.3277),
    ("long / long", "`long / long`", 0.0437, 0.3121),
    ("uint * uint → ulong", "`uint * uint` to `ulong`", 1.727, 4.946),
    ("ulong shift by a constant", "`ulong` shift by a constant", 4.046, 10.74),
    ("ulong add, subtract", "`ulong` add, subtract", 6.261, 11.28),
    ("ulong * ulong", "`ulong * ulong`", 2.738, 3.960),
]
# speed.py, G sin/s without a local size
GROUPS = [
    ("262,144", 2.430, 2.852),
    ("100,000", 1.652, 3.332),
    ("100,003 (prime)", 0.0731, 3.331),
    ("1,021 x 257", 0.0736, 3.101),
    ("640 x 480", 2.482, 2.927),
    ("1,366 x 768", 2.729, 3.296),
]
# checks that failed before: name, failed, all; then all checks of this version (none fails)
WRONG = [
    ("Random programs, all types", "`fuzz-types.py`", 58, 190, 1042),
    ("Random programs, uint and ulong", "`fuzz.py`", 22, 141, 987),
    ("Images", "`check-images.py`", 206, 4052, 6916),
    ("Integer operations", "`check-single-ops.py`", 17, 451, 451),
    ("Math functions", "`check-math.py`", 3, 168, 168),
]
# bench.py, gpu_matmul.py and cpu.c: LLVM 14 version, this version, processor, unit, more is better
TASKS = [
    ("Mandelbrot 1024 x 1024", 8.3, 5.4, 53.2, "ms", 0),
    ("sin, cos, exp, log, sqrt", 824, 1136, 207, "M values/s", 1),
    ("n-body, 8192 points", 1419, 5078, 1755, "M pairs/s", 1),
    ("Float multiply and add", 233, 236, 99.0, "GFLOPS", 1),
    ("Matrices 2048 x 2048", 68.7, 148, 70.0, "GFLOPS", 1),
    ("32-bit integers", 38.9, 44.6, 42.0, "G ops/s", 1),
    ("a*x + y, limited by memory", 16.1, 18.9, 17.7, "GB/s", 1),
]

THEMES = {
    "light": dict(
        surface="#ffffff",
        ink="#191919",
        soft="#666666",
        grid="#e7e7e7",
        axis="#c2c2c2",
        now="#257de0",
        before="#a3a3a3",
        edge="#e1e1e1",
    ),
    "dark": dict(
        surface="#191919",
        ink="#efefef",
        soft="#9c9c9c",
        grid="#303030",
        axis="#474747",
        now="#338ced",
        before="#777777",
        edge="#333333",
    ),
}
W, LEFT, RIGHT, TOP = 820, 250, 70, 84


def chart(name, title, subtitle, rows, ticks, tick, value, legend=None, ref=None):
    """rows: (label, [(color, value), ...]); one or two bars from a common zero line."""
    two = len(rows[0][1]) > 1
    bar, step = (13, 46) if two else (18, 34)
    top = TOP + (24 if legend else 0)
    h = top + step * len(rows) + 40
    x = lambda v: LEFT + (W - LEFT - RIGHT) * v / ticks[-1]
    for theme, c in THEMES.items():
        s = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img" font-family="system-ui, -apple-system, \'Segoe UI\', \'Liberation Sans\', sans-serif" font-size="13">',
            f"<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>",
            f'<rect x=".5" y=".5" width="{W - 1}" height="{h - 1}" rx="8" fill="{c["surface"]}" stroke="{c["edge"]}"/>',
        ]
        text = lambda px, py, t, ink="soft", more="": s.append(
            f'<text x="{px:.1f}" y="{py:.1f}" fill="{c[ink]}" {more}>{escape(t)}</text>'
        )
        text(24, 34, title, "ink", 'font-size="17" font-weight="600"')
        text(24, 56, subtitle)
        if legend:
            px = 24
            for color, t in legend:
                s.append(
                    f'<rect x="{px}" y="72" width="12" height="12" rx="3" fill="{c[color]}"/>'
                )
                text(px + 18, 82, t)
                px += 40 + 7 * len(t)
        end = top + step * len(rows)
        for t in ticks:
            s.append(
                f'<path d="M{x(t):.1f} {top}V{end}" stroke="{c["axis" if t == 0 else "grid"]}"/>'
            )
            text(x(t), end + 20, tick(t), more='text-anchor="middle"')
        for i, (label, bars) in enumerate(rows):
            y = top + i * step + (step - len(bars) * bar - 2 * (len(bars) - 1)) / 2
            text(
                LEFT - 12,
                top + i * step + step / 2 + 4.5,
                label,
                "ink",
                'text-anchor="end"',
            )
            for color, v in bars:
                w = x(v) - LEFT
                r = min(4, w)
                if w > 0:
                    s.append(
                        f'<path d="M{LEFT} {y:.1f}h{w - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}v{bar - 2 * r:.1f}a{r:.1f} {r:.1f} 0 0 1 -{r:.1f} {r:.1f}h-{w - r:.1f}z" fill="{c[color]}"/>'
                    )
                at = x(v) + 7
                if ref and x(v) < x(ref[0]) + 1 and at + 32 > x(ref[0]):
                    at = x(ref[0]) + 8  # not on the dashed line
                text(at, y + bar / 2 + 4.5, value(v), "ink")
                y += bar + 2
        if ref:
            s.append(
                f'<path d="M{x(ref[0]):.1f} {top - 6}V{end}" stroke="{c["soft"]}" stroke-width="1.5" stroke-dasharray="6 4"/>'
            )
            text(x(ref[0]) + 6, top - 4, ref[1])
        (DOCS / "images" / f"{name}-{theme}.svg").write_text(
            "\n".join(s + ["</svg>", ""])
        )


def section(page, name, new=None):
    """Reads or replaces the text between <!-- name --> and <!-- /name -->."""
    text = (DOCS / page).read_text()
    start, end = (
        text.index(f"<!-- {name} -->") + len(f"<!-- {name} -->"),
        text.index(f"<!-- /{name} -->"),
    )
    if new is not None:
        (DOCS / page).write_text(text[:start] + new + text[end:])
    return text[start:end]


def table(page, name, head, rows):
    section(
        page,
        name,
        "\n\n"
        + "\n".join(
            "| " + " | ".join(row) + " |" for row in [head, ["---"] * len(head), *rows]
        )
        .replace("| --- ", "|---")
        .replace("--- |", "---|")
        + "\n\n",
    )


times = lambda v: f"{v:.1f}x"
plain = lambda v: f"{v:g}"
chart(
    "speedup",
    "Single operations: how many times faster",
    "This version compared with the LLVM 14 version it started from, same laptop",
    [(n, [("now", b / a)]) for n, _, a, b in OPS],
    range(0, 13, 2),
    lambda t: f"{t}x",
    times,
    ref=(1, "1x: LLVM 14 version"),
)
chart(
    "work-groups",
    "Speed when the program gives no work-group size",
    "Billion sin per second, by number of work items",
    [(n, [("before", a), ("now", b)]) for n, a, b in GROUPS],
    range(5),
    plain,
    lambda v: f"{v:.2f}",
    [("before", "LLVM 14 version"), ("now", "this version")],
)
chart(
    "wrong-results",
    "Share of checks with a wrong result",
    "Random programs and single functions, compared with exact results",
    [(n, [("before", 100 * a / b), ("now", 0)]) for n, _, a, b, _ in WRONG],
    range(0, 41, 10),
    lambda t: f"{t}%",
    lambda v: f"{v:.1f}%" if v else "0",
    [("before", "before"), ("now", "this version")],
)
chart(
    "processor",
    "Graphics unit compared with the processor of the same laptop",
    "HD Graphics 4000 with this version, Core i7-3520M with C code or NumPy; above 1x the graphics unit is faster",
    [(n, [("now", b / p if more else p / b)]) for n, _, b, p, _, more in TASKS],
    range(0, 11, 2),
    lambda t: f"{t}x",
    times,
    ref=(1, "1x: processor"),
)

# The table of fixed bugs is the source of this chart
count = Counter(
    re.findall(r"^\| ([^|]+?) \|", section("fixed-bugs.md", "bugs"), re.M)[1:]
)
chart(
    "bugs",
    f"Fixed bugs by part: {count.total()}",
    "Rows of the table of fixed bugs",
    [(n, [("now", v)]) for n, v in count.most_common()],
    range(0, max(count.values()) + 3, 2),
    plain,
    plain,
)

g3 = lambda v: f"{v:.3g}" if v < 1000 else f"{v:,.0f}"
speed = lambda v: f"{v * 1000:.0f} M/s" if v < 1 else f"{v:.1f} G/s"
table(
    "performance.md",
    "operations",
    ["Operation", "LLVM 14 version", "this version", "faster"],
    [(n, speed(a), speed(b), f"{b / a:.1f}x") for _, n, a, b in OPS],
)
table(
    "performance.md",
    "groups",
    ["Work items", "LLVM 14 version", "this version", "faster"],
    [
        (n, f"{a:.2f} G/s", f"{b:.2f} G/s", f"{b / a:.{0 if b / a > 10 else 1}f}x")
        for n, a, b in GROUPS
    ],
)
table(
    "performance.md",
    "tasks",
    ["Task", "LLVM 14 version", "this version", "processor", "against the processor"],
    [
        (
            n,
            f"{g3(a)} {u}",
            f"{g3(b)} {u}",
            f"{g3(p)} {u}",
            f"{b / p if more else p / b:.1f}x",
        )
        for n, a, b, p, u, more in TASKS
    ],
)
table(
    "fixed-bugs.md",
    "wrong",
    ["Check", "failed before", "fails now"],
    [(f"{n} ({t})", f"{a} of {b:,}", f"0 of {now:,}") for n, t, a, b, now in WRONG],
)
