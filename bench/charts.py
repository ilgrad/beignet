"""Draws the charts of the documentation (docs/images/*.svg, light and dark) and writes its tables.

    python charts.py
The numbers are measurements of one laptop, see docs/performance.md.
"""

import math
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
        slower="#d9662b",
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
        slower="#d9773d",
        edge="#333333",
    ),
}
W, LEFT, RIGHT, TOP = 820, 250, 70, 84


class Svg:
    """A card with a title; write() puts it into docs/images"""

    def __init__(self, h, title, subtitle, c):
        self.c = c
        self.s = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" role="img" font-family="system-ui, -apple-system, \'Segoe UI\', \'Liberation Sans\', sans-serif" font-size="13">',
            f"<title>{escape(title)}</title><desc>{escape(subtitle)}</desc>",
            f'<rect x=".5" y=".5" width="{W - 1}" height="{h - 1}" rx="8" fill="{c["surface"]}" stroke="{c["edge"]}"/>',
        ]
        self.text(24, 34, title, "ink", 'font-size="17" font-weight="600"')
        self.text(24, 56, subtitle)

    def text(self, x, y, t, ink="soft", more=""):
        self.s.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{self.c[ink]}" {more}>{escape(t)}</text>'
        )

    def line(self, x, top, end, color="grid", more=""):
        self.s.append(
            f'<path d="M{x:.1f} {top}V{end}" stroke="{self.c[color]}" {more}/>'
        )

    def write(self, name, theme):
        (DOCS / "images" / f"{name}-{theme}.svg").write_text(
            "\n".join(self.s + ["</svg>", ""])
        )


def chart(name, title, subtitle, rows, ticks, tick, value, legend=None, ref=None):
    """rows: (label, [(color, value), ...]); one or two bars from a common zero line."""
    two = len(rows[0][1]) > 1
    bar, step = (13, 46) if two else (18, 34)
    top = TOP + (24 if legend else 0)
    h = top + step * len(rows) + 40
    x = lambda v: LEFT + (W - LEFT - RIGHT) * v / ticks[-1]
    for theme, c in THEMES.items():
        card = Svg(h, title, subtitle, c)
        s, text = card.s, card.text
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
        card.write(name, theme)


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


# The tables of docs/programs.md are the source of these charts: program, unit, more is better, smallest time on the processor in the chart
PROGRAMS = [
    ("darktable", "darktable", "pictures of its own tests, pixel pipeline", 0, 0),
    ("gegl", "GEGL (GIMP)", "operations on 12 megapixels", 0, 0),
    ("imagemagick", "ImageMagick", "operations on 12 megapixels", 0, 0),
    ("ffmpeg", "ffmpeg", "filters, video of 1920 x 1080", 1, 0),
    ("opencv", "OpenCV", "functions that take the processor 2 ms or more", 0, 2),
    ("clblast", "CLBlast", "matrices and vectors against OpenBLAS", 1, 0),
    ("clblas", "clBLAS", "matrices and vectors against OpenBLAS", 1, 0),
    ("vkfft", "VkFFT", "Fourier transforms against FFTW", 1, 0),
    ("lightgbm", "LightGBM", "training of decision trees", 0, 0),
    ("silx", "silx", "pictures and tomography", 0, 0),
    ("openmm", "OpenMM", "simulated time of molecules", 1, 0),
]
LOW, HIGH = 1 / 16, 16
FASTER, SLOWER = 1.1, 1 / 1.1  # between them: equal
TICKS = [2**k for k in range(-4, 5)]


def ratio(v):
    """How many times faster the faster side is"""
    v = max(v, 1 / v)
    return f"{v:.{0 if v >= 9.95 else 1}f}x"


def position(v, left, right):
    """Logarithmic: twice as fast and half as fast are equally far from the middle"""
    share = math.log(min(max(v, LOW), HIGH) / LOW) / math.log(HIGH / LOW)
    return left + (right - left) * share


def color(v):
    return "now" if v >= FASTER else "slower" if v <= SLOWER else "before"


def results(name, more):
    """Of a table: label, processor, graphics unit, how many times faster"""
    rows = re.findall(
        r"^\| ([^|]+?) \| ([\d.,]+) \| ([\d.,]+) \|",
        section("programs.md", name),
        re.M,
    )
    for label, *numbers in rows:
        cpu, gpu = (float(n.replace(",", "")) for n in numbers)
        yield label.replace("`", ""), cpu, gpu, gpu / cpu if more else cpu / gpu


def axis(card, left, right, top, end, beyond=False):
    for t in TICKS:
        x = position(t, left, right)
        card.line(x, top, end, "axis" if t == 1 else "grid")
        label = f"{t}x" if t > 1 else "equal" if t == 1 else f"1/{round(1 / t)}"
        if t == HIGH and beyond:
            label = f"{t}x or more"
        card.text(x, end + 20, label, more='text-anchor="middle"')
    middle = position(1, left, right)
    card.text(middle - 10, top - 8, "← processor faster", more='text-anchor="end"')
    card.text(middle + 10, top - 8, "graphics unit faster →")


def versus(name, title, subtitle, rows):
    """One bar for each row, from the middle to the side that is faster"""
    top, step, bar = 98, 24, 12
    left, right = 292, W - 62
    end = top + step * len(rows)
    middle = position(1, left, right)
    for theme, c in THEMES.items():
        card = Svg(end + 38, title, subtitle, c)
        axis(card, left, right, top, end)
        for i, (label, _, _, v) in enumerate(rows):
            y, x = top + i * step + step / 2, position(v, left, right)
            card.text(24, y + 4.5, label, "ink")
            w, side = abs(x - middle), 1 if x > middle else -1
            r = min(4, w)
            if w > 0.5:
                card.s.append(
                    f'<path d="M{middle:.1f} {y - bar / 2}h{side * (w - r):.1f}a{r:.1f} {r:.1f} 0 0 {int(side > 0)} {side * r:.1f} {r:.1f}v{bar - 2 * r:.1f}a{r:.1f} {r:.1f} 0 0 {int(side > 0)} {-side * r:.1f} {r:.1f}h{-side * (w - r):.1f}z" fill="{c[color(v)]}"/>'
                )
            if not LOW <= v <= HIGH:  # the bar is cut
                card.s.append(
                    f'<path d="M{x - side * 16:.1f} {y + 8}l6 -16M{x - side * 16 + 5:.1f} {y + 8}l6 -16" stroke="{c["surface"]}" stroke-width="2.5"/>'
                )
            anchor = "" if side > 0 else 'text-anchor="end"'
            card.text(x + side * 7, y + 4.5, ratio(v), "ink", anchor)
        card.write(name, theme)


def overview(name, title, subtitle, programs):
    """A row for each program, a dot for each thing that it did"""
    top, step, radius = 98, 66, 4
    left, right = 190, W - 130
    end = top + step * len(programs)
    for theme, c in THEMES.items():
        card = Svg(end + 38, title, subtitle, c)
        axis(card, left, right, top, end, beyond=True)
        for i, (label, rows) in enumerate(programs):
            middle, placed = top + i * step + step / 2, []
            if i:
                card.s.append(
                    f'<path d="M24 {top + i * step}H{W - 24}" stroke="{c["grid"]}"/>'
                )
            card.text(24, middle + 4.5, label, "ink", 'font-weight="600"')
            faster = sum(v >= FASTER for *_, v in rows)
            card.text(
                W - 24,
                middle + 4.5,
                f"{faster} of {len(rows)} faster",
                more='text-anchor="end"',
            )
            for *_, v in sorted(rows, key=lambda row: row[-1]):
                x = position(v, left, right)
                # the nearest free place above or below the middle of the row
                for k in range(2 * len(rows) + 1):
                    y = (k + 1) // 2 * (1 if k % 2 else -1) * 1.5
                    if all(
                        (x - px) ** 2 + (y - py) ** 2 >= (2 * radius + 1) ** 2
                        for px, py in placed
                    ):
                        break
                y = max(min(y, step / 2 - 5), 5 - step / 2)
                placed.append((x, y))
                card.s.append(
                    f'<circle cx="{x:.1f}" cy="{middle + y:.1f}" r="{radius}" fill="{c[color(v)]}" stroke="{c["surface"]}"/>'
                )
        card.write(name, theme)


speeds = {key: list(results(key, more)) for key, _, _, more, _ in PROGRAMS}
for key, title, subtitle, more, least in PROGRAMS:
    versus(
        f"speed-{key}",
        f"{title}: graphics unit against processor",
        f"HD Graphics 4000 and Core i7-3520M (2 cores, 4 threads): {subtitle}",
        sorted(
            (row for row in speeds[key] if row[1] >= least),
            key=lambda row: -row[-1],
        ),
    )
overview(
    "programs",
    "Real programs: graphics unit against processor",
    "Each dot is one operation, picture or filter. ThinkPad X230, HD Graphics 4000 and Core i7-3520M with all threads",
    [(title, speeds[key]) for key, title, *_ in PROGRAMS],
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
