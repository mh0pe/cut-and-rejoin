"""Rebuild cut-and-rejoin README figures from CSVs using Python and Pillow."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
NAVY, MUTED, BLUE, TEAL, SLATE, AMBER, RED, GRID = (
    "#142e45",
    "#40596d",
    "#49789f",
    "#00766c",
    "#5d6f7e",
    "#a66322",
    "#a63a3a",
    "#ced9e1",
)
S = 3
W = 940


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Chart:
    def __init__(self, height, title, details):
        self.im = Image.new("RGB", (W * S, height * S), "#f6f8fa")
        self.draw = ImageDraw.Draw(self.im)
        self.text(25, 39, title, 24, bold=True)
        self.text(25, 70, details, 15, MUTED)

    def text(self, x, y, value, size=15, color=NAVY, bold=False, right=False):
        face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        self.draw.text(
            (S * x, S * y),
            value,
            fill=color,
            font=ImageFont.truetype(face, size * S),
            anchor="rs" if right else "ls",
        )

    def bar(self, x, y, length, color, h=18):
        if length <= 0:
            return
        xx, yy = S * x, S * y
        width, height = max(1, round(S * length)), S * h
        self.draw.rectangle((xx, yy, xx + width - 1, yy + height - 1), fill=color)

    def vline(self, x, y0, y1, color, width=2):
        self.draw.line((S * x, S * y0, S * x, S * y1), fill=color, width=S * width)

    def save(self, name):
        self.im.save(ROOT / name, optimize=True)


def four_scrolls():
    data = rows("four-scrolls.csv")
    scrolls = ["PHerc1299", "PHerc1451", "PHerc1545", "PHerc0332"]
    ctrl = {"PHerc1299": 1.316, "PHerc1451": 0.830, "PHerc1545": 1.378, "PHerc0332": 0.549}
    fig = Chart(
        625,
        "Cut and rejoin vs baselines at equal area (four scrolls)",
        "Layer changes per 100 steps (lower is better)    /    N50 sheet size in cm2 (higher is better)",
    )
    fig.text(25, 112, "Scroll / variant", 14, bold=True)
    fig.text(260, 112, "Changes / 100 steps", 14, bold=True)
    fig.text(555, 112, "N50 (cm2)", 14, bold=True)
    fig.text(915, 112, "Random-drop ctrl", 14, bold=True, right=True)

    colors = {
        "HerculeX's trace": SLATE,
        "cut only": AMBER,
        "joined only": BLUE,
        "cut and joined": TEAL,
    }
    by_key = {(r["scroll"], r["sheets_from"]): r for r in data}
    y = 128
    for sc in scrolls:
        fig.text(25, y + 14, sc, 15, bold=True)
        fig.text(915, y + 14, f"{ctrl[sc]:.3f} chg/100", 12, MUTED, right=True)
        y += 22
        max_n50 = max(float(by_key[(sc, v)]["equal_area_half_in_sheets_of_cm2"]) for v in colors)
        for v, col in colors.items():
            r = by_key[(sc, v)]
            chg = float(r["equal_area_changes_in_100_steps"])
            n50 = float(r["equal_area_half_in_sheets_of_cm2"])
            fig.text(38, y + 13, v, 12, MUTED if v != "cut and joined" else NAVY, bold=(v == "cut and joined"))
            fig.bar(260, y + 2, 180 * chg / 1.45, col, h=13)
            fig.text(495, y + 13, f"{chg:.2f}", 12, bold=(v == "cut and joined"), right=True)
            fig.bar(555, y + 2, 220 * n50 / max_n50, col, h=13)
            fig.text(838, y + 13, f"{n50:.2f}", 12, bold=(v == "cut and joined"), right=True)
            y += 19
        y += 8

    fig.bar(25, 568, 890, GRID, 1)
    fig.text(25, 590, "Joining lifts N50 by 7.9x-12.8x vs cut-only (delta jump <= +0.035; 95% CI spans 0 on all four scrolls).", 13, MUTED)
    fig.text(25, 610, "Random-drop equal-area control shows layer-change drop is from disagreement cuts, not area loss alone.", 13, MUTED)
    fig.save("four-scrolls.png")


def wider_scrolls():
    data = [r for r in rows("multi_scroll.csv") if r["group"] == "wider_2trace" and r["area_cm2"]]
    fig = Chart(
        465,
        "Wider two-trace corpus (whole-sheets-20261224, unsealed)",
        "23 unsealed scrolls: 36,194 cm2 total    /    14 two-trace scrolls: 32,136 cm2    /    11 uncut m7 sets: 0.66-3.06 chg/100",
    )
    fig.text(25, 112, "Scroll", 14, bold=True)
    fig.text(165, 112, "Traced area (cm2)", 14, bold=True)
    fig.text(560, 112, "Sheets", 14, bold=True, right=True)
    fig.text(725, 112, "Changes / 100", 14, bold=True, right=True)
    fig.text(915, 112, "vs 1-trace", 14, bold=True, right=True)

    max_area = max(float(r["area_cm2"]) for r in data)
    for i, r in enumerate(data):
        y = 132 + i * 36
        area = float(r["area_cm2"])
        chg = r["changes_per_100_steps"]
        col = TEAL if chg and float(chg) <= 0.50 else BLUE
        fig.text(25, y + 16, r["scroll"], 15, bold=True)
        fig.bar(165, y + 2, 260 * area / max_area, col, h=19)
        fig.text(490, y + 16, f"{int(area):,}", 13, bold=True, right=True)
        fig.text(560, y + 16, r["sheets"] or "—", 13, right=True)
        chg_label = f"{float(chg):.2f} (<=0.50)" if chg else "—"
        fig.text(725, y + 16, chg_label, 13, TEAL if chg else MUTED, bold=bool(chg), right=True)
        cmp_txt = f"{r['one_trace_changes_per_100']} chg / {r['area_ratio_vs_1trace']}x" if r["one_trace_changes_per_100"] else (
            f"max {r['largest_sheet_cm2']} cm2" if r["largest_sheet_cm2"] else "—"
        )
        fig.text(915, y + 16, cmp_txt, 13, MUTED, right=True)

    fig.bar(25, 405, 890, GRID, 1)
    fig.text(25, 428, "PHerc0257 two-trace rate: 0.59 chg/100 (fails <=0.50 target). 3rd-trace ablation cuts area (-18% on 332; 30,539 -> 24,544 cm2).", 12, MUTED)
    fig.text(25, 450, "Unsealed scroll cohort. Downstream Sheet Recovery v3 (unsealed): 752 sheets / 10,160 cm2 across 26 scrolls.", 12, MUTED)
    fig.save("wider-scrolls.png")


if __name__ == "__main__":
    four_scrolls()
    wider_scrolls()
    print("Generated four-scrolls.png and wider-scrolls.png")
