"""PDF report of the screening results for every pair."""
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from pairs_breakdown.data import ROOT, load_config
from pairs_breakdown.screening import OUT

PDF = ROOT / "results" / "screening_report.pdf"
GREEN, GREY, HEAD = "#a9dcae", "#e6e6e6", "#dde6f0"
st = getSampleStyleSheet()


def table(rows, widths, extra=(), size=7.5):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), size), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(HEAD)),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b8c4")),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"), ("TOPPADDING", (0, 0), (-1, -1), 0.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1), ("LEADING", (0, 0), (-1, -1), size + 1), *extra]))
    return t


def main():
    cfg = load_config()
    d = pd.read_csv(OUT, parse_dates=["form_start", "obs_start", "obs_end"])
    cut = cfg["screening"]["p_value"]
    n_pairs = d.groupby(["A", "B"]).ngroups
    H = lambda t: Paragraph(t, st["Heading2"])
    P = lambda t: Paragraph(t, st["BodyText"])
    windows = sorted(d.obs_start.unique())

    story = [Paragraph("Pairs screening report", st["Title"]),
             P(f"{n_pairs} same-sector pairs, {len(windows)} rolling windows, {len(d)} "
               f"Engle-Granger tests. Each window tests the previous 24 months. A pair is "
               f"selected if p &lt; {cut} and beta &gt; 0. A is the alphabetically first stock."),
             P(f"<b>{int(d.selected.sum())} selections ({d.selected.mean():.1%}).</b> If no pair "
               f"were truly linked, about {cut * len(d):.0f} tests would be expected to fall below "
               f"{cut} by chance. The excess suggests some real relationships, but it is not proof: "
               "windows overlap and pairs share stocks, so results are not independent."),
             P("These are formation-window results only. They say nothing yet about whether a pair "
               f"kept working afterwards or made money. Data from {cfg['windows']['lock_from']} is "
               "held back. Source: Yahoo Finance, not cross-checked; current stock list."),
             H("By sector")]
    g = d.groupby("sector", sort=False)
    rows = [["Sector", "Pairs", "Tests", "Selected", "Share"]]
    for s, x in g:
        rows.append([s, len(x) // len(windows), len(x), int(x.selected.sum()), f"{x.selected.mean():.1%}"])
    story += [table(rows, [110, 55, 55, 60, 55], size=8.5), H("By window")]
    rows = [["Formation from", "Observation from", "Pairs selected"]]
    for w, x in d.groupby("obs_start"):
        rows.append([f"{x.form_start.iloc[0]:%b %Y}", f"{w:%b %Y}", int(x.selected.sum())])
    story += [table(rows, [100, 100, 90], size=8.5), PageBreak()]

    story += [H("All pairs: p-value in every window"),
              P(f"Column = start of the observation period. Green = selected. Grey = p &lt; {cut} "
                "but rejected for negative beta. 'Passed' = number of windows selected."),
              Spacer(1, 6)]
    head = ["Sector", "Pair"] + [f"{pd.Timestamp(w):%b%y}" for w in windows] + ["Passed"]
    rows, style = [head], []
    for r, ((sector, a, b), x) in enumerate(d.groupby(["sector", "A", "B"], sort=False), start=1):
        x = x.set_index("obs_start")
        row = [sector, f"{a} / {b}"]
        for c, w in enumerate(windows, start=2):
            if w not in x.index:
                row.append("-")
                continue
            p = x.at[w, "p_value"]
            row.append(f"{p:.2f}" if p >= 0.095 else f"{p:.3f}")
            if p < cut:
                colour = GREEN if x.at[w, "selected"] else GREY
                style.append(("BACKGROUND", (c, r), (c, r), colors.HexColor(colour)))
        rows.append(row + [int(x.selected.sum())])
    story += [table(rows, [58, 125] + [37] * len(windows) + [36], style, size=6.8), PageBreak()]

    story += [H("All pairs: summary, most often selected first"),
              P("Medians are over all windows for that pair, selected or not. 'never' half-life "
                "means no mean reversion was measured. Beta change compares the two halves of a window."),
              Spacer(1, 6)]
    summary = d.groupby(["sector", "A", "B"], sort=False).agg(
        passed=("selected", "sum"), p=("p_value", "median"), beta=("beta", "median"),
        hl=("half_life", "median"), change=("beta_change", "median"),
        corr=("return_corr", "median")).reset_index()
    summary = summary.sort_values(["passed", "p"], ascending=[False, True])
    rows = [["Sector", "Pair", "Passed", "Median p", "Median beta", "Half-life (days)",
             "Beta change", "Return corr."]]
    for s in summary.itertuples():
        rows.append([s.sector, f"{s.A} / {s.B}", int(s.passed), f"{s.p:.3f}", f"{s.beta:.2f}",
                     f"{s.hl:.0f}" if np.isfinite(s.hl) else "never", f"{s.change:.0%}",
                     f"{s.corr:.2f}"])
    story.append(table(rows, [75, 145, 45, 55, 65, 80, 65, 65]))

    def number(c, doc):
        c.setFont("Helvetica", 8)
        c.drawRightString(landscape(A4)[0] - 30, 18, str(doc.page))

    SimpleDocTemplate(str(PDF), pagesize=landscape(A4), leftMargin=25, rightMargin=25,
                      topMargin=28, bottomMargin=30, title="Pairs screening report").build(
        story, onFirstPage=number, onLaterPages=number)
    print(summary.head(10).to_string(index=False))
    print("never selected:", int((summary.passed == 0).sum()))
    print(d.groupby("sector").selected.agg(["sum", "mean"]))


if __name__ == "__main__":
    main()
