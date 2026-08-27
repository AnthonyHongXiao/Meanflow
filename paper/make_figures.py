"""Generate a vector paper figure from preserved experiment measurements."""

import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parent


def main() -> None:
    steps_mf = [25, 50, 75, 100, 125, 150, 160]
    fid_mf = [337.6279, 93.3590, 27.8400, 19.6917, 17.3607, 15.7316, 15.6665]
    steps_bellman = [25, 50, 75, 100]
    fid_bellman = [336.2590, 93.3036, 29.4748, 21.2673]

    width, height = 405, 238
    left, right, bottom, top = 48, 12, 34, 14
    plot_w, plot_h = width - left - right, height - bottom - top
    x_min, x_max = 20.0, 165.0
    y_min, y_max = math.log10(12.0), math.log10(400.0)

    def sx(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return bottom + (math.log10(y) - y_min) / (y_max - y_min) * plot_h

    c = canvas.Canvas(str(ROOT / "fig" / "fid_curve.pdf"), pagesize=(width, height))
    c.setFont("Helvetica", 7.5)
    c.setStrokeColor(HexColor("#D6DCE5"))
    for y in [15, 20, 30, 50, 100, 200, 400]:
        yy = sy(y)
        c.line(left, yy, width - right, yy)
        c.setFillColor(HexColor("#4A5568"))
        c.drawRightString(left - 5, yy - 2.5, str(y))
    for x in [25, 50, 75, 100, 125, 150]:
        xx = sx(x)
        c.setStrokeColor(HexColor("#E7EBF0"))
        c.line(xx, bottom, xx, height - top)
        c.setFillColor(HexColor("#4A5568"))
        c.drawCentredString(xx, bottom - 12, str(x))

    def path(xs, ys, color, dashed=False, square=False):
        c.setStrokeColor(color)
        c.setFillColor(color)
        c.setLineWidth(1.8)
        c.setDash(5, 3) if dashed else c.setDash()
        p = c.beginPath()
        p.moveTo(sx(xs[0]), sy(ys[0]))
        for x, y in zip(xs[1:], ys[1:]):
            p.lineTo(sx(x), sy(y))
        c.drawPath(p)
        c.setDash()
        for x, y in zip(xs, ys):
            xx, yy = sx(x), sy(y)
            if square:
                c.rect(xx - 2.5, yy - 2.5, 5, 5, fill=1, stroke=0)
            else:
                c.circle(xx, yy, 2.6, fill=1, stroke=0)

    blue = HexColor("#2B6CB0")
    orange = HexColor("#C05621")
    path(steps_mf, fid_mf, blue)
    path(steps_bellman, fid_bellman, orange, dashed=True, square=True)

    c.setFont("Helvetica-Bold", 7.5)
    c.setFillColor(blue)
    c.drawString(218, 214, "Plain MeanFlow")
    c.setFillColor(orange)
    c.drawString(307, 214, "Bellman")
    c.setStrokeColor(HexColor("#718096"))
    c.setDash(2, 2)
    c.line(sx(100), bottom, sx(100), height - top)
    c.setDash()
    c.setFillColor(HexColor("#1A202C"))
    c.drawString(sx(103), sy(35), "+8.0% FID at matched 100k")
    c.line(sx(115), sy(33), sx(101), sy(22))

    c.setFont("Helvetica", 8)
    c.drawCentredString(left + plot_w / 2, 7, "Training updates (thousands)")
    c.saveState()
    c.translate(10, bottom + plot_h / 2)
    c.rotate(90)
    c.drawCentredString(0, 0, "FID-10k (log scale; lower is better)")
    c.restoreState()
    c.showPage()
    c.save()


if __name__ == "__main__":
    main()
