"""
Digitisation of the published chi T (T) figures used in Section 3.7.

Every figure is described by one entry in FIGURES: the source (DOI, page, figure), the
embedded image, the panel crop, the axis calibration (two labelled ticks per axis, pixel
positions found with the tick detector and checked by eye), and how the markers of each
series are found (Hough circles for open circles crossed by fit lines; connected blobs
with shape classification for filled or mixed symbols; selection by colour where series
are colour-coded). Each run writes data/experimental/<id>.csv and an overlay image
data/experimental/_figures/<id>_check.png showing every recovered point on the figure.
The figures themselves are not redistributed; with the publisher PDFs in PDF_DIR the
script reproduces the CSV files exactly.

    python scripts/digitize_figures.py [id ...]
"""
import json, os, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import cv2
from chitnet.digitize import Axis, extract_images, render_page, find_markers, classify, overlay

root = pathlib.Path(__file__).resolve().parents[1]
PDF_DIR = os.environ.get("PDF_DIR", "/mnt/user-data/uploads/disovery papers")
OUT = root / "data" / "experimental"
WORK = OUT / "_figures"


def color_mask(img, rule):
    b, g, r = (img[:, :, i].astype(int) for i in range(3))
    env = {"b": b, "g": g, "r": r, "np": np}
    return eval(rule, {"__builtins__": {}}, env).astype(np.uint8) * 255


def hough_points(img, fr, rule, rmin, rmax, param2=12, min_dist=10):
    x0, y0, x1, y1 = fr
    m = color_mask(img, rule)
    m[:, :x0 + 2] = 0; m[:, x1 - 1:] = 0; m[:y0 + 2] = 0; m[y1 - 1:] = 0
    c = cv2.HoughCircles(cv2.GaussianBlur(m, (5, 5), 1.5), cv2.HOUGH_GRADIENT, dp=1, minDist=min_dist,
                         param1=100, param2=param2, minRadius=rmin, maxRadius=rmax)
    if c is None:
        return []
    return [_snap(m, x, y, r) for x, y, r in c[0]]


def _snap(m, x, y, r, win=4):
    """Move a Hough centre to the position where a ring of radius r covers most marker ink
    (the Hough centre can be pulled off by a fit line running through the marker)."""
    yy, xx = np.mgrid[-win:win + 1, -win:win + 1]
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    best, bx, by = -1, x, y
    for dx, dy in zip(xx.ravel(), yy.ravel()):
        px = np.round(x + dx + r * np.cos(t)).astype(int); py = np.round(y + dy + r * np.sin(t)).astype(int)
        ok = (px >= 0) & (py >= 0) & (px < m.shape[1]) & (py < m.shape[0])
        score = (m[py[ok], px[ok]] > 0).sum()
        if score > best:
            best, bx, by = score, x + dx, y + dy
    return float(bx), float(by)


def blob_points(img, fr, rule, area, open_px=3, shapes=None, close_px=0):
    x0, y0, x1, y1 = fr
    m = color_mask(img, rule)
    if close_px:                 # rejoin filled markers split by a fit line drawn over them
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px)))
    sub = np.zeros_like(img); sub[m > 0] = (0, 0, 0); sub[m == 0] = (255, 255, 255)
    mk = find_markers(sub, fr, None, dark=128, area=tuple(area), open_px=open_px)
    if shapes:
        mk = [q for q in mk if classify(q) in shapes]
    return [(q["x"], q["y"]) for q in mk]


def _smooth_ok(T, y, tol):
    """Reject isolated false detections (on the fit line between markers): a point is dropped
    when it departs from the straight line through its two neighbours by more than tol x
    the curve's range, while those neighbours themselves agree with the curve."""
    n = len(T); ok = np.ones(n, bool)
    if n < 5 or tol <= 0:
        return ok
    span = np.ptp(y)
    for i in range(1, n - 1):
        if T[i + 1] == T[i - 1]:
            continue
        yi = y[i - 1] + (y[i + 1] - y[i - 1]) * (T[i] - T[i - 1]) / (T[i + 1] - T[i - 1])
        if abs(y[i] - yi) > tol * span:
            ok[i] = False
    return ok


def column_profile(m, fr, xa, xb, max_width):
    """Mid-point (y) of the marker run in every pixel column between xa and xb; nan where the
    column is empty or the run is wider than max_width."""
    x0, y0, x1, y1 = fr
    out = np.full(int(xb) - int(xa) + 1, np.nan)
    for i, x in enumerate(range(int(xa), int(xb) + 1)):
        ys = np.where(m[y0 + 2:y1 - 1, x])[0]
        if len(ys) == 0:
            continue
        groups = np.split(ys, np.where(np.diff(ys) > 3)[0] + 1)
        g = max(groups, key=len) + y0 + 2
        if g.max() - g.min() <= max_width:
            out[i] = 0.5 * (g.min() + g.max())
    return out


def marker_points(img, fr, rule, xa, xb, diam, close_px=3, max_width=30, steep=None):
    """Filled markers along one curve, separated or merged.

    Each run of consecutive columns containing marker pixels gives one point (its mean x and
    the mean of the column mid-points) if it is about one marker wide; a longer run (markers
    merged into a band) is cut into pieces one marker diameter long. In the steep section
    steep = [x from, x to] the same is done along rows instead of columns."""
    m = color_mask(img, rule)
    if close_px:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px)))
    m = m > 0
    pts = []
    xs_lo = steep[1] + 1 if steep else xa
    prof = column_profile(m, fr, xs_lo, xb, max_width)
    have = ~np.isnan(prof)
    idx = np.where(have)[0]
    for run in (np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(idx) else []):
        if len(run) < max(2, diam // 3):
            continue
        nseg = max(1, int(round(len(run) / diam)))
        for piece in np.array_split(run, nseg):
            pts.append((xs_lo + piece.mean(), np.nanmean(prof[piece])))
    if steep:
        x0, y0, x1, y1 = fr
        sub = m[:, int(steep[0]):int(steep[1]) + 1]
        rows = [y for y in range(y0 + 2, y1 - 1) if sub[y].any()]
        if rows:
            rows = np.array(rows)
            for run in np.split(rows, np.where(np.diff(rows) > 1)[0] + 1):
                nseg = max(1, int(round(len(run) / diam)))
                for piece in np.array_split(run, nseg):
                    xc = [np.where(sub[y])[0].mean() + steep[0] for y in piece]
                    pts.append((float(np.mean(xc)), float(piece.mean())))
    return pts


def band_points(img, fr, rule, xa, xb, step, max_width=40):
    """Centre line of a run of overlapping markers (where symbols merge into a band and
    single markers cannot be separated): in every step-th pixel column between xa and xb the
    mid-point between the highest and lowest pixel of the band is taken. Columns where the band
    is wider than max_width pixels (steep sections) are skipped."""
    m = color_mask(img, rule) > 0
    x0, y0, x1, y1 = fr
    out = []
    for x in range(int(xa), int(xb) + 1, step):
        ys = np.where(m[y0 + 2:y1 - 1, x])[0]
        if len(ys) == 0:
            continue
        ys = ys + y0 + 2
        groups = np.split(ys, np.where(np.diff(ys) > 3)[0] + 1)
        g = max(groups, key=len)
        if g.max() - g.min() <= max_width:
            out.append((float(x), 0.5 * (g.min() + g.max())))
    return out


def palette_points(img, fr, palette, rmin, rmax, param2=8, min_dist=7, sat=60, min_share=0.6):
    """Colour-coded series with overlapping curves: circles are found by Hough on the mask of
    all saturated pixels, and each circle is assigned to the legend colour (Lab distance) that
    most of the coloured pixels on its ring are closest to; circles whose ring has no clear
    majority (overlapping markers of different series) are discarded."""
    x0, y0, x1, y1 = fr
    im = img.astype(int)
    m = ((im.max(2) - im.min(2)) > sat).astype(np.uint8) * 255
    m[:, :x0 + 2] = 0; m[:, x1 - 1:] = 0; m[:y0 + 2] = 0; m[y1 - 1:] = 0
    c = cv2.HoughCircles(cv2.GaussianBlur(m, (5, 5), 1.5), cv2.HOUGH_GRADIENT, dp=1, minDist=min_dist,
                         param1=100, param2=param2, minRadius=rmin, maxRadius=rmax)
    keys = list(palette)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(float)
    ref = cv2.cvtColor(np.array([[palette[k] for k in keys]], np.uint8), cv2.COLOR_BGR2LAB)[0].astype(float)
    out = {k: [] for k in keys}
    if c is None:
        return out
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    for x, y, r in c[0]:
        votes = []
        for rr in (r - 1, r, r + 1):
            px = np.clip(np.round(x + rr * np.cos(t)).astype(int), 0, img.shape[1] - 1)
            py = np.clip(np.round(y + rr * np.sin(t)).astype(int), 0, img.shape[0] - 1)
            on = m[py, px] > 0
            if on.any():
                d = ((lab[py[on], px[on]][:, None, :] - ref[None]) ** 2).sum(2)
                votes += list(d.argmin(1))
        if len(votes) < 20:
            continue
        cnt = np.bincount(votes, minlength=len(keys))
        if cnt.max() >= min_share * cnt.sum():
            out[keys[cnt.argmax()]].append(_snap(m, x, y, r))
    return out


def _monotone_ok(y, sign, tol):
    """Points consistent with a monotonic curve (sign +1 increasing, -1 decreasing in T): the
    pool-adjacent-violators fit is computed and points further than tol from it are dropped,
    one at a time, worst first (removes markers assigned to the wrong series)."""
    idx = np.arange(len(y)); ok = np.ones(len(y), bool)
    while ok.sum() > 3:
        v = sign * y[ok]; blocks = [[a, 1.0] for a in v]
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][0] > blocks[i + 1][0]:
                a, n = blocks[i]; b, m2 = blocks[i + 1]
                blocks[i] = [(a * n + b * m2) / (n + m2), n + m2]; del blocks[i + 1]
                i = max(i - 1, 0)
            else:
                i += 1
        fit = np.concatenate([[a] * int(n) for a, n in blocks]) * sign
        res = np.abs(y[ok] - fit)
        if res.max() <= tol:
            break
        ok[idx[ok][res.argmax()]] = False
    return ok


def _spline_ok(T, y, tol):
    """Points within tol of a smoothing spline through the series (in log T), dropping the
    worst point and refitting until all residuals are below tol."""
    from scipy.interpolate import UnivariateSpline
    ok = np.ones(len(y), bool)
    x = np.log(T)
    while ok.sum() > 8:
        xs, ys = x[ok], y[ok]
        u, k = np.unique(xs, return_index=True)
        sp = UnivariateSpline(u, ys[k], k=3, s=len(u) * (tol / 2) ** 2)
        res = np.abs(ys - sp(xs))
        if res.max() <= tol:
            break
        ok[np.where(ok)[0][res.argmax()]] = False
    return ok


def template_points(img, fr, rule, shape, size, thick, thr=0.5, min_dist=None):
    """Hollow symbols found by matching an outline template (circle, square or upward triangle
    of the given size and line thickness, in pixels) against the colour mask; peaks of the
    normalised correlation above thr, at least min_dist apart, are the symbol centres."""
    x0, y0, x1, y1 = fr
    m = (color_mask(img, rule) > 0).astype(np.float32)
    m[:, :x0 + 2] = 0; m[:, x1 - 1:] = 0; m[:y0 + 2] = 0; m[y1 - 1:] = 0
    n = size + 2 * thick + 4
    t = np.zeros((n, n), np.float32); c = n // 2; h = size // 2
    if shape == "circle":
        cv2.circle(t, (c, c), h, 1, thick)
    elif shape == "square":
        cv2.rectangle(t, (c - h, c - h), (c + h, c + h), 1, thick)
    else:
        pts = np.array([[c, c - int(0.58 * size)], [c - h, c + int(0.29 * size)], [c + h, c + int(0.29 * size)]], np.int32)
        cv2.polylines(t, [pts], True, 1, thick)
    res = cv2.matchTemplate(cv2.GaussianBlur(m, (5, 5), 1.5), cv2.GaussianBlur(t, (5, 5), 1.5), cv2.TM_CCORR_NORMED)
    md = min_dist or int(0.6 * size)
    peak = (res == cv2.dilate(res, np.ones((md, md), np.uint8))) & (res > thr)
    ys, xs = np.where(peak)
    return [(float(x + c), float(y + c)) for x, y in zip(xs, ys)]


def run(spec):
    WORK.mkdir(parents=True, exist_ok=True)
    pdf = os.path.join(PDF_DIR, spec["pdf"])
    if spec.get("render"):
        path = render_page(pdf, spec["page"], str(WORK / f"{spec['id']}_page.png"), dpi=spec["render"], clip=spec.get("clip"))
    else:
        imgs = extract_images(pdf, spec["page"], str(WORK))
        path = imgs[spec.get("image", 0)][0]
    img = cv2.imread(path)
    if spec.get("invert"):
        img = 255 - img
    fr = tuple(spec["frame"])
    X = Axis(*spec["x_cal"], log=spec.get("x_log", False))
    Y = Axis(*spec["y_cal"], log=spec.get("y_log", False))
    results = {}
    if "palette" in spec:            # all series of the panel detected together and split by colour
        pal = palette_points(img, fr, {s["id"]: s["bgr"] for s in spec["series"]}, spec["rmin"], spec["rmax"],
                             spec.get("param2", 8), spec.get("min_dist", 7))
    acc = {}
    for s in spec["series"]:
        # a series may be split over the main panel and an inset: each part can carry its own frame and calibration,
        # and parts with the same id are merged into one file
        fr = tuple(s.get("frame", spec["frame"]))
        X = Axis(*s.get("x_cal", spec["x_cal"]), log=spec.get("x_log", False))
        Y = Axis(*s.get("y_cal", spec["y_cal"]), log=spec.get("y_log", False))
        if s["method"] == "palette":
            pts = pal[s["id"]]
        elif s["method"] == "hough":
            pts = hough_points(img, fr, s["rule"], s["rmin"], s["rmax"], s.get("param2", 12), s.get("min_dist", 10))
            if "band" in s:          # dense section digitised as a band: [x from, x to, step]; Hough points inside it are dropped
                xa, xb, step = s["band"]
                pts = [p for p in pts if not (xa <= p[0] <= xb)] + band_points(img, fr, s["rule"], xa, xb, step, s.get("band_width", 40))
        elif s["method"] == "template":
            pts = template_points(img, fr, s["rule"], s["shape"], s["size"], s["thick"], s.get("thr", 0.5), s.get("min_dist"))
        elif s["method"] == "markers":
            pts = marker_points(img, fr, s["rule"], s["xr"][0], s["xr"][1], s["diam"], s.get("close_px", 3),
                                s.get("band_width", 30), s.get("steep"))
        elif s["method"] == "band":
            xa, xb, step = s["band"]
            pts = band_points(img, fr, s["rule"], xa, xb, step, s.get("band_width", 40))
        else:
            pts = blob_points(img, fr, s["rule"], s["area"], s.get("open_px", 3), s.get("shapes"), s.get("close_px", 0))
        for bx0, by0, bx1, by1 in s.get("exclude", []):      # pixel boxes to ignore (insets, legends)
            pts = [p for p in pts if not (bx0 <= p[0] <= bx1 and by0 <= p[1] <= by1)]
        T = X([p[0] for p in pts]); yv = Y([p[1] for p in pts])
        keep = (T > s.get("tmin", 0)) & (T < s.get("tmax", 1e9)) & (yv > s.get("ymin", -1e9)) & (yv < s.get("ymax", 1e9))
        T, yv = T[keep], yv[keep]
        o = np.argsort(T)
        T, yv = T[o], yv[o]
        pts = [pts[i] for i in np.where(keep)[0][o]]
        good = _smooth_ok(T, yv, s.get("outlier", 0.0))
        if "monotone" in s:          # [sign, tolerance in y units]
            good &= _monotone_ok(yv, *s["monotone"])
        if "smooth" in s:            # tolerance in y units
            good &= _spline_ok(T, yv, s["smooth"])
        rejected = [p for p, g in zip(pts, good) if not g]
        T, yv, pts = T[good], yv[good], [p for p, g in zip(pts, good) if g]
        a = acc.setdefault(s["id"], dict(T=[], y=[], pts=[], rej=[], fr=fr))
        a["T"] += list(T); a["y"] += list(yv); a["pts"] += pts; a["rej"] += rejected
    for sid, a in acc.items():
        T, yv = np.array(a["T"]), np.array(a["y"])
        o = np.argsort(T)
        T, yv = T[o], yv[o]
        if sid in RANK_RISE:
            # On a linear temperature axis the symbols below about 10 K overlap, and a horizontal error of
            # a few pixels can swap the temperature order of neighbouring points. On the low-temperature
            # side of the maximum chi T must increase with T, so the recovered values are reassigned in
            # rank order (the set of T and of chi T values is unchanged, only their pairing).
            k = int(np.argmax(yv)) + 1
            yv[:k] = np.sort(yv[:k])
            o = np.arange(len(T))
        np.savetxt(OUT / f"{sid}.csv", np.c_[T[o], yv[o]], delimiter=",", header="T,y", comments="", fmt="%.5g")
        overlay(img, a["pts"] + a["rej"], str(WORK / f"{sid}_check.png"), a["fr"],
                labels=["kept"] * len(a["pts"]) + ["rejected"] * len(a["rej"]))
        results[sid] = len(T)
    return results


RANK_RISE = {*(f"Ni_jana2023_{k}" for k in range(1, 9)), "Fe_yu2017_1", "Fe_yu2017_2", "Ni_jeremies2016_8"}
JANA = "(b>185)&(b-g>15)&(g>120)&(g<215)&(r>120)&(r<225)"
JANA_PALE = "(b>150)&(b-r>6)&(b-g>6)&(g>100)&(r>90)&(np.minimum(np.minimum(b,g),r)<230)"

FIGURES = [
    # Fe(III)2, Hoshikawa et al., Molecules 2021, Fig. 4: chi_M T of complex 1, blue open circles, red fit line
    dict(id="hoshikawa2021_fig4", pdf="hoshikawa2021.pdf", page=7, frame=[347, 58, 2032, 1202],
         x_cal=[909, 100, 1468, 200], y_cal=[914, 0.5, 629, 1.0],
         series=[dict(id="Fe_hoshikawa2021_1", method="hough", rule="(b>150)&(r<120)&(g<120)", rmin=11, rmax=22)]),
    # Cu(II)2, Kawano et al., New J. Chem. 2025, Fig. 2: black open circles, red fit line
    dict(id="kawano2025_fig2", pdf="Magnetic-superexchange-couplings-in-doubly-bis-2-pyridyl-pyrazolato-bridged-dinuclear-copper.pdf",
         page=3, frame=[166, 18, 946, 642], x_cal=[296, 50, 815, 250], y_cal=[517, 0.1, 143, 0.4],
         series=[dict(id="Cu_kawano2025_1", method="hough", rule="(r<110)&(g<110)&(b<110)", rmin=5, rmax=10, param2=9, min_dist=6)]),
    # Ni(II)2 (Ni2Zn2 for 1 and 2), Vassilyeva et al., Dalton Trans. 2021, Fig. 11: 1 and 2 dark blue, 3 green
    dict(id="vassilyeva2021_fig11", pdf="vassilyeva2021.pdf", page=8, frame=[99, 2, 898, 474],
         x_cal=[229, 50, 878, 300], y_cal=[361, 1.0, 25, 4.0],
         series=[dict(id="Ni_vassilyeva2021_1", method="hough", rule="(b>85)&(b<140)&(g<60)&(r<70)", rmin=4, rmax=9, param2=9, min_dist=5),
                 dict(id="Ni_vassilyeva2021_2", method="hough", rule="(b>145)&(g>45)&(g<115)&(r<90)", rmin=4, rmax=9, param2=9, min_dist=5),
                 dict(id="Ni_vassilyeva2021_3", method="hough", rule="(g>100)&(b<100)&(r<60)", rmin=4, rmax=9, param2=9, min_dist=5)]),
    # Cu(II)2, Wannarit et al., PCCP 2013, Fig. 3: complex 4, black open circles, red line (chi_M T in emu mol-1 K = cm3 K mol-1)
    dict(id="wannarit2013_fig3", pdf="wannarit2013.pdf", page=6, image=1, frame=[119, 12, 927, 510],
         x_cal=[253, 50, 791, 250], y_cal=[344, 1.0, 178, 1.1],
         series=[dict(id="Cu_wannarit2013_4", method="hough", rule="(r<120)&(g<120)&(b<120)", rmin=5, rmax=10, param2=9, min_dist=6)]),
    # Ni(II)2, Mondal et al., Magnetochemistry 2018, Fig. 5 (compound 3): small open circles under a thick black line
    dict(id="mondal2018_fig5", pdf="mondal2018.pdf", page=6, frame=[86, 8, 585, 415],
         x_cal=[263, 100, 556, 300], y_cal=[302, 2.8, 155, 3.2],
         series=[dict(id="Ni_mondal2018_3", method="hough", rule="(r<170)&(g<170)&(b<170)", rmin=2, rmax=5, param2=7, min_dist=3)]),
    # Mn(II)2, Mautner et al., New J. Chem. 2023, 47, 15638, Fig. 6: mu_eff per Mn2 (right axis), blue open circles, blue fit line
    dict(id="mautner2023_fig6", pdf="Structure-and-magnetic-characterization-of-some-bicompartmental-N-sub-6-sub-O-sub-2-sub-divalent.pdf",
         page=6, image=1, frame=[124, 4, 804, 433], x_cal=[131, 0, 796, 300], y_cal=[95.5, 8.0, 423.5, 0.0],
         series=[dict(id="Mn_mautner2023_1", method="hough", rule="(b>170)&(r<140)&(g<160)", rmin=4, rmax=8, param2=9, min_dist=5)]),
    # Ni(II)2, Horn et al., Front. Chem. 2018, 6, 441, Fig. 4 main panel: chi_M T, black open circles, black fit line (frameless axes;
    # x calibrated from the tick-label centres, y from the labels 1 and 3); the chi_M inset is masked out
    dict(id="horn2018_fig4", pdf="10.3389@fchem.2018.00441.pdf", page=6, image=0, frame=[57, 0, 944, 638],
         x_cal=[180.9, 50, 921.5, 300], y_cal=[473.0, 1.0, 143.5, 3.0],
         series=[dict(id="Ni_horn2018_1", method="hough", rule="(r<120)&(g<120)&(b<120)", rmin=5, rmax=10, param2=10, min_dist=7,
                      exclude=[[430, 290, 944, 640], [574, 168, 590, 186]])]),
    # Cr(III)2, Gamage et al., Inorg. Chem. 2022, 61, 6160, Fig. 4 (a-d): chi T (blue open circles, left axis), 0.1 T; fitted with
    # biquadratic exchange (outside the networks' Hamiltonian), +J convention
    dict(id="gamage2022_fig4", pdf="gamage2022.pdf", page=6, image=1, frame=[107, 58, 771, 558],
         x_cal=[216, 50, 753, 300], y_cal=[129, 3.0, 487, 0.5],
         series=[dict(id="Cr_gamage2022_a", method="band", rule="(b>170)&(r<110)&(g<110)", band=[112, 766, 8])]),
    dict(id="gamage2022_fig4b", pdf="gamage2022.pdf", page=6, image=1, frame=[988, 58, 1650, 558],
         x_cal=[1097, 50, 1632, 300], y_cal=[72, 3.5, 488, 0.5],
         series=[dict(id="Cr_gamage2022_b", method="hough", rule="(b>170)&(r<110)&(g<110)", rmin=4, rmax=8, param2=9, min_dist=4)]),
    dict(id="gamage2022_fig4c", pdf="gamage2022.pdf", page=6, image=1, frame=[107, 592, 771, 1092],
         x_cal=[214, 50, 756, 300], y_cal=[648, 2.0, 1032, 0.0],
         series=[dict(id="Cr_gamage2022_c", method="hough", rule="(b>170)&(r<110)&(g<110)", rmin=4, rmax=8, param2=9, min_dist=4, band=[112, 322, 6])]),
    dict(id="gamage2022_fig4d", pdf="gamage2022.pdf", page=6, image=1, frame=[988, 595, 1650, 1092],
         x_cal=[998, 0, 1635, 300], y_cal=[616, 4.5, 1039, 0.5],
         series=[dict(id="Cr_gamage2022_d", method="hough", rule="(b>170)&(r<110)&(g<110)", rmin=4, rmax=8, param2=9, min_dist=4, band=[1040, 1210, 6], band_width=30)]),
    # Cr(III)2, Fraser et al. 2017, Fig. (chi_M T of 1-8): colour-coded open symbols with black fit lines; circles found on all
    # saturated pixels and assigned to the legend colours; the legend is masked out
    dict(id="fraser2017_fig", pdf="fraser2017.pdf", page=6, image=1, frame=[120, 17, 942, 678],
         x_cal=[246, 50, 879, 300], y_cal=[99, 3.5, 595, 0.5], palette=True, rmin=5, rmax=11, param2=8, min_dist=6,
         # series 2, 3 and 5 lie under the others over most of the range and cannot be recovered (excluded in metadata.csv);
        # series 1 is used up to 175 K, where it starts to cross the curves of 2, 4 and 5
        series=[dict(id=f"Cr_fraser2017_{k}", method="palette", bgr=bgr, exclude=[[820, 360, 942, 678]] + extra,
                     monotone=[1, 0.03], tmax=tmax)
                for k, bgr, tmax, extra in [(1, (76, 188, 102), 175, [[438, 266, 460, 288]]), (2, (137, 52, 129), 1e9, []),
                                            (3, (72, 66, 232), 1e9, []), (4, (158, 79, 187), 1e9, []),
                                            (5, (71, 139, 26), 1e9, []), (6, (76, 160, 245), 1e9, []),
                                            (7, (159, 76, 67), 1e9, []), (8, (217, 204, 113), 1e9, [])]]),
    # Ni(II)2, Jana et al., RSC Adv. 2023, 13, 11311: chi T at 10 kOe of complexes 1 and 3 (Fig. 3) and 2, 4-8 (Fig. 4);
    # pale lavender filled circles, partly merged, with red fit lines: one point per marker-sized run of columns,
    # and along rows in the steep low-temperature rise
    *[dict(id=f"jana2023_{k}", pdf="Magneto-structural-studies-on-a-number-of-doubly-end-on-cyanate-and-azide-bridged-dinuclear.pdf",
           page=pg, image=0, frame=fr, x_cal=xc, y_cal=yc,
           series=[dict(id=f"Ni_jana2023_{k}", method="markers", rule=JANA_PALE, xr=[fr[0] + 3, fr[2] - 3], diam=d, steep=st,
                          exclude=[[326, 150, 342, 172]] if k == 1 else [])])
      for k, pg, fr, xc, yc, d, st in [
          (1, 7, [102, 23, 788, 576], [122, 0, 767, 300], [161, 3.0, 438, 1.0], 12, [124, 150]),
          (3, 7, [953, 22, 1642, 579], [973, 0, 1620, 300], [162, 3.0, 440, 1.0], 12, [975, 1000]),
          (2, 8, [75, 15, 568, 449], [90, 0, 552, 300], [123, 3.0, 340, 1.0], 10, [92, 105]),
          (4, 8, [680, 19, 1171, 452], [695, 0, 1155, 300], [126, 3.0, 343, 1.0], 10, [697, 712]),
          (5, 8, [1275, 15, 1763, 445], [1290, 0, 1747, 300], [100, 4.0, 358, 1.0], 10, [1292, 1310]),
          (6, 8, [77, 567, 566, 1000], [91, 0, 550, 300], [675, 3.0, 891, 1.0], 10, [93, 108]),
          (7, 8, [678, 566, 1166, 999], [692, 0, 1151, 300], [674, 3.0, 890, 1.0], 10, [694, 712]),
          (8, 8, [1274, 548, 1767, 985], [1289, 0, 1752, 300], [657, 3.0, 876, 1.0], 10, [1291, 1305])]],
    # Ni(II)2, Herchel et al., J. Am. Chem. Soc. 2007, 129, 10306, Fig. 2: mu_eff at 0.1 T (white on black, inverted
    # before processing); main panel above 30 K, inset for 2-30 K; D_A from HF-EPR
    dict(id="herchel2007_fig2", pdf="herchel2007.pdf", page=1, image=1, invert=True, frame=[139, 17, 1122, 885],
         x_cal=[139, 0, 1122, 300], y_cal=[885, 0.0, 17, 6.0],
         series=[dict(id="Ni_herchel2007_1", method="hough", rule="(r<110)&(g<110)&(b<110)", rmin=10, rmax=17, param2=12,
                      min_dist=12, tmin=30, exclude=[[520, 290, 1110, 860]]),
                 dict(id="Ni_herchel2007_1", method="hough", rule="(r<110)&(g<110)&(b<110)", rmin=10, rmax=17, param2=12,
                      min_dist=10, frame=[619, 308, 1081, 772], x_cal=[619, 0, 1081, 30], y_cal=[772, 3.0, 370, 5.0])]),
    # Ni(II)2, Ansbro et al., Dalton Trans. 2018, 47, 11953, Fig. 2a: chi_M T (black open circles, left axis), 0.1 T;
    # D measured independently by inelastic neutron scattering; the legend is masked out
    dict(id="ansbro2018_fig2", pdf="ansbro2018.pdf", page=3, image=0, frame=[141, 30, 836, 494],
         x_cal=[254, 50, 824, 300], y_cal=[123, 2.0, 401, 0.5],
         series=[dict(id="Ni_ansbro2018_1", method="hough", rule="(r<100)&(g<100)&(b<100)", rmin=5, rmax=10, param2=9, min_dist=5,
                      exclude=[[600, 190, 790, 290]])]),
    # Ni(II)2, Jeremies et al., Inorg. Chem. 2016, 55, 1621, Fig. 5: mu_eff per dimer at 0.5 T for 3 (circles) and 8 (squares),
    # white on black (inverted); filled symbols on the fit line: blobs after an opening above 22 K, marker runs below
    dict(id="jeremies2016_fig5", pdf="jeremies2016.pdf", page=4, image=0, invert=True, frame=[318, 20, 2845, 1878],
         x_cal=[483, 25, 2674, 325], y_cal=[1888, 0.0, 179, 5.0],
         series=[dict(id="Ni_jeremies2016_8", method="blob", rule="(r<110)&(g<110)&(b<110)", area=[300, 5000], open_px=17,
                      tmin=22, tmax=301, ymin=4.25),
                 dict(id="Ni_jeremies2016_8", method="markers", rule="(r<110)&(g<110)&(b<110)", xr=[312, 450], diam=34,
                      close_px=0, band_width=60, steep=[312, 340], frame=[312, 20, 450, 700], tmax=22, monotone=[1, 0.1]),
                 dict(id="Ni_jeremies2016_3", method="blob", rule="(r<110)&(g<110)&(b<110)", area=[300, 5000], open_px=17,
                      tmin=22, tmax=301, ymax=4.25),
                 dict(id="Ni_jeremies2016_3", method="markers", rule="(r<110)&(g<110)&(b<110)", xr=[312, 455], diam=34,
                      close_px=0, steep=[312, 455], frame=[312, 1150, 455, 1878], tmax=22)]),
    # Fe(III)2, Yu et al., Dalton Trans. 2017, 46, 3853 (accepted manuscript), Fig. 2: chi_M T at 0.1 T for 1 (green triangles),
    # 2 (magenta squares) and 3 (red circles); vector figure rendered at 600 dpi; inset and legend masked out; D from HF-EPR
    dict(id="yu2017_fig2", pdf="yu2017.pdf", page=19, render=600, clip=[150, 110, 475, 350], frame=[347, 99, 2607, 1887],
         x_cal=[508, 0, 2445, 300], y_cal=[1883, 0.0, 101, 12.0],
         series=[dict(id="Fe_yu2017_1", method="template", rule="(g>180)&(r<120)&(b<120)", shape="triangle", size=80, thick=9,
                      thr=0.55, exclude=[[1340, 760, 2440, 1700], [1400, 150, 2600, 300]]),
                 dict(id="Fe_yu2017_2", method="template", rule="(r>170)&(b>170)&(g<120)", shape="square", size=60, thick=9,
                      thr=0.55, exclude=[[1340, 760, 2440, 1700], [1400, 150, 2600, 300]]),
                 dict(id="Fe_yu2017_3", method="hough", rule="(r>170)&(g<110)&(b<110)", rmin=12, rmax=30, param2=14, min_dist=18,
                      exclude=[[1340, 760, 2440, 1700], [1400, 150, 2600, 300]])]),
]


if __name__ == "__main__":
    want = set(sys.argv[1:])
    for spec in FIGURES:
        if want and spec["id"] not in want:
            continue
        print(spec["id"], run(spec))
