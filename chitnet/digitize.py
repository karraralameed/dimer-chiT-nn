"""
Semi-automatic digitisation of chi T (T) plots from published figures.

Workflow for one figure (recorded per figure in scripts/digitize_figures.py):
  1. extract the embedded figure image at its native resolution (extract_images) or
     render the page (render_page) for vector figures;
  2. find the plot frame and the tick marks on the x and y axes (find_frame, find_ticks)
     and calibrate each axis from two labelled ticks read off the figure (Axis);
  3. detect the data markers inside the frame by colour or darkness, fill hollow symbols,
     remove thin fit lines by a morphological opening, and classify the remaining blobs
     by shape (find_markers) so that several series in one panel can be separated;
  4. convert marker centroids to data values, save T, y as CSV, and write an overlay image
     of the recovered points on the figure for visual checking (overlay).
"""
import subprocess
import numpy as np
import cv2


def extract_images(pdf, page, outdir, min_px=300):
    """Extract the embedded raster images of one page (1-based) at native resolution."""
    import fitz
    doc = fitz.open(pdf)
    out = []
    for k, info in enumerate(doc[page - 1].get_images(full=True)):
        pix = fitz.Pixmap(doc, info[0])
        if pix.n - pix.alpha >= 4:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        if min(pix.width, pix.height) < min_px:
            continue
        path = f"{outdir}/p{page}_img{k}.png"
        pix.save(path)
        out.append((path, pix.width, pix.height))
    return out


def render_page(pdf, page, out_png, dpi=400, clip=None):
    """Render one PDF page (1-based); clip = (x0, y0, x1, y1) in PDF points."""
    import fitz
    doc = fitz.open(pdf)
    pg = doc[page - 1]
    m = fitz.Matrix(dpi / 72, dpi / 72)
    pix = pg.get_pixmap(matrix=m, clip=fitz.Rect(*clip) if clip else None, alpha=False)
    pix.save(out_png)
    return out_png


class Axis:
    """Linear or logarithmic mapping from pixel coordinate to data value."""

    def __init__(self, p1, v1, p2, v2, log=False):
        self.log = log
        f = np.log10 if log else (lambda v: v)
        self.a = (f(v2) - f(v1)) / (p2 - p1)
        self.b = f(v1) - self.a * p1

    def __call__(self, p):
        v = self.a * np.asarray(p, float) + self.b
        return 10 ** v if self.log else v


def dark_mask(img, dark=120):
    return (img.max(axis=2) < dark).astype(np.uint8)


def find_frame(img, dark=120, min_frac=0.35):
    """Locate the axes box: the longest dark horizontal and vertical lines.

    Returns (x0, y0, x1, y1) of the frame (left axis x, top y, right x, bottom axis y).
    """
    m = dark_mask(img, dark)
    h, w = m.shape
    rows = m.sum(1); cols = m.sum(0)
    yr = np.where(rows > min_frac * w)[0]
    xc = np.where(cols > min_frac * h)[0]
    if len(yr) == 0 or len(xc) == 0:
        return None
    return int(xc.min()), int(yr.min()), int(xc.max()), int(yr.max())


def find_ticks(img, frame, axis="x", dark=120, length=(3, 25)):
    """Pixel positions of tick marks just outside or inside the given axis line."""
    m = dark_mask(img, dark)
    x0, y0, x1, y1 = frame
    pos = []
    if axis == "x":
        band_out = m[y1 + 2:y1 + 2 + length[1], x0:x1 + 1]
        band_in = m[max(y1 - length[1], 0):y1 - 1, x0:x1 + 1]
        for band in (band_out, band_in):
            col = band[:length[0]].sum(0) >= length[0]
            pos += list(_runs(col, x0))
    else:
        band_out = m[y0:y1 + 1, max(x0 - length[1], 0):x0 - 1]
        band_in = m[y0:y1 + 1, x0 + 2:x0 + 2 + length[1]]
        for band, side in ((band_out, "out"), (band_in, "in")):
            sub = band[:, -length[0]:] if side == "out" else band[:, :length[0]]
            row = sub.sum(1) >= length[0]
            pos += list(_runs(row, y0))
    return sorted(set(int(round(p)) for p in pos))


def _runs(b, offset):
    idx = np.where(b)[0]
    if len(idx) == 0:
        return []
    groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    return [offset + g.mean() for g in groups if len(g) <= 6]


def find_markers(img, frame, color=None, tol=70, dark=120, area=(12, 5000), open_px=3,
                 margin=3, max_aspect=2.5):
    """Blobs (data markers) inside the frame, with shape descriptors.

    color : (B, G, R) of the markers, or None for dark markers.
    Returns a list of dicts: x, y (pixel centroid), area, fill (area / bounding box),
    hollow (True if the symbol encloses white space), circ (circularity), verts (polygon
    vertices), w, h.
    """
    x0, y0, x1, y1 = frame
    roi = img[y0 + margin:y1 - margin, x0 + margin:x1 - margin].astype(int)
    if color is None:
        m = (roi.max(axis=2) < dark)
    else:
        m = (np.abs(roi - np.array(color)[None, None, :]).sum(2) < tol)
    m = m.astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cnts, -1, 255, thickness=cv2.FILLED)
    if open_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
        filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, k)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(filled)
    out = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if not (area[0] <= a <= area[1]) or not (1 / max_aspect < w / max(h, 1) < max_aspect):
            continue
        blob = (lab == i).astype(np.uint8)
        ink = (m > 0) & (blob > 0)
        c, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        per = cv2.arcLength(c[0], True)
        approx = cv2.approxPolyDP(c[0], 0.08 * per, True)
        out.append(dict(x=cent[i][0] + x0 + margin, y=cent[i][1] + y0 + margin, area=int(a),
                        fill=a / max(w * h, 1), hollow=ink.sum() < 0.8 * a,
                        circ=4 * np.pi * a / max(per ** 2, 1), verts=len(approx), w=int(w), h=int(h)))
    return out


def classify(m):
    """Rough marker shape: circle / square / triangle / diamond (+ open/filled)."""
    if m["verts"] == 3 or m["fill"] < 0.6:
        s = "triangle" if m["verts"] == 3 else "diamond"
    elif m["circ"] > 0.82 and m["fill"] < 0.86:
        s = "circle"
    else:
        s = "square"
    return ("open " if m["hollow"] else "filled ") + s


def overlay(img, pts, out_png, frame=None, labels=None):
    """Draw recovered markers (crosses, coloured by label) and the frame for checking."""
    o = img.copy()
    if frame is not None:
        cv2.rectangle(o, tuple(frame[:2]), tuple(frame[2:]), (0, 200, 0), 1)
    pal = [(0, 0, 255), (255, 0, 0), (0, 160, 0), (200, 0, 200), (0, 140, 255), (128, 128, 0), (0, 0, 0)]
    keys = sorted(set(labels)) if labels is not None else [None]
    for i, (x, y) in enumerate(pts):
        col = pal[keys.index(labels[i]) % len(pal)] if labels is not None else pal[0]
        cv2.drawMarker(o, (int(x), int(y)), col, cv2.MARKER_CROSS, 12, 2)
    cv2.imwrite(out_png, o)
    return out_png
