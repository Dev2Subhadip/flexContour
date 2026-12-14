"""Sensor geometry in millimetres.

Local frame: x across the strip (0 at one film edge), y along the strip from the
row-1 end (0 at the film end). Display rotation/mirroring is a separate, pure
coordinate transform (see `to_display` / `to_local`), applied identically to
footprints, outlines, the tail and the end labels.

Kinds of dimension are kept apart on purpose:
  body      film/body outline            centre   sensing-element centre spacing
  span      centre-to-centre span        footprint physical sensing-element size
  tail      connector tail
A pitch or a film width is never used as a physical sensing-element size: when
the element size is unknown the footprint is a *visualization* grid cell and
its area is reported as unknown (NaN).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .importer import canon

# Read from the "90 Deg Bend Sensor" / "Straight Sensor" drawings (mm).
DRAWING_DEFAULTS = dict(
    body_length=80.0,        # dim "80": sensing-strip film length
    film_width=6.0,          # dim "6": film width
    row_span_16=75.18,       # dim "75,18": first-to-last element centre, 16 rows
    row_pitch=75.18 / 15,    # = 5.012; drawing label "5,01" is this value rounded
    first_row_offset=2.4,    # dim "2,4": film end -> first row centre (interpretation)
    sensing_width=3.15,      # dim "3,15": width across the 3 sensing columns (interpretation)
    col_pitch=1.05,          # dim "1,05" = 3.15 / 3 (interpretation)
    elem_len=None,           # physical sensing-element size: NOT given by the drawings
    elem_wid=None,
    tail_length=150.0,       # dim "150"
    tail_width=6.0,          # dim "6" on the tail
    connector_width=10.0,    # dim "10"
)

MANUAL_DEFAULTS = dict(
    length=80.0, width=6.0,          # overall rectangle (along rows, across columns)
    spacing="tiled",                 # 'tiled' (evenly spaced) | 'explicit'
    row_pitch=5.0, col_pitch=2.0, row_offset=2.5, col_offset=1.0,
    elem_len=None, elem_wid=None,    # common physical footprint (along, across); None = unknown
    overrides={},                    # cell id -> [len, wid]
)


@dataclass
class Geometry:
    n_rows: int
    n_cols: int
    cells: list[str]
    cx: np.ndarray          # centre, across (local x)
    cy: np.ndarray          # centre, along (local y)
    fw: np.ndarray          # footprint size across
    fl: np.ndarray          # footprint size along
    physical: np.ndarray    # True where fw/fl are real sensing-element dimensions
    width: float            # body extent across
    length: float           # body extent along
    routing: str            # 'bend90' | 'straight' (only affects the tail)
    tail_length: float
    tail_width: float
    provisional: bool
    notes: list[dict] = field(default_factory=list)   # name, value, kind, source
    errors: list[str] = field(default_factory=list)
    footprint_label: str = ""

    @property
    def area(self) -> np.ndarray:
        """Physical sensing area in mm^2; NaN where the element size is not known."""
        return np.where(self.physical, self.fw * self.fl, np.nan)

    def bounds(self):
        """(x0, y0, x1, y1) per cell in the local frame."""
        return self.cx - self.fw / 2, self.cy - self.fl / 2, self.cx + self.fw / 2, self.cy + self.fl / 2

    def tail_polygon(self, draw_length: float | None = None) -> np.ndarray:
        """Tail outline (local frame), leaving the last-row end. Truncated to draw_length."""
        tl = self.tail_length if draw_length is None else min(draw_length, self.tail_length)
        W, L, tw = self.width, self.length, self.tail_width
        if self.routing == "straight":
            x0 = (W - tw) / 2
            return np.array([[x0, L], [x0 + tw, L], [x0 + tw, L + tl], [x0, L + tl]])
        return np.array([[0, L], [W + tl, L], [W + tl, L + tw], [0, L + tw]])


def _finish(n_rows, n_cols, xs, ys, fw, fl, phys, W, L, routing, tail, prov, notes, label, overrides=None):
    cells = [canon(r, c) for r in range(1, n_rows + 1) for c in range(1, n_cols + 1)]
    cx = np.tile(xs, n_rows).astype(float)
    cy = np.repeat(ys, n_cols).astype(float)
    k = len(cells)
    fw = np.full(k, float(fw))
    fl = np.full(k, float(fl))
    phys = np.full(k, bool(phys))
    for cid, (ol, ow) in (overrides or {}).items():
        if cid in cells:
            i = cells.index(cid)
            fl[i], fw[i], phys[i] = float(ol), float(ow), True
    g = Geometry(n_rows, n_cols, cells, cx, cy, fw, fl, phys, float(W), float(L), routing,
                 float(tail[0]), float(tail[1]), prov, notes, [], label)
    g.errors = validate(g)
    return g


def validate(g: Geometry) -> list[str]:
    e = []
    if g.n_rows < 1 or g.n_cols < 1:
        return ["Row and column counts must be positive."]
    if not (g.width > 0 and g.length > 0):
        e.append("Body length and width must be positive.")
    if (g.fw <= 0).any() or (g.fl <= 0).any():
        e.append("Footprint dimensions must be positive.")
    x0, y0, x1, y1 = g.bounds()
    tol = 1e-9
    out = (x0 < -tol) | (y0 < -tol) | (x1 > g.width + tol) | (y1 > g.length + tol)
    if out.any():
        e.append("Footprints outside the body bounds: " + ", ".join(np.array(g.cells)[out][:8])
                 + (" ..." if out.sum() > 8 else ""))
    if g.n_rows > 1 and np.any(np.diff(g.cy[:: g.n_cols]) <= 0):
        e.append("Row pitch must be positive.")
    if g.n_cols > 1 and np.any(np.diff(g.cx[: g.n_cols]) <= 0):
        e.append("Column pitch must be positive.")
    if g.n_rows > 1 and np.any(np.diff(g.cy[:: g.n_cols]) < g.fl[:-g.n_cols: g.n_cols] / 2 + g.fl[g.n_cols:: g.n_cols] / 2 - 1e-9):
        e.append("Footprints overlap along the strip (footprint length exceeds row pitch).")
    if g.n_cols > 1 and np.any(np.diff(g.cx[: g.n_cols]) < g.fw[: g.n_cols - 1] / 2 + g.fw[1: g.n_cols] / 2 - 1e-9):
        e.append("Footprints overlap across the strip (footprint width exceeds column pitch).")
    return e


def drawing_geometry(n_rows: int, n_cols: int, routing: str, params: dict | None = None) -> Geometry:
    p = {**DRAWING_DEFAULTS, **(params or {})}
    d = DRAWING_DEFAULTS
    ys = p["first_row_offset"] + np.arange(n_rows) * p["row_pitch"]
    xs = p["film_width"] / 2 + (np.arange(n_cols) - (n_cols - 1) / 2) * p["col_pitch"]
    known = p["elem_len"] and p["elem_wid"]
    if known:
        fl, fw, label = p["elem_len"], p["elem_wid"], "physical sensing-element footprint (user-entered)"
    else:
        # visualization tile: one pitch, trimmed so the end tiles stay inside the film
        fl = min(p["row_pitch"], 2 * ys[0], 2 * (p["body_length"] - ys[-1])) if n_rows else p["row_pitch"]
        fw = min(p["col_pitch"], 2 * xs[0], 2 * (p["film_width"] - xs[-1])) if n_cols else p["col_pitch"]
        label = "grid-cell visualization footprint (pitch-sized tile; physical sensing area unknown)"

    def src(key, text):
        return text if p[key] == d[key] else f"user-edited (drawing: {d[key]:g}); {text}"

    span = (n_rows - 1) * p["row_pitch"]
    notes = [
        dict(name="Body (film) length", value=p["body_length"], kind="body", source=src("body_length", 'drawing dim "80"')),
        dict(name="Film width", value=p["film_width"], kind="body", source=src("film_width", 'drawing dim "6"')),
        dict(name="Row pitch (centre spacing)", value=p["row_pitch"], kind="centre",
             source=src("row_pitch", 'derived: dim "75,18" / 15 intervals; drawing label "5,01" is rounded')),
        dict(name=f"Centre-to-centre span, {n_rows} rows", value=span, kind="span",
             source='(rows - 1) x row pitch; drawing dim "75,18" is the 16-row span'),
        dict(name="Film end to first row centre", value=p["first_row_offset"], kind="centre",
             source=src("first_row_offset", 'ASSUMPTION: drawing dim "2,4" read as end offset (80 - 75.18 = 4.82 = 2 x 2.41)')),
        dict(name="Column pitch (centre spacing)", value=p["col_pitch"], kind="centre",
             source=src("col_pitch", 'ASSUMPTION: dim "1,05" read as column pitch (3 x 1.05 = dim "3,15"); not dimensioned directly')),
        dict(name="Physical element length x width", value=(f"{p['elem_len']:g} x {p['elem_wid']:g}" if known else "unknown"),
             kind="footprint", source="user-entered" if known else "NOT in drawings; maps use labelled visualization tiles, area not reported"),
        dict(name="Tail length", value=p["tail_length"], kind="tail", source=src("tail_length", 'drawing dim "150"')),
        dict(name="Tail width", value=p["tail_width"], kind="tail", source=src("tail_width", 'drawing dim "6" (tail)')),
        dict(name="Connector width", value=p["connector_width"], kind="tail", source='drawing dim "10" (not drawn)'),
        dict(name='Dims "1,87", "0,87", "1,4"', value="unused", kind="unused",
             source="end-detail offsets whose applicability is ambiguous at drawing resolution"),
    ]
    if n_rows == 15:
        notes.append(dict(name="15-row placement", value="rows 1-15 start at the row-1 end", kind="centre",
                          source="ASSUMPTION: bend drawing shows 16 rows; straight drawing shows 15 starting 2.4 mm from the free end. "
                                 "Edit the first-row offset if the absent row is at the other end."))
    elif n_rows != 16 or n_cols != 3:
        notes.append(dict(name="Non-drawing grid", value=f"{n_rows} x {n_cols}", kind="centre",
                          source="ASSUMPTION: drawing pitches extrapolated to a grid the drawings do not show"))
    # Always provisional: column pitch, end offset and element size are interpretations.
    return _finish(n_rows, n_cols, xs, ys, fw, fl, bool(known), p["film_width"], p["body_length"], routing,
                   (p["tail_length"], p["tail_width"]), True, notes, label)


def manual_geometry(n_rows: int, n_cols: int, routing: str, params: dict | None = None,
                    tail=(150.0, 6.0)) -> Geometry:
    p = {**MANUAL_DEFAULTS, **(params or {})}
    L, W = float(p["length"]), float(p["width"])
    if p["spacing"] == "tiled":
        rp, cp = L / n_rows, W / n_cols
        ro, co = rp / 2, cp / 2
        spacing_src = "evenly spaced grid: overall rectangle tiled into rows x columns"
    else:
        rp, cp, ro, co = (float(p[k]) for k in ("row_pitch", "col_pitch", "row_offset", "col_offset"))
        spacing_src = "user-entered pitch and offsets"
    ys = ro + np.arange(n_rows) * rp
    xs = co + np.arange(n_cols) * cp
    known = p["elem_len"] and p["elem_wid"]
    if known:
        fl, fw, label = p["elem_len"], p["elem_wid"], "physical sensing-element footprint (user-entered)"
    else:
        fl, fw = rp, cp
        label = "grid-cell visualization footprint (pitch-sized tile; physical sensing area unknown)"
    notes = [
        dict(name="Overall length x width", value=f"{L:g} x {W:g}", kind="body", source="user-entered"),
        dict(name="Row / column pitch", value=f"{rp:g} / {cp:g}", kind="centre", source=spacing_src),
        dict(name="First centre offset (along / across)", value=f"{ro:g} / {co:g}", kind="centre", source=spacing_src),
        dict(name="Element length x width", value=(f"{fl:g} x {fw:g}" if known else "unknown"), kind="footprint",
             source="user-entered" if known else "not supplied; visualization tiles, area not reported"),
    ]
    return _finish(n_rows, n_cols, xs, ys, fw, fl, bool(known), W, L, routing, tail, False, notes, label,
                   p.get("overrides"))


def build_geometry(grid: dict, geom_cfg: dict) -> Geometry:
    if geom_cfg["mode"] == "manual":
        dp = {**DRAWING_DEFAULTS, **geom_cfg.get("drawing", {})}
        return manual_geometry(grid["rows"], grid["cols"], geom_cfg["routing"], geom_cfg.get("manual"),
                               (dp["tail_length"], dp["tail_width"]))
    return drawing_geometry(grid["rows"], grid["cols"], geom_cfg["routing"], geom_cfg.get("drawing"))


# --- display transform ------------------------------------------------------
def _fwd(x, y, rotation, mirror):
    u, v = np.asarray(x, float), -np.asarray(y, float)   # row 1 at the top for rotation 0
    if mirror:
        u = -u
    for _ in range((int(rotation) // 90) % 4):            # 90 deg counter-clockwise steps
        u, v = -v, u
    return u, v


def _shift(g: Geometry, rotation, mirror):
    cu, cv = _fwd([0, g.width, 0, g.width], [0, 0, g.length, g.length], rotation, mirror)
    return cu.min(), cv.min(), cu.max() - cu.min(), cv.max() - cv.min()


def display_size(g: Geometry, disp: dict):
    """(width, height) of the body in display mm."""
    return _shift(g, disp["rotation"], disp["mirror"])[2:]


def to_display(g: Geometry, x, y, disp: dict):
    """Local (x, y) -> display (X, Y), Y up, body bounding box starting at (0, 0)."""
    u, v = _fwd(x, y, disp["rotation"], disp["mirror"])
    u0, v0, _, _ = _shift(g, disp["rotation"], disp["mirror"])
    return u - u0, v - v0


def to_local(g: Geometry, X, Y, disp: dict):
    """Inverse of to_display."""
    u0, v0, _, _ = _shift(g, disp["rotation"], disp["mirror"])
    u, v = np.asarray(X, float) + u0, np.asarray(Y, float) + v0
    for _ in range((int(disp["rotation"]) // 90) % 4):
        u, v = v, -u
    if disp["mirror"]:
        u = -u
    return u, -v
