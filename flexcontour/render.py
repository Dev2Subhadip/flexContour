"""Pressure-map rendering. One raster and one scene feed both renderers:
Plotly (interactive views) and Matplotlib (PNG and animation frames).

The raster only ever contains (a) the footprint of a valid active cell at its
measured value and (b), in smooth mode, bilinear patches between four mutually
adjacent valid active cells. Inactive, missing and unmapped cells stay NaN, so
nothing is bridged across a masked strip or a gap; sparse or collinear
selections have no complete 2x2 neighbourhood and fall back to footprints.
"""
from __future__ import annotations

import colorsys

import numpy as np

from .geometry import Geometry, display_size, to_display, to_local

ACTIVE_COLOR = "#00A651"     # green outline
INACTIVE_COLOR = "#E6B800"   # yellow outline
MISSING_COLOR = "#555555"
SELECT_COLOR = "#FF00FF"
INACTIVE_FILL = "#F2F2F2"


def band_colors(n: int) -> list[str]:
    """Abaqus-style stepped rainbow, blue (low) to red (high)."""
    out = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb((2 / 3) * (1 - i / max(n - 1, 1)), 1.0, 1.0)
        out.append(f"#{round(r * 255):02X}{round(g * 255):02X}{round(b * 255):02X}")
    return out


def band_levels(vmin: float, vmax: float, n: int) -> np.ndarray:
    return np.linspace(vmin, vmax, n + 1)


def fmt(v: float) -> str:
    return f"{v:.4g}"


def raster(g: Geometry, disp: dict, values, smooth: bool = False, n_long: int = 800):
    """Display-space raster (row 0 at display Y = 0). Returns (Z, mm_per_pixel)."""
    values = np.asarray(values, float)
    res = max(g.width, g.length) / n_long
    nx, ny = int(np.ceil(g.width / res)), int(np.ceil(g.length / res))
    Z = np.full((ny, nx), np.nan)
    x0, y0, x1, y1 = g.bounds()
    ix = lambda v: int(np.clip(round(v / res), 0, nx))
    iy = lambda v: int(np.clip(round(v / res), 0, ny))
    for i in np.flatnonzero(np.isfinite(values)):
        Z[iy(y0[i]):max(iy(y1[i]), iy(y0[i]) + 1), ix(x0[i]):max(ix(x1[i]), ix(x0[i]) + 1)] = values[i]
    if smooth and g.n_rows > 1 and g.n_cols > 1:
        v2 = values.reshape(g.n_rows, g.n_cols)
        xs, ys = g.cx[: g.n_cols], g.cy[:: g.n_cols]
        px, py = (np.arange(nx) + 0.5) * res, (np.arange(ny) + 0.5) * res
        for r in range(g.n_rows - 1):
            for c in range(g.n_cols - 1):
                q = v2[r:r + 2, c:c + 2]
                if not np.isfinite(q).all():
                    continue
                mx = (px >= xs[c]) & (px <= xs[c + 1])
                my = (py >= ys[r]) & (py <= ys[r + 1])
                u = ((px[mx] - xs[c]) / (xs[c + 1] - xs[c]))[None, :]
                w = ((py[my] - ys[r]) / (ys[r + 1] - ys[r]))[:, None]
                Z[np.ix_(my, mx)] = (q[0, 0] * (1 - u) * (1 - w) + q[0, 1] * u * (1 - w)
                                     + q[1, 0] * (1 - u) * w + q[1, 1] * u * w)
    DW, DH = display_size(g, disp)
    nX, nY = int(np.ceil(DW / res)), int(np.ceil(DH / res))
    X, Y = np.meshgrid((np.arange(nX) + 0.5) * res, (np.arange(nY) + 0.5) * res)
    lx, ly = to_local(g, X, Y, disp)
    return Z[np.clip((ly / res).astype(int), 0, ny - 1), np.clip((lx / res).astype(int), 0, nx - 1)], res


def scene(g: Geometry, disp: dict) -> dict:
    """Display-space primitives shared by both renderers."""
    x0, y0, x1, y1 = g.bounds()
    ax, ay = to_display(g, x0, y0, disp)
    bx, by = to_display(g, x1, y1, disp)
    cx, cy = to_display(g, g.cx, g.cy, disp)
    DW, DH = display_size(g, disp)
    tail = g.tail_polygon(None if disp.get("show_tail") else g.tail_width)
    tx, ty = to_display(g, tail[:, 0], tail[:, 1], disp)
    m = 0.04 * g.length + 1.0
    last_y = g.length + m + (g.tail_width if g.routing == "bend90" else 0.0)
    ex, ey = to_display(g, [g.width / 2, g.width / 2], [-m, last_y], disp)
    xs = np.r_[0, DW, tx, ex]
    ys = np.r_[0, DH, ty, ey]
    pad = 0.03 * max(DW, DH) + 1.0
    return dict(
        rects=np.c_[np.minimum(ax, bx), np.minimum(ay, by), np.maximum(ax, bx), np.maximum(ay, by)],
        cx=cx, cy=cy, body=(0.0, 0.0, DW, DH), tail=np.c_[tx, ty],
        ends=[(float(ex[0]), float(ey[0]), disp["label_first"]), (float(ex[1]), float(ey[1]), disp["label_last"])],
        xlim=(float(xs.min() - pad), float(xs.max() + pad)), ylim=(float(ys.min() - pad), float(ys.max() + pad)),
        tail_note="connector tail (full length)" if disp.get("show_tail") else "connector tail (truncated)",
    )


def stretch(disp: dict) -> tuple[float, float]:
    """(x, y) display stretch. Physical aspect is (1, 1); 'exaggerate' widens the across-strip direction only
    and is always labelled as not to scale."""
    e = max(float(disp.get("exaggerate", 1.0) or 1.0), 1.0)
    return (e, 1.0) if (int(disp["rotation"]) // 90) % 2 == 0 else (1.0, e)


def axis_titles(disp: dict) -> tuple[str, str]:
    sx, sy = stretch(disp)
    note = lambda s: f" (×{s:g}, not to scale)" if s != 1 else ""
    return f"display X [mm]{note(sx)}", f"display Y [mm]{note(sy)}"


def cell_status(values, active, mapped) -> np.ndarray:
    """'active' | 'inactive' | 'missing' (active but no valid reading) | 'unmapped'."""
    st = np.where(active, "active", "inactive").astype(object)
    st[np.asarray(active) & ~np.isfinite(values)] = "missing"
    st[~np.asarray(mapped)] = "unmapped"
    return st


# --- Plotly -------------------------------------------------------------------
def plotly_map(g: Geometry, disp: dict, cells, values, active, mapped, limits, n_bands, unit, title="",
               smooth=False, selected=None, show_values=True):
    import plotly.graph_objects as go

    sc = scene(g, disp)
    values = np.asarray(values, float)
    status = cell_status(values if show_values else np.zeros(len(cells)), active, mapped)
    fig = go.Figure()
    lv = band_levels(*limits, n_bands)
    if show_values:
        Z, res = raster(g, disp, values, smooth)
        cols = band_colors(n_bands)
        scale = [[j / n_bands, cols[min(i, n_bands - 1)]] for i in range(n_bands) for j in (i, i + 1)]
        fig.add_trace(go.Heatmap(
            z=Z, x0=res / 2, dx=res, y0=res / 2, dy=res, zmin=limits[0], zmax=limits[1], colorscale=scale,
            hoverinfo="skip", zsmooth=False,
            colorbar=dict(title=dict(text=f"Pressure [{unit}]<br>{n_bands} bands", side="top"), tickvals=lv,
                          ticktext=[fmt(v) for v in lv], len=0.9, outlinewidth=1, thickness=18)))
    shapes = [dict(type="rect", x0=0, y0=0, x1=sc["body"][2], y1=sc["body"][3], line=dict(color="#888", width=1),
                   layer="below", fillcolor="white"),
              dict(type="path", path="M " + " L ".join(f"{x},{y}" for x, y in sc["tail"]) + " Z",
                   line=dict(color="#888", width=1, dash="dot"), layer="below")]
    for i, (rx0, ry0, rx1, ry1) in enumerate(sc["rects"]):
        s = status[i]
        shapes.append(dict(
            type="rect", x0=rx0, y0=ry0, x1=rx1, y1=ry1,
            line=dict(color=ACTIVE_COLOR if s == "active" else INACTIVE_COLOR if s == "inactive" else MISSING_COLOR,
                      width=1.5, dash="solid" if s == "active" else "dash" if s == "inactive" else "dot"),
            fillcolor=INACTIVE_FILL if s != "active" or not show_values else "rgba(0,0,0,0)"))
    if selected in cells:
        rx0, ry0, rx1, ry1 = sc["rects"][cells.index(selected)]
        shapes.append(dict(type="rect", x0=rx0, y0=ry0, x1=rx1, y1=ry1, line=dict(color=SELECT_COLOR, width=3)))
    area = g.area
    hover = [
        f"<b>{c}</b> ({status[i]})<br>value: {fmt(values[i]) + ' ' + unit if np.isfinite(values[i]) else '—'}"
        f"<br>centre: ({sc['cx'][i]:.2f}, {sc['cy'][i]:.2f}) mm"
        f"<br>footprint: {g.fl[i]:.3g} × {g.fw[i]:.3g} mm"
        + (f" = {area[i]:.3g} mm²" if g.physical[i] else " (visualization tile, area unknown)")
        for i, c in enumerate(cells)]
    sym = {"active": "circle-open", "inactive": "line-ew", "missing": "x-thin", "unmapped": "x-thin"}
    fig.add_trace(go.Scatter(
        x=sc["cx"], y=sc["cy"], mode="markers+text" if disp.get("show_ids") else "markers",
        text=cells, textposition="middle right", textfont=dict(size=9, color="#222"),
        marker=dict(size=[3 if s == "active" else 6 for s in status], symbol=[sym[s] for s in status],
                    color="#222", opacity=0.6, line=dict(width=1, color="#222")),
        customdata=cells, hovertext=hover, hoverinfo="text", showlegend=False, name="cells"))
    for name, color, dash in (("Active", ACTIVE_COLOR, "solid"), ("Inactive", INACTIVE_COLOR, "dash"),
                              ("Missing / unmapped ×", MISSING_COLOR, "dot")):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=color, dash=dash, width=3),
                                 name=name))
    for x, y, text in sc["ends"]:
        fig.add_annotation(x=x, y=y, text=f"<b>{text}</b>", showarrow=False, font=dict(size=14, color="#111"),
                           bgcolor="rgba(255,255,255,0.85)")
    zoom = float(disp.get("zoom", 7.0))
    sx, sy = stretch(disp)
    xt, yt = axis_titles(disp)
    w = (sc["xlim"][1] - sc["xlim"][0]) * zoom * sx
    h = (sc["ylim"][1] - sc["ylim"][0]) * zoom * sy
    fig.update_layout(
        shapes=shapes, title=dict(text=title, font=dict(size=13)), width=int(w + 300), height=int(h + 170),
        margin=dict(l=60, r=20, t=50, b=110), plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", y=0.0, yanchor="bottom", yref="container", x=0),
        xaxis=dict(title=xt, range=sc["xlim"], constrain="domain", scaleanchor="y", scaleratio=sx / sy,
                   showgrid=False, zeroline=False),
        yaxis=dict(title=yt, range=sc["ylim"], constrain="domain", showgrid=False, zeroline=False),
        clickmode="event+select", dragmode="pan")
    return fig


# --- Matplotlib -----------------------------------------------------------------
class MplMap:
    """Static scene drawn once; `update(values)` swaps the raster and missing markers (used per video frame)."""

    def __init__(self, ax, g: Geometry, disp: dict, cells, active, mapped, limits, n_bands, unit, smooth=False,
                 colorbar=True):
        from matplotlib.colors import BoundaryNorm, ListedColormap
        from matplotlib.lines import Line2D
        from matplotlib.patches import Polygon, Rectangle

        self.g, self.disp, self.smooth = g, disp, smooth
        self.active, self.mapped = np.asarray(active, bool), np.asarray(mapped, bool)
        self.sc = sc = scene(g, disp)
        lv = band_levels(*limits, n_bands)
        cmap = ListedColormap(band_colors(n_bands)).with_extremes(bad=(0, 0, 0, 0))
        _, _, DW, DH = sc["body"]
        ax.add_patch(Rectangle((0, 0), DW, DH, fc="white", ec="#888", lw=0.8, zorder=0))
        ax.add_patch(Polygon(sc["tail"], closed=True, fc="none", ec="#888", lw=0.8, ls=":", zorder=0))
        Z0, _ = raster(g, disp, np.full(len(cells), np.nan), smooth)
        self.im = ax.imshow(Z0, origin="lower", extent=(0, DW, 0, DH), cmap=cmap,
                            norm=BoundaryNorm(lv, n_bands, clip=True), interpolation="nearest", zorder=1)
        for i, (x0, y0, x1, y1) in enumerate(sc["rects"]):
            act = self.active[i] and self.mapped[i]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=not act, fc=INACTIVE_FILL,
                                   ec=ACTIVE_COLOR if act else INACTIVE_COLOR if self.mapped[i] else MISSING_COLOR,
                                   lw=0.9, ls="-" if act else "--", zorder=2))
        self.miss = ax.scatter([], [], marker="x", s=18, c=MISSING_COLOR, lw=1, zorder=3)
        for x, y, text in sc["ends"]:
            ax.text(x, y, text, ha="center", va="center", fontsize=10, fontweight="bold", zorder=4,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
        ax.set_xlim(*sc["xlim"])
        ax.set_ylim(*sc["ylim"])
        sx, sy = stretch(disp)
        ax.set_aspect(sy / sx)
        xt, yt = axis_titles(disp)
        ax.set_xlabel(xt)
        ax.set_ylabel(yt)
        ax.legend(handles=[Line2D([], [], color=ACTIVE_COLOR, lw=2, label="Active"),
                           Line2D([], [], color=INACTIVE_COLOR, lw=2, ls="--", label="Inactive"),
                           Line2D([], [], color=MISSING_COLOR, marker="x", ls="", label="Missing")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.12 if DH * sy >= DW * sx else -0.45), ncol=3,
                  fontsize=7, frameon=False)
        if colorbar:
            cb = ax.figure.colorbar(self.im, ax=ax, ticks=lv, fraction=0.08, pad=0.04)
            cb.ax.set_yticklabels([fmt(v) for v in lv], fontsize=7)
            cb.set_label(f"Pressure [{unit}]")

    def update(self, values):
        values = np.asarray(values, float)
        Z, _ = raster(self.g, self.disp, values, self.smooth)
        self.im.set_data(np.ma.masked_invalid(Z))
        m = (self.active & ~np.isfinite(values)) | ~self.mapped
        self.miss.set_offsets(np.c_[self.sc["cx"][m], self.sc["cy"][m]] if m.any() else np.empty((0, 2)))
