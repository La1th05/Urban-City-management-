"""Unified PySide6 desktop studio for the 4-stage CityRL project.

Integrates:
- Member 1: MAE encoder 3-seed probe summaries and local embedding inspection.
- Member 2: Pixel/vector Land Layout Planner, adaptive Google Maps importer,
  screenshot underlay slider, undo/redo, and street health analytics.
- Member 3: Zoning & Transit RL on procedural cities or imported/painted maps
  (via encoders.map_adapter crossing-based road graphs).
- Member 4: Stage 3-4 baselines, Masked PPO training/evaluation, and district equity.
- Per-map report generator: map_report.gui.PlotsDialog integration.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QPointF, QProcess, QProcessEnvironment, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QShortcut,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

PROJECT_ROOT = Path(__file__).resolve().parent
UNDO_LIMIT = 50

COLORS: dict[str, str] = {
    "Street": "#6b6b6b",
    "Green": "#2e9e4f",
    "House": "#e8b23a",
    "Building": "#d3543c",
    "Commercial": "#7d5bbe",
    "Water": "#3a7bd5",
    "Out of bound": "#111111",
    "Terrain": "#8a6f4d",
}
LABEL_ORDER = list(COLORS.keys())
DEFAULT_LAND_USE_FALLBACK = ["Terrain", "House", "Commercial", "Building", "Green"]


def get_project_grid_schema() -> tuple[int, int, list[str]]:
    """Return (H, W, land_use_names) from common.get_settings() with a safe fallback."""
    try:
        from common import get_settings

        cfg = get_settings()
        return int(cfg.H), int(cfg.W), [str(x) for x in cfg.LAND_USE]
    except Exception:
        return 20, 20, list(DEFAULT_LAND_USE_FALLBACK)


DEFAULT_PLAN_CELLS = 400


def plan_grid_for(h: int, w: int, cells: int = DEFAULT_PLAN_CELLS) -> tuple[int, int]:
    """Planning grid (H, W) for an h x w canvas: about `cells` cells with the canvas's aspect
    ratio (300 x 200 -> 16 x 24), from encoders.map_adapter.plan_grid. The agents plan on it;
    the plan is painted back onto the canvas at its full size."""
    try:
        from encoders.map_adapter import plan_grid

        return plan_grid(h, w, cells)
    except Exception:
        cells = max(16, int(cells))
        W = max(4, min(w, int(round((cells * w / h) ** 0.5))))
        return max(4, min(h, int(round(W * h / w)))), W


def map_land_use_name_to_canvas_label(name: str, idx: int) -> str:
    """Map a simulator LAND_USE class name to one of the canvas palette keys."""
    low = name.strip().lower()
    if any(k in low for k in ("water", "river", "lake", "sea")):
        return "Water"
    if any(k in low for k in ("road", "street", "highway", "transit")):
        return "Street"
    if any(k in low for k in ("res", "house", "home", "housing")):
        return "House"
    if any(k in low for k in ("comm", "shop", "retail", "office", "mixed")):
        return "Commercial"
    if any(k in low for k in ("ind", "factory", "build", "civic", "infra")):
        return "Building"
    if any(k in low for k in ("green", "park", "forest", "veg", "crop", "pasture", "agri")):
        return "Green"
    if any(k in low for k in ("empty", "vacant", "open", "terrain", "undevel", "bare")):
        return "Terrain"
    return DEFAULT_LAND_USE_FALLBACK[idx % len(DEFAULT_LAND_USE_FALLBACK)]


def reshape_grid_array(arr: np.ndarray, rows: int, cols: int) -> Optional[np.ndarray]:
    """Reshape a 1D (rows*cols,) or 2D (rows, cols) numpy array cleanly."""
    if arr.ndim == 2 and arr.shape == (rows, cols):
        return arr
    if arr.ndim == 1 and arr.size == rows * cols:
        return arr.reshape(rows, cols)
    if arr.ndim == 3 and arr.shape[:2] == (rows, cols):
        return np.argmax(arr, axis=-1)
    return None


# =========== IMAGE IMPORT (Google Maps map view, adaptive road detection) ===========
IMPORT_MAX_SIDE = 300
DETECT_MAX_SIDE = 800
LINE_MAX = 40

HUE_GREEN = (75, 170)
HUE_WATER = (170, 260)
SAT_MIN = 25
ROAD_HUE_MAX = 65
SAT_ROAD = 50
ROAD_VAL_MIN = 140
ROAD_WHITE_VAL = 252
ROAD_WHITE_SAT = 20
ROAD_WHITE_ABOVE_LAND = 4
VOTE_MIN_PCT = 0.5
STREET_MIN_PCT = 0.2
VOTE_RATIO = 2
CROP_MARGIN_CELLS = 10
BRIDGE_PASSES = 1  # gap-closing passes; more passes fill narrow blocks in dense maps

# Road modes. On a zoomed-out city view (e.g. OpenStreetMap), small white streets run through
# almost every agent cell, so the street graph links everything and routes can go anywhere.
# "Main roads only" keeps the coloured roads (yellow / orange / red: primary, trunk, motorway).
ROAD_MODES = ("Auto", "All streets", "Main roads only")
MAIN_ROADS_AUTO_PCT = 0.30  # Auto: switch when all streets cover more than this share of land
MAIN_ROADS_MIN_PCT = 0.03  # ...and main roads still cover at least this share


def pixel_label(r: int, g: int, b: int, white_val: int = ROAD_WHITE_VAL) -> Optional[str]:
    """Classify one scan pixel into 'Water' / 'Green' / 'Street' / None."""
    lab = pixel_label_ex(r, g, b, white_val)
    return "Street" if lab == "Main" else lab


def pixel_label_ex(r: int, g: int, b: int, white_val: int = ROAD_WHITE_VAL) -> Optional[str]:
    """Like pixel_label, but coloured (main) roads come back as 'Main' and white ones as 'Street'."""
    mx = max(r, g, b)
    mn = min(r, g, b)
    d = mx - mn
    if d == 0:
        h = 0.0
    elif mx == r:
        h = 60 * ((g - b) / d)
    elif mx == g:
        h = 60 * (2 + (b - r) / d)
    else:
        h = 60 * (4 + (r - g) / d)
    if h < 0:
        h += 360
    s = 255 * d / mx if mx else 0
    v = mx
    if HUE_WATER[0] <= h <= HUE_WATER[1] and s >= SAT_MIN and v >= 120:
        return "Water"
    if HUE_GREEN[0] <= h <= HUE_GREEN[1] and s >= SAT_MIN and v >= 100:
        return "Green"
    warm = h <= ROAD_HUE_MAX or h >= 330
    if warm and s >= SAT_ROAD and v >= ROAD_VAL_MIN:
        return "Main"
    if s <= ROAD_WHITE_SAT and v >= white_val:
        return "Street"
    return None


def land_brightness(
    buf: bytes,
    bpr: int,
    dw: int,
    dh: int,
    gw: int,
    gh: int,
    is_inside: list[list[bool]],
) -> Optional[int]:
    """90th percentile brightness of bright colorless non-road land pixels inside the loop."""
    vals: list[int] = []
    step = max(1, (dw * dh) // 60000)
    i = 0
    for dy in range(dh):
        base = dy * bpr
        grow = dy * gh // dh
        for dx in range(dw):
            i += 1
            if i % step or not is_inside[grow][dx * gw // dw]:
                continue
            o = base + dx * 4
            b, g, r = buf[o], buf[o + 1], buf[o + 2]
            mx = max(r, g, b)
            if 200 <= mx < 253 and 255 * (mx - min(r, g, b)) / mx <= ROAD_WHITE_SAT:
                vals.append(mx)
    if not vals:
        return None
    vals.sort()
    return vals[int(len(vals) * 0.9)]


def classify_import(
    original: QImage,
    parent: Optional[QWidget] = None,
    _crop: bool = True,
    road_mode: str = "Auto",
) -> tuple[Optional[list[list[str]]], dict[str, Any]]:
    """Convert a map screenshot with a closed black loop into (grid, diagnostics).

    road_mode: "All streets", "Main roads only", or "Auto" (main roads only when all
    streets would cover more than MAIN_ROADS_AUTO_PCT of the land)."""
    k = min(1.0, IMPORT_MAX_SIDE / max(original.width(), original.height()))
    gw = max(1, round(original.width() * k))
    gh = max(1, round(original.height() * k))
    dk = min(1.0, DETECT_MAX_SIDE / max(original.width(), original.height()))
    detect = original.scaled(
        max(1, round(original.width() * dk)),
        max(1, round(original.height() * dk)),
        Qt.IgnoreAspectRatio,
        Qt.FastTransformation,
    ).convertToFormat(QImage.Format_ARGB32)
    dw, dh = detect.width(), detect.height()

    line = [[False] * gw for _ in range(gh)]
    buf = detect.constBits().tobytes()
    bpr = detect.bytesPerLine()
    line_found = 0
    for dy in range(dh):
        base = dy * bpr
        lrow = line[dy * gh // dh]
        for dx in range(dw):
            o = base + dx * 4
            if buf[o + 2] <= LINE_MAX and buf[o + 1] <= LINE_MAX and buf[o] <= LINE_MAX:
                lrow[dx * gw // dw] = True
                line_found += 1
    if line_found == 0:
        QMessageBox.warning(
            parent,
            "Import",
            "No black line found in this image.\n"
            "Draw a black line around your area in Google Maps and\n"
            "screenshot it with the whole line visible.",
        )
        return None, {}

    grown = [row[:] for row in line]
    for r in range(gh):
        for c in range(gw):
            if not line[r][c] and (
                (r > 0 and line[r - 1][c])
                or (r < gh - 1 and line[r + 1][c])
                or (c > 0 and line[r][c - 1])
                or (c < gw - 1 and line[r][c + 1])
            ):
                grown[r][c] = True
    line = grown

    outside = [[False] * gw for _ in range(gh)]
    stack = [(0, c) for c in range(gw)] + [(gh - 1, c) for c in range(gw)]
    stack += [(r, 0) for r in range(gh)] + [(r, gw - 1) for r in range(gh)]
    while stack:
        r, c = stack.pop()
        if 0 <= r < gh and 0 <= c < gw and not outside[r][c] and not line[r][c]:
            outside[r][c] = True
            stack.append((r + 1, c))
            stack.append((r - 1, c))
            stack.append((r, c + 1))
            stack.append((r, c - 1))

    inside = [[not line[r][c] and not outside[r][c] for c in range(gw)] for r in range(gh)]

    seen = [[False] * gw for _ in range(gh)]
    best: list[tuple[int, int]] = []
    for r in range(gh):
        for c in range(gw):
            if not inside[r][c] or seen[r][c]:
                continue
            comp: list[tuple[int, int]] = []
            stack = [(r, c)]
            seen[r][c] = True
            while stack:
                cr, cc = stack.pop()
                comp.append((cr, cc))
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < gh and 0 <= nc < gw and inside[nr][nc] and not seen[nr][nc]:
                        seen[nr][nc] = True
                        stack.append((nr, nc))
            if len(comp) > len(best):
                best = comp

    if len(best) < max(8, gw * gh // 2000):
        QMessageBox.warning(
            parent,
            "Import",
            "A black line was found, but no big closed loop came out of it.\n"
            "The line is probably open or cut off by the image edge.\n"
            "Close the loop fully inside the screenshot and try again.",
        )
        return None, {}

    if _crop:
        rs = [r for r, _ in best]
        cs = [c for _, c in best]
        top, bot = min(rs), max(rs)
        left, right = min(cs), max(cs)
        gains = (bot - top + 1) < gh * 0.95 or (right - left + 1) < gw * 0.95
        if gains:
            m = round(CROP_MARGIN_CELLS / k)
            x0 = max(0, int(left / k) - m)
            y0 = max(0, int(top / k) - m)
            x1 = min(original.width(), int((right + 1) / k) + m)
            y1 = min(original.height(), int((bot + 1) / k) + m)
            if x1 - x0 > 5 and y1 - y0 > 5:
                return classify_import(
                    original.copy(x0, y0, x1 - x0, y1 - y0),
                    parent=parent,
                    _crop=False,
                    road_mode=road_mode,
                )

    seen_l = [[False] * gw for _ in range(gh)]
    comps: list[list[tuple[int, int]]] = []
    for r in range(gh):
        for c in range(gw):
            if not line[r][c] or seen_l[r][c]:
                continue
            comp = []
            stack = [(r, c)]
            seen_l[r][c] = True
            while stack:
                cr, cc = stack.pop()
                comp.append((cr, cc))
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < gh and 0 <= nc < gw and line[nr][nc] and not seen_l[nr][nc]:
                        seen_l[nr][nc] = True
                        stack.append((nr, nc))
            comps.append(comp)
    main_i = max(range(len(comps)), key=lambda i: len(comps[i]))

    is_inside = [[False] * gw for _ in range(gh)]
    for r, c in best:
        is_inside[r][c] = True
    for i, comp in enumerate(comps):
        if i == main_i:
            continue
        touches = any(
            any(
                0 <= nr < gh and 0 <= nc < gw and is_inside[nr][nc]
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
            )
            for r, c in comp
        )
        if touches:
            for r, c in comp:
                is_inside[r][c] = True

    ppc = (dw * dh) / (gw * gh)
    vote_min = max(1, round(ppc * VOTE_MIN_PCT))
    # ceil, not round: with ~7 scan pixels per cell, round() made a single pixel
    # (an anti-aliased edge or a label halo) enough for a street cell.
    street_min = max(1, math.ceil(ppc * STREET_MIN_PCT))

    land_v = land_brightness(buf, bpr, dw, dh, gw, gh, is_inside)
    white_val = ROAD_WHITE_VAL
    if land_v is not None:
        white_val = max(225, min(ROAD_WHITE_VAL, land_v + ROAD_WHITE_ABOVE_LAND))

    votes_w = [[0] * gw for _ in range(gh)]
    votes_g = [[0] * gw for _ in range(gh)]
    votes_s = [[0] * gw for _ in range(gh)]
    votes_m = [[0] * gw for _ in range(gh)]  # coloured (main) road pixels; also counted in votes_s
    for dy in range(dh):
        base = dy * bpr
        grow = dy * gh // dh
        for dx in range(dw):
            ccol = dx * gw // dw
            if not is_inside[grow][ccol]:
                continue
            o = base + dx * 4
            lab = pixel_label_ex(buf[o + 2], buf[o + 1], buf[o], white_val)
            if lab == "Water":
                votes_w[grow][ccol] += 1
            elif lab == "Green":
                votes_g[grow][ccol] += 1
            elif lab == "Street":
                votes_s[grow][ccol] += 1
            elif lab == "Main":
                votes_s[grow][ccol] += 1
                votes_m[grow][ccol] += 1

    def build_grid(sv: list[list[int]]) -> list[list[str]]:
        """Label every cell from the votes, with sv as the street votes; then close gaps."""
        grid: list[list[str]] = []
        for r in range(gh):
            row: list[str] = []
            for c in range(gw):
                if not is_inside[r][c]:
                    row.append("Out of bound")
                    continue
                pairs = sorted(
                    (
                        ("Water", votes_w[r][c]),
                        ("Green", votes_g[r][c]),
                        ("Street", sv[r][c]),
                    ),
                    key=lambda t: t[1],
                    reverse=True,
                )
                (name1, n1), (_, n2) = pairs[0], pairs[1]
                if n1 >= vote_min and n1 >= VOTE_RATIO * n2:
                    row.append(name1)
                elif sv[r][c] >= street_min and sv[r][c] * VOTE_RATIO >= votes_w[r][c]:
                    row.append("Street")
                else:
                    row.append("Terrain")
            grid.append(row)

        def st(r0: int, c0: int) -> bool:
            return 0 <= r0 < gh and 0 <= c0 < gw and grid[r0][c0] == "Street"

        def bridge_fill() -> None:
            for _ in range(BRIDGE_PASSES):
                promo: list[tuple[int, int]] = []
                for r in range(gh):
                    for c in range(gw):
                        if not is_inside[r][c] or grid[r][c] != "Terrain":
                            continue
                        if (
                            (st(r, c - 1) and st(r, c + 1))
                            or (st(r - 1, c) and st(r + 1, c))
                            or (st(r - 1, c - 1) and st(r + 1, c + 1))
                            or (st(r - 1, c + 1) and st(r + 1, c - 1))
                        ):
                            promo.append((r, c))
                if not promo:
                    break
                for r, c in promo:
                    grid[r][c] = "Street"

        bridge_fill()

        for r in range(gh - 1):
            for c in range(gw - 1):
                tl = grid[r][c] == "Street"
                tr = grid[r][c + 1] == "Street"
                bl = grid[r + 1][c] == "Street"
                br = grid[r + 1][c + 1] == "Street"
                if tl and br and not tr and not bl:
                    if grid[r][c + 1] == "Terrain":
                        grid[r][c + 1] = "Street"
                    elif grid[r + 1][c] == "Terrain":
                        grid[r + 1][c] = "Street"
                elif bl and tr and not tl and not br:
                    if grid[r + 1][c] == "Terrain":
                        grid[r + 1][c] = "Street"
                    elif grid[r][c + 1] == "Terrain":
                        grid[r][c + 1] = "Street"
        bridge_fill()
        return grid

    land_n = max(1, len(best))
    grid_all = build_grid(votes_s)
    all_pct = sum(row.count("Street") for row in grid_all) / land_n
    grid_main = build_grid(votes_m)
    main_pct = sum(row.count("Street") for row in grid_main) / land_n
    if road_mode == "Main roads only":
        use_main = True
    elif road_mode == "All streets":
        use_main = False
    else:
        use_main = all_pct > MAIN_ROADS_AUTO_PCT and main_pct >= MAIN_ROADS_MIN_PCT
    grid = grid_main if use_main else grid_all

    diag = {
        "image": original,
        "land_v": land_v,
        "white_val": white_val,
        "street_cells": sum(row.count("Street") for row in grid),
        "land_cells": len(best),
        "road_mode": road_mode,
        "roads_used": "main" if use_main else "all",
        "all_streets_pct": 100.0 * all_pct,
        "main_roads_pct": 100.0 * main_pct,
    }
    return grid, diag


# =========== GRID CANVAS ===========
class GridCanvas(QWidget):
    """Fast cached pixel grid + Taubin vectorization + screenshot underlay + RL overlays."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        on_change: Optional[Any] = None,
        on_hover: Optional[Any] = None,
    ):
        super().__init__(parent)
        self.rows = 0
        self.cols = 0
        self.cells: list[list[Optional[str]]] = []
        self.painting = False
        self.paint_value: Optional[str] = None
        self.current_label: str = "Street"
        self.view_mode: str = "pixels"
        self.zoom = 1.0
        self.brush = 1
        self.spacing = 0
        self.hover_cell: Optional[tuple[int, int]] = None
        self.vec_paths: list[tuple[str, QPainterPath]] = []
        self._vec_dirty = True

        # History & fast 1-px-per-cell cache
        self.undo_stack: list[tuple[int, int, list[list[Optional[str]]]]] = []
        self.redo_stack: list[tuple[int, int, list[list[Optional[str]]]]] = []
        self.overlay: Optional[QImage] = None
        self.overlay_opacity: float = 0.0
        self._img: Optional[QImage] = None
        self._img_dirty = True

        self.on_change = on_change
        self.on_hover = on_hover

        # Stage 1-4 overlay data
        self.transit_edges: list[tuple[int, int]] = []
        self.street_edges: list[tuple[int, int]] = []
        self.street_mask: Optional[np.ndarray] = None
        self.show_transit: bool = True
        self.show_streets: bool = True
        self.overlays: dict[str, np.ndarray] = {}
        self.active_overlay: str = "None"
        self.handoff_meta: dict[str, Any] = {}
        # Planning grid of the loaded handoff when the canvas shows the plan at the imported
        # map's full size: node ids, street masks and heatmaps are on this (rows, cols) grid.
        self.plan_shape: Optional[tuple[int, int]] = None
        self.plan_for: Optional[tuple[int, int]] = None  # canvas size the plan was painted onto

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)

    # ---------- history ----------
    def _snapshot(self) -> tuple[int, int, list[list[Optional[str]]]]:
        return (self.rows, self.cols, [row[:] for row in self.cells])

    def _restore(self, snap: tuple[int, int, list[list[Optional[str]]]]) -> None:
        if (snap[0], snap[1]) != (self.rows, self.cols):
            self.overlay = None
            self.transit_edges = []
            self.street_edges = []
            self.street_mask = None
            self.overlays = {}
            self.handoff_meta = {}
        self.rows, self.cols, cells = snap
        self.cells = [row[:] for row in cells]
        self._changed()

    def push_undo(self) -> None:
        self.undo_stack.append(self._snapshot())
        del self.undo_stack[:-UNDO_LIMIT]
        self.redo_stack.clear()

    def undo(self) -> None:
        if self.undo_stack:
            self.redo_stack.append(self._snapshot())
            self._restore(self.undo_stack.pop())

    def redo(self) -> None:
        if self.redo_stack:
            self.undo_stack.append(self._snapshot())
            self._restore(self.redo_stack.pop())

    def _render_cells(self) -> QImage:
        img = QImage(self.cols, self.rows, QImage.Format_ARGB32)
        img.fill(Qt.transparent)
        cache = {k: QColor(v) for k, v in COLORS.items()}
        for r, row in enumerate(self.cells):
            for c, label in enumerate(row):
                if label and label in cache:
                    img.setPixelColor(c, r, cache[label])
        return img

    def _changed(self) -> None:
        self._img_dirty = True
        self._vec_dirty = True
        self.update()
        if callable(self.on_change):
            self.on_change()

    def set_grid(self, rows: int, cols: int) -> None:
        if self.cells:
            self.push_undo()
        self.overlay = None
        self.rows, self.cols = rows, cols
        self.cells = [[None] * cols for _ in range(rows)]
        self.transit_edges = []
        self.street_edges = []
        self.street_mask = None
        self.overlays = {}
        self.handoff_meta = {}
        self.zoom = 1.0
        self.hover_cell = None
        self._changed()

    def load_grid(
        self,
        cells: list[list[Optional[str]]],
        overlay: Optional[QImage] = None,
        transit_edges: Optional[list[tuple[int, int]]] = None,
        street_edges: Optional[list[tuple[int, int]]] = None,
        street_mask: Optional[np.ndarray] = None,
        overlays: Optional[dict[str, np.ndarray]] = None,
        handoff_meta: Optional[dict[str, Any]] = None,
        plan_shape: Optional[tuple[int, int]] = None,
    ) -> None:
        """Adopt a ready-made grid (from image import, JSON, or Member 3 handoff).

        plan_shape: the (rows, cols) grid that transit / street edges and overlays refer to,
        when it is coarser than cells (a plan painted at the imported map's full size)."""
        if self.cells:
            self.push_undo()
        self.overlay = overlay
        self.rows = len(cells)
        self.cols = len(cells[0]) if self.rows else 0
        self.cells = cells
        self.transit_edges = list(transit_edges) if transit_edges else []
        self.street_edges = list(street_edges) if street_edges else []
        self.street_mask = street_mask
        self.overlays = dict(overlays) if overlays else {}
        self.handoff_meta = dict(handoff_meta) if handoff_meta else {}
        self.plan_shape = tuple(plan_shape) if plan_shape else None
        self.plan_for = (self.rows, self.cols) if plan_shape else None
        self.zoom = 1.0
        self.hover_cell = None
        self._changed()

    def _overlay_grid(self, cell: float) -> tuple[int, int, float, float]:
        """(rows, cols, cell width, cell height) of the grid the overlays are defined on."""
        if self.plan_shape and self.plan_for == (self.rows, self.cols):
            gr, gc = self.plan_shape
            return gr, gc, cell * self.cols / gc, cell * self.rows / gr
        return self.rows, self.cols, cell, cell

    def clear(self) -> None:
        if not self.cells:
            return
        self.push_undo()
        for r in range(self.rows):
            for c in range(self.cols):
                self.cells[r][c] = None
        self.transit_edges = []
        self.street_edges = []
        self.street_mask = None
        self.overlays = {}
        self.handoff_meta = {}
        self._changed()

    def counts(self) -> dict[Optional[str], int]:
        out: dict[Optional[str], int] = {}
        for row in self.cells:
            for v in row:
                out[v] = out.get(v, 0) + 1
        return out

    def _layout(self) -> tuple[float, float, float]:
        if not self.cells or self.rows <= 0 or self.cols <= 0:
            return 10.0, 0.0, 0.0
        fit = min(self.width() / self.cols, self.height() / self.rows)
        cell = max(1e-3, fit * self.zoom)
        ox = (self.width() - self.cols * cell) / 2
        oy = (self.height() - self.rows * cell) / 2
        return cell, ox, oy

    # ---------- VECTORIZATION PIPELINE ----------
    def build_vector_paths(self) -> None:
        self.vec_paths = []
        if not self.cells:
            return
        seen = [[False] * self.cols for _ in range(self.rows)]
        for r in range(self.rows):
            for c in range(self.cols):
                label = self.cells[r][c]
                if label is None or seen[r][c]:
                    continue
                region = self._flood(r, c, label, seen)
                for loop in self._trace_region(region):
                    verts = self._simplify(loop)
                    edges_long = all(
                        abs(verts[i][0] - verts[(i + 1) % len(verts)][0])
                        + abs(verts[i][1] - verts[(i + 1) % len(verts)][1])
                        >= 2
                        for i in range(len(verts))
                    )
                    final = loop if (3 <= len(verts) <= 8 and edges_long) else self._smooth(loop)
                    path = QPainterPath()
                    path.moveTo(QPointF(*final[0]))
                    for pt in final[1:]:
                        path.lineTo(QPointF(*pt))
                    path.closeSubpath()
                    self.vec_paths.append((label, path))

    def _flood(
        self, r0: int, c0: int, label: str, seen: list[list[bool]]
    ) -> list[tuple[int, int]]:
        stack = [(r0, c0)]
        seen[r0][c0] = True
        region: list[tuple[int, int]] = []
        while stack:
            r, c = stack.pop()
            region.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if (
                    0 <= rr < self.rows
                    and 0 <= cc < self.cols
                    and not seen[rr][cc]
                    and self.cells[rr][cc] == label
                ):
                    seen[rr][cc] = True
                    stack.append((rr, cc))
        return region

    def _trace_region(self, region: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
        rset = set(region)
        edges: dict[tuple[int, int], list[tuple[int, int]]] = {}

        def add(a: tuple[int, int], b: tuple[int, int]) -> None:
            edges.setdefault(a, []).append(b)

        for r, c in region:
            if (r - 1, c) not in rset:
                add((c, r), (c + 1, r))
            if (r + 1, c) not in rset:
                add((c + 1, r + 1), (c, r + 1))
            if (r, c - 1) not in rset:
                add((c, r + 1), (c, r))
            if (r, c + 1) not in rset:
                add((c + 1, r), (c + 1, r + 1))

        loops: list[list[tuple[int, int]]] = []
        while edges:
            start = next(iter(edges))
            cur = start
            loop = [start]
            while True:
                ends = edges[cur]
                nxt = ends.pop()
                if not ends:
                    del edges[cur]
                cur = nxt
                if cur == start:
                    break
                loop.append(cur)
            loops.append(loop)
        return loops

    def _simplify(self, pts: list[tuple[int, int]]) -> list[tuple[int, int]]:
        n = len(pts)
        if n < 4:
            return list(pts)

        def direction(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
            if b[0] != a[0]:
                return (1 if b[0] > a[0] else -1, 0)
            return (0, 1 if b[1] > a[1] else -1)

        verts = []
        for i in range(n):
            if direction(pts[i - 1], pts[i]) != direction(pts[i], pts[(i + 1) % n]):
                verts.append(pts[i])
        return verts

    def _smooth(self, pts: list[tuple[int, int]]) -> list[tuple[float, float]]:
        n = len(pts)
        if n < 4:
            return [(float(x), float(y)) for x, y in pts]
        cur: list[tuple[float, float]] = [(float(x), float(y)) for x, y in pts]
        lam, mu = 0.5, -0.53
        iters = max(2, min(12, n // 4))
        for _ in range(iters):
            for factor in (lam, mu):
                out: list[tuple[float, float]] = []
                for i in range(n):
                    ax, ay = cur[i]
                    bx, by = cur[i - 1]
                    cx, cy = cur[(i + 1) % n]
                    mx, my = (bx + cx) / 2, (by + cy) / 2
                    out.append((ax + factor * (mx - ax), ay + factor * (my - ay)))
                cur = out
        return cur

    # ---------- OVERLAYS ----------
    def _overlay_color(self, key: str, norm_val: float) -> QColor:
        t = max(0.0, min(1.0, float(norm_val)))
        if key == "asset_condition":
            r = int(230 * (1.0 - t) + 40 * t)
            g = int(50 * (1.0 - t) + 210 * t)
            b = 60
            return QColor(r, g, b, 135)
        r = int(35 * (1.0 - t) + 255 * t)
        g = int(90 * (1.0 - t) + 205 * t)
        b = int(200 * (1.0 - t) + 40 * t)
        return QColor(r, g, b, 130)

    def _draw_overlays(self, p: QPainter, cell: float, ox: float, oy: float) -> None:
        # Overlays live on the planning grid (gr x gc). That is the canvas grid, or a coarser
        # grid when a plan is shown at the imported map's full size: then scale positions.
        gr, gc, cw, chh = self._overlay_grid(cell)
        unit = min(cw, chh)

        def centre(node: int) -> QPointF:
            r, c = divmod(node, gc)
            return QPointF(ox + (c + 0.5) * cw, oy + (r + 0.5) * chh)

        # 1. Scalar heatmap overlay (population / demand / asset_condition)
        if self.active_overlay != "None" and self.active_overlay in self.overlays:
            arr = self.overlays[self.active_overlay]
            if arr.shape == (gr, gc):
                finite = arr[np.isfinite(arr)]
                if finite.size > 0:
                    vmin = float(finite.min())
                    vmax = float(finite.max())
                    span = vmax - vmin if vmax > vmin else 1.0
                    for r in range(gr):
                        for c in range(gc):
                            val = float(arr[r, c])
                            if not math.isfinite(val):
                                continue
                            col = self._overlay_color(self.active_overlay, (val - vmin) / span)
                            x0, y0 = ox + c * cw, oy + r * chh
                            p.fillRect(
                                int(x0),
                                int(y0),
                                int(math.ceil(x0 + cw)) - int(x0),
                                int(math.ceil(y0 + chh)) - int(y0),
                                col,
                            )

        # 2. Road graph links from map_adapter (or fallback street_mask)
        if self.show_streets:
            n_nodes = gr * gc
            if self.street_edges:
                p.save()
                p.setRenderHint(QPainter.Antialiasing)
                road_w = max(1.8, min(5.0, unit * 0.16))
                p.setPen(QPen(QColor(240, 240, 240, 185), road_w, Qt.SolidLine, Qt.RoundCap))
                for u, v in self.street_edges:
                    if not (0 <= u < n_nodes and 0 <= v < n_nodes):
                        continue
                    p.drawLine(centre(u), centre(v))
                p.restore()
            elif self.street_mask is not None and self.street_mask.shape == (gr, gc):
                p.save()
                p.setRenderHint(QPainter.Antialiasing)
                road_w = max(1.8, min(5.0, unit * 0.16))
                p.setPen(QPen(QColor(240, 240, 240, 185), road_w, Qt.SolidLine, Qt.RoundCap))
                for r in range(gr):
                    for c in range(gc):
                        if not self.street_mask[r, c]:
                            continue
                        a = centre(r * gc + c)
                        if c + 1 < gc and self.street_mask[r, c + 1]:
                            p.drawLine(a, centre(r * gc + c + 1))
                        if r + 1 < gr and self.street_mask[r + 1, c]:
                            p.drawLine(a, centre((r + 1) * gc + c))
                p.restore()

        # 3. Built Stage 2 transit routes (fast links where edge_time_min *= 0.45)
        if self.show_transit and self.transit_edges:
            p.save()
            p.setRenderHint(QPainter.Antialiasing)
            line_w = max(2.8, min(6.5, unit * 0.22))
            p.setPen(QPen(QColor(0, 235, 255, 240), line_w, Qt.SolidLine, Qt.RoundCap))
            stations: set[int] = set()
            n_nodes = gr * gc
            for u, v in self.transit_edges:
                if not (0 <= u < n_nodes and 0 <= v < n_nodes):
                    continue
                p.drawLine(centre(u), centre(v))
                stations.add(u)
                stations.add(v)

            rad = max(3.0, min(6.5, unit * 0.20))
            p.setPen(QPen(QColor("#0a2a36"), 1.4))
            p.setBrush(QColor("#ffffff"))
            for node in stations:
                p.drawEllipse(centre(node), rad, rad)
            p.restore()

    # ---------- RENDERING ----------
    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#242424"))
        if not self.cells:
            p.setPen(QColor("#888888"))
            p.drawText(
                self.rect(),
                Qt.AlignCenter,
                "Create a grid, import a map, or load a Member 3 handoff (.npz) to begin.",
            )
            return
        cell, ox, oy = self._layout()

        if self.view_mode == "vectors":
            if self._vec_dirty:
                self.build_vector_paths()
                self._vec_dirty = False
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.save()
            p.translate(ox, oy)
            p.scale(cell, cell)
            for label, path in self.vec_paths:
                col = QColor(COLORS.get(label, "#888888"))
                p.fillPath(path, col)
                p.strokePath(path, QPen(col, 0.12))
            p.restore()
            self._draw_overlays(p, cell, ox, oy)
            return

        # Pixels mode (cached 1-px-per-cell QImage + screenshot underlay)
        target = QRectF(ox, oy, self.cols * cell, self.rows * cell)
        if self.overlay is not None and self.overlay_opacity > 0:
            p.drawImage(target, self.overlay)
            p.setOpacity(1.0 - self.overlay_opacity)

        gap = self.spacing
        if gap == 0:
            if self._img_dirty or self._img is None:
                self._img = self._render_cells()
                self._img_dirty = False
            p.drawImage(target, self._img)
        else:
            side = max(cell - gap, 1.0)
            inset = gap / 2
            for r in range(self.rows):
                for c in range(self.cols):
                    label = self.cells[r][c]
                    if label:
                        p.fillRect(
                            int(ox + c * cell + inset),
                            int(oy + r * cell + inset),
                            int(side),
                            int(side),
                            QColor(COLORS.get(label, "#888888")),
                        )

        p.setOpacity(1.0)
        if gap == 0 and cell >= 4:
            p.setPen(QPen(QColor("#1a1a1a")))
            gw, gh = self.cols * cell, self.rows * cell
            for c in range(self.cols + 1):
                x = int(ox + c * cell)
                p.drawLine(x, int(oy), x, int(oy + gh))
            for r in range(self.rows + 1):
                y = int(oy + r * cell)
                p.drawLine(int(ox), y, int(ox + gw), y)

        self._draw_overlays(p, cell, ox, oy)

        if self.hover_cell:
            hr, hc = self.hover_cell
            half = self.brush // 2
            p.setPen(QPen(QColor("white")))
            p.setBrush(Qt.NoBrush)
            p.drawRect(
                int(ox + (hc - half) * cell),
                int(oy + (hr - half) * cell),
                int(self.brush * cell),
                int(self.brush * cell),
            )

    def wheelEvent(self, event: Any) -> None:
        if not self.cells:
            return
        delta = event.angleDelta().y()
        factor = 1.25 if delta > 0 else 0.8
        new_zoom = self.zoom * factor
        if self._fit_check(new_zoom):
            self.zoom = new_zoom
            self.update()

    def _fit_check(self, zoom: float) -> bool:
        fit = min(self.width() / self.cols, self.height() / self.rows)
        return 2.0 <= fit * zoom <= 80.0

    def _cell_at(self, pos: QPointF) -> Optional[tuple[int, int]]:
        if not self.cells:
            return None
        cell, ox, oy = self._layout()
        c = int((pos.x() - ox) // cell)
        r = int((pos.y() - oy) // cell)
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return r, c
        return None

    def mousePressEvent(self, event: Any) -> None:
        self.setFocus()
        cell = self._cell_at(event.position())
        if not cell:
            return
        self.push_undo()
        self.painting = True
        self.paint_value = None if event.button() == Qt.RightButton else self.current_label
        self._paint_cell(cell)

    def mouseMoveEvent(self, event: Any) -> None:
        cell = self._cell_at(event.position())
        if cell != self.hover_cell:
            self.hover_cell = cell
            if callable(self.on_hover):
                self.on_hover(cell)
            if self.view_mode == "pixels":
                self.update()
        if self.painting and cell:
            self._paint_cell(cell)

    def leaveEvent(self, event: Any) -> None:
        self.hover_cell = None
        if callable(self.on_hover):
            self.on_hover(None)
        self.update()

    def mouseReleaseEvent(self, event: Any) -> None:
        if self.painting:
            self.painting = False
            if self.undo_stack and self.undo_stack[-1][2] == self.cells:
                self.undo_stack.pop()
            elif callable(self.on_change):
                self.on_change()

    def _paint_cell(self, cell_rc: tuple[int, int]) -> None:
        r, c = cell_rc
        half = self.brush // 2
        changed = False
        for rr in range(r - half, r - half + self.brush):
            for cc in range(c - half, c - half + self.brush):
                if 0 <= rr < self.rows and 0 <= cc < self.cols:
                    if self.cells[rr][cc] != self.paint_value:
                        self.cells[rr][cc] = self.paint_value
                        changed = True
                        if self._img is not None and not self._img_dirty:
                            self._img.setPixelColor(
                                cc,
                                rr,
                                QColor(COLORS[self.paint_value])
                                if self.paint_value
                                else QColor(0, 0, 0, 0),
                            )
        if changed:
            self._vec_dirty = True
            self.update()


class ToggleTab(QPushButton):
    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.open_state = True
        self.hovered = False
        self.color = QColor("#3a3a3a")
        self.hover_color = QColor("#555555")
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(20, 100)

    def paintEvent(self, event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(self.hover_color if self.hovered else self.color)
        p.drawRoundedRect(self.rect().adjusted(0, 0, 10, 0), 10, 10)
        self.draw_arrow(p)

    def draw_arrow(self, p: QPainter) -> None:
        p.setBrush(Qt.white)
        cx, cy = self.width() / 2, self.height() / 2
        s = 7
        if self.open_state:
            p.drawPolygon(
                QPolygonF(
                    [QPointF(cx - s, cy - s), QPointF(cx - s, cy + s), QPointF(cx + s, cy)]
                )
            )
        else:
            p.drawPolygon(
                QPolygonF(
                    [QPointF(cx + s, cy - s), QPointF(cx + s, cy + s), QPointF(cx - s, cy)]
                )
            )

    def enterEvent(self, event: Any) -> None:
        self.hovered = True
        self.update()

    def leaveEvent(self, event: Any) -> None:
        self.hovered = False
        self.update()


# =========== MAIN INTEGRATED APPLICATION ===========
class CityRLWindow(QWidget):
    """Unified GUI connecting Member 1-4 pipelines, map_report plots, and city visualization."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("CityRL — Integrated Land Layout & RL Studio (Stages 1–4)")
        ico_path = PROJECT_ROOT / "i.ico"
        if ico_path.exists():
            self.setWindowIcon(QIcon(str(ico_path)))
        self.setMinimumSize(1120, 680)
        self.setStyleSheet(
            """
            QWidget { background-color: #242424; color: #dddddd; font-size: 11px; }
            QPushButton { background-color: #3f3f3f; color: #eeeeee; border: 1px solid #555;
                          padding: 4px 8px; border-radius: 3px; }
            QPushButton:hover { background-color: #4f4f4f; }
            QPushButton:disabled { background-color: #2c2c2c; color: #777; }
            QComboBox, QSpinBox { background-color: #1e1e1e; color: #eeeeee;
                                  border: 1px solid #555; padding: 2px 4px; }
            QPlainTextEdit, QTextEdit { background-color: #181818; color: #d6e2d6;
                                        border: 1px solid #444; font-family: Consolas, monospace;
                                        font-size: 11px; }
            """
        )

        self.current_label: str = "Street"
        self.import_img: Optional[QImage] = None
        self.last_import: dict[str, Any] = {}
        self.label_buttons: dict[str, QPushButton] = {}
        self.job_buttons: list[QPushButton] = []
        self.plot_paths: list[Path] = []
        self._newest_plot_mtime: float = 0.0

        # Non-blocking subprocess queue
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self._on_proc_output)
        self.proc.finished.connect(self._on_proc_finished)
        self.proc.errorOccurred.connect(self._on_proc_error)
        self.job_queue: list[tuple[str, list[str]]] = []
        self.current_job_label: str = ""
        self._post_queue_callback: Optional[Any] = None

        self._build_ui()
        self._setup_shortcuts()
        self.refresh_all_outputs()

    # ---------- UI CONSTRUCTION ----------
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)

        tools_scroll = QScrollArea()
        tools_scroll.setFixedWidth(270)
        tools_scroll.setWidgetResizable(True)
        tools_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        tools_scroll.setFrameShape(QFrame.NoFrame)
        tools_scroll.setStyleSheet("background-color: #3a3a3a;")

        tools = QWidget()
        tools.setStyleSheet("background-color: #3a3a3a;")
        self.tools_lay = QVBoxLayout(tools)
        self.tools_lay.setContentsMargins(0, 0, 0, 0)
        self.tools_lay.setSpacing(3)
        tools_scroll.setWidget(tools)

        self._build_strip1_header()
        self._build_strip2_draw_import()
        self._build_strip3_encoder()
        self._build_strip4_zoning_transit()
        self._build_strip5_pricing_maint()
        self.tools_lay.addStretch(1)

        # Center canvas area
        canvas_area = QWidget()
        canvas_v = QVBoxLayout(canvas_area)
        canvas_v.setContentsMargins(0, 0, 0, 0)
        canvas_v.setSpacing(2)

        view_bar = QWidget()
        view_bar.setFixedHeight(32)
        view_h = QHBoxLayout(view_bar)
        view_h.setContentsMargins(6, 2, 6, 2)
        view_h.setSpacing(6)

        view_h.addWidget(QLabel("Handoff:"))
        self.combo_handoff = QComboBox()
        self.combo_handoff.setMinimumWidth(210)
        self.combo_handoff.currentIndexChanged.connect(self._on_handoff_selected)
        view_h.addWidget(self.combo_handoff)

        view_h.addWidget(QLabel("Overlay:"))
        self.combo_overlay = QComboBox()
        self.combo_overlay.addItems(["None", "population", "demand", "asset_condition"])
        self.combo_overlay.currentTextChanged.connect(self._on_overlay_changed)
        view_h.addWidget(self.combo_overlay)

        self.chk_transit = QCheckBox("Transit Routes")
        self.chk_transit.setChecked(True)
        self.chk_transit.toggled.connect(self._on_transit_toggled)
        view_h.addWidget(self.chk_transit)

        self.chk_streets = QCheckBox("Map Streets")
        self.chk_streets.setChecked(True)
        self.chk_streets.toggled.connect(self._on_streets_toggled)
        view_h.addWidget(self.chk_streets)

        view_h.addStretch(1)

        self.btn_vectors = QPushButton("Vectors")
        self.btn_pixels = QPushButton("Pixels")
        for b in (self.btn_vectors, self.btn_pixels):
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(
                """
                QPushButton { background: #3a3a3a; color: #bbb; border: none;
                              padding: 3px 10px; font-size: 11px; }
                QPushButton:checked { background: #2e9e4f; color: white; font-weight: bold; }
                QPushButton:hover:!checked { background: #4a4a4a; }
                """
            )
        self.btn_pixels.setChecked(True)
        view_group = QButtonGroup(self)
        view_group.addButton(self.btn_vectors)
        view_group.addButton(self.btn_pixels)
        self.btn_vectors.clicked.connect(self._set_view_mode)
        self.btn_pixels.clicked.connect(self._set_view_mode)
        view_h.addWidget(self.btn_vectors)
        view_h.addWidget(self.btn_pixels)

        canvas_v.addWidget(view_bar)

        self.canvas = GridCanvas(
            on_change=self._refresh_city_summary,
            on_hover=self._show_hover,
        )
        self.canvas.current_label = self.current_label
        canvas_v.addWidget(self.canvas, 1)

        self.status_bar = QLabel(
            "Import a screenshot or create a grid.  "
            "Ctrl+Z undo · Ctrl+Y redo · 1-8 pick label · V toggle view"
        )
        self.status_bar.setFixedHeight(22)
        self.status_bar.setStyleSheet("font-size: 11px; color: #bbb; padding-left: 6px;")
        canvas_v.addWidget(self.status_bar)

        # Right collapsible analytics panel
        self.toggle = ToggleTab()
        self.toggle.clicked.connect(self._toggle_analytics)
        self.analytics = self._build_analytics_panel()

        root.addWidget(tools_scroll)
        root.addWidget(canvas_area, 1)
        root.addWidget(self.toggle)
        root.addWidget(self.analytics)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence.Undo, self, self.canvas.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, self.canvas.redo)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, self.canvas.redo)

    def keyPressEvent(self, event: Any) -> None:
        """Handle 1-8 brush picks and V view toggle when not typing in an input widget."""
        key = event.key()
        if Qt.Key_1 <= key <= Qt.Key_8:
            idx = key - Qt.Key_1
            if idx < len(LABEL_ORDER):
                self._select_label(LABEL_ORDER[idx])
                return
        elif key == Qt.Key_V:
            (self.btn_pixels if self.btn_vectors.isChecked() else self.btn_vectors).setChecked(True)
            self._set_view_mode()
            return
        super().keyPressEvent(event)

    def _make_strip(self, title: Optional[str] = None) -> tuple[QWidget, QVBoxLayout]:
        strip = QWidget()
        strip.setStyleSheet("background-color: #2e2e2e;")
        lay = QVBoxLayout(strip)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(5)
        if title:
            lbl = QLabel(title)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("font-size: 12px; font-weight: bold; color: white;")
            lay.addWidget(lbl)
        self.tools_lay.addWidget(strip)
        return strip, lay

    def _build_strip1_header(self) -> None:
        _, lay = self._make_strip()
        row = QHBoxLayout()
        logo = QLabel()
        logo_path = PROJECT_ROOT / "i2.png"
        if logo_path.exists():
            logo.setPixmap(QPixmap(str(logo_path)))
            logo.setScaledContents(True)
            logo.setFixedSize(56, 56)
            row.addWidget(logo)
        title_box = QVBoxLayout()
        t1 = QLabel("CityRL Studio")
        t1.setStyleSheet("font-size: 14px; font-weight: bold; color: white;")
        self.lbl_status = QLabel("Idle")
        self.lbl_status.setStyleSheet("color: #7ee08f; font-size: 11px;")
        title_box.addWidget(t1)
        title_box.addWidget(self.lbl_status)
        row.addLayout(title_box, 1)
        lay.addLayout(row)

    def _build_strip2_draw_import(self) -> None:
        _, lay = self._make_strip("Member 2 · Draw / Import")
        tabs = QTabWidget()
        tabs.setStyleSheet(
            """
            QTabWidget::pane { border: 1px solid #555; }
            QTabBar::tab { background: #3a3a3a; color: #bbb; padding: 3px 6px; font-size: 11px; }
            QTabBar::tab:selected { background: #555555; color: white; }
            """
        )

        # Import tab (with screenshot underlay slider & diagnostics)
        tab_import = QWidget()
        imp_lay = QVBoxLayout(tab_import)
        imp_lay.setContentsMargins(6, 6, 6, 6)
        btn_import = QPushButton("Import Map Screenshot")
        btn_import.clicked.connect(self.import_image)
        imp_lay.addWidget(btn_import)
        road_row = QHBoxLayout()
        road_row.addWidget(QLabel("Roads:"))
        self.combo_roads = QComboBox()
        self.combo_roads.addItems(list(ROAD_MODES))
        self.combo_roads.setToolTip(
            "Auto: main roads only when small white streets would cover more than "
            f"{MAIN_ROADS_AUTO_PCT:.0%} of the land (zoomed-out city views such as OpenStreetMap).\n"
            "All streets: every white and coloured road.\n"
            "Main roads only: coloured roads (yellow / orange / red) only.\n"
            "Changing this re-imports the last screenshot (Ctrl+Z undoes it)."
        )
        self.combo_roads.currentIndexChanged.connect(self._reimport_roads)
        road_row.addWidget(self.combo_roads, 1)
        imp_lay.addLayout(road_row)
        self.import_preview = QLabel("No image yet")
        self.import_preview.setAlignment(Qt.AlignCenter)
        self.import_preview.setFixedHeight(95)
        self.import_preview.setStyleSheet("border: 1px solid #555;")
        imp_lay.addWidget(self.import_preview)

        self.overlay_label = QLabel("Screenshot under grid: 0%")
        self.overlay_label.setStyleSheet("font-size: 11px;")
        imp_lay.addWidget(self.overlay_label)
        self.overlay_slider = QSlider(Qt.Horizontal)
        self.overlay_slider.setRange(0, 100)
        self.overlay_slider.setToolTip(
            "Blend the imported screenshot under the cells to verify detected streets (pixels view)."
        )
        self.overlay_slider.valueChanged.connect(self._set_underlay_opacity)
        imp_lay.addWidget(self.overlay_slider)

        self.import_info = QLabel(
            "Tip: PNG of the default (light) Google Maps style,\nblack loop drawn around the area."
        )
        self.import_info.setWordWrap(True)
        self.import_info.setStyleSheet("font-size: 10px; color: #aaa;")
        imp_lay.addWidget(self.import_info)

        # Size tab
        tab_size = QWidget()
        form_size = QFormLayout(tab_size)
        form_size.setContentsMargins(6, 6, 6, 6)
        self.spin_w = QSpinBox()
        self.spin_w.setRange(1, 10000)
        self.spin_w.setValue(20)
        self.spin_h = QSpinBox()
        self.spin_h.setRange(1, 10000)
        self.spin_h.setValue(20)
        self.spin_mpp = QSpinBox()
        self.spin_mpp.setRange(1, 100)
        self.spin_mpp.setValue(2)
        self.spin_brush = QSpinBox()
        self.spin_brush.setRange(1, 25)
        self.spin_brush.setValue(1)
        self.spin_gap = QSpinBox()
        self.spin_gap.setRange(0, 10)
        self.spin_gap.setValue(0)
        self.spin_mpp.valueChanged.connect(lambda _: self._refresh_city_summary())
        self.spin_brush.valueChanged.connect(self._set_brush)
        self.spin_gap.valueChanged.connect(self._set_gap)
        form_size.addRow("Width", self.spin_w)
        form_size.addRow("Height", self.spin_h)
        form_size.addRow("Meters / Cell", self.spin_mpp)
        form_size.addRow("Brush Size", self.spin_brush)
        form_size.addRow("Cell Gap (px)", self.spin_gap)

        # Labels tab
        tab_labels = QWidget()
        lab_lay = QVBoxLayout(tab_labels)
        lab_lay.setContentsMargins(6, 6, 6, 6)
        lab_lay.setSpacing(3)

        def legend_header(text: str) -> None:
            h = QLabel(text)
            h.setStyleSheet("font-weight: bold; color: white; font-size: 11px;")
            lab_lay.addWidget(h)

        def legend_row(text: str, shortcut_num: int) -> None:
            row = QWidget()
            rh = QHBoxLayout(row)
            rh.setContentsMargins(0, 0, 0, 0)
            sw = QPushButton()
            sw.setFixedSize(14, 14)
            sw.setCursor(Qt.PointingHandCursor)
            sw.clicked.connect(lambda _=False, n=text: self._select_label(n))
            self.label_buttons[text] = sw
            rh.addWidget(sw)
            rh.addWidget(QLabel(f"{shortcut_num}. {text}"))
            rh.addStretch(1)
            lab_lay.addWidget(row)

        legend_header("Land")
        for idx, lbl in enumerate(("Street", "Green", "House", "Building", "Commercial"), start=1):
            legend_row(lbl, idx)
        legend_header("Water")
        legend_row("Water", 6)
        legend_header("Out of bounds")
        legend_row("Out of bound", 7)
        legend_row("Terrain", 8)
        self._select_label("Street")

        # I/O tab (includes Generate Plots from map_report.gui)
        tab_apply = QWidget()
        apply_lay = QVBoxLayout(tab_apply)
        apply_lay.setContentsMargins(6, 6, 6, 6)
        apply_lay.setSpacing(4)

        btn_apply = QPushButton("Create Blank Grid")
        btn_apply.setStyleSheet(
            "QPushButton { background-color: #2e9e4f; color: white; font-weight: bold; border: none; }"
            "QPushButton:hover { background-color: #3cb861; }"
        )
        btn_apply.clicked.connect(self._apply_size)
        apply_lay.addWidget(btn_apply)

        btn_load_json = QPushButton("Load Grid (.json)")
        btn_load_json.clicked.connect(self.load_grid_json)
        apply_lay.addWidget(btn_load_json)

        btn_export = QPushButton("Export Grid (.json)")
        btn_export.clicked.connect(self.export_grid_json)
        apply_lay.addWidget(btn_export)

        btn_export_npz = QPushButton("Export Adapted Map (.npz)")
        btn_export_npz.clicked.connect(self.export_city_npz)
        apply_lay.addWidget(btn_export_npz)

        try:
            from map_report.gui import add_plots_button

            params = inspect.signature(add_plots_button).parameters
            if "get_plan_cells" in params:
                add_plots_button(
                    apply_lay,
                    self,
                    lambda: self.canvas.cells,
                    self.spin_mpp.value,
                    on_done=self._on_map_report_done,
                    get_plan_cells=lambda: self.spin_m3_plan_cells.value(),
                )
            elif "on_done" in params:
                add_plots_button(
                    apply_lay,
                    self,
                    lambda: self.canvas.cells,
                    self.spin_mpp.value,
                    on_done=self._on_map_report_done,
                )
            else:
                add_plots_button(
                    apply_lay,
                    self,
                    lambda: self.canvas.cells,
                    self.spin_mpp.value,
                )
        except ImportError:
            pass

        btn_clear = QPushButton("Clear Painting")
        btn_clear.setStyleSheet(
            "QPushButton { background-color: #c0392b; color: white; font-weight: bold; border: none; }"
            "QPushButton:hover { background-color: #e74c3c; }"
        )
        btn_clear.clicked.connect(lambda _=False: self.canvas.clear())
        apply_lay.addWidget(btn_clear)

        tabs.addTab(tab_import, "Import")
        tabs.addTab(tab_size, "Size")
        tabs.addTab(tab_labels, "Labels")
        tabs.addTab(tab_apply, "I/O")
        lay.addWidget(tabs)

    def _build_strip3_encoder(self) -> None:
        _, lay = self._make_strip("Member 1 · MAE Encoder")
        form = QFormLayout()
        form.setContentsMargins(2, 2, 2, 2)
        self.combo_enc_src = QComboBox()
        self.combo_enc_src.addItems(["real", "handcrafted", "random", "none"])
        self.spin_enc_seed = QSpinBox()
        self.spin_enc_seed.setRange(0, 10)
        self.spin_enc_seed.setValue(0)
        form.addRow("Source", self.combo_enc_src)
        form.addRow("Enc Seed", self.spin_enc_seed)
        lay.addLayout(form)

        btn_sum = QPushButton("Summarize 3-Seed Probes")
        btn_sum.clicked.connect(self.run_member1_summary)
        self.job_buttons.append(btn_sum)
        lay.addWidget(btn_sum)

        btn_emb = QPushButton("Inspect Local Embeddings")
        btn_emb.clicked.connect(self.inspect_local_embeddings)
        lay.addWidget(btn_emb)

    def _build_strip4_zoning_transit(self) -> None:
        _, lay = self._make_strip("Member 3 · Zoning & Transit")

        self.chk_use_canvas_map = QCheckBox("Use Canvas Map (--map-path)")
        self.chk_use_canvas_map.setToolTip(
            "Exports the canvas via encoders.map_adapter (street crossings + edge_index)\n"
            "and trains Member 3 on it with --embedding-source none."
        )
        self.chk_use_canvas_map.setChecked(False)
        lay.addWidget(self.chk_use_canvas_map)

        self.chk_fresh_run = QCheckBox("Fresh Run (clear previous ckpts)")
        self.chk_fresh_run.setChecked(False)
        lay.addWidget(self.chk_fresh_run)

        form = QFormLayout()
        form.setContentsMargins(2, 2, 2, 2)
        self.spin_city_seed = QSpinBox()
        self.spin_city_seed.setRange(0, 999)
        self.spin_city_seed.setValue(0)
        self.spin_m3_epochs = QSpinBox()
        self.spin_m3_epochs.setRange(1, 50)
        self.spin_m3_epochs.setValue(4)
        self.spin_m3_seeds = QSpinBox()
        self.spin_m3_seeds.setRange(1, 10)
        self.spin_m3_seeds.setValue(1)
        form.addRow("City Seed", self.spin_city_seed)
        self.spin_m3_plan_cells = QSpinBox()
        self.spin_m3_plan_cells.setRange(100, 2500)
        self.spin_m3_plan_cells.setSingleStep(100)
        self.spin_m3_plan_cells.setValue(DEFAULT_PLAN_CELLS)
        self.spin_m3_plan_cells.setToolTip(
            "Canvas maps: size of the grid the agents plan on (about this many cells, with the\n"
            "canvas's aspect ratio). The zoning is painted back onto the canvas at its full size.\n"
            "More cells = finer zoning blocks but slower training. The synthetic city stays 20 x 20."
        )
        form.addRow("Epochs", self.spin_m3_epochs)
        form.addRow("Seeds", self.spin_m3_seeds)
        form.addRow("Plan Cells", self.spin_m3_plan_cells)
        lay.addLayout(form)

        btn_run_m3 = QPushButton("Train Zoning + Transit & Pipeline")
        btn_run_m3.setStyleSheet(
            "QPushButton { background-color: #29689a; color: white; font-weight: bold; border: none; }"
            "QPushButton:hover { background-color: #357fb8; }"
        )
        btn_run_m3.clicked.connect(self.run_member3_pipeline)
        self.job_buttons.append(btn_run_m3)
        lay.addWidget(btn_run_m3)

        btn_load_handoff = QPushButton("Load Handoff (.npz)...")
        btn_load_handoff.clicked.connect(self.browse_and_load_handoff)
        lay.addWidget(btn_load_handoff)

        btn_check_handoff = QPushButton("Verify Stage 3-4 Handoff")
        btn_check_handoff.clicked.connect(self.run_handoff_check)
        self.job_buttons.append(btn_check_handoff)
        lay.addWidget(btn_check_handoff)

    def _build_strip5_pricing_maint(self) -> None:
        _, lay = self._make_strip("Member 4 · Pricing & Maint.")
        form = QFormLayout()
        form.setContentsMargins(2, 2, 2, 2)
        self.combo_m4_label = QComboBox()
        self.combo_m4_label.addItems(["synthetic", "composed", "real-city"])
        self.spin_m4_steps = QSpinBox()
        self.spin_m4_steps.setRange(512, 200000)
        self.spin_m4_steps.setSingleStep(1024)
        self.spin_m4_steps.setValue(8192)
        self.spin_m4_seed = QSpinBox()
        self.spin_m4_seed.setRange(0, 99)
        self.spin_m4_seed.setValue(0)
        form.addRow("Data Label", self.combo_m4_label)
        form.addRow("PPO Steps", self.spin_m4_steps)
        form.addRow("Seed", self.spin_m4_seed)
        lay.addLayout(form)

        btn_base_eq = QPushButton("Run Baselines & Equity")
        btn_base_eq.clicked.connect(self.run_member4_baselines_equity)
        self.job_buttons.append(btn_base_eq)
        lay.addWidget(btn_base_eq)

        btn_ppo = QPushButton("Train & Eval Masked PPO")
        btn_ppo.setStyleSheet(
            "QPushButton { background-color: #6b469c; color: white; font-weight: bold; border: none; }"
            "QPushButton:hover { background-color: #7f58b5; }"
        )
        btn_ppo.clicked.connect(self.run_member4_ppo)
        self.job_buttons.append(btn_ppo)
        lay.addWidget(btn_ppo)

        self.btn_stop = QPushButton("Stop Running Job")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet(
            "QPushButton { background-color: #9e2e2e; color: white; font-weight: bold; border: none; }"
            "QPushButton:disabled { background-color: #2c2c2c; color: #666; }"
        )
        self.btn_stop.clicked.connect(self.stop_jobs)
        lay.addWidget(self.btn_stop)

    def _build_analytics_panel(self) -> QWidget:
        panel = QWidget()
        panel.setFixedWidth(360)
        panel.setStyleSheet("background-color: #2e2e2e;")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        title = QLabel("Analytics & Pipeline Outputs")
        title.setStyleSheet("font-size: 13px; font-weight: bold; color: white;")
        btn_ref = QPushButton("Refresh")
        btn_ref.setFixedWidth(68)
        btn_ref.clicked.connect(lambda _=False: self.refresh_all_outputs())
        hdr.addWidget(title)
        hdr.addStretch(1)
        hdr.addWidget(btn_ref)
        lay.addLayout(hdr)

        self.analytics_tabs = QTabWidget()
        self.analytics_tabs.setStyleSheet(
            """
            QTabWidget::pane { border: 1px solid #555; }
            QTabBar::tab { background: #3a3a3a; color: #bbb; padding: 4px 8px; font-size: 11px; }
            QTabBar::tab:selected { background: #555555; color: white; }
            """
        )

        tab_city = QWidget()
        city_lay = QVBoxLayout(tab_city)
        self.txt_city = QTextEdit()
        self.txt_city.setReadOnly(True)
        city_lay.addWidget(self.txt_city)

        tab_metrics = QWidget()
        met_lay = QVBoxLayout(tab_metrics)
        self.txt_metrics = QPlainTextEdit()
        self.txt_metrics.setReadOnly(True)
        met_lay.addWidget(self.txt_metrics)

        tab_plots = QWidget()
        plot_lay = QVBoxLayout(tab_plots)
        self.combo_plots = QComboBox()
        self.combo_plots.currentIndexChanged.connect(lambda _idx=0: self._display_selected_plot())
        plot_lay.addWidget(self.combo_plots)
        self.lbl_plot_img = QLabel("No PNG figures found under outputs/ yet.")
        self.lbl_plot_img.setAlignment(Qt.AlignCenter)
        self.lbl_plot_img.setStyleSheet("border: 1px solid #555; background-color: #1c1c1c;")
        self.lbl_plot_img.setMinimumHeight(320)
        plot_lay.addWidget(self.lbl_plot_img, 1)
        self.lbl_plot_path = QLabel("")
        self.lbl_plot_path.setWordWrap(True)
        self.lbl_plot_path.setStyleSheet("color: #aaaaaa; font-size: 10px;")
        plot_lay.addWidget(self.lbl_plot_path)

        tab_logs = QWidget()
        log_lay = QVBoxLayout(tab_logs)
        self.txt_logs = QPlainTextEdit()
        self.txt_logs.setReadOnly(True)
        log_lay.addWidget(self.txt_logs, 1)
        btn_clr_log = QPushButton("Clear Logs")
        btn_clr_log.clicked.connect(self.txt_logs.clear)
        log_lay.addWidget(btn_clr_log)

        self.analytics_tabs.addTab(tab_city, "City")
        self.analytics_tabs.addTab(tab_metrics, "Metrics")
        self.analytics_tabs.addTab(tab_plots, "Plots")
        self.analytics_tabs.addTab(tab_logs, "Logs")
        lay.addWidget(self.analytics_tabs, 1)
        return panel

    # ---------- MAP REPORT CALLBACK ----------
    def _on_map_report_done(self, out_dir: Path) -> None:
        """Refresh analytics, jump to the new map's plots, and load its handoff."""
        out_path = Path(out_dir)
        self.refresh_all_outputs(select_dir=out_path)
        runs_dir = out_path / "runs"
        if runs_dir.exists():
            first_handoff = next(
                (p for p in (runs_dir / "handoff_gnn_0.npz", runs_dir / "handoff_mlp_0.npz") if p.exists()),
                None,
            )
            if first_handoff is None:
                first_handoff = next(iter(sorted(runs_dir.glob("handoff_*.npz"))), None)
            if first_handoff is not None:
                self.load_handoff_npz(first_handoff)
                idx = self.combo_handoff.findData(str(first_handoff))
                if idx >= 0:
                    self.combo_handoff.blockSignals(True)
                    self.combo_handoff.setCurrentIndex(idx)
                    self.combo_handoff.blockSignals(False)
        self.analytics_tabs.setCurrentIndex(2)  # Plots tab

    # ---------- CANVAS & MEMBER 2 HANDLERS ----------
    def _select_label(self, name: str) -> None:
        self.current_label = name
        if hasattr(self, "canvas"):
            self.canvas.current_label = name
        for n, b in self.label_buttons.items():
            border = "2px solid white" if n == name else "1px solid #666"
            b.setStyleSheet(f"background-color: {COLORS[n]}; border: {border};")

    def _apply_size(self) -> None:
        self.canvas.set_grid(self.spin_h.value(), self.spin_w.value())

    def _set_brush(self, val: int) -> None:
        self.canvas.brush = val

    def _set_gap(self, val: int) -> None:
        self.canvas.spacing = val
        self.canvas.update()

    def _set_underlay_opacity(self, val: int) -> None:
        self.canvas.overlay_opacity = val / 100.0
        self.overlay_label.setText(f"Screenshot under grid: {val}%")
        self.canvas.update()

    def _set_view_mode(self) -> None:
        self.canvas.view_mode = "vectors" if self.btn_vectors.isChecked() else "pixels"
        self.canvas.update()

    def _on_overlay_changed(self, text: str) -> None:
        self.canvas.active_overlay = text
        self.canvas.update()

    def _on_transit_toggled(self, checked: bool) -> None:
        self.canvas.show_transit = checked
        self.canvas.update()

    def _on_streets_toggled(self, checked: bool) -> None:
        self.canvas.show_streets = checked
        self.canvas.update()

    def _toggle_analytics(self) -> None:
        self.analytics.setVisible(not self.analytics.isVisible())
        self.toggle.open_state = self.analytics.isVisible()
        self.toggle.update()

    def _show_hover(self, cell: Optional[tuple[int, int]]) -> None:
        if cell is None or not self.canvas.cells:
            return
        r, c = cell
        mpc = self.spin_mpp.value()
        self.status_bar.setText(
            f"row {r}, col {c}  ({c * mpc} m, {r * mpc} m)   "
            f"{self.canvas.cells[r][c] or 'unpainted'}   |   brush: {self.current_label}"
        )

    def import_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose image", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not path:
            return
        img = QImage(path)
        if img.isNull():
            QMessageBox.warning(self, "Import", "Could not load that image.")
            return
        self.import_img = img
        self.import_path = path
        self.import_preview.setPixmap(
            QPixmap.fromImage(img).scaled(180, 90, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        self._classify_screenshot(img, path)

    def _reimport_roads(self, _index: int = 0) -> None:
        """Road mode changed: classify the last screenshot again (undoable)."""
        if self.import_img is not None and getattr(self, "import_path", None):
            self._classify_screenshot(self.import_img, self.import_path)

    def _classify_screenshot(self, img: QImage, path: str) -> None:
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.status_bar.setText("Importing screenshot...")
        QApplication.processEvents()
        try:
            cells, diag = classify_import(img, parent=self, road_mode=self.combo_roads.currentText())
        finally:
            QApplication.restoreOverrideCursor()

        if cells is None:
            self.status_bar.setText("Import failed (see message).")
            return

        self.last_import = diag
        self.canvas.load_grid(cells, overlay=diag.get("image"))
        gh, gw = len(cells), len(cells[0])
        self.spin_w.setValue(gw)
        self.spin_h.setValue(gh)
        self.chk_use_canvas_map.setChecked(True)
        self.import_preview.setToolTip(f"{img.width()} x {img.height()} px -> grid {gw} x {gh}")

        n_st = diag.get("street_cells", 0)
        pct = 100.0 * n_st / max(1, diag.get("land_cells", 1))
        jpeg = path.lower().endswith((".jpg", ".jpeg"))
        if diag.get("roads_used") == "main":
            why = "auto: " if diag.get("road_mode") == "Auto" else ""
            roads = (
                f"main roads only ({why}all streets would be {diag.get('all_streets_pct', 0):.0f}% of land)"
            )
        else:
            roads = "all streets"
        self.import_info.setText(
            f"{gw} x {gh} cells, streets {pct:.1f}% of land, {roads} "
            f"(land v={diag.get('land_v')}, road v>={diag.get('white_val')})"
            + ("\nJPEG: compression adds false street specks; PNG is cleaner." if jpeg else "")
        )
        self.status_bar.setText(
            f"Imported {Path(path).name}: {gw} x {gh} cells. "
            "Adjust Meters/Cell before running Member 3 or Generate Plots."
        )
        self._append_log(
            f"[INFO] Imported {Path(path).name} ({gw}x{gh}, streets={pct:.1f}%, "
            f"roads={diag.get('roads_used')}, all streets={diag.get('all_streets_pct', 0):.1f}%, "
            f"main roads={diag.get('main_roads_pct', 0):.1f}%, "
            f"road_v>={diag.get('white_val')}). Enabled 'Use Canvas Map (--map-path)'."
        )
        if n_st == 0:
            QMessageBox.warning(
                self,
                "Import",
                "No streets were detected inside your area.\n\n"
                "The RL pipeline will then have no road network. Try:\n"
                " - the default (light) map style, not satellite or dark mode\n"
                " - a PNG screenshot instead of JPEG\n"
                " - zooming in so local roads are at least ~4 px wide\n"
                " - or paint the streets with the Street label.",
            )

    def _write_canvas_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"meters_per_cell": self.spin_mpp.value(), "cells": self.canvas.cells}
        path.write_text(json.dumps(payload), encoding="utf-8")

    def export_grid_json(self) -> None:
        if not self.canvas.cells:
            QMessageBox.warning(self, "Export", "Nothing to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export grid", "map_grid.json", "JSON (*.json)")
        if path:
            self._write_canvas_json(Path(path))
            self._append_log(f"[INFO] Exported JSON grid to {path}")

    def load_grid_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load grid JSON", "", "JSON (*.json)")
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            cells = data["cells"] if isinstance(data, dict) else data
            bad = {v for row in cells for v in row if v is not None and v not in COLORS}
            if not cells or bad or len({len(r) for r in cells}) != 1:
                raise ValueError(f"unknown labels {sorted(bad)}" if bad else "empty or ragged grid")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, "Load grid", f"Could not load that grid:\n{exc}")
            return
        self.canvas.load_grid(cells)
        self.spin_h.setValue(len(cells))
        self.spin_w.setValue(len(cells[0]))
        if isinstance(data, dict) and data.get("meters_per_cell"):
            self.spin_mpp.setValue(int(round(data["meters_per_cell"])))
        self.chk_use_canvas_map.setChecked(True)
        self._append_log(f"[INFO] Loaded JSON grid ({len(cells)}x{len(cells[0])}) from {path}")

    def export_city_npz(self) -> None:
        """Run encoders.map_adapter on the current canvas to export a crossing-based map NPZ."""
        if not self.canvas.cells:
            QMessageBox.warning(self, "Export NPZ", "Draw or import a city grid first.")
            return
        target_h, target_w = plan_grid_for(
            len(self.canvas.cells), len(self.canvas.cells[0]), self.spin_m3_plan_cells.value()
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Adapted Map NPZ",
            str(PROJECT_ROOT / "outputs" / "map_city.npz"),
            "NumPy Archive (*.npz)",
        )
        if not path:
            return
        out_npz = Path(path)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_json = Path(tmp) / "map_grid.json"
            self._write_canvas_json(tmp_json)
            cmd = [
                sys.executable,
                "-m",
                "encoders.map_adapter",
                "--labels",
                str(tmp_json),
                "--grid",
                str(target_h),
                str(target_w),
                "--out",
                str(out_npz),
            ]
            res = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
        if res.stdout:
            self._append_log(res.stdout)
        if res.stderr:
            self._append_log(res.stderr)
        if res.returncode != 0:
            QMessageBox.warning(
                self, "Export NPZ", f"map_adapter failed (exit {res.returncode}). See Logs tab."
            )
            self.analytics_tabs.setCurrentIndex(3)
        else:
            self._append_log(f"[INFO] Adapted ({target_h}x{target_w}) map saved to {out_npz}")

    # ---------- MEMBER 3 HANDOFF LOADING ----------
    def browse_and_load_handoff(self) -> None:
        start_dir = PROJECT_ROOT / "outputs" / "maps"
        if not start_dir.exists():
            start_dir = PROJECT_ROOT / "outputs" / "member3"
        if not start_dir.exists():
            start_dir = PROJECT_ROOT / "outputs"
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Member 3 Handoff NPZ", str(start_dir), "NumPy Archive (*.npz)"
        )
        if path:
            self.load_handoff_npz(Path(path))

    def _on_handoff_selected(self, idx: int) -> None:
        if idx <= 0:
            return
        data_path = self.combo_handoff.itemData(idx)
        if data_path:
            self.load_handoff_npz(Path(data_path))

    def load_handoff_npz(self, path: Path) -> None:
        """Load a Member 3 or map_report handoff_*.npz onto GridCanvas with road & transit overlays."""
        try:
            with np.load(path, allow_pickle=False) as archive:
                raw = {k: archive[k] for k in archive.files}
        except Exception as exc:
            QMessageBox.warning(self, "Load Handoff", f"Could not read {path.name}:\n{exc}")
            return

        if "land_use" not in raw:
            QMessageBox.warning(
                self, "Load Handoff", f"{path.name} does not contain a 'land_use' array."
            )
            return

        cfg_h, cfg_w, land_use_names = get_project_grid_schema()
        lu_raw = np.asarray(raw["land_use"])
        if lu_raw.ndim == 2:
            rows, cols = int(lu_raw.shape[0]), int(lu_raw.shape[1])
            lu_2d = lu_raw
        elif lu_raw.ndim == 1 and lu_raw.size == cfg_h * cfg_w:
            rows, cols = cfg_h, cfg_w
            lu_2d = lu_raw.reshape(rows, cols)
        else:
            side = int(round(math.sqrt(lu_raw.size)))
            if side * side != lu_raw.size:
                QMessageBox.warning(
                    self, "Load Handoff", f"Unsupported land_use shape: {lu_raw.shape}"
                )
                return
            rows, cols = side, side
            lu_2d = lu_raw.reshape(rows, cols)

        water_2d = (
            reshape_grid_array(np.asarray(raw["water"]), rows, cols) if "water" in raw else None
        )

        # Restore outside / street masks and crossing road graph from sibling map.npz or map_city.npz
        outside_2d: Optional[np.ndarray] = None
        street_2d: Optional[np.ndarray] = None
        street_edges: list[tuple[int, int]] = []
        sibling_map = next(
            (
                p
                for p in (
                    path.parent / "map.npz",
                    path.parent / "map_city.npz",
                    path.parent.parent / "map_city.npz",
                )
                if p.exists()
            ),
            None,
        )
        if sibling_map is not None:
            try:
                with np.load(sibling_map, allow_pickle=False) as mf:
                    if "outside" in mf:
                        outside_2d = reshape_grid_array(
                            np.asarray(mf["outside"], dtype=bool), rows, cols
                        )
                    if "street" in mf:
                        street_2d = reshape_grid_array(
                            np.asarray(mf["street"], dtype=bool), rows, cols
                        )
                    if "edge_index" in mf:
                        mei = np.asarray(mf["edge_index"])
                        if mei.ndim == 2 and mei.shape[0] == 2:
                            seen_s: set[tuple[int, int]] = set()
                            for col_i in range(mei.shape[1]):
                                u, v = int(mei[0, col_i]), int(mei[1, col_i])
                                pair = (min(u, v), max(u, v))
                                if u != v and pair not in seen_s:
                                    seen_s.add(pair)
                                    street_edges.append(pair)
            except Exception:
                pass

        cells: list[list[Optional[str]]] = []
        for r in range(rows):
            row: list[Optional[str]] = []
            for c in range(cols):
                if outside_2d is not None and bool(outside_2d[r, c]):
                    row.append("Out of bound")
                    continue
                if water_2d is not None and float(water_2d[r, c]) > 0.5:
                    row.append("Water")
                    continue
                cls_idx = int(lu_2d[r, c])
                cls_name = (
                    land_use_names[cls_idx] if 0 <= cls_idx < len(land_use_names) else str(cls_idx)
                )
                row.append(map_land_use_name_to_canvas_label(cls_name, cls_idx))
            cells.append(row)

        # Extract built transit links (edge_time_min scaled by 0.45 in envs.py)
        total_graph_edges = 0
        transit_edges: list[tuple[int, int]] = []
        if "edge_index" in raw:
            ei = np.asarray(raw["edge_index"])
            times = (
                np.asarray(raw["edge_time_min"], dtype=float)
                if "edge_time_min" in raw
                else None
            )
            fast_cutoff: Optional[float] = None
            if times is not None and times.size == ei.shape[1] and times.size > 0:
                # Built transit links are 0.45 x the road time. On imported maps the road
                # links also include slower access links (3 min per cell of distance), so
                # the 95th percentile overestimates the road time and marks ordinary
                # streets as transit. The most common time is the plain road time.
                vals, counts = np.unique(np.round(times, 3), return_counts=True)
                base = float(vals[int(np.argmax(counts))])
                if base > 0 and float(times.min()) < 0.70 * base:
                    fast_cutoff = 0.62 * base

            if ei.ndim == 2 and ei.shape[0] == 2:
                seen_all: set[tuple[int, int]] = set()
                seen_fast: set[tuple[int, int]] = set()
                for col_i in range(ei.shape[1]):
                    u, v = int(ei[0, col_i]), int(ei[1, col_i])
                    if u == v:
                        continue
                    pair = (min(u, v), max(u, v))
                    seen_all.add(pair)
                    if (
                        fast_cutoff is not None
                        and times is not None
                        and float(times[col_i]) <= fast_cutoff
                        and pair not in seen_fast
                    ):
                        seen_fast.add(pair)
                        transit_edges.append(pair)
                total_graph_edges = len(seen_all)

        overlays: dict[str, np.ndarray] = {}
        for key in ("population", "demand", "asset_condition"):
            if key in raw:
                grid_arr = reshape_grid_array(np.asarray(raw[key], dtype=float), rows, cols)
                if grid_arr is not None:
                    overlays[key] = grid_arr

        meta: dict[str, Any] = {
            "source_file": str(path.relative_to(PROJECT_ROOT))
            if path.is_relative_to(PROJECT_ROOT)
            else str(path),
            "transit_edges": len(transit_edges),
            "total_graph_edges": total_graph_edges,
            "street_links": len(street_edges),
            "street_cells": int(street_2d.sum()) if street_2d is not None else 0,
        }
        for scalar_key in ("budget", "fare", "congestion_charge"):
            if scalar_key in raw:
                meta[scalar_key] = float(np.asarray(raw[scalar_key]).item())
        for key, arr in overlays.items():
            meta[f"{key}_mean"] = float(np.nanmean(arr))
            meta[f"{key}_min"] = float(np.nanmin(arr))
            meta[f"{key}_max"] = float(np.nanmax(arr))

        # Show the plan at the imported map's own size when its app grid sits next to the
        # handoff (map_grid.json, written by the Member 3 canvas run and by Generate Plots).
        full = self._paint_plan_full_size(path, cells, rows, cols)
        plan_shape: Optional[tuple[int, int]] = None
        if full is not None:
            cells = full
            plan_shape = (rows, cols)
            meta["plan_grid"] = f"{rows} x {cols}"
            meta["shown_at"] = f"{len(full)} x {len(full[0])}"

        self.canvas.load_grid(
            cells,
            overlay=None,
            transit_edges=transit_edges,
            street_edges=street_edges,
            street_mask=street_2d,
            overlays=overlays,
            handoff_meta=meta,
            plan_shape=plan_shape,
        )
        self.spin_h.setValue(len(cells))
        self.spin_w.setValue(len(cells[0]))
        size = f"{rows}x{cols}" + (f" plan shown at {len(cells)}x{len(cells[0])}" if full else "")
        self._append_log(
            f"[INFO] Loaded {meta['source_file']} ({size}, "
            f"{len(transit_edges)} built transit links / {total_graph_edges} graph edges)"
        )

    def _paint_plan_full_size(
        self, handoff: Path, plan_cells: list[list[Optional[str]]], rows: int, cols: int
    ) -> Optional[list[list[Optional[str]]]]:
        """Plan labels on the rows x cols planning grid -> the imported app grid at full size.

        Each app cell takes its planning block's zone (the same blocks map_adapter.coarsen
        uses); streets, water and out-of-bound cells, and every cell of a water / outside
        block, keep their imported label. None when no matching app grid is found."""
        src = next(
            (p for p in (handoff.parent / "map_grid.json", handoff.parent.parent / "map_grid.json")
             if p.exists()),
            None,
        )
        if src is None:
            return None
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
            fine = data["cells"] if isinstance(data, dict) else data
            fh, fw = len(fine), len(fine[0])
        except Exception:
            return None
        if (fh, fw) == (rows, cols) or fh < rows or fw < cols:
            return None
        rb = (np.arange(fh) * rows) // fh
        cb = (np.arange(fw) * cols) // fw
        plan = np.empty((rows, cols), dtype=object)
        plan[:, :] = [list(r) for r in plan_cells]
        keep_block = np.isin(plan, ["Water", "Out of bound"])
        fine_arr = np.empty((fh, fw), dtype=object)
        fine_arr[:, :] = [list(r) for r in fine]
        keep = np.isin(fine_arr, ["Street", "Water", "Out of bound"]) | keep_block[rb[:, None], cb[None, :]]
        return np.where(keep, fine_arr, plan[rb[:, None], cb[None, :]]).tolist()

    # ---------- SUBPROCESS QUEUE (NON-BLOCKING PIPELINE RUNNER) ----------
    def _set_jobs_running(self, running: bool, label: str = "") -> None:
        for btn in self.job_buttons:
            btn.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        if running:
            self.lbl_status.setText(f"Running: {label}")
            self.lbl_status.setStyleSheet("color: #f5c542; font-size: 11px;")
        else:
            self.lbl_status.setText("Idle")
            self.lbl_status.setStyleSheet("color: #7ee08f; font-size: 11px;")

    def _append_log(self, text: str) -> None:
        self.txt_logs.appendPlainText(text.rstrip("\n"))

    def start_job_queue(
        self, jobs: list[tuple[str, list[str]]], on_complete: Optional[Any] = None
    ) -> None:
        if self.proc.state() != QProcess.NotRunning:
            QMessageBox.information(self, "Pipeline Busy", "Wait for or stop the current job first.")
            return
        self.job_queue = list(jobs)
        self._post_queue_callback = on_complete
        self.analytics_tabs.setCurrentIndex(3)
        self._launch_next_job()

    def _launch_next_job(self) -> None:
        if not self.job_queue:
            self._set_jobs_running(False)
            self.refresh_all_outputs()
            if callable(self._post_queue_callback):
                cb = self._post_queue_callback
                self._post_queue_callback = None
                cb()
            return

        entry = self.job_queue.pop(0)
        label, args = entry[0], entry[1]
        env_extra = entry[2] if len(entry) > 2 and entry[2] else {}
        self.current_job_label = label
        self._set_jobs_running(True, label)
        prefix = " ".join(f"{k}={v}" for k, v in env_extra.items())
        self._append_log(
            f"\n=== [{label}] ===\n$ {prefix + ' ' if prefix else ''}{sys.executable} {' '.join(args)}"
        )
        env = QProcessEnvironment.systemEnvironment()  # reset every job: the QProcess is reused
        for k, v in env_extra.items():
            env.insert(k, v)
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(PROJECT_ROOT))
        self.proc.start(sys.executable, ["-u", *args])

    def _on_proc_output(self) -> None:
        data = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        if data:
            self.txt_logs.moveCursor(QTextCursor.MoveOperation.End)
            self.txt_logs.insertPlainText(data)
            self.txt_logs.ensureCursorVisible()

    def _on_proc_finished(self, exit_code: int, _exit_status: Any) -> None:
        self._append_log(f"--- [{self.current_job_label}] exited with code {exit_code} ---")
        if exit_code != 0:
            self.job_queue.clear()
            self._post_queue_callback = None
            self._set_jobs_running(False)
            self.refresh_all_outputs()
            return
        self._launch_next_job()

    def _on_proc_error(self, err: Any) -> None:
        self._append_log(f"[ERROR] Process error ({err}): {self.proc.errorString()}")
        self.job_queue.clear()
        self._post_queue_callback = None
        self._set_jobs_running(False)

    def stop_jobs(self) -> None:
        self.job_queue.clear()
        self._post_queue_callback = None
        if self.proc.state() != QProcess.NotRunning:
            self._append_log("[WARN] Terminating active process...")
            self.proc.terminate()
            if not self.proc.waitForFinished(2000):
                self.proc.kill()
        self._set_jobs_running(False)

    # ---------- TEAM PIPELINE ACTIONS ----------
    def run_member1_summary(self) -> None:
        self.start_job_queue(
            [
                (
                    "Member 1: 3-Seed Probe Summary",
                    [
                        "-m",
                        "encoders.summarize_seeds",
                        "outputs/mae",
                        "outputs/mae_seed1",
                        "outputs/mae_seed2",
                    ],
                )
            ],
            on_complete=lambda: self.analytics_tabs.setCurrentIndex(1),
        )

    def inspect_local_embeddings(self) -> None:
        data_dir = PROJECT_ROOT / "data"
        lines = [f"Inspecting local encoder artifacts under: {data_dir}"]
        if not data_dir.exists():
            lines.append("  data/ directory not found.")
        else:
            files = sorted(list(data_dir.rglob("*.npy")) + list(data_dir.rglob("*.npz")))
            if not files:
                lines.append("  No .npy or .npz files found under data/.")
            for fp in files[:25]:
                rel = fp.relative_to(PROJECT_ROOT)
                try:
                    if fp.suffix == ".npy":
                        arr = np.load(fp, mmap_mode="r")
                        lines.append(f"  {rel}: shape={arr.shape}, dtype={arr.dtype}")
                    else:
                        with np.load(fp, allow_pickle=False) as z:
                            shapes = ", ".join(f"{k}:{z[k].shape}" for k in z.files[:5])
                        lines.append(f"  {rel}: [{shapes}]")
                except Exception as exc:
                    lines.append(f"  {rel}: unreadable ({exc})")
        self._append_log("\n".join(lines))
        self.analytics_tabs.setCurrentIndex(3)

    def run_member3_pipeline(self) -> None:
        epochs = self.spin_m3_epochs.value()
        seeds = self.spin_m3_seeds.value()
        jobs: list[tuple] = []
        grid_env: Optional[dict[str, str]] = None  # H / W override for canvas maps

        if self.chk_use_canvas_map.isChecked():
            if not self.canvas.cells:
                QMessageBox.warning(
                    self,
                    "Canvas Map Empty",
                    "Import or draw a map first, or uncheck 'Use Canvas Map' to use a procedural City Seed.",
                )
                return
            # Plan on a grid with the canvas's own aspect ratio instead of .env's 20 x 20;
            # learn / pipeline get it through H / W environment variables (they override .env).
            target_h, target_w = plan_grid_for(
                len(self.canvas.cells), len(self.canvas.cells[0]), self.spin_m3_plan_cells.value()
            )
            grid_env = {"H": str(target_h), "W": str(target_w)}
            self._append_log(
                f"[INFO] Canvas {len(self.canvas.cells)} x {len(self.canvas.cells[0])} -> planning grid "
                f"{target_h} x {target_w}; the zoning is shown back at the canvas size."
            )
            payload_str = json.dumps(
                {"meters_per_cell": self.spin_mpp.value(), "cells": self.canvas.cells},
                separators=(",", ":"),
            )
            digest = hashlib.sha256(
                f"{target_h}x{target_w}:{payload_str}".encode("utf-8")
            ).hexdigest()[:8]
            out_path = PROJECT_ROOT / "outputs" / "member3" / f"map_{digest}"
            if self.chk_fresh_run.isChecked() and out_path.exists():
                shutil.rmtree(out_path, ignore_errors=True)
            out_path.mkdir(parents=True, exist_ok=True)

            grid_json = out_path / "map_grid.json"
            map_npz = out_path / "map.npz"
            grid_json.write_text(payload_str, encoding="utf-8")

            if self.combo_enc_src.currentText() != "none":
                self._append_log(
                    "[INFO] Using --embedding-source none for custom map (EuroSAT exports "
                    "do not correspond to app maps, city.py)."
                )

            jobs.append(
                (
                    "Map Adapter: Coarsen & Extract Road Graph",
                    [
                        "-m",
                        "encoders.map_adapter",
                        "--labels",
                        str(grid_json),
                        "--grid",
                        str(target_h),
                        str(target_w),
                        "--out",
                        str(map_npz),
                    ],
                )
            )
            jobs.append(
                (
                    "Member 3: Train Zoning & Transit (Real Map)",
                    [
                        "-m",
                        "agents.member3.learn",
                        "--map-path",
                        str(map_npz),
                        "--embedding-source",
                        "none",
                        "--data-dir",
                        "data",
                        "--out",
                        str(out_path),
                        "--epochs",
                        str(epochs),
                        "--seeds",
                        str(seeds),
                    ],
                    grid_env,
                )
            )
        else:
            city_seed = self.spin_city_seed.value()
            src = self.combo_enc_src.currentText()
            enc_seed = self.spin_enc_seed.value()
            out_path = PROJECT_ROOT / "outputs" / "member3" / f"city{city_seed}_{src}_enc{enc_seed}"
            if self.chk_fresh_run.isChecked() and out_path.exists():
                shutil.rmtree(out_path, ignore_errors=True)
            jobs.append(
                (
                    "Member 3: Train Zoning & Transit",
                    [
                        "-m",
                        "agents.member3.learn",
                        "--city-seed",
                        str(city_seed),
                        "--embedding-source",
                        src,
                        "--encoder-seed",
                        str(enc_seed),
                        "--data-dir",
                        "data",
                        "--out",
                        str(out_path),
                        "--epochs",
                        str(epochs),
                        "--seeds",
                        str(seeds),
                    ],
                )
            )

        jobs.append(
            (
                "Member 3: Export Handoffs",
                ["-m", "agents.member3.pipeline", "--out", str(out_path)],
                grid_env,
            )
        )

        def _after() -> None:
            self.refresh_all_outputs(select_dir=out_path)
            first = out_path / "handoff_gnn_0.npz"
            if not first.exists():
                first = out_path / "handoff_mlp_0.npz"
            if first.exists():
                self.load_handoff_npz(first)
                idx = self.combo_handoff.findData(str(first))
                if idx >= 0:
                    self.combo_handoff.blockSignals(True)
                    self.combo_handoff.setCurrentIndex(idx)
                    self.combo_handoff.blockSignals(False)
                self.analytics_tabs.setCurrentIndex(0)

        self.start_job_queue(jobs, on_complete=_after)

    def run_handoff_check(self) -> None:
        self.start_job_queue(
            [("Member 3 -> 4: Handoff Verification", ["-m", "agents.member3.check_stage_handoff"])]
        )

    def run_member4_baselines_equity(self) -> None:
        label = self.combo_m4_label.currentText()
        eq_dir = PROJECT_ROOT / "outputs" / "member4" / "equity"
        self.start_job_queue(
            [
                ("Member 4: Stage 3-4 Experiment Harness", ["-m", "experiments.runner"]),
                (
                    "Member 4: District Equity Analysis",
                    [
                        "-m",
                        "experiments.equity",
                        "--output-dir",
                        str(eq_dir),
                        "--data-label",
                        label,
                    ],
                ),
            ],
            on_complete=lambda: (
                self.refresh_all_outputs(select_dir=eq_dir),
                self.analytics_tabs.setCurrentIndex(1),
            ),
        )

    def run_member4_ppo(self) -> None:
        label = self.combo_m4_label.currentText()
        steps = str(self.spin_m4_steps.value())
        seed = str(self.spin_m4_seed.value())
        p_dir = "outputs/member4/ppo_pricing"
        m_dir = "outputs/member4/ppo_maint"
        p_csv = "outputs/member4/pricing_curve.csv"
        m_csv = "outputs/member4/maint_curve.csv"
        p_ckpt = f"{p_dir}/pricing_seed{seed}/best.pt"
        m_ckpt = f"{m_dir}/maintenance_seed{seed}/best.pt"
        eval_dir = PROJECT_ROOT / "outputs" / "member4" / "eval"

        self.start_job_queue(
            [
                (
                    "Member 4: Train Pricing PPO",
                    [
                        "-m",
                        "agents.train_ppo",
                        "--stage",
                        "pricing",
                        "--seed",
                        seed,
                        "--total-steps",
                        steps,
                        "--data-label",
                        label,
                        "--checkpoint-dir",
                        p_dir,
                        "--curve-csv",
                        p_csv,
                    ],
                ),
                (
                    "Member 4: Train Maintenance PPO",
                    [
                        "-m",
                        "agents.train_ppo",
                        "--stage",
                        "maintenance",
                        "--seed",
                        seed,
                        "--total-steps",
                        steps,
                        "--data-label",
                        label,
                        "--checkpoint-dir",
                        m_dir,
                        "--curve-csv",
                        m_csv,
                    ],
                ),
                (
                    "Member 4: Benchmark PPO vs Baselines",
                    [
                        "-m",
                        "experiments.eval_ppo",
                        "--pricing-ckpt",
                        p_ckpt,
                        "--maint-ckpt",
                        m_ckpt,
                        "--pricing-curves",
                        p_csv,
                        "--maint-curves",
                        m_csv,
                        "--output-dir",
                        str(eval_dir),
                        "--data-label",
                        label,
                    ],
                ),
            ],
            on_complete=lambda: (
                self.refresh_all_outputs(select_dir=eval_dir),
                self.analytics_tabs.setCurrentIndex(1),
            ),
        )

    # ---------- ANALYTICS REFRESH ----------
    def refresh_all_outputs(self, select_dir: Optional[Path] = None) -> None:
        target_dir = Path(select_dir) if isinstance(select_dir, (Path, str)) else None
        self._refresh_handoff_dropdown()
        self._refresh_city_summary()
        self._refresh_metrics_text()
        self._refresh_plot_list(select_dir=target_dir)

    def _refresh_handoff_dropdown(self) -> None:
        current_path = self.combo_handoff.currentData()
        self.combo_handoff.blockSignals(True)
        self.combo_handoff.clear()
        self.combo_handoff.addItem("Select handoff (.npz)...", None)
        outputs_dir = PROJECT_ROOT / "outputs"
        if outputs_dir.exists():
            handoffs = sorted(
                outputs_dir.rglob("handoff_*.npz"),
                key=lambda p: (-p.stat().st_mtime, str(p)),
            )
            for hp in handoffs:
                rel = hp.relative_to(PROJECT_ROOT)
                if hp.parent.name == "runs" and hp.parent.parent != outputs_dir:
                    display = f"{hp.parent.parent.name}/{hp.name}"
                else:
                    display = f"{hp.parent.name}/{hp.name}"
                self.combo_handoff.addItem(display, str(hp))
                self.combo_handoff.setItemData(
                    self.combo_handoff.count() - 1, str(rel), Qt.ToolTipRole
                )
        if current_path:
            idx = self.combo_handoff.findData(current_path)
            if idx >= 0:
                self.combo_handoff.setCurrentIndex(idx)
        self.combo_handoff.blockSignals(False)

    def _refresh_city_summary(self) -> None:
        if not self.canvas.cells:
            self.txt_city.setHtml(
                "<i>Canvas empty. Import a screenshot, create a grid, or load a handoff.</i>"
            )
            return

        counts = self.canvas.counts()
        total = self.canvas.rows * self.canvas.cols
        land = total - counts.get("Out of bound", 0)
        mpc = self.spin_mpp.value()

        rows_html = "".join(
            f"<tr><td style='color:{COLORS[name]}'>&#9632;</td>"
            f"<td>{name}</td>"
            f"<td align='right' style='padding-left:10px'>{counts[name]}</td>"
            f"<td align='right' style='padding-left:10px'>"
            f"{100.0 * counts[name] / max(1, total if name == 'Out of bound' else land):.1f}%</td></tr>"
            for name in COLORS
            if counts.get(name)
        )
        if counts.get(None):
            rows_html += (
                f"<tr><td></td><td>unpainted</td>"
                f"<td align='right' style='padding-left:10px'>{counts[None]}</td><td></td></tr>"
            )

        blocks = [
            f"<b>Grid:</b> {self.canvas.cols} x {self.canvas.rows} ({total} cells)<br>"
            f"<b>Scale:</b> {mpc} m/cell &rarr; {self.canvas.cols * mpc} x {self.canvas.rows * mpc} m",
            f"<table cellspacing='2'>{rows_html}</table>",
        ]

        # Street health check when editing/importing a map (not viewing a 20x20 handoff)
        if not self.canvas.handoff_meta:
            street_cnt = counts.get("Street", 0)
            street_pct = 100.0 * street_cnt / max(1, land)
            if street_cnt == 0:
                blocks.append(
                    "<b style='color:#ff7b6b'>No Street cells: the RL stages will have no road network.</b>"
                )
            elif street_pct < 3.0:
                blocks.append(
                    f"<b style='color:#f0b84a'>Only {street_pct:.1f}% streets: "
                    "verify detection with the screenshot overlay slider.</b>"
                )
            if self.last_import.get("white_val") is not None and self.canvas.overlay is not None:
                blocks.append(
                    f"Road white threshold: v &ge; {self.last_import['white_val']} "
                    f"(land v={self.last_import.get('land_v')})"
                )

        if self.canvas.handoff_meta:
            meta = self.canvas.handoff_meta
            h_lines = [
                "<b>Loaded Handoff State</b>",
                f"File: {meta.get('source_file', '')}",
                f"Transit Links: {meta.get('transit_edges', 0)} built "
                f"(of {meta.get('total_graph_edges', 0)} graph edges)",
            ]
            if meta.get("plan_grid"):
                h_lines.append(
                    f"Plan grid: {meta['plan_grid']}, shown at the map's size {meta.get('shown_at', '')}"
                )
            if meta.get("street_links", 0) > 0 or meta.get("street_cells", 0) > 0:
                h_lines.append(
                    f"Map Streets: {meta.get('street_cells', 0)} cells / "
                    f"{meta.get('street_links', 0)} crossing links"
                )
            for k in ("budget", "fare", "congestion_charge"):
                if k in meta:
                    h_lines.append(f"{k}: {meta[k]:.4f}")
            for k in ("population", "demand", "asset_condition"):
                if f"{k}_mean" in meta:
                    h_lines.append(
                        f"{k}: mean={meta[f'{k}_mean']:.3f} "
                        f"[{meta[f'{k}_min']:.3f}, {meta[f'{k}_max']:.3f}]"
                    )
            blocks.append("<br>".join(h_lines))

        self.txt_city.setHtml("<br><br>".join(blocks))

    def _format_csv_block(self, title: str, path: Path) -> str:
        if not path.exists():
            return f"=== {title} ===\n  (Not generated yet: {path.relative_to(PROJECT_ROOT)})\n"
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            if not rows:
                return f"=== {title} ===\n  (Empty CSV)\n"
            widths = [
                max(len(r[i]) if i < len(r) else 0 for r in rows[:25]) for i in range(len(rows[0]))
            ]
            out = [f"=== {title} ({path.relative_to(PROJECT_ROOT)}) ==="]
            for idx, r in enumerate(rows[:25]):
                line = " | ".join(
                    (r[i] if i < len(r) else "").ljust(widths[i]) for i in range(len(widths))
                )
                out.append(line)
                if idx == 0:
                    out.append("-" * len(line))
            return "\n".join(out) + "\n"
        except Exception as exc:
            return f"=== {title} ===\n  Error reading CSV: {exc}\n"

    def _format_comparison_block(self, folder: str, path: Path) -> str:
        """map_report comparison.csv as: policy | synthetic % | this map % | gap."""
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))

            def pct(v: str) -> str:
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    return "-"
                return "-" if x != x else f"{x:6.1f}"

            out = [
                f"=== This map vs synthetic city ({folder}) ===",
                "  0 % = random play, 100 % = best known (zoning: annealing, transit: exact optimum,",
                "  pricing: grid search, maintenance: worst first); each city on its own scale.",
                f"  {'Stage':<12}{'Policy':<16}{'Synthetic %':>12}{'This map %':>12}{'Gap (pts)':>11}",
            ]
            for r in rows:
                gap = pct(r.get("gap_pct_points", ""))
                if gap != "-" and not gap.strip().startswith("-"):
                    gap = "+" + gap.strip()
                out.append(
                    f"  {r['stage']:<12}{r['label']:<16}{pct(r.get('synthetic_pct')):>12}"
                    f"{pct(r.get('map_pct')):>12}{gap.strip():>11}"
                )
            out.append("  '-' = no usable scale (reference and random score almost the same).")
            return "\n".join(out) + "\n"
        except Exception as exc:
            return f"=== This map vs synthetic city ===\n  Error reading {path.name}: {exc}\n"

    def _refresh_metrics_text(self) -> None:
        sections: list[str] = []

        # Latest map_report per-map summary (if generated)
        maps_root = PROJECT_ROOT / "outputs" / "maps"
        map_summaries = (
            sorted(maps_root.glob("*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            if maps_root.exists()
            else []
        )
        if map_summaries:
            latest = map_summaries[0]
            comparison = latest.parent / "comparison.csv"
            if comparison.exists():
                sections.append(self._format_comparison_block(latest.parent.name, comparison))
            try:
                data = json.loads(latest.read_text(encoding="utf-8"))
                sections.append(
                    f"=== Latest Map Report ({latest.parent.name}) ===\n"
                    + json.dumps(data, indent=2)[:2500]
                    + "\n"
                )
            except Exception as exc:
                sections.append(f"=== Map Report ({latest.parent.name}) ===\n  Error reading JSON: {exc}\n")

        # Member 1 JSON summary
        m1_json = PROJECT_ROOT / "outputs" / "multi_seed_probe_summary.json"
        if m1_json.exists():
            try:
                data = json.loads(m1_json.read_text(encoding="utf-8"))
                sections.append(
                    "=== Member 1 · 3-Seed Encoder Probe Summary ===\n"
                    + json.dumps(data, indent=2)[:2500]
                    + "\n"
                )
            except Exception as exc:
                sections.append(f"=== Member 1 ===\n  Error reading JSON: {exc}\n")
        else:
            sections.append("=== Member 1 ===\n  Run 'Summarize 3-Seed Probes' to generate JSON.\n")

        # Member 3 CSV summaries (newest runs first)
        m3_root = PROJECT_ROOT / "outputs" / "member3"
        m3_csvs = (
            sorted(m3_root.rglob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
            if m3_root.exists()
            else []
        )
        if m3_csvs:
            for cp in m3_csvs[:4]:
                sections.append(self._format_csv_block(f"Member 3 · {cp.parent.name}/{cp.name}", cp))
        else:
            sections.append("=== Member 3 ===\n  No CSV summaries found in outputs/member3/ yet.\n")

        # Member 4 Eval, Harness, and Equity CSVs
        eval_dir = PROJECT_ROOT / "outputs" / "member4" / "eval"
        eval_csvs = sorted(eval_dir.glob("*summary*.csv")) if eval_dir.exists() else []
        if eval_csvs:
            sections.append(self._format_csv_block("Member 4 · PPO vs Baselines", eval_csvs[0]))
        else:
            sections.append(
                self._format_csv_block(
                    "Member 4 · Experiment Harness",
                    PROJECT_ROOT / "outputs" / "experiments" / "summary.csv",
                )
            )
        sections.append(
            self._format_csv_block(
                "Member 4 · District Equity",
                PROJECT_ROOT / "outputs" / "member4" / "equity" / "equity_summary.csv",
            )
        )

        self.txt_metrics.setPlainText("\n".join(sections))

    def _refresh_plot_list(self, select_dir: Optional[Path] = None) -> None:
        prev = self.combo_plots.currentData()
        self.combo_plots.blockSignals(True)
        self.combo_plots.clear()
        outputs_dir = PROJECT_ROOT / "outputs"
        raw_paths = list(outputs_dir.rglob("*.png")) if outputs_dir.exists() else []

        # Order folders newest-first while preserving 01_.. -> 07_.. order within each folder
        folder_mtime: dict[Path, float] = {}
        for pp in raw_paths:
            try:
                mt = pp.stat().st_mtime
            except OSError:
                mt = 0.0
            folder_mtime[pp.parent] = max(folder_mtime.get(pp.parent, 0.0), mt)

        self.plot_paths = sorted(
            raw_paths,
            key=lambda p: (-folder_mtime.get(p.parent, 0.0), str(p.parent), p.name),
        )
        for pp in self.plot_paths:
            self.combo_plots.addItem(str(pp.relative_to(PROJECT_ROOT)), str(pp))

        newest_mtime = max(folder_mtime.values(), default=0.0)
        target_idx = -1

        if select_dir is not None:
            sel_resolved = select_dir.resolve()
            for i, pp in enumerate(self.plot_paths):
                resolved = pp.resolve()
                if resolved.parent == sel_resolved or sel_resolved in resolved.parents:
                    target_idx = i
                    break

        # Auto-jump to the newest run whenever newer PNGs appear on disk
        if target_idx < 0 and newest_mtime > self._newest_plot_mtime and self.plot_paths:
            target_idx = 0

        if target_idx < 0 and prev:
            target_idx = self.combo_plots.findData(prev)

        if target_idx >= 0:
            self.combo_plots.setCurrentIndex(target_idx)

        self._newest_plot_mtime = newest_mtime
        self.combo_plots.blockSignals(False)
        self._display_selected_plot()

    def _display_selected_plot(self) -> None:
        path_str = self.combo_plots.currentData()
        if not path_str:
            self.lbl_plot_img.setPixmap(QPixmap())
            self.lbl_plot_img.setText("No PNG figures found under outputs/ yet.")
            self.lbl_plot_path.setText("")
            return
        img = QImage(path_str)  # Bypass QPixmapCache so overwritten PNGs always reload
        if img.isNull():
            self.lbl_plot_img.setText(f"Could not render {path_str}")
            return
        pix = QPixmap.fromImage(img)
        target_w = max(280, self.lbl_plot_img.width() - 8)
        target_h = max(240, self.lbl_plot_img.height() - 8)
        self.lbl_plot_img.setPixmap(
            pix.scaled(target_w, target_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        self.lbl_plot_path.setText(path_str)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self.plot_paths:
            self._display_selected_plot()


def main() -> None:
    app = QApplication(sys.argv)
    window = CityRLWindow()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()