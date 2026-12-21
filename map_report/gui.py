"""'Generate plots' for the PySide6 app: runs python -m map_report in a background process.

Hook it into main.py with two lines (any layout works):

    from map_report.gui import add_plots_button
    add_plots_button(apply_lay, window, lambda: canvas.cells, spin_mpp.value)

The app stays responsive while training runs; the dialog shows live progress and, when the run
finishes, a thumbnail gallery of the new plots (click one to open it full size).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "outputs" / "maps"
BUTTON_STYLE = """
    QPushButton { background-color: #7d5bbe; color: white; font-weight: bold;
                  padding: 6px; border: none; }
    QPushButton:hover { background-color: #9172cf; }
    QPushButton:disabled { background-color: #555555; color: #aaaaaa; }
"""


class ClickLabel(QLabel):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(f"{path.name}\nClick to open")

    def mousePressEvent(self, event):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path)))


class PlotsDialog(QDialog):
    def __init__(self, parent, cells, meters_per_cell, on_done=None, plan_cells=None):
        super().__init__(parent)
        self.plan_cells = plan_cells  # planning-grid size; None = map_report's default
        self.on_done = on_done  # called with the output folder after a successful run
        self.setWindowTitle("Generate plots for this map")
        self.resize(980, 720)
        self.cells, self.mpp = cells, meters_per_cell
        self.proc: QProcess | None = None
        self.out_dir: Path | None = None

        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Map name:"))
        self.name = QLineEdit("map")
        self.name.setToolTip("Used for the output folder; a content hash is added, so a changed map gets a new folder")
        row.addWidget(self.name, 1)
        self.quick = QCheckBox("Quick preview (1 seed, 3 updates)")
        self.quick.setChecked(True)
        self.quick.setToolTip("Untick for the full run used in the report: 3 seeds, 8 PPO updates")
        row.addWidget(self.quick)
        self.compare = QCheckBox("Compare with synthetic city")
        self.compare.setChecked(True)
        self.compare.setToolTip("Also run the synthetic baseline city with the same settings (once, then cached) "
                                "and plot both on a 0 = random, 100 = best known scale")
        row.addWidget(self.compare)
        self.start = QPushButton("Generate")
        self.start.setStyleSheet(BUTTON_STYLE)
        self.start.clicked.connect(self.run)
        row.addWidget(self.start)
        self.cancel = QPushButton("Cancel")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self.stop)
        row.addWidget(self.cancel)
        lay.addLayout(row)

        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.status = QLabel("Ready. Training runs in the background; the app stays usable.")
        lay.addWidget(self.bar)
        lay.addWidget(self.status)

        self.log = QPlainTextEdit(readOnly=True)
        self.log.setFont(QFont("Monospace", 8))
        self.log.setMaximumHeight(140)
        lay.addWidget(self.log)

        self.gallery = QWidget()
        self.grid = QGridLayout(self.gallery)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.gallery)
        lay.addWidget(scroll, 1)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.open_btn = QPushButton("Open output folder")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out_dir))))
        bottom.addWidget(self.open_btn)
        lay.addLayout(bottom)

    # ---------------------------------------------------------------------------------------
    def run(self):
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", self.name.text()).strip("_") or "map"
        imports = OUT_ROOT / "_imports"
        imports.mkdir(parents=True, exist_ok=True)
        grid = imports / f"{name}.json"
        grid.write_text(json.dumps({"meters_per_cell": self.mpp, "cells": self.cells}))

        args = ["-u", "-m", "map_report", "--grid", str(grid), "--out", str(OUT_ROOT)]
        if self.quick.isChecked():
            args.append("--quick")
        if not self.compare.isChecked():
            args.append("--no-compare")
        if self.plan_cells:
            args += ["--plan-cells", str(int(self.plan_cells))]
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(PROJECT_ROOT))  # .env and imports resolve from the repo root
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read)
        self.proc.finished.connect(self.done)
        self.log.clear()
        self.bar.setValue(0)
        self.start.setEnabled(False)
        self.cancel.setEnabled(True)
        self.proc.start(sys.executable, args)

    def read(self):
        for line in bytes(self.proc.readAllStandardOutput()).decode(errors="replace").splitlines():
            if line.startswith("PROGRESS "):
                _, pct, text = line.split(" ", 2)
                self.bar.setValue(int(pct))
                self.status.setText(text)
            elif line.startswith("OUTPUT "):
                self.out_dir = Path(line[7:].strip())
            elif line.startswith("ERROR "):
                self.status.setText(line)
            self.log.appendPlainText(line)

    def stop(self):
        if self.proc and self.proc.state() != QProcess.NotRunning:
            self.proc.kill()
            self.status.setText("Cancelled. Finished training steps are checkpointed; Generate resumes them.")

    def done(self, code, _status):
        self.start.setEnabled(True)
        self.cancel.setEnabled(False)
        if code != 0 or self.out_dir is None:
            if "Cancelled" not in self.status.text():
                QMessageBox.warning(self, "Plots", "Plot generation failed; see the log for details.")
            return
        self.open_btn.setEnabled(True)
        self.show_gallery()
        if self.on_done is not None:
            try:
                self.on_done(self.out_dir)
            except Exception as exc:  # the plots are saved; a failing host callback must not hide them
                self.log.appendPlainText(f"on_done callback failed: {exc}")

    def show_gallery(self):
        while self.grid.count():
            self.grid.takeAt(0).widget().deleteLater()
        summary = self.out_dir / "summary.json"
        if summary.exists():
            warn = json.loads(summary.read_text()).get("warnings", [])
            if warn:
                self.status.setText("Done, with warnings: " + " | ".join(warn))
        for i, png in enumerate(sorted((self.out_dir / "plots").glob("*.png"))):
            thumb = ClickLabel(png)
            thumb.setPixmap(QPixmap(str(png)).scaledToWidth(440, Qt.SmoothTransformation))
            box = QWidget()
            box_lay = QVBoxLayout(box)
            box_lay.addWidget(thumb)
            box_lay.addWidget(QLabel(png.stem.replace("_", " ")))
            self.grid.addWidget(box, i // 2, i % 2)

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)


def add_plots_button(layout, window, get_cells, get_meters_per_cell, on_done=None, get_plan_cells=None):
    """Add a 'Generate Plots' button that opens PlotsDialog for the grid currently on the canvas.

    on_done(out_dir: Path) runs in the GUI thread after a successful run, e.g. to load
    out_dir / "runs" / "handoff_gnn_0.npz" into the main window.
    get_plan_cells() -> int gives the planning-grid size (e.g. the window's Plan Cells box)."""
    btn = QPushButton("Generate Plots")
    btn.setStyleSheet(BUTTON_STYLE)
    btn.setToolTip("Run zoning, transit, pricing and maintenance on this map and plot the results")

    def open_dialog():
        cells = get_cells()
        if not cells:
            QMessageBox.warning(window, "Generate Plots", "Import or paint a map first.")
            return
        plan = get_plan_cells() if get_plan_cells is not None else None
        PlotsDialog(window, cells, get_meters_per_cell(), on_done, plan).show()

    btn.clicked.connect(open_dialog)
    layout.addWidget(btn)
    return btn
