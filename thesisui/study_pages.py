"""Native pages for live commissioning and measured experiment comparisons."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QHeaderView, QProgressBar,
                             QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from thesisui import theme as t
from thesisui.data import MATCHED_METHODS, METHOD_NAMES, TARGETS, TARGET_NAMES, summary, target_comparison
from thesisui.plots import ComparisonPlot, Plot
from thesisui.widgets import Metric, button, label, panel


class TrainingPage(QWidget):
    run_requested = Signal(str, list)
    results_requested = Signal()

    def __init__(self):
        super().__init__()
        self.rows = []
        self.last_checkpoint = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(15)
        controls, body = panel("Live teacher–student commissioning", "A new local training session using source labels and unlabeled target signals.")
        row = QHBoxLayout()
        self.target = QComboBox()
        for code in TARGETS:
            self.target.addItem(TARGET_NAMES[code], code)
        self.seed = QComboBox()
        for seed in [7, 17, 27]:
            self.seed.addItem(f"Seed {seed}", seed)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 30)
        self.epochs.setValue(10)
        self.epochs.setSuffix(" epochs")
        self.start = button("Start live training", True)
        row.addWidget(self.target, 2)
        row.addWidget(self.seed)
        row.addWidget(self.epochs)
        row.addWidget(self.start)
        body.addLayout(row)
        self.plan = label("", "Subtitle", True)
        body.addWidget(self.plan)
        body.addWidget(label("Prepared source model · EMA 0.99 · confidence cutoff 0.90 · no target reference labels", "Subtitle", True))
        layout.addWidget(controls)
        phase_row = QHBoxLayout()
        self.phase = label("Ready · models and prepared data will be verified when you start", "Subtitle", True)
        phase_row.addWidget(self.phase, 1)
        self.open_result = button("Saved result")
        self.open_result.setEnabled(False)
        self.open_result.clicked.connect(self.results_requested)
        phase_row.addWidget(self.open_result)
        layout.addLayout(phase_row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        metrics = QHBoxLayout()
        self.epoch_metric = Metric("Epoch / batch", "—", "No active training session", t.CYAN)
        self.source_metric = Metric("Source loss", "—", "Supervised objective")
        self.acceptance_metric = Metric("Accepted pseudo-labels", "—", "True target labels remain hidden", t.PURPLE)
        self.validation_metric = Metric("Source validation F1", "—", "Diagnostic only", t.GREEN)
        for widget in [self.epoch_metric, self.source_metric, self.acceptance_metric, self.validation_metric]:
            metrics.addWidget(widget, 1)
        layout.addLayout(metrics)
        charts = QHBoxLayout()
        self.loss = Plot("Training objectives", "Completed epoch", "Loss", 270)
        self.loss.placeholder("Source and target losses appear as epochs finish")
        self.acceptance = Plot("Teacher and student behaviour", "Completed epoch", "Fraction", 270)
        self.acceptance.placeholder("Acceptance, confidence and disagreement appear here")
        charts.addWidget(self.loss, 1)
        charts.addWidget(self.acceptance, 1)
        layout.addLayout(charts, 1)
        self.explanation = label("Interactive runs save in outputs/desktop_sessions. Your published experiments remain available on the Experiments screen.", "Subtitle", True)
        layout.addWidget(self.explanation)
        self.start.clicked.connect(self.request)
        self.target.currentIndexChanged.connect(self.update_plan)
        self.seed.currentIndexChanged.connect(self.update_plan)
        self.epochs.valueChanged.connect(self.update_plan)
        self.update_plan()

    def update_plan(self, *_):
        count = self.epochs.value()
        kind = "Saved study's epoch budget" if count == 10 else "Custom epoch budget"
        self.plan.setText(f"{self.target.currentText()} · seed {self.seed.currentData()} · {count} epochs. "
                          f"{kind}; a separate run without target evaluation.")

    def request(self):
        self.rows = []
        self.last_checkpoint = None
        self.open_result.setEnabled(False)
        self.progress.setValue(0)
        self.loss.placeholder("Waiting for the first completed epoch…")
        self.acceptance.placeholder("Waiting for the first completed epoch…")
        self.epoch_metric.update_value("Starting", "Loading and checking data")
        self.source_metric.update_value("—")
        self.acceptance_metric.update_value("—")
        self.validation_metric.update_value("—")
        self.run_requested.emit("train", ["--target", self.target.currentData(), "--seed", str(self.seed.currentData()),
                                          "--epochs", str(self.epochs.value())])

    def handle(self, item):
        event = item["event"]
        if event == "stage":
            self.phase.setText(item["message"])
        elif event == "training_started":
            self.phase.setText(f"{item['device'].upper()} · {item['source_windows']:,} labeled source windows + "
                               f"{item['target_windows']:,} unlabeled target windows")
        elif event == "batch":
            progress = ((item["epoch"] - 1) + item["step"] / item["steps"]) / item["total_epochs"]
            self.progress.setValue(round(progress * 1000))
            self.epoch_metric.update_value(f"{item['epoch']} / {item['total_epochs']}",
                                           f"Batch {item['step']} / {item['steps']} completed")
            self.source_metric.update_value(f"{item['source_loss']:.4f}", "Latest completed source batch")
        elif event == "epoch":
            self.rows.append(item)
            epochs = [r["epoch"] for r in self.rows]
            self.source_metric.update_value(f"{item['source_loss']:.4f}", "Mean over completed epoch")
            self.acceptance_metric.update_value(f"{item['acceptance']:.1%}",
                                                f"Epoch {item['epoch']} · {item['accepted']:,} / {item['target_exposures']:,} exposures")
            self.validation_metric.update_value(f"{item['source_val_teacher_macro_f1']:.1%}",
                                                f"Epoch {item['epoch']} · source bearings only")
            self.loss.series([("Source", epochs, [r["source_loss"] for r in self.rows], t.CYAN),
                              ("Target", epochs, [r["target_loss_full_batch"] for r in self.rows], t.PURPLE)])
            self.acceptance.series([("Accepted", epochs, [r["acceptance"] for r in self.rows], t.GREEN),
                                    ("Confidence", epochs, [r["mean_confidence"] for r in self.rows], t.PURPLE),
                                    ("Disagreement", epochs, [r["teacher_student_disagreement"] for r in self.rows], t.AMBER)],
                                   ylim=(-.03, 1.04), percent=True)
            self.explanation.setText(f"Accepted at completed epoch {item['epoch']}: healthy {item['accepted_healthy']:,} · faulty {item['accepted_faulty']:,}. "
                                     "These are model guesses, not reference labels.")
        elif event == "result" and item.get("kind") == "train":
            self.progress.setValue(1000)
            self.last_checkpoint = item["checkpoint"]
            self.phase.setText(f"Complete · {item['updates']} updates · teacher checkpoint saved")
            self.explanation.setText("Saved: " + item["checkpoint"])
        elif event in {"error", "cancelled"}:
            self.last_checkpoint = None
            self.open_result.setEnabled(False)
            self.phase.setText(("Cancelled · " if event == "cancelled" else "Failed · ") + item["message"])

    def set_busy(self, busy):
        for widget in [self.start, self.target, self.seed, self.epochs]:
            widget.setEnabled(not busy)


class ExperimentsPage(QWidget):
    CORE_METRICS = (("Macro F1", "macro_f1"), ("Fault recall", "fault_recall"))
    EXTRA_METRICS = (("Balanced accuracy", "balanced_accuracy"), ("Healthy false alarms", "healthy_false_positive_rate"))
    TABLE_ROW_HEIGHT = 32
    METHOD_DETAILS = {
        "source_only": "Starting model, before additional training.",
        "continued_source": "Same additional source training as the matched methods, without EMA.",
        "source_ema": "Labeled source data only, with exponential moving average (EMA) of model weights.",
        "teacher_student": "Same source updates and EMA, plus learning from pseudo-labels on unlabeled target data.",
    }

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        controls = QHBoxLayout()
        controls.addWidget(label("Paderborn · saved exploratory study", "SectionTitle", True), 1)
        controls.addStretch()
        self.target = QComboBox()
        for code in TARGETS:
            self.target.addItem(TARGET_NAMES[code], code)
        self.target.setAccessibleName("Operating condition")
        controls.addWidget(self.target)
        self.show_all = button("Show all four methods")
        self.show_all.setCheckable(True)
        controls.addWidget(self.show_all)
        layout.addLayout(controls)
        self.comparison_note = label("", "Subtitle", True)
        layout.addWidget(self.comparison_note)
        self.delta = label("", "SectionTitle", True)
        self.delta.setStyleSheet(f"color:{t.CYAN};")
        self.delta.setToolTip("Teacher–student minus Source EMA, calculated before rounding the two displayed scores.")
        layout.addWidget(self.delta)
        self.chart = ComparisonPlot("Mean macro F1 by method", "", "Macro F1 (%)", 160)
        layout.addWidget(self.chart, 1)
        self.table = QTableWidget()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table)
        layout.addWidget(label("Mean ± standard deviation across 3 seeds. Fault recall is the share of faulty recordings detected.",
                               "Subtitle", True))
        self.finding = label("", "Subtitle", True)
        self.finding.setStyleSheet(f"color:{t.AMBER};")
        layout.addWidget(self.finding)
        layout.addWidget(label("Exploratory evidence: one held-out healthy bearing. Seed variability does not measure population uncertainty. "
                               "These saved results are distinct from a live training session.", "Subtitle", True))
        self.target.currentIndexChanged.connect(self.refresh)
        self.show_all.toggled.connect(self.refresh)
        self.refresh()

    @staticmethod
    def macro_f1_gap(teacher, control):
        value = round(100 * (teacher - control), 2)
        return f"{value:+.2f}" if value else "0.00"

    def refresh(self, *_):
        data = summary()
        target = self.target.currentData()
        expanded = self.show_all.isChecked()
        methods = tuple(METHOD_NAMES) if expanded else MATCHED_METHODS
        metrics = self.CORE_METRICS + self.EXTRA_METRICS if expanded else self.CORE_METRICS
        self.show_all.setText("Show main comparison" if expanded else "Show all four methods")
        self.comparison_note.setText("Initial source is the starting model. Extra source adds the same amount of source training, without EMA."
                                     if expanded else "Both use the same additional source training and weight averaging (EMA). Only teacher–student also learns from unlabeled target data.")
        self.chart.comparison(data, target, methods=methods)
        rows = target_comparison(data, target)
        teacher = rows.get("teacher_student", {}).get("macro_f1_mean")
        control = rows.get("source_ema", {}).get("macro_f1_mean")
        if teacher is not None and control is not None:
            self.delta.setText(f"Selected condition · Teacher–student minus Source EMA: {self.macro_f1_gap(teacher, control)} percentage points in macro F1")
        else:
            self.delta.setText("Selected condition · matched comparison unavailable")
        self.table.setRowCount(len(methods))
        self.table.setColumnCount(len(metrics) + 1)
        self.table.setHorizontalHeaderLabels(["Method", *(title for title, _ in metrics)])
        for row_index, method in enumerate(methods):
            values = [METHOD_NAMES[method]]
            row = rows.get(method, {})
            for _, key in metrics:
                mean, deviation = row.get(key + "_mean"), row.get(key + "_sd")
                values.append(f"{mean*100:.2f} ± {deviation*100:.2f}%" if mean is not None and deviation is not None else "Unavailable")
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                else:
                    item.setToolTip(self.METHOD_DETAILS[method])
                if method == "teacher_student":
                    item.setForeground(QColor(t.PURPLE))
                self.table.setItem(row_index, col, item)
            self.table.setRowHeight(row_index, self.TABLE_ROW_HEIGHT)
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height() + self.TABLE_ROW_HEIGHT * len(methods) + 3)
        means = data.get("overall_target_macro_f1", {})
        teacher, ema = means.get("teacher_student"), means.get("source_ema")
        if teacher is not None and ema is not None:
            self.finding.setText(f"Across all targets · teacher–student {teacher:.2%} vs Source EMA {ema:.2%} "
                                 f"({self.macro_f1_gap(teacher, ema)} percentage points).")
        else:
            self.finding.setText("No saved study results found. See the setup and data restoration guide.")
