"""Release acceptance checks for local history, portable reports and settings."""

import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from thesisui.data import (commissioning_checkpoint, paderborn_example_path,
                           prediction_demo_requirements, training_requirements, write_job_status)
from thesisui.sessions import export_session, list_sessions, read_session

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_API", "pyside6")
try:
    from PySide6.QtCore import QPoint, QSettings
    from PySide6.QtTest import QTest
    from thesisui.window import MainWindow, create_application
    HAS_QT = True
except ImportError:
    HAS_QT = False


def save_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def create_prediction(parent):
    path = parent / "20261125_123456_predict_test"
    path.mkdir(parents=True)
    save_json(path / "prediction.json", {"input_file": "K006.mat", "window_count": 2,
              "mean_faulty_score": .2, "dataset": "paderborn", "predicted_class": "healthy",
              "classes": ["healthy", "faulty"]})
    np.savez(path / "window_predictions.npz", probabilities=np.array([[.7, .3], [.9, .1]]))
    write_job_status(path, "predict", "complete")
    return path


def create_training(parent, status="complete"):
    path = parent / "20261125_123500_train_test"
    path.mkdir(parents=True)
    save_json(path / "completed.json", {"target": "N09_M07_F10", "seed": 7, "epochs": 10,
              "status": "complete", "target_labels_used": False, "updates": 730,
              "final": {"acceptance": .71, "source_val_teacher_macro_f1": .44}})
    save_json(path / "run_manifest.json", {"config": {"adaptation_epochs": 10}})
    (path / "history.csv").write_text("epoch,acceptance\n10,0.71\n", encoding="utf-8")
    (path / "teacher.pt").write_bytes(b"never deserialize in history or reporting")
    write_job_status(path, "train", status)
    return path


class SessionReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.sessions = self.root / "sessions"
        self.export = self.root / "exports"

    def test_prediction_export_contains_scores_and_preserves_inputs(self):
        folder = create_prediction(self.sessions)
        before = (folder / "prediction.json").read_bytes()
        out = export_session(read_session(folder), self.export)
        with ZipFile(out) as z:
            self.assertEqual(set(z.namelist()), {"summary.txt", "prediction.json", "window_scores.csv"})
            self.assertIn("not calibrated", z.read("summary.txt").decode())
            rows = list(csv.DictReader(z.read("window_scores.csv").decode().splitlines()))
            self.assertEqual(len(rows), 2)
            self.assertAlmostEqual(float(rows[0]["fault_class_score"]), .3)
            self.assertEqual(before, z.read("prediction.json"))
        self.assertEqual(before, (folder / "prediction.json").read_bytes())

    def test_training_report_excludes_models_and_raw_data(self):
        folder = create_training(self.sessions)
        session = list_sessions(self.sessions)[0]
        self.assertEqual(session.teacher, folder / "teacher.pt")
        with ZipFile(export_session(session, self.export)) as z:
            self.assertEqual(set(z.namelist()), {"summary.txt", "completed.json", "run_manifest.json", "history.csv"})
            self.assertIn("Acceptance is not accuracy", z.read("summary.txt").decode())

    def test_non_committed_or_missing_files_cannot_publish_a_teacher(self):
        folder = create_training(self.sessions, "cancelled")
        for status in ("cancelled", "failed", "started"):
            write_job_status(folder, "train", status)
            session = read_session(folder)
            self.assertIsNone(session.teacher)
            with self.assertRaises(ValueError):
                export_session(session, self.export)
        write_job_status(folder, "train", "complete")
        (folder / "teacher.pt").unlink()
        self.assertEqual(read_session(folder).status, "incomplete")

    def test_malformed_json_and_bad_predictions_fail_safely(self):
        folder = create_prediction(self.sessions)
        model_report = folder / "prediction.json"
        original = model_report.read_bytes()
        model_report.write_text("{bad json", encoding="utf-8")
        self.assertEqual(read_session(folder).status, "incomplete")
        model_report.write_bytes(original)
        np.savez(folder / "window_predictions.npz", probabilities=np.array([[.5, .5]]))
        with self.assertRaises(ValueError):
            export_session(read_session(folder), self.export)
        self.assertEqual(list(self.export.iterdir()), [])

    def test_preflight_points_to_source_and_selected_target_files(self):
        missing = training_requirements("N09_M07_F10", 7, self.root)
        self.assertTrue(any("source_fit.npz" in p for p in missing))
        self.assertTrue(any("N09_M07_F10_unlabeled.npz" in p for p in missing))
        self.assertFalse(any("evaluator" in p or p.endswith("_labels.npz") for p in missing))

    def test_prediction_demo_can_use_published_teacher_even_with_partial_runtime(self):
        target = "N09_M07_F10"
        recording = paderborn_example_path(target, False, self.root)
        recording.parent.mkdir(parents=True)
        recording.touch()
        published = self.root / f"results/paderborn_commissioning_v1/seed_7/{target}/teacher_student.pt"
        published.parent.mkdir(parents=True)
        published.touch()
        runtime = self.root / "outputs/paderborn_commissioning_v1"
        runtime.mkdir(parents=True)
        save_json(runtime / "evaluation.json", {})
        self.assertEqual(commissioning_checkpoint(7, target, "teacher_student", self.root), published)
        self.assertEqual(prediction_demo_requirements(False, self.root), [])
        self.assertIn("KA22", prediction_demo_requirements(True, self.root)[0])

    def test_verification_runs_do_not_appear_in_personal_history(self):
        demo = create_prediction(self.sessions)
        checks = self.sessions / ".verification" / "run"
        training = create_training(checks)
        self.assertEqual([run.folder for run in list_sessions(self.sessions)], [demo])
        self.assertEqual([run.folder for run in list_sessions(checks)], [training])


@unittest.skipUnless(HAS_QT, "Optional native Qt dependency is not installed")
class ReleaseWindowChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.history = self.root / "sessions"
        self.ini = QSettings(str(self.root / "test.ini"), QSettings.Format.IniFormat)
        self.window = self.build_window()

    def build_window(self):
        window = MainWindow(auto_health=False, settings=self.ini, session_root=self.history, report_directory=self.root / "reports")
        window.gpu_timer.stop()
        self.addCleanup(window.close)
        return window

    def test_restarting_restores_preferences_and_selects_completed_teacher(self):
        run = create_training(self.history)
        self.window.training_page.epochs.setValue(9)
        self.window.signal_page.device.setCurrentIndex(1)
        self.window.close()
        restarted = self.build_window()
        self.assertEqual(restarted.training_page.epochs.value(), 9)
        self.assertEqual(restarted.signal_page.device.currentData(), "cpu")
        restarted.navigate(4)
        restarted.session_page.teacher_button.click()
        self.assertEqual(restarted.stack.currentIndex(), 1)
        self.assertEqual(restarted.signal_page.model.currentData(), str(run / "teacher.pt"))

    def test_missing_recording_does_not_launch_worker(self):
        self.window.signal_page.file.setText(str(self.root / "no.mat"))
        with patch.object(self.window.controller, "start") as start:
            self.window.signal_page.request("predict")
        start.assert_not_called()
        self.assertIn("existing .mat", self.window.signal_page.score.text())

    def test_demo_can_load_available_example_when_the_other_is_missing(self):
        with patch("thesisui.window.prediction_demo_requirements",
                   side_effect=lambda faulty: [] if faulty else ["K006.mat"]), \
                patch("thesisui.window.training_requirements", return_value=["source_fit.npz"]):
            self.window.navigate(0)
            self.assertFalse(self.window.demo_buttons[0].isEnabled())
            self.assertTrue(self.window.demo_buttons[1].isEnabled())
            self.assertIn("files missing", self.window.demo_note.text())
            self.assertIn("K006.mat", self.window.demo_buttons[0].toolTip())

    def test_worker_launch_failure_reports_an_error_and_uses_configured_history(self):
        recording = self.root / "available.mat"
        recording.touch()
        self.window.signal_page.file.setText(str(recording))
        with patch("thesisui.jobs.sys.executable", str(self.root / "missing_python.exe")):
            self.window.signal_page.request("inspect")
        for _ in range(100):
            if not self.window.controller.busy:
                break
            QTest.qWait(20)
        self.assertFalse(self.window.controller.busy)
        self.assertEqual(self.window.signal_page.decision.text(), "Could not finish")
        self.assertIn("Check the thesis Python environment", self.window.signal_page.score.text())
        self.assertEqual(self.window.controller.session.parent, self.history)
        self.assertEqual(read_session(self.window.controller.session).status, "failed")

    def test_full_score_chart_fits_compact_visible_page(self):
        self.window.resize(1024, 670)
        self.window.show()
        self.window.navigate(1)
        page = self.window.signal_page
        page.tabs.setCurrentWidget(page.window_scores)
        self.app.processEvents()
        self.assertLessEqual(self.window.width(), 1024)
        self.assertTrue(page.rect().contains(page.window_scores.mapTo(page, QPoint(0, 0))))
        self.assertTrue(page.rect().contains(page.window_scores.mapTo(page, page.window_scores.rect().bottomRight())))
        self.assertFalse(self.window.console.isVisible())

    def test_experiments_defaults_to_matched_pair_and_can_show_all_controls(self):
        self.window.navigate(3)
        page = self.window.experiments_page
        self.assertEqual([page.table.item(i, 0).text() for i in range(page.table.rowCount())],
                         ["Source EMA", "Teacher–student"])
        self.assertEqual(page.table.horizontalHeaderItem(2).text(), "Fault recall")
        self.assertEqual(len(page.chart.ax.patches), 2)
        self.assertIn("+0.42 percentage points", page.delta.text())
        self.assertIn("-0.46 percentage points", page.finding.text())
        page.show_all.click()
        self.assertEqual([page.table.item(i, 0).text() for i in range(page.table.rowCount())],
                         ["Initial source", "Extra source", "Source EMA", "Teacher–student"])
        self.assertEqual(page.table.columnCount(), 5)
        self.assertEqual(len(page.chart.ax.patches), 4)
        page.show_all.click()
        self.assertEqual((page.table.rowCount(), page.table.columnCount(), len(page.chart.ax.patches)), (2, 3, 2))

    def test_experiments_main_chart_and_recall_table_fit_compact_window(self):
        self.window.resize(1460, 980)
        self.window.show()
        self.window.navigate(3)
        page = self.window.experiments_page
        view = self.window.stack.currentWidget().viewport()
        self.app.processEvents()
        page.target.setCurrentIndex(page.target.findData("N15_M07_F04"))
        self.window.resize(1024, 670)
        self.app.processEvents()
        for widget in (page.chart, page.table):
            self.assertTrue(view.rect().contains(widget.mapTo(view, QPoint(0, 0))))
            self.assertTrue(view.rect().contains(widget.mapTo(view, widget.rect().bottomRight())))
        self.assertLess(page.chart.geometry().bottom(), page.table.geometry().top())

    def test_experiments_updates_the_gap_and_fault_recall_for_each_condition(self):
        page = self.window.experiments_page
        page.target.setCurrentIndex(page.target.findData("N15_M07_F04"))
        self.assertIn("-1.80 percentage points", page.delta.text())
        self.assertTrue(page.table.item(1, 2).text().startswith("21.33"))
        page.target.setCurrentIndex(page.target.findData("N15_M01_F10"))
        self.assertIn(" 0.00 percentage points", page.delta.text())
        self.assertTrue(page.table.item(1, 2).text().startswith("100.00"))

    def test_experiments_does_not_plot_a_missing_result_as_zero(self):
        page = self.window.experiments_page
        partial = {"summary": [{"scope": "target", "adaptation_target": "N09_M07_F10", "method": "source_ema",
                                "macro_f1_mean": 0.0, "macro_f1_sd": 0.0}]}
        with patch("thesisui.study_pages.summary", return_value=partial):
            page.refresh()
        self.assertEqual([bar.get_height() for bar in page.chart.ax.patches], [0.0])
        self.assertEqual(page.table.item(1, 1).text(), "Unavailable")
        self.assertIn("matched comparison unavailable", page.delta.text())
