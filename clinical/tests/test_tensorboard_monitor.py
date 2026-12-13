"""The external follower must survive training resume without replaying events."""
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from clinical.tensorboard_monitor import PARTIAL_FORMAT, TensorBoardMonitor


class TensorBoardMonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.run = Path(self.temp.name) / "run"
        self.run.mkdir()
        self.output = self.run / "tb"
        self.evaluations = self.run / "monitor_evaluations"
        self.evaluations.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def history(self, rows):
        (self.run / "history.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))

    @staticmethod
    def row(step, loss=1.5):
        return {"step": step, "synthetic_tangent_mse": loss, "lr": 1e-4,
                "optimizer_step_skipped": False, "valid_voxel_fraction": .95,
                "patch_samples_per_case": {"normal-a": step*4}}

    def events(self):
        reader = EventAccumulator(str(self.output), size_guidance={"scalars": 0, "images": 0})
        reader.Reload()
        return reader

    def monitor(self):
        return TensorBoardMonitor(self.run, eval_dir=self.evaluations)

    def evaluation(self, step=50, case="severe-a", status="completed", identity=None):
        folder = self.evaluations / f"step_{step:06d}"
        folder.mkdir(exist_ok=True)
        Image.new("RGB", (16, 8), color=(100, 50, 25)).save(folder / "comparison.png")
        report = {"status": status, "step": step, "case_id": case,
                  "evaluation_identity": identity or {"input_sha256": "fixed-input", "ode_steps": 8},
                  "images": {"eval/severe_motion/comparison": "comparison.png"},
                  "scalars": {"eval/severe_motion/finite_fraction": 1.0}}
        (folder / "report.json").write_text(json.dumps(report))
        return folder / "report.json"

    def partial(self, completed=1, step=50):
        folder = self.evaluations / f"step_{step:06d}"
        folder.mkdir(exist_ok=True)
        name = f"progress_ode_{completed:02d}"
        Image.new("RGB", (16, 8), color=(50, 100, 25)).save(folder / (name + ".png"))
        report = {"format": PARTIAL_FORMAT, "status": "partial", "step": step,
                  "checkpoint_step": step, "checkpoint_sha256": "a"*64, "case_id": "severe-a",
                  "evaluation_identity": {"input_sha256": "fixed-input", "ode_steps": 20},
                  "ode_completed": completed, "total_ode_steps": 20,
                  "images": {"eval/severe_motion/" + name: name + ".png"}, "scalars": {}}
        path = folder / (name + ".json")
        path.write_text(json.dumps(report))
        return path

    def test_backfill_restart_and_atomic_training_history_rewrite(self):
        self.history([self.row(1), self.row(50, 2)])
        with self.monitor() as monitor:
            self.assertGreater(monitor.poll(), 0)
            self.assertEqual(monitor.poll(), 0)
        # Resume may replace history with an older checkpoint's shorter list.
        self.history([self.row(1, 99)])
        with self.monitor() as monitor:
            self.assertEqual(monitor.poll(), 0)
            self.history([self.row(1, 99), self.row(50, 88), self.row(100, 3)])
            monitor.poll()
        events = self.events()
        loss = events.Scalars("train/fm_loss")
        self.assertEqual([event.step for event in loss], [1, 50, 100])
        self.assertEqual([event.value for event in loss], [1.5, 2, 3])
        self.assertEqual([event.step for event in events.Scalars("train/lr")], [1, 50, 100])
        self.assertAlmostEqual(events.Scalars("train/fm_loss_logged_ma50")[-1].value, 6.5/3, places=6)
        self.assertNotIn("train/fm_loss_ma50", events.Tags()["scalars"])

    def test_partial_last_line_is_not_emitted_until_complete(self):
        path = self.run / "history.jsonl"
        path.write_text(json.dumps(self.row(50)))
        with self.monitor() as monitor:
            monitor.poll()
            self.assertEqual(monitor.state["history_last_step"], -1)
            with path.open("a") as stream:
                stream.write("\n")
            monitor.poll()
        self.assertEqual([event.step for event in self.events().Scalars("train/fm_loss")], [50])

    def test_event_recovery_when_cursor_write_was_lost(self):
        self.history([self.row(50)])
        with self.monitor() as monitor:
            monitor.poll()
        cursor = self.output / "monitor_state.json"
        state = json.loads(cursor.read_text())
        state.update(tag_steps={}, history_last_step=-1, recent_logged_losses=[])
        cursor.write_text(json.dumps(state))
        self.history([self.row(50), self.row(100)])
        with self.monitor() as monitor:
            monitor.poll()
        self.assertEqual([event.step for event in self.events().Scalars("train/fm_loss")], [50, 100])

    def test_single_writer_lock_and_identity(self):
        with self.monitor():
            with self.assertRaisesRegex(RuntimeError, "another monitor"):
                self.monitor()
        with self.monitor() as monitor:
            monitor.poll()
        with self.assertRaisesRegex(ValueError, "different run or evaluation"):
            TensorBoardMonitor(self.run)

    def test_report_uses_live_progress_and_logs_terminal_status_at_same_step(self):
        report = {"status": "running", "phase": "training", "completed_steps": 25,
                  "progress": {"completed_steps": 100}, "last_checkpoint_step": 25}
        path = self.run / "training_report.json"
        path.write_text(json.dumps(report))
        with self.monitor() as monitor:
            monitor.poll()
            report.update(status="stopped", phase="stopped")
            path.write_text(json.dumps(report))
            monitor.poll()
        events = self.events()
        self.assertEqual(events.Scalars("monitor/completed_steps")[0].step, 100)
        self.assertEqual(events.Scalars("monitor/status/stopped")[0].step, 100)

    def test_only_completed_images_are_logged_once_and_case_is_fixed(self):
        path = self.evaluation(status="running")
        with self.monitor() as monitor:
            monitor.poll()
            self.assertIsNone(monitor.state["case_id"])
            payload = json.loads(path.read_text())
            payload["status"] = "completed"
            path.write_text(json.dumps(payload))
            monitor.poll()
            self.assertEqual(monitor.poll(), 0)
        with self.monitor() as monitor:
            self.assertEqual(monitor.poll(), 0)
            self.evaluation(step=100, case="different-case")
            with self.assertRaisesRegex(ValueError, "evaluation case changed"):
                monitor.poll()
        events = self.events()
        image = events.Images("eval/severe_motion/comparison")
        self.assertEqual(len(image), 1)
        self.assertEqual((image[0].step, image[0].width, image[0].height), (50, 16, 8))
        self.assertEqual(len(events.Scalars("eval/severe_motion/finite_fraction")), 1)

    def test_changed_input_identity_and_completed_report_are_rejected(self):
        path = self.evaluation()
        with self.monitor() as monitor:
            monitor.poll()
            later = self.evaluation(step=100, identity={"input_sha256": "changed", "ode_steps": 8})
            with self.assertRaisesRegex(ValueError, "input/FOV/config identity"):
                monitor.poll()
            later.unlink()
            payload = json.loads(path.read_text())
            payload["scalars"]["eval/severe_motion/finite_fraction"] = .9
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "report was modified"):
                monitor.poll()

    def test_image_cannot_escape_evaluation_directory(self):
        path = self.evaluation()
        payload = json.loads(path.read_text())
        payload["images"]["eval/severe_motion/comparison"] = "../../outside.png"
        path.write_text(json.dumps(payload))
        with self.monitor() as monitor:
            with self.assertRaisesRegex(ValueError, "escapes evaluation directory"):
                monitor.poll()

    def test_partial_progress_uses_separate_tags_and_does_not_complete_evaluation(self):
        identity = {"input_sha256": "fixed-input", "ode_steps": 20}
        final = self.evaluation(status="running", identity=identity)
        self.partial(1)
        with self.monitor() as monitor:
            monitor.poll()
            self.assertNotIn("eval/severe_motion/comparison", monitor.state["tag_steps"])
            self.partial(5)
            monitor.poll()
            self.assertEqual(monitor.poll(), 0)
            report = json.loads(final.read_text())
            report.update(status="completed", checkpoint_sha256="a"*64)
            final.write_text(json.dumps(report))
            monitor.poll()
        with self.monitor() as monitor:
            self.assertEqual(monitor.poll(), 0)
        events = self.events()
        for name in ("progress_ode_01", "progress_ode_05", "comparison"):
            images = events.Images("eval/severe_motion/" + name)
            self.assertEqual([image.step for image in images], [50])

    def test_partial_schema_rejects_false_final_tags_bad_steps_and_checkpoint(self):
        path = self.partial()
        original = json.loads(path.read_text())
        mutations = [
            {"checkpoint_step": 51},
            {"step": 51, "checkpoint_step": 51},
            {"checkpoint_sha256": "missing-digest"},
            {"ode_completed": 0},
            {"ode_completed": 20},
            {"ode_completed": 5},
            {"total_ode_steps": 19},
            {"images": {"eval/severe_motion/comparison": "progress_ode_01.png"}},
            {"scalars": {"eval/severe_motion/accuracy": 1.0}},
            {"image_sha256": "b"*64},
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                path.write_text(json.dumps({**original, **mutation}))
                with self.monitor() as monitor:
                    with self.assertRaises(ValueError):
                        monitor.poll()
        self.assertNotIn("eval/severe_motion/comparison", self.events().Tags()["images"])

    def test_partial_and_final_same_step_cannot_change_checkpoint(self):
        self.partial()
        with self.monitor() as monitor:
            monitor.poll()
            path = self.evaluation(identity={"input_sha256": "fixed-input", "ode_steps": 20})
            report = json.loads(path.read_text())
            report["checkpoint_sha256"] = "b"*64
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                monitor.poll()


if __name__ == "__main__":
    unittest.main()
