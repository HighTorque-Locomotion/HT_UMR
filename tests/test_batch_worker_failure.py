import sys
import tempfile
import threading
import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import humanoid_retarget_pipeline_batch as batch
from batch_dispatch import Admission


class WorkerFailureTests(unittest.TestCase):
    def test_cleanup_and_journal_errors_do_not_strand_queue(self):
        queue = Queue()
        task = {
            "motion_file": Path("a"),
            "out_path": Path("b"),
            "source_feature_cache": Path("cache"),
        }
        queue.put(task)
        queue.put(None)
        results = []
        gate = Admission(1)
        gate.slots.acquire()
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(
                    batch, "run_one", return_value={"status": "ok", "motion": "a"}
                ),
                patch.object(batch, "remove_cache", side_effect=OSError("disk error")),
            ):
                batch.worker_loop(
                    0,
                    queue,
                    results,
                    threading.Lock(),
                    threading.Lock(),
                    False,
                    gate,
                    Path(tmp),
                )
        self.assertEqual(queue.unfinished_tasks, 0)
        self.assertTrue(gate.slots.acquire(False))
        self.assertEqual(results[0]["status"], "failed")
        self.assertGreaterEqual(results[0]["queue_seconds"], 0)
