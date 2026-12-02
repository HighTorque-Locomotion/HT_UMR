import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from batch_cpu_worker import DONE, serve


class WorkerProtocolTests(unittest.TestCase):
    def test_failure_does_not_drop_next_job(self):
        calls = []

        def main(argv):
            calls.append(argv)
            if argv == ["bad"]:
                raise ValueError("expected")

        stream = io.StringIO(
            "".join(
                json.dumps({"id": i, "argv": a}) + "\n"
                for i, a in enumerate([["a"], ["bad"], ["a"]])
            )
        )
        output = io.StringIO()
        serve(main, stream, output)
        results = [
            json.loads(s[len(DONE) :])
            for s in output.getvalue().splitlines()
            if s.startswith(DONE)
        ]
        self.assertEqual(calls, [["a"], ["bad"], ["a"]])
        self.assertEqual(
            results, [{"id": 0, "code": 0}, {"id": 1, "code": 1}, {"id": 2, "code": 0}]
        )

    def test_parent_reuses_process_and_restarts_after_exit(self):
        import tempfile
        import threading
        import contextlib
        from unittest.mock import patch
        import humanoid_retarget_pipeline_batch as pipeline

        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            (root / "batch_cpu_worker.py").write_text(
                'import sys,json\nfor line in sys.stdin:\n r=json.loads(line)\n print("__UMR_WORKER_DONE__"+json.dumps({"id":r["id"],"code":0}),flush=True)\n'
            )
            task = dict(
                worker=0,
                index=1,
                total=3,
                motion_file=root / "input",
                out_path=root / "out",
                temp_config_path=root / "config",
                cmd=[sys.executable, "unused"],
                dry_run=False,
                compact_log=True,
                tail_lines_on_error=4,
                persistent_workers=True,
            )
            state = {}
            try:
                with patch.object(pipeline, "SCRIPTS", root):
                    self.assertEqual(
                        pipeline.run_one(task, threading.Lock(), worker_state=state)[
                            "status"
                        ],
                        "ok",
                    )
                    first = state["proc"]
                    pid = first.pid
                    self.assertEqual(
                        pipeline.run_one(task, threading.Lock(), worker_state=state)[
                            "status"
                        ],
                        "ok",
                    )
                    self.assertEqual(state["proc"].pid, pid)
                    first.kill()
                    first.wait()
                    self.assertEqual(
                        pipeline.run_one(task, threading.Lock(), worker_state=state)[
                            "status"
                        ],
                        "ok",
                    )
                    self.assertIsNot(state["proc"], first)
            finally:
                pipeline.close_cpu_worker(state)
