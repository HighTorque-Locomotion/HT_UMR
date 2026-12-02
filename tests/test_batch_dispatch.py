import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from batch_dispatch import Admission, dispatch


class DispatchTests(unittest.TestCase):
    def test_budget_and_failures_release_admission(self):
        admission = Admission(8, 100, 40)
        self.assertEqual(admission.limit, 2)
        results = []
        errors = []
        with ThreadPoolExecutor(2) as pool:

            def work(task):
                if task == 2:
                    raise ValueError("bad")
                return task * 2

            def ready(task, result):
                results.append((task, result))
                admission.release()

            dispatch(
                range(7),
                2,
                lambda i, t: pool.submit(work, t),
                ready,
                lambda i, t, e: errors.append(t),
                admission,
            )
        self.assertEqual(sorted(results), [(i, i * 2) for i in range(7) if i != 2])
        self.assertEqual(errors, [2])
        self.assertTrue(admission.slots.acquire(False))
        self.assertTrue(admission.slots.acquire(False))
        self.assertFalse(admission.slots.acquire(False))

    def test_reject_bad_budget(self):
        with self.assertRaises(ValueError):
            Admission(4, 10, 20)

    def test_broken_executor_is_quarantined(self):
        from concurrent.futures import Future, BrokenExecutor

        seen = []
        errors = []
        gate = Admission(2)

        def submit(index, task):
            seen.append((index, task))
            f = Future()
            if index == 0:
                f.set_exception(BrokenExecutor("crashed"))
            else:
                f.set_result(task)
            return f

        def ready(task, result):
            gate.release()

        dispatch(range(6), 2, submit, ready, lambda i, t, e: errors.append(t), gate)
        self.assertEqual(errors, [0])
        self.assertEqual([i for i, t in seen], [0, 1, 1, 1, 1, 1])

    def test_consumers_stop_on_controller_exception(self):
        from batch_dispatch import running_consumers
        from queue import Queue
        import threading

        queue = Queue()

        def worker():
            while True:
                value = queue.get()
                queue.task_done()
                if value is None:
                    return

        thread = threading.Thread(target=worker)
        with self.assertRaises(KeyboardInterrupt), running_consumers([thread], queue):
            raise KeyboardInterrupt()
        self.assertFalse(thread.is_alive())
