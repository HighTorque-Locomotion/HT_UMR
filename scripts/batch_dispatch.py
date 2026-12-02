"""Bounded admission across preprocessing, ready queues and CPU consumption."""

import threading
from collections import deque
from concurrent.futures import FIRST_COMPLETED, BrokenExecutor, wait
from contextlib import contextmanager


class Admission:
    def __init__(self, tasks, cache_budget_bytes=0, cache_reservation_bytes=0):
        if tasks < 1 or cache_budget_bytes < 0 or cache_reservation_bytes < 0:
            raise ValueError(
                "Admission limits must be positive (or zero for disabled byte budget)"
            )
        if cache_budget_bytes:
            if (
                not cache_reservation_bytes
                or cache_reservation_bytes > cache_budget_bytes
            ):
                raise ValueError(
                    "Cache byte budget requires a positive per-task reservation <= budget"
                )
            tasks = min(tasks, cache_budget_bytes // cache_reservation_bytes)
        self.limit = tasks
        self.slots = threading.BoundedSemaphore(tasks)

    def release(self):
        self.slots.release()


def dispatch(tasks, executor_count, submit, ready, failed, admission):
    if executor_count < 1:
        raise ValueError("At least one feeder is required")
    remaining = iter(tasks)
    idle = deque(range(executor_count))
    pending = {}
    exhausted = False
    while pending or not exhausted:
        while idle and not exhausted and admission.slots.acquire(blocking=False):
            try:
                task = next(remaining)
            except StopIteration:
                admission.release()
                exhausted = True
                break
            index = idle.popleft()
            try:
                pending[submit(index, task)] = (index, task)
            except Exception as exc:  # noqa: BLE001 - isolate per-task/native worker failures
                admission.release()
                if not isinstance(exc, BrokenExecutor):
                    idle.append(index)
                failed(index, task, exc)
        if not pending:
            if not idle and not exhausted:
                for task in remaining:
                    failed(-1, task, BrokenExecutor("No healthy source feeder remains"))
                break
            if not exhausted:
                threading.Event().wait(0.05)
            continue
        completed, _ = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
        for future in completed:
            index, task = pending.pop(future)
            try:
                result = future.result()
                ready(task, result)  # nonblocking: admission bounds this queue
                idle.append(index)
            except Exception as exc:  # noqa: BLE001 - isolate per-task/native worker failures
                admission.release()
                if not isinstance(exc, BrokenExecutor):
                    idle.append(index)
                failed(index, task, exc)


@contextmanager
def running_consumers(threads, queue):
    started = []
    try:
        for thread in threads:
            thread.start()
            started.append(thread)
        yield
    finally:
        for _ in started:
            queue.put(None)
        queue.join()
        for thread in started:
            thread.join()
