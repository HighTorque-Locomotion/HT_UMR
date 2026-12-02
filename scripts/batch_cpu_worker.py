"""Sequential, optional CPU worker: interpreter reuse, fresh retarget call per job."""

import gc
import json
import sys
import traceback

DONE = "__UMR_WORKER_DONE__"


def serve(main, source=None, output=None):
    source = sys.stdin if source is None else source
    output = sys.stdout if output is None else output
    for line in source:
        request = json.loads(line)
        code = 0
        try:
            main(request["argv"])
        except SystemExit as exc:
            code = (
                0
                if exc.code is None
                else (exc.code if isinstance(exc.code, int) else 1)
            )
        except Exception:  # noqa: BLE001 - report task failure without dropping next job
            traceback.print_exc(file=output)
            code = 1
        finally:
            gc.collect()
        print(
            DONE + json.dumps({"id": request["id"], "code": code}),
            file=output,
            flush=True,
        )


if __name__ == "__main__":
    from retarget_smpl_to_humanoid_surface_vector_batch import main

    serve(main)
