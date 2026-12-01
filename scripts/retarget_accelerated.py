"""Opt-in native acceleration; forwards the original sequential retarget CLI."""

import argparse
import sys
from umr_acceleration import BACKENDS, enable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="cpp")
    parser.add_argument("retarget_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    forwarded = args.retarget_args
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    import retarget_smpl_to_humanoid_surface_vector as rt

    enable(rt, args.backend)
    sys.argv = [rt.__file__, *forwarded]
    rt.main()


if __name__ == "__main__":
    main()
