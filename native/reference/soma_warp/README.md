# SOMA alignment kernels

These are unmodified Warp-generated C++ and CUDA sources from NVIDIA
`py-soma-x==0.3.6`, module `soma.geometry.align_vectors_warp`, generated with
`warp-lang==1.19.0`. Original NVIDIA Apache-2.0 notices remain in the upstream
module; license copies are included here. Warp is distributed under its included
Apache-2.0 license.

Developer-only regeneration (requires the pinned Python packages and a CUDA host):

    python scripts/benchmarks/native_workflow/generate_soma_warp.py OUTPUT_DIRECTORY

Compare generated file SHA-256 values with `provenance.json` before replacing
sources. Runtime does not execute this generator or load Python. It uses native
Warp compiler/runtime libraries and headers, supplied in a native-only bundle:
`bin/warp.so`, `bin/warp-clang.so`, and `native/`.

`WarpAlignment` compiles these files on a cold start, with original FP fusion
and original block dimensions (CPU 1, CUDA 256), and reuses compiled artifacts
under a content hash with a process-shared file lock and atomic publication.
CPU compilation uses the original O2 flags; CUDA uses original O3 flags,
`fuse_fp=True`, `fast_math=False`. Original generated kernels, including unused
backward and precision specializations, are retained to avoid changing the
module graph. Only the original float32 forward kernels are called by UMR.

The generated kernels alone are not the workflow implementation. Native C++
owns model loading, tensor operations, skeleton fitting/fallbacks, procedural
transforms, skinning and the source wrapper. GPU baseline nondeterminism remains
an unresolved acceptance gate; see the evidence ledger.
