# Native JPEG header dependency

Unmodified `jpeglib.h` and `jmorecfg.h` from libjpeg-turbo tag `3.2.0`.
`jconfig.h` is generated from that tag's `src/jconfig.h.in` for JPEG ABI 62,
8-bit samples, Linux signed shifts, SIMD and arithmetic codec support. These
match the Pillow 13.0.0 native library used by the pinned reference environment.

Source: https://github.com/libjpeg-turbo/libjpeg-turbo/tree/3.2.0
No Python extension or interpreter is used; CMake links the separately supplied
native `UMR_VISER_JPEG_LIBRARY`. Do not combine these headers with JPEG ABI 80.
