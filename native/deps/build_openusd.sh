#!/usr/bin/env bash
# Build OpenUSD 26.11.0 without Python. Source/headers are build inputs only.
# Source tag v26.11.0: 5b3c21a1f20a77383fd6e7814ce6bde4e6c1895d.
# Use reference oneTBB 2021.12 headers and the exact native 12.12 library.
set -euo pipefail
source_dir=$(realpath "$1")
build_dir=$(realpath -m "$2")
prefix=$(realpath -m "$3")
tbb_headers=$(realpath "$4")
tbb_library=$(realpath "$5")
cmake_binary=$(realpath "$6")
mkdir -p "$build_dir/tbb-config" "$prefix/lib"
cp "$tbb_library" "$prefix/lib/$(basename "$tbb_library")"
cat > "$build_dir/tbb-config/TBBConfig.cmake" <<CONFIG
if(NOT TARGET TBB::tbb)
 add_library(TBB::tbb SHARED IMPORTED)
 set_target_properties(TBB::tbb PROPERTIES IMPORTED_LOCATION "$prefix/lib/$(basename "$tbb_library")" INTERFACE_INCLUDE_DIRECTORIES "$tbb_headers")
endif()
set(TBB_FOUND TRUE)
set(TBB_tbb_FOUND TRUE)
set(TBB_VERSION 2021.12.0)
CONFIG
"$cmake_binary" -S "$source_dir" -B "$build_dir" \
 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
 -DPXR_ENABLE_PYTHON_SUPPORT=OFF -DPXR_BUILD_MONOLITHIC=ON \
 -DPXR_BUILD_IMAGING=OFF -DPXR_BUILD_USD_IMAGING=OFF \
 -DPXR_BUILD_USD_TOOLS=OFF -DPXR_BUILD_TESTS=OFF \
 -DPXR_BUILD_EXAMPLES=OFF -DPXR_BUILD_TUTORIALS=OFF \
 -DTBB_DIR="$build_dir/tbb-config"
"$cmake_binary" --build "$build_dir" -j "${UMR_BUILD_JOBS:-4}"
"$cmake_binary" --install "$build_dir"
if nm -D "$prefix/lib/libusd_ms.so" | grep -E ' U (_?Py[A-Za-z_])' > "$build_dir/python-symbols.txt"; then
 echo 'Python symbols remain in native USD library' >&2; exit 1
fi
