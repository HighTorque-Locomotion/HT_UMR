# Native Viser migration — component checkpoint

This checkpoint implements C++ server-side components; it does **not** enable the public Viser viewer or complete the full workflow migration. The browser's existing JavaScript remains unchanged. Python scripts under `scripts/benchmarks/native_workflow` are offline differential oracles/code generators, not runtime components.

Reference: the frozen UMR checkout on the RTX 4060 host, installed Viser 1.1.1, NumPy 1.26.4, trimesh 5.2.2, MuJoCo 3.3.7. Numerical targets disable contraction/fast math. Evidence is in `docs/native_full_evidence/viser/`.

| Component | Implemented behavior | Verified boundary |
|---|---|---|
| Wire codec | MessagePack, hybrid zstd/raw-array windows, UTF-8 and malformed-input checks | 67 metadata byte comparisons, 5 hybrid windows, 3 inbound binary cases, 11 rejects. Compressed zstd stream bytes are not required equal across library versions; decoded metadata and raw bytes are equal. Outgoing inline bytes remain pending. |
| Transport | Native Boost.Beast HTTP/static gzip and WebSocket version negotiation, binary receive/send, shutdown | 16 HTTP responses, 5 exchanges, 3 version rejects, 3 malformed/text rejects against original. 26 shutdown cases include callback destruction and racing idle connections. Generic transport still needs application validation and backpressure integration. |
| Capsule meshes | Original trimesh revolve/filter/merge order | 14 size/degenerate cases, vertex and face bytes equal. Pinned latitude/longitude constants are API math codegen, not preconverted user assets. |
| MuJoCo scene | Body frames and primitive/mesh geometry creation, pose updates and original allclose suppression | G1, PiPlus and primitive fixture; each has 6 dynamic updates. All message fields and array bytes equal. One compiled model per scene instance. Same-name replacement is pending. |
| Overlay frames | Source, robot-surface and ground-contact points/colors | 12 cases with 6 fields byte equal; 6 RGB input dtypes. |
| Playback clock | Rate-limited/unlimited/recording branches, 60 Hz cap, clock reset, loop/end | Original loop AST executed for 12 configurations × 200 events. States, timing and frame decisions equal. |
| Message buffer | Redundancy keys, entity purges, client exclusions, 128-message windows, explicit replay boundary, nested atomic blocking | 236 mutation steps equal; 14 original async-generator comparisons cover persistent/nonpersistent buffers, empty backlog, overwritten history and live messages. GC and delivery scheduling remain integration work. |
| GUI | Playback/view/capture controls and unchanged hotkey iframe, setters, global order, live create props | 32 cases compare fields after random UUID normalization, half through the actual persistent buffer. Creation props retain shared ownership across enqueue and update. Owning viewer must serialize access to these live props. |
| Camera | Initial position, target smoothing, root/nonroot follow, lock toggles, float32 world position | 24 configurations × 120 events compare original functions exactly. This verifies states, not yet actual browser camera requests. |

GUI tests caught global order counting and deferred create-props mutation. Initial camera-button color must remain the RGB tuple on the wire, not a visually equivalent CSS hex string. Shared props are carried by `ViserEnvelope::live_props` so moving a create message into the persistent buffer does not freeze it prematurely. `flatten_viser_window()` takes the current props snapshot under the owner's state lock.

Still required: public viewer integration; bootstrap/static browser asset deployment; inbound GUI/camera dispatch; coordinated persistent/per-client delivery, replay and backpressure; full overlay update lifecycle; result-directory clip browser; browser snapshot/render requests, exact image resizing, downloads and recording; standalone deployment audit and end-to-end original comparison. Existing EGL reference self-variation and the full-workflow acceptance gaps remain open. No speedup is claimed by this checkpoint.

## Integrated single/all viewer checkpoint

The public `umr-native view --viewer-backend viser` route now supports a single
result and `--all`. C++ owns model/overlay updates, inbound GUI/camera events,
per-client replay/delivery, render requests, PNG snapshots and FFmpeg recording.
The bundled Viser 1.1.1 browser asset is unchanged (Apache-2.0); JavaScript remains
the original browser renderer, not a server-side Python fallback.

Additional differential evidence (`docs/native_full_evidence/viser/`):

- Inline MessagePack binary: 14 direct/nested cases, including 1 MiB.
- Bootstrap: 16 messages; camera handle: 1,000 setters plus 12 rollback errors.
- Point clouds: initial visibility, empty arrays, NaN, signed zero and reconnect
  replay. Creation arrays are snapshots; GUI creation props remain shared.
- Public single viewer: 67 initial messages, camera handshake, 11 GUI actions,
  three malformed messages (close 1011; server survives). Overlay integration:
  75 initial messages and the same action/error sequence. G1 plus PiPlus all-mode:
  647 initial messages and the same sequence. Metadata and array bytes match;
  UUIDs/run IDs are normalized and network window boundaries are excluded.
- Delivery: eight reconnects with 400 history messages each; 10,000 updates to
  one node coalesce to its latest state. Only one write window is outstanding per
  client. This is not a measured blocked-network memory bound.
- Image processing: 12 RGB/RGBA/Lanczos cases are byte-exact. PNG/JPEG decoding:
  27 cases. PNG encoding: 15 cases, including random 2560x1440, whole-file exact.
  The encoder uses namespaced zlib 1.2.11; JPEG decoding uses the native Pillow
  libjpeg-turbo 3.2.0 ABI 62 library with matching vendored headers, not Python.
- Actual WebSocket capture: successful snapshot, supersampling fallback, total
  failure, recording start/next/stop, simultaneous snapshot/record, pending-render
  disconnect/reconnect. PNG and two-frame MP4 bytes match. GUI final properties
  match; transient finishing labels can coalesce differently under asynchronous
  scheduling. Ordered scene/render/download messages are compared separately.
- A test caught render requests overtaking current-frame poses. Render delivery
  now waits for the existing broadcast watermark before private capture requests.
  Another audit removed a state/render lock inversion. Workers stop and join
  before transport destruction, including exception unwinding.
- `native/tests/check_isolated_viser.sh` runs the capture suite in an ELF-only
  filesystem with no Python interpreter, modules or libpython exposed. Its strace
  filter passes. The host-side Python driver is only an offline oracle.
- Actual in-app browser: G1 visible, Next advances 0 to 1, snapshot downloads as
  a 2560x1440 PNG. This confirms browser execution, not cross-GPU pixel equality.
- All native targets build; all 10 CTests pass (2.59 seconds). Read-only review
  found no remaining confirmed high-risk capture issue. A proposed difference
  about stop-button blocking was withdrawn after checking the original lock scope.

Still unfinished: live result-directory browser, broad deployment/package options,
remaining whole-workflow parity gates and final trajectory/batch timing. No new
speedup or complete-migration claim is made.

## Native result-folder workflow

`view --result-dir DIR --viewer-backend viser` now scans and selects results,
loads clips asynchronously after the synchronous initial load, updates controls,
retains unlocked cameras, removes old scenes, and supports snapshot/recording.
It shares the single-result preparation path, including source objects and slot
and contact overlays. No Python runtime participates. Snapshot tasks use a lazy
32-worker pool, with render requests serialized as in the original.

Differential evidence includes 13 G1/PiPlus mixed-directory states with all three
overlays, 14 initially-empty-folder states, eight capture/concurrency/error cases,
and eight capture cases in an ELF-only filesystem. Persistent scene comparison
ignores removal tombstones whose retention depends on client delivery timing;
the garbage-collection policy is separately compared over 120 buffer operations.
Directory scanning covers hidden files, symlinks, malformed archives and Unicode
sort order. Fifteen filename/path boundaries and 32 advertised-URL cases match.
Single/all regressions, 18 object/HiPHI preparation cases (10 model fields and qpos)
and nine public view success/error cases pass after the shared preparation change.
Three of the object cases also produce video; this is not a new pixel-exact claim.

The original folder's 3-millisecond positive notifications and failed-load behavior
are preserved: a descriptor failure removes the existing scene, and a subsequent
step callback fails without terminating the server. Tests include recovery by
loading another valid clip. Sibling node removal order and thread scheduling are
not asserted identical. Real browser single-result rendering/screenshot was checked;
folder capture evidence uses the actual protocol with a test render client.

The recording regressions require the pinned native FFmpeg executable on PATH or
`IMAGEIO_FFMPEG_EXE`. A run without either failed to spawn FFmpeg, and passed after
restoring that dependency. The final install bundle must include it. These results
are functional migration evidence, not the final deployment or speed gate.
