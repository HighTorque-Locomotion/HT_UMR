# Clean timing, explicitly partial matrix

Source checkpoint `f53b92b`, pinned 4060 host. No stage profiling, AST timer insertion or /proc sampling. Every worker completes a full warmup. Output files are removed before timing and newly generated outputs compared afterward.

Single job/single worker: five complete alternating pairs, 3945 frames each, all 12 fields exact. Medians: 82.990 s original, 18.528 s native, 4.479x.

Four jobs/single worker: 2 completed pairs retained separately. Further repeated timing was stopped to prioritize delivery after the user requested faster progress. No median claim from the incomplete matrix; raw end-to-end clean benchmark was not run. The earlier observed full matrix remains separately labeled, not relabeled clean. Subsequent workflow edge fixes are not part of this timed binary.
