# Reproducing the reference run

## Reference values

Run `bash start.sh --headless` from a configured project. The nominal flight uses seed 20261220. The validator runs a second mission with seed 2027, initial horizontal position offsets sampled within ±0.12 m and horizontal velocities sampled with a standard deviation of 0.025 m/s. Both runs use the same fixed set of simulated aircraft. Mass varies within ±3% of nominal and rotor time constants within ±8%. The controller has access to calibrated mass and inertia.

| Metric | Nominal | Perturbed |
| --- | ---: | ---: |
| Closest aircraft centres | 1.570 m | 1.573 m |
| Closest aircraft surface gap | 0.730 m | 0.733 m |
| Closest pillar surface gap | 0.506 m | 0.505 m |
| Formation RMSE across the mission | 0.2141 m | 0.2147 m |
| Formation RMSE at 60 s | 0.0169 m | 0.0158 m |
| Aircraft landed | 10 | 10 |

Source files are [metrics.json](../reference/metrics.json) and [validation_results.json](../reference/validation_results.json). Run `bash start.sh` to generate `outputs/rollout.npz` and `outputs/swarm_scene.blend` locally.

## What is checked

- **Formation tracking.** The simulator computes the root mean squared Euclidean distance between aircraft centres and assigned targets, over all ten aircraft and sampled times. During 46.5–48.5 s a horizontal and vertical disturbance acts on the aircraft. The nominal peak formation RMSE during 46.5–51.5 s is 0.751 m.
- **Separation.** A sphere of radius 0.42 m encloses each aircraft. The reported pair gap subtracts 0.84 m from the closest centre distance. The pillar metric uses the signed distance to a finite cylinder minus the aircraft radius. Both are evaluated at the 300 Hz physics samples. Intentional contact with the ground during landing is counted separately.
- **Motion.** The simulator integrates 18,000 steps over 60 s. The recording includes 1,801 state snapshots with both endpoints. The 30 fps animation uses 1,800 frames. The last state at exactly 60 s is retained for evaluation.
- **C inference.** The validator checks the selected model against the recorded weights, compiles the C99 export and replays the 1,501 policy samples per aircraft, including the final endpoint. The raw INT8 outputs match Python exactly. Scaling the outputs back to acceleration also reproduces the logged pre-filter commands. The network runs before the external safety filter, which adjusted approximately 1.07% of nominal aircraft decisions.
- **Landing.** The validator checks that all ten landed flags are set and the bodies have reached the simulated 0.14 m landing-gear height. The perturbed run must finish with ten landed aircraft and zero sampled overlaps.

## Reproduce training and check the full pipeline

See the [training instructions](../README.md#train-a-new-model). The [model manifest](../model/model_manifest.json) contains the feature order, normalization scales, architecture and seeds. Evaluation against the teacher uses 20,000 held-out synthetic states. INT8 acceleration RMSE on this set is 0.04176 m/s². This is a different quantity from the closed-loop formation error in metres.

With the environment activated, run `python tests/smoke_test.py`. The test compares the flight history checksum and key metrics with the reference, replays the C network, runs a perturbed start and reopens the exported Blender file. It checks ten animated bodies, forty rotors and selected poses. It renders and decodes a two-second H.264 clip at 640 × 360, then runs a small one-epoch training and export test in a separate directory.

Inspect `outputs/qa_smoke/qa_result.json` and the per-stage logs in `outputs/qa_smoke/qa_logs/`. The test records the full flight history SHA-256 match. Cross-platform numerical differences or archive compression may change that checksum. The test requires six flight metrics to agree within 1e-9 and reports a warning when only the archive checksum differs. The test does not certify other scenarios, continuous clearance, real-world aerodynamics or operation on an embedded device.
