# TinySwarm

Ten simulated quadrotors fly a 60-second mission using one shared INT8 neural network. They take off in two rows, form a V, pass two pillars, switch to a ring and a grid, recover from a wind gust, and land.

The compact edition includes the trained model, C export and all simulation code. Running the project generates the 3D replay and complete flight history locally. After the scene opens, move the pointer over the 3D viewport and press **Space**. Jump to frame **1141** for the ring, or frame **1396** for the start of the gust.

## Run the simulation

The installer targets Ubuntu 22.04 and 24.04 on x86-64, including WSL2. From the project root, run the following commands. A fresh installation needs internet access and permission to install system packages.

```bash
bash environment/setup_ubuntu.sh
bash start.sh
```

The second command loads the trained model, runs the simulation, checks the C implementation, tests a perturbed start and exports a new Blender scene. It opens the scene if a display is available. Press **Space** to play. For a server, use `bash start.sh --headless`.

If you have an existing TinySwarm installation with the pinned Python environment and Blender, skip setup and run `bash start.sh --reuse /path/to/TinySwarm`. This uses its installed tools and writes results in the current project. Keep the existing installation in place while using this option.

[Installation, WSL graphics and Docker](environment/README.md) · [Validation and interpretation](docs/VALIDATION.md) · [Publishing to GitHub](docs/GITHUB.md)

## How the controller works

The Python simulator integrates six-degree-of-freedom rigid-body dynamics at 300 Hz. At 25 Hz, each quadrotor evaluates the same 12 → 32 → 32 → 3 network. Its inputs are position error, velocity, reference velocity and a local repulsion vector. Each quantity has three components. The three outputs request acceleration along the world axes.

Training uses supervised imitation of a bounded proportional-derivative controller with repulsion. The mission sets the formation targets and assigns positions. A separate rule-based filter can adjust the network commands before the attitude controller and four motor models act on them. Blender Workbench replays the recorded states at 30 frames per second.

The network has 1,571 parameters. Its quantized weights, biases and rescaling constants occupy 1,796 bytes. This figure excludes executable code, stack, preprocessing and flight-control logic.

## Reference results

| Measure | Nominal start | Perturbed start |
| --- | ---: | ---: |
| Aircraft landed | 10/10 | 10/10 |
| Minimum centre-to-centre distance | 1.570 m | 1.573 m |
| Minimum aircraft-to-pillar surface gap | 0.506 m | 0.505 m |
| Formation tracking RMSE | 0.214 m | 0.215 m |
| Sampled steps with aircraft or pillar overlap | 0 | 0 |

The exported C network reproduced all 15,010 recorded network outputs in the nominal flight. See the [reference metrics](reference/metrics.json) and [validation report](reference/validation_results.json). These measurements cover two simulated starts. They provide no continuous-time safety guarantee or hardware benchmark.

## Run individual stages

After a local setup, activate the environment once per shell. Use a clean shell or remove inherited ROS Python paths as shown below.

```bash
unset PYTHONPATH PYTHONHOME
source .venv/bin/activate
python run.py doctor
python run.py simulate
python run.py validate
python run.py scene --open
```

| Task | Command |
| --- | --- |
| Reopen the latest scene | `python run.py view` |
| Render a short preview | `python run.py render --seconds 3 --width 960 --height 540 --workers 2` |
| Render the 60-second 1080p video | `python run.py render --workers 2` |
| Run the integration test | `python tests/smoke_test.py` |

Both render commands use `outputs/rollout.npz` and write `outputs/swarm_demo.mp4`. The second render replaces the first video. Rendering all 1,800 frames can take much longer than the simulation. The replay and MP4 share the same recorded motion.

## Train a new model

The training script generates synthetic input states and their teacher targets. It trains the model, calibrates INT8 inference, exports C99 source, compiles it with GCC and checks it against Python. The default training run uses 120,000 examples and 160 epochs.

```bash
python run.py train
python run.py simulate --model-dir outputs/trained_model --output-dir outputs/retrained
python run.py validate --model-dir outputs/trained_model --output-dir outputs/retrained
python run.py scene --output-dir outputs/retrained --open
```

Training writes to `outputs/trained_model/` by default, preserving the supplied weights. To run another initial condition, use `python run.py simulate --perturb --seed 42 --output-dir outputs/seed42`, then `python run.py validate --output-dir outputs/seed42`.

## Code and data

| Path | Contents |
| --- | --- |
| [run.py](run.py) and [start.sh](start.sh) | Command-line interface and end-to-end launcher |
| [simulation/dynamics.py](simulation/dynamics.py) | Mission schedule, formation assignments, controller and physics |
| [policy.py](policy.py) and [train_policy.py](train_policy.py) | Features, teacher, training, quantization and export |
| [model/](model/) | Float and INT8 models, C source, header, vectors and training metadata |
| [simulation/validate.py](simulation/validate.py) | Mission checks and C replay |
| [simulation/blender_scene.py](simulation/blender_scene.py) | Geometry, camera and animation |
| [reference/](reference/) | Nominal metrics and validation report for comparison |
| [tests/smoke_test.py](tests/smoke_test.py) | Reproducibility, scene, video and training checks |
| `outputs/` | Local run results, rendered frames and compiled libraries, ignored by Git |

TinySwarm uses its own Python dynamics engine and Blender for visualization. It has no Gazebo or ROS dependency. The simulator assumes access to state estimates and known obstacle geometry. No physical flights, microcontroller deployment, power measurements or real-time hardware tests are reported.
