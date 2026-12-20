# TinySwarm

In this TinyML simulation, ten quadrotors share a **1,571-parameter INT8 policy**. Each aircraft requests its own acceleration 25 times a second as the swarm passes two pillars, forms a ring, regroups into a grid and recovers from a wind gust.

[Quick start](#quick-start) · [Flight results](#flight-results) · [Control loop](#control-loop) · [Neural network](#neural-network) · [Training](#train-a-new-model) · [Validation](docs/VALIDATION.md)

![Blender replay of ten quadrotors taking off, navigating two pillars, changing formation, recovering from a gust and landing. The lower strip shows simulated time, closest pair distance and tracking error.](docs/assets/mission.gif)

*The full 60-second mission at 4× speed. The inset shows the swarm from above. The readouts come from the recorded flight, and the camera angle changes between phases.*

## Quick start

Use **Ubuntu 22.04 or 24.04 on x86-64**, including WSL2. The repository includes the trained weights. A fresh setup needs Git, internet access and `sudo` for system packages. In WSL, work in your Linux home directory.

```bash
cd ~
git clone https://github.com/OmarBatis/TinySwarm.git
cd TinySwarm
bash environment/setup_ubuntu.sh && bash start.sh
```

The launcher checks dependencies, simulates the flight, compares the C and Python outputs, tests a perturbed start and exports `outputs/swarm_scene.blend`. With a display available, Blender opens the scene automatically.

- **Play the flight** with **Space** over the 3D viewport. Jump to frame **1141** for the ring or **1396** for the gust.
- **Run without a window** with `bash start.sh --headless`. This still exports the animated scene.
- **Speed up slow WSL playback** by selecting **Playback → Sync → Frame Dropping** in Blender's Timeline. This changes preview timing only. You can also open the saved scene in Windows Blender.

See the [environment guide](environment/README.md) for Docker, WSL graphics and reusing an existing installation.

## Flight results

Both runs use the same policy and mission. The second run perturbs each aircraft's initial horizontal position and velocity. The nominal run uses seed `20261220` and the perturbed run uses `2027`.

| Across ten aircraft | Nominal start | Perturbed start |
| :--- | ---: | ---: |
| Aircraft landed | 10/10 | 10/10 |
| Closest centre-to-centre distance | 1.570 m | 1.573 m |
| Minimum gap between aircraft surfaces | 0.730 m | 0.733 m |
| Minimum gap to a pillar | 0.506 m | 0.505 m |
| Formation RMSE over the flight | 0.2141 m | 0.2147 m |
| Formation RMSE at 60 s | 0.0169 m | 0.0158 m |
| Samples with aircraft or pillar overlap | 0 | 0 |

The simulator checks clearance at 300 Hz using a 0.42 m radius around each aircraft. For example, the closest nominal pair had a surface gap of **1.570 − 2 × 0.42 = 0.730 m**. These two runs establish sampled clearance only. They cannot guarantee continuous separation or safety in other scenarios.

### What happens during a gust?

At 46.5 s the simulator applies a two-second acceleration disturbance. The policy senses the resulting position and velocity changes through its normal inputs. The swarm's tracking error peaks at **0.751 m** just after the gust ends, then falls to **0.023 m** by 53 s, before descent begins.

![Formation RMSE over the nominal flight. The gust from 46.5 to 48.5 seconds causes the highest error, followed by recovery and landing.](docs/assets/tracking-error.svg)

The plot shows the root mean square error (RMSE) of the ten aircraft positions at each recorded instant, sampled at 30 Hz. The table's whole-flight value uses all $K=18{,}001$ physics samples, including both endpoints. Each error is relative to the aircraft's assigned target.

```math
E_k = \sqrt{\frac{1}{10}\sum_{i=1}^{10}
\left\|\mathbf p_{i,k}^{d}-\mathbf p_{i,k}\right\|_2^2},
\qquad
E_{\mathrm{flight}} = \sqrt{\frac{1}{K}\sum_{k=1}^{K} E_k^2}
```

[Nominal metrics](reference/metrics.json) · [C replay and perturbed run](reference/validation_results.json) · [How to reproduce the checks](docs/VALIDATION.md)

## Control loop

The mission planner assigns each aircraft a place in the formation. Each aircraft evaluates the same network using its own state, assigned reference and a repulsion vector computed from nearby aircraft and known obstacles. The network proposes an acceleration. A separate braking rule can adjust that proposal before the attitude controller converts it to motor commands.

![The mission supplies targets to the observation and INT8 network. A local braking filter passes acceleration commands to the attitude and motor controller. Rigid-body motion feeds the next observation, while recorded poses drive Blender.](docs/assets/control-loop.svg)

The controller holds each acceleration command for **12 physics steps**. The simulator records a pose every **10 steps**. [Blender Workbench](simulation/blender_scene.py) replays those poses independently of the control loop. The [Python simulator](simulation/dynamics.py) integrates six-degree-of-freedom rigid-body dynamics without ROS or Gazebo.

<details>
<summary><strong>Formation targets and local braking</strong></summary>

For the V, ring and grid formations, the planner minimises the sum of squared travel distances when assigning new slots. Within a move from $t_0$ to $t_1$, the target follows a quintic curve with zero velocity and acceleration at both ends.

<p align="center">
  <img src="docs/assets/equations/quintic.svg" alt="The quintic blend is 10 u cubed minus 15 u to the fourth plus 6 u to the fifth, with u normalised to the duration of the move.">
</p>

<p align="center">
  <img src="docs/assets/equations/reference.svg" alt="Target position interpolates from the initial to the final slot using the quintic blend. Target velocity is its time derivative.">
</p>

For a neighbour within 3 m, let $d$ be the centre distance, $\mathbf n$ the unit vector from the neighbour to aircraft $i$, and $\dot d$ the relative radial speed. The governor applies the following correction to the current acceleration proposal, in SI units.

<p align="center">
  <img src="docs/assets/equations/braking-bound.svg" alt="The minimum radial acceleration is minus 2.5 times the radial speed minus 1.8 times the distance above 1.25 metres.">
</p>

<p align="center">
  <img src="docs/assets/equations/braking-update.svg" alt="Add the positive shortfall in radial acceleration along the outward unit vector.">
</p>

The rule assumes zero neighbour acceleration over the next control interval. The pillar rule uses a horizontal surface gap with a 0.35 m margin. The simulator processes constraints sequentially, then clips the final acceleration. This heuristic changed **160 of 15,010** nominal aircraft decisions.

</details>

<details>
<summary><strong>Rigid-body and rotor dynamics</strong></summary>

For one airborne vehicle, $R$ maps body coordinates to the world frame. The total rotor thrust $T$ acts along the body axis $\mathbf e_3=(0,0,1)^\top$. The vehicle has mass $m$, inertia $J$, angular velocity $\boldsymbol\omega$ and body torque $\boldsymbol\tau$.

<p align="center">
  <img src="docs/assets/equations/rigid-body.svg" alt="The vehicle accelerates under thrust, gravity, linear drag and wind. Its attitude follows the body angular velocity and its torque follows Euler’s rigid-body equation.">
</p>

The cross-product matrix satisfies $[\boldsymbol\omega]_\times\mathbf x=\boldsymbol\omega\times\mathbf x$. The motor mixer computes four thrust commands and limits each to 0–3 N. Each actual thrust $f_j$ approaches its command with time constant $\tau_j$ over $\Delta t=1/300$ s.

<p align="center">
  <img src="docs/assets/equations/rotor-lag.svg" alt="Each rotor approaches commanded thrust exponentially. The remaining error scales by exp(−Δt ∕ τ) at every time step.">
</p>

The model uses a nominal mass of 0.45 kg and a rotor time constant of 35 ms. Mass varies by up to 3% and motor lag by up to 8%. The controller knows each vehicle's mass and inertia. Landing uses a simple ground plane and horizontal damping. The rotor animation illustrates thrust and does not measure RPM.

</details>

## Neural network

The [shared policy](policy.py) maps four three-axis vectors to a requested acceleration in world coordinates. Two hidden layers use ReLU. The output layer is linear before clipping and rescaling.

![Four three-axis inputs feed two fully connected layers of 32 ReLU units each and a three-axis output. The layers contain 416, 1056 and 99 parameters.](docs/assets/int8-policy.svg)

Each evaluation uses **1,504 multiply-accumulates**. The **1,796 bytes** of model data comprise 1,504 INT8 weights, 67 INT32 biases and six INT32 rescaling constants. This excludes executable code, activation buffers, stack and preprocessing.

<details>
<summary><strong>Input scaling, teacher and INT8 inference</strong></summary>

Define position error $\mathbf e_i=\mathbf p_i^d-\mathbf p_i$ and local repulsion $\mathbf r_i$. The four input groups use SI units. The policy divides them by their respective scales and clips each component.

<p align="center">
  <img src="docs/assets/equations/observation.svg" alt="Divide position error, velocity, target velocity and repulsion by 6, 3, 2 and 4 respectively. Clip all components to the interval from minus one to one.">
</p>

The training teacher is a bounded proportional-derivative controller. For each axis $j$, the tildes denote physical values recovered from the clipped inputs. The gains are $k_p=1.0$ and $k_d=1.6$. The acceleration limits are $\mathbf L=(4,4,3)$ m/s².

<p align="center">
  <img src="docs/assets/equations/teacher.svg" alt="The teacher applies a scaled hyperbolic tangent to the proportional, derivative and repulsion terms on each axis.">
</p>

At inference time the trained network replaces the teacher. It uses signed 8-bit inputs, weights and activations, 32-bit accumulators and 64-bit intermediates for rescaling. Feature preparation and conversion back to physical units use floating point.

<p align="center">
  <img src="docs/assets/equations/quantisation.svg" alt="Round the normalised inputs times 127, evaluate the INT8 network and multiply each output by its axis limit divided by 127.">
</p>

The exported [C99 implementation](model/tinyswarm_policy.c) accepts 12 signed bytes and returns three signed bytes. See the [header](model/tinyswarm_policy.h) for the interface and the [manifest](model/model_manifest.json) for the input order and quantization settings.

</details>

### What the C replay verifies

The validator compiles the C network with GCC and replays **1,501 observations per aircraft**. All **15,010** INT8 outputs matched Python exactly, including the final timestamp. The converted accelerations also matched the recorded commands before braking. These checks cover neural inference on the host. Microcontroller latency, power use, full firmware memory and physical flight remain unmeasured.

## Train a new model

The [training script](train_policy.py) generates 120,000 synthetic examples and trains for 160 epochs by supervised imitation. It calibrates the INT8 model, exports C99 and checks 1,000 test vectors against Python. The commands below preserve the shipped weights in `model/` and write a separate experiment under `outputs/`.

```bash
unset PYTHONPATH PYTHONHOME
source .venv/bin/activate
python run.py train
python run.py simulate --model-dir outputs/trained_model --output-dir outputs/retrained
python run.py validate --model-dir outputs/trained_model --output-dir outputs/retrained
python run.py scene --output-dir outputs/retrained --open
```

On 20,000 held-out synthetic observations, the per-axis acceleration RMSE against the teacher was **0.00931 m/s²** for the float model and **0.04176 m/s²** for INT8. This measures imitation accuracy. The flight results above measure position tracking in metres.

## Run individual stages

From the project directory, run `unset PYTHONPATH PYTHONHOME` and `source .venv/bin/activate` once per shell. The default commands read and write `outputs/`.

| Task | Command |
| --- | --- |
| Check installed versions | `python run.py doctor` |
| Run the nominal mission | `python run.py simulate` |
| Replay in C and test a perturbed start | `python run.py validate` |
| Export and open the animation | `python run.py scene --open` |
| Reopen the existing scene | `python run.py view` |
| Render a three-second preview | `python run.py render --seconds 3 --width 960 --height 540 --workers 2` |
| Render the full 1080p flight | `python run.py render --workers 2` |
| Run the [integration test](tests/smoke_test.py) | `python tests/smoke_test.py` |

Both renders write `outputs/swarm_demo.mp4`. The full render replaces the preview. To try a new initial condition without changing the nominal recording, run the following commands.

```bash
python run.py simulate --perturb --seed 42 --output-dir outputs/seed42
python run.py validate --output-dir outputs/seed42
```

The integration test checks reference metrics, C replay, ten animated bodies, forty rotors, a short H.264 render and a one-epoch training export. It writes its report to `outputs/qa_smoke/qa_result.json`.

[Command-line interface](run.py) · [Mission and dynamics](simulation/dynamics.py) · [Validation code](simulation/validate.py) · [Model files](model/) · [Project documentation](docs/)

## License

This project is licensed under the [MIT License](LICENSE).

Copyright © 2026 Omar Abdullah Salem Batis.
