"""TinySwarm: reproducible learned-policy quadrotor simulation, revision 2.

This is a generic rigid-body model, not a validated commercial airframe.
The INT8 network supplies acceleration references. A disclosed local safety
governor, geometric attitude PD, and first-order motors execute them.
Formation schedules/assignments are predefined; navigation is not learned.
This revision matches the 0.79 m rendered rotorcraft, translates the swarm
through a two-pillar region, models inter-aircraft motor/mass differences,
and lands using a simple unilateral landing-gear contact constraint.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
N = 10
PHYSICS_HZ = 300
POLICY_HZ = 25
VIDEO_HZ = 30
DURATION = 60.0
DT = 1.0 / PHYSICS_HZ
MASS = 0.45
GRAVITY = 9.81
ARM = 0.27
INERTIA = np.array([0.0023, 0.0023, 0.0040])
RADIUS = 0.42
GEAR_HEIGHT = 0.14
LINEAR_DRAG = 0.12
MOTOR_TAU = 0.035
MAX_ROTOR_THRUST = 3.0
OBSTACLES = np.array([[0.0, 0.0, 0.58, 4.2], [3.0, 0.0, 0.58, 4.2]])
LOCAL_RADIUS = 3.0
STAGES = [(0, 6, 'TAKEOFF'), (6, 14, 'V FORMATION'),
          (14, 28, 'OBSTACLE PASSAGE'), (28, 39, 'RING FORMATION'),
          (39, 46, 'GRID FORMATION'), (46, 53, 'WIND RECOVERY'),
          (53, 60.01, 'LANDING')]


def normclip(x, limit):
    return x * np.minimum(1.0, limit / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12))


def assign(previous, candidate):
    _, columns = linear_sum_assignment(np.sum((previous[:, None, :] - candidate[None, :, :]) ** 2, axis=2))
    return candidate[columns]


class Mission:
    def __init__(self):
        initial = np.array([[x, y, 0.16] for y in [-3.8, 3.8]
                            for x in np.linspace(-7.4, 1.4, 5)])
        takeoff = initial.copy()
        takeoff[:, 2] = 2.8
        vshape = np.array([[x, s*y, 2.8] for s in [-1, 1]
                           for x, y in zip([-6.0, -4.4, -2.8, -1.2, .4], [4.7, 3.85, 3.0, 2.15, 1.3])])
        vshape = assign(takeoff, vshape)
        transit = vshape.copy()
        transit[:, 0] += 6.0
        angles = np.linspace(0, 2*np.pi, N, endpoint=False) + np.pi/10
        ring = np.column_stack([2.5+4.5*np.cos(angles), 4.5*np.sin(angles), np.full(N, 2.8)])
        ring = assign(transit, ring)
        grid = np.array([[x, y, 2.8] for y in [-2.6, 2.6]
                         for x in np.linspace(-3.1, 5.7, 5)])
        grid = assign(ring, grid)
        self.initial = initial
        landed = grid.copy()
        landed[:, 2] = GEAR_HEIGHT
        self.moves = [(0.8, 5.5, initial, takeoff), (6., 12., takeoff, vshape),
                      (14., 26., vshape, transit), (28., 36., transit, ring),
                      (39., 44., ring, grid), (53.5, 58.5, grid, landed)]
        self.final = landed

    def reference(self, t):
        for begin, end, start, finish in self.moves:
            if t < begin:
                return start.copy(), np.zeros_like(start)
            if t <= end:
                u = (t-begin)/(end-begin)
                s = 10*u**3 - 15*u**4 + 6*u**5
                ds = (30*u**2 - 60*u**3 + 30*u**4)/(end-begin)
                return start+(finish-start)*s, (finish-start)*ds
        return self.final.copy(), np.zeros_like(self.final)

    @staticmethod
    def stage(t):
        return next(label for begin, end, label in STAGES if begin <= t < end)


def local_repulsion(position, velocity):
    """Permutation-invariant local features; no global other-drone state input."""
    d = position[:, None, :] - position[None, :, :]
    distance = np.linalg.norm(d, axis=2)
    np.fill_diagonal(distance, np.inf)
    normal = d / np.maximum(distance[:, :, None], 1e-6)
    gain = 2.2 * np.maximum(0.0, (2.0-distance)/2.0)**2
    rep = np.sum(normal*gain[:, :, None], axis=1)
    for x, y, radius, height in OBSTACLES:
        delta = position[:, :2] - [x, y]
        dist = np.linalg.norm(delta, axis=1)
        surface_gap = dist-radius-RADIUS
        influence = np.maximum(0, (1.0-surface_gap)/1.0)**2
        magnitude = 2.3*influence
        magnitude[position[:, 2] > height+RADIUS+.3] = 0
        rep[:, :2] += delta/np.maximum(dist[:, None], .001)*magnitude[:, None]
    return normclip(rep, 4.0)


def safety_governor(position, velocity, proposed, enabled=True):
    """Local radial braking constraints; a heuristic, NOT a safety certificate.

    Each agent uses neighbors within 3 m and assumes zero neighbor acceleration
    over the next controller interval. The conservative stand-off is 1.25 m
    between centers and a 0.35 m aircraft-surface gap to each obstacle. This is external to
    the network and its intervention frequency is logged.
    """
    if not enabled:
        return proposed.copy(), np.zeros(N, dtype=bool)
    a = proposed.copy()
    original = a.copy()
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            dvec = position[i]-position[j]
            d = np.linalg.norm(dvec)
            if d >= LOCAL_RADIUS or d < 1e-8:
                continue
            n = dvec/d
            vr = np.dot(velocity[i]-velocity[j], n)
            # Relative radial acceleration lower bound for a damped barrier.
            lower = -2.5*vr - 1.8*(d-1.25)
            violation = lower - np.dot(a[i], n)
            if violation > 0:
                a[i] += violation*n
        for ox, oy, radius, height in OBSTACLES:
            delta = position[i, :2]-[ox, oy]
            d = np.linalg.norm(delta)
            if d > 3.0 or position[i, 2] > height+RADIUS+.3 or d < 1e-8:
                continue
            n = delta/d
            vr = np.dot(velocity[i, :2], n)
            gap = d-radius-RADIUS
            lower = -3.0*vr - 2.3*(gap-0.35)
            violation = lower - np.dot(a[i, :2], n)
            if violation > 0:
                a[i, :2] += violation*n
    a[:, :2] = normclip(a[:, :2], 4.5)
    a[:, 2] = np.clip(a[:, 2], -3., 3.)
    return a, np.linalg.norm(a-original, axis=1) > 1e-5


def desired_rotation(accel):
    force = accel.copy()
    force[:, 2] += GRAVITY
    # Enforce a conservative 28 degree desired tilt.
    force[:, :2] = normclip(force[:, :2], np.maximum(force[:, 2:3], 1.0)*np.tan(np.deg2rad(28)))
    b3 = force / np.linalg.norm(force, axis=1, keepdims=True)
    xheading = np.tile([1., 0., 0.], (N, 1))
    b2 = np.cross(b3, xheading)
    b2 /= np.linalg.norm(b2, axis=1, keepdims=True)
    b1 = np.cross(b2, b3)
    return np.stack([b1, b2, b3], axis=2), force


class Dynamics:
    def __init__(self, initial, rng, perturb):
        self.p = initial.copy()
        if perturb:
            self.p[:, :2] += rng.uniform(-.12, .12, (N, 2))
        self.v = rng.normal(0, .025, (N, 3)) if perturb else np.zeros((N, 3))
        self.v[:, 2] = 0
        self.R = np.tile(np.eye(3), (N, 1, 1))
        self.omega = np.zeros((N, 3))
        # Fixed mild inter-aircraft variation, independent of rollout perturbations.
        param_rng = np.random.default_rng(817)
        self.mass = MASS*param_rng.uniform(.97,1.03,(N,1))
        self.inertia = INERTIA*(self.mass/MASS)
        self.motor_tau = MOTOR_TAU*param_rng.uniform(.92,1.08,(N,4))
        self.f = np.tile(self.mass*GRAVITY/4.,(1,4))
        self.landed = np.zeros(N,dtype=bool)
        a = ARM/np.sqrt(2)
        rotor_x = np.array([a, -a, -a, a])
        rotor_y = np.array([a, a, -a, -a])
        self.mixer = np.array([np.ones(4), rotor_y, -rotor_x, .0075*np.array([1., -1., 1., -1.])])
        self.inverse_mixer = np.linalg.inv(self.mixer)
        self.ground_contacts = 0
        self.motor_saturation_count = 0

    def step(self, accel, wind, dt=DT, landing=False):
        rd, desired_force_per_mass = desired_rotation(accel)
        err_matrix = np.transpose(rd, (0, 2, 1))@self.R - np.transpose(self.R, (0, 2, 1))@rd
        eR = .5*np.column_stack([err_matrix[:, 2, 1], err_matrix[:, 0, 2], err_matrix[:, 1, 0]])
        desired_angular_accel = -110.*eR - 20.*self.omega
        torque = desired_angular_accel*self.inertia + np.cross(self.omega, self.omega*self.inertia)
        # The local controller uses each aircraft's calibrated mass/inertia.
        collective = self.mass[:,0]*np.sum(desired_force_per_mass*self.R[:, :, 2], axis=1)
        wrench = np.column_stack([collective, torque])
        command = wrench@self.inverse_mixer.T
        self.motor_saturation_count += int(np.count_nonzero((command<0)|(command>MAX_ROTOR_THRUST)))
        command = np.clip(command, 0, MAX_ROTOR_THRUST)
        command[self.landed] = 0
        self.f += (1-np.exp(-dt/self.motor_tau))*(command-self.f)
        realized = self.f@self.mixer.T
        alpha = (realized[:, 1:]-np.cross(self.omega, self.omega*self.inertia))/self.inertia
        self.omega += alpha*dt
        delta_R = Rotation.from_rotvec(self.omega*dt).as_matrix()
        self.R = self.R@delta_R
        acc = self.R[:, :, 2]*(realized[:, 0:1]/self.mass) - np.array([0., 0., GRAVITY]) - LINEAR_DRAG*self.v + wind
        self.v += acc*dt
        self.p += self.v*dt
        below = self.p[:, 2] < GEAR_HEIGHT
        self.ground_contacts += int(np.count_nonzero(below))
        if np.any(below):
            self.p[below, 2] = GEAR_HEIGHT
            self.v[below, 2] = np.maximum(0, self.v[below, 2])
            self.v[below,:2] *= np.exp(-8*dt)
            self.omega[below] *= np.exp(-12*dt)
            if landing:
                self.landed[below] = True


def distances(position):
    distance = np.linalg.norm(position[:, None, :]-position[None, :, :], axis=2)
    np.fill_diagonal(distance, np.inf)
    pair_min = float(np.min(distance))
    obstacle_min = np.inf
    for ox, oy, radius, height in OBSTACLES:
        horizontal = np.linalg.norm(position[:, :2]-[ox, oy], axis=1)-radius
        vertical = np.maximum(-position[:, 2], position[:, 2]-height)
        # Exact signed distance from point to the closed finite cylinder.
        signed = np.minimum(np.maximum(horizontal, vertical), 0) + np.linalg.norm(np.maximum(np.column_stack([horizontal, vertical]), 0), axis=1)
        obstacle_min = min(obstacle_min, float(np.min(signed-RADIUS)))
    return pair_min, obstacle_min


def simulate(seed=20261220, perturb=False, policy_mode='int8', safety=True, save=True, output_dir=None, model_dir=None):
    from policy import Int8Policy, FloatPolicy, feature, teacher_action
    rng = np.random.default_rng(seed)
    mission = Mission()
    dynamics = Dynamics(mission.initial, rng, perturb)
    model_dir=Path(model_dir).resolve() if model_dir is not None else PROJECT/'model'
    policy = FloatPolicy(model_dir/'policy_float.npz') if policy_mode == 'float' else Int8Policy(model_dir/'policy_int8.npz')
    frame_step = PHYSICS_HZ//VIDEO_HZ
    policy_step = PHYSICS_HZ//POLICY_HZ
    frames = {k: [] for k in ['t', 'position', 'velocity', 'rotation', 'target', 'active',
                              'min_separation', 'formation_rmse', 'safety_fraction', 'stage',
                              'obstacle_clearance', 'policy_action', 'governed_action', 'wind', 'rotor_thrust', 'landed']}
    min_pair, min_obstacle = np.inf, np.inf
    max_speed, max_tilt, max_rotation_error = 0., 0., 0.
    collision_steps, obstacle_collision_steps = 0, 0
    all_errors = []
    intervention_count, decision_count = 0, 0
    safety_decisions = []
    stage_errors = {s[2]: [] for s in STAGES}
    raw_a = np.zeros((N, 3))
    a = raw_a.copy()
    started = time.perf_counter()
    policy_input_log, policy_output_log = [], []
    for step in range(int(DURATION*PHYSICS_HZ)+1):
        t = step*DT
        goal, goal_v = mission.reference(t)
        if step % policy_step == 0:
            repulsion = local_repulsion(dynamics.p, dynamics.v)
            features = feature(dynamics.p, dynamics.v, goal, goal_v, repulsion)
            if policy_mode == 'teacher':
                raw_a = teacher_action(features)
            elif policy_mode == 'float':
                raw_a = policy.action(features)
            elif policy_mode == 'zero':
                raw_a = np.zeros((N, 3))
            else:
                raw_a = policy.action(features)
            a, intervention = safety_governor(dynamics.p, dynamics.v, raw_a, enabled=safety)
            intervention_count += int(intervention.sum())
            decision_count += N
            safety_decisions.append(float(np.mean(intervention)))
            policy_input_log.append(features.copy())
            policy_output_log.append(raw_a.copy())
        wind = np.zeros((N, 3))
        # Finite-duration external acceleration disturbance; no wind input to NN.
        if 46.5 <= t < 48.5:
            wind[:] = np.array([.75, .55, .08])*(1.0+.12*np.sin(np.arange(N)))[:, None]
        dmin, omin = distances(dynamics.p)
        min_pair, min_obstacle = min(min_pair, dmin), min(min_obstacle, omin)
        collision_steps += int(dmin < 2*RADIUS)
        obstacle_collision_steps += int(omin < 0)
        err = float(np.sqrt(np.mean(np.sum((goal-dynamics.p)**2, axis=1))))
        all_errors.append(err)
        stage = mission.stage(t)
        stage_errors[stage].append(err)
        max_speed = max(max_speed, float(np.linalg.norm(dynamics.v, axis=1).max()))
        max_tilt = max(max_tilt, float(np.rad2deg(np.arccos(np.clip(dynamics.R[:, 2, 2], -1, 1))).max()))
        max_rotation_error = max(max_rotation_error, float(np.max(np.abs(np.transpose(dynamics.R,(0,2,1))@dynamics.R-np.eye(3)))))
        if step % frame_step == 0:
            values = dict(t=t, position=dynamics.p.copy(), velocity=dynamics.v.copy(), rotation=dynamics.R.copy(), target=goal.copy(),
                          active=np.ones(N, bool), min_separation=dmin, formation_rmse=err,
                          safety_fraction=np.mean(safety_decisions[-25:]), stage=stage,
                          obstacle_clearance=omin, policy_action=raw_a.copy(), governed_action=a.copy(), wind=wind.copy(),
                          rotor_thrust=dynamics.f.copy(),landed=dynamics.landed.copy())
            for key in frames:
                frames[key].append(values[key])
        if step < int(DURATION*PHYSICS_HZ):
            dynamics.step(a, wind, landing=(t>55))
    metrics = dict(seed=seed, initial_state_perturbed=perturb, policy_mode=policy_mode,
                   safety_governor_enabled=safety, num_drones=N, duration_s=DURATION, physics_hz=PHYSICS_HZ,
                   policy_hz=POLICY_HZ, video_fps=VIDEO_HZ, physics_steps=int(DURATION*PHYSICS_HZ),
                   min_separation_m=min_pair, drone_radius_m=RADIUS, min_pair_surface_clearance_m=min_pair-2*RADIUS,
                   min_obstacle_surface_clearance_m=min_obstacle, collision_steps=collision_steps,
                   obstacle_collision_steps=obstacle_collision_steps, collisions=int(collision_steps>0)+int(obstacle_collision_steps>0),
                   formation_rmse_over_time_m=float(np.sqrt(np.mean(np.asarray(all_errors)**2))),
                   final_formation_rmse_m=all_errors[-1], final_2s_mean_error_m=float(np.mean(all_errors[-2*PHYSICS_HZ:])),
                   wind_peak_error_m=float(np.max(all_errors[int(46.5*PHYSICS_HZ):int(51.5*PHYSICS_HZ)])),
                   max_speed_m_s=max_speed, max_tilt_degrees=max_tilt, max_rotation_orthogonality_error=max_rotation_error,
                   safety_intervention_fraction=intervention_count/max(1,decision_count), agent_decisions=decision_count,
                   ground_contact_agent_steps=dynamics.ground_contacts, motor_saturation_values=dynamics.motor_saturation_count,
                   landed_aircraft=int(dynamics.landed.sum()),
                   wind_gust_interval_s=[46.5,48.5], wind_peak_evaluation_interval_s=[46.5,51.5],
                   mass_variation_range_fraction=[-.03,.03], motor_tau_variation_range_fraction=[-.08,.08],
                   ground_contact_scope='Landing-gear plane contact; ground agent-steps include intentional touchdown and resting contact.',
                   simulation_wall_time_s=time.perf_counter()-started,
                   stage_rmse_m={k:float(np.sqrt(np.mean(np.asarray(v)**2))) for k,v in stage_errors.items()},
                   dynamics=dict(mass_kg=MASS, inertia_kg_m2=INERTIA.tolist(), arm_m=ARM, motor_time_constant_s=MOTOR_TAU,
                                 per_drone_mass_kg=dynamics.mass.ravel().tolist(),per_rotor_time_constant_s=dynamics.motor_tau.tolist(),
                                 mass_calibration_known_to_controller=True, gear_height_m=GEAR_HEIGHT,
                                 linear_drag_per_s=LINEAR_DRAG, max_rotor_thrust_N=MAX_ROTOR_THRUST),
                   disclosure='Offline imitation learning; predefined assigned formation references; local avoidance features and an external heuristic safety governor; generic unvalidated 6-DoF dynamics with calibrated per-aircraft mass and inertia, varied rotor lag, and simplified landing-gear plane contact; no Gazebo-engine execution, MCU or real-flight measurement.')
    metrics['model_directory_relative_to_project']=(str(model_dir.relative_to(PROJECT)) if model_dir.is_relative_to(PROJECT) else None)
    metrics['model_directory']=metrics['model_directory_relative_to_project'] or str(model_dir)
    metrics['file_sha256'] = {(str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else 'selected_model/'+path.name):
                              hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in [model_dir/'policy_int8.npz', model_dir/'policy_float.npz',
                                           model_dir/'tinyswarm_policy.c', PROJECT/'policy.py', ROOT/'dynamics.py']}
    if save:
        result_dir = Path(output_dir).resolve() if output_dir is not None else PROJECT/'outputs'
        result_dir.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(result_dir/'rollout.npz', **{k:np.asarray(v) for k,v in frames.items()}, obstacles=OBSTACLES,
                            policy_inputs=np.asarray(policy_input_log), policy_outputs=np.asarray(policy_output_log))
        model_manifest = model_dir/'model_manifest.json'
        if model_manifest.exists():
            metrics.update(json.loads(model_manifest.read_text()))
        (result_dir/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=20261220)
    parser.add_argument('--perturb', action='store_true')
    parser.add_argument('--mode', choices=['int8','teacher','float','zero'], default='int8')
    parser.add_argument('--no-safety', action='store_true')
    parser.add_argument('--no-save', action='store_true')
    parser.add_argument('--output-dir', type=Path, default=PROJECT/'outputs')
    parser.add_argument('--model-dir', type=Path, default=PROJECT/'model')
    args = parser.parse_args()
    metrics = simulate(args.seed, args.perturb, args.mode, not args.no_safety, not args.no_save,
                       output_dir=args.output_dir, model_dir=args.model_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
