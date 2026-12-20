"""Check the recorded mission, replay C inference, and test a perturbed start."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import ctypes
import hashlib
import subprocess
import json
import argparse
import numpy as np

import dynamics as sim
from policy import Int8Policy, ACCEL_LIMITS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=sim.PROJECT/'outputs')
    parser.add_argument('--gcc', default='gcc')
    parser.add_argument('--model-dir', type=Path, default=sim.PROJECT/'model')
    parser.add_argument('--skip-perturbed', action='store_true', help='Only check the saved mission and replay its actions.')
    args = parser.parse_args()
    results = args.results.resolve()
    model_dir=args.model_dir.resolve()
    metrics = json.loads((results/'metrics.json').read_text())
    if metrics['policy_mode'] != 'int8':
        raise SystemExit('C replay requires an INT8 simulation.')
    if metrics['collision_steps'] or metrics['obstacle_collision_steps']:
        raise SystemExit('The recorded mission contains a sampled overlap. Inspect metrics.json.')
    model_hash = hashlib.sha256((model_dir/'policy_int8.npz').read_bytes()).hexdigest()
    saved_hashes = [v for k,v in metrics['file_sha256'].items() if Path(k).name == 'policy_int8.npz']
    if saved_hashes != [model_hash]:
        raise SystemExit('The selected INT8 weights differ from the recorded mission.')
    with np.load(results/'rollout.npz') as data:
        features = data['policy_inputs'].reshape(-1,12)
        recorded = data['policy_outputs'].reshape(-1,3)
        positions = data['position'].copy()
        rotations = data['rotation'].copy()
        landed = data['landed'].copy()
        times = data['t'].copy()
    if not all(np.isfinite(x).all() for x in (positions, rotations, features, recorded, times)):
        raise SystemExit('Non-finite state or action in the recorded mission.')
    if (positions.shape != (sim.VIDEO_HZ*int(sim.DURATION)+1,sim.N,3)
            or not np.isclose(times[-1],sim.DURATION) or len(features)!=metrics['agent_decisions']
            or len(features)!=(int(sim.DURATION*sim.POLICY_HZ)+1)*sim.N):
        raise SystemExit('The recorded mission is incomplete.')
    if not landed[-1].all() or not np.allclose(positions[-1,:,2],sim.GEAR_HEIGHT,atol=1e-6):
        raise SystemExit('One or more aircraft did not land at the expected height.')
    policy = Int8Policy(model_dir/'policy_int8.npz')
    vectors = np.ascontiguousarray(policy.quantize_input(features))
    expected = policy.infer_int8(vectors)
    library = results/'validation_policy.so'
    subprocess.run([args.gcc,'-std=c99','-O3','-fPIC','-shared',
                    str(model_dir/'tinyswarm_policy.c'),'-o',str(library)],
                    check=True)
    lib = ctypes.CDLL(str(library))
    ptr = ctypes.POINTER(ctypes.c_int8)
    lib.tinyswarm_infer.argtypes=[ptr,ptr]
    lib.tinyswarm_infer.restype=None
    actual=np.zeros_like(expected)
    for x,y in zip(vectors,actual):
        lib.tinyswarm_infer(x.ctypes.data_as(ptr),y.ctypes.data_as(ptr))
    physical = actual.astype(np.float64)*policy.output_scale*ACCEL_LIMITS
    replay_exact = np.array_equal(physical,recorded)
    integer_exact = np.array_equal(actual,expected)
    if not (replay_exact and integer_exact):
        raise SystemExit('C replay and the Python mission disagree. Check the selected model directory.')
    checks = {
        'actual_logged_controller_inputs':len(vectors),
        'c_python_int8_exact':bool(integer_exact),
        'recorded_physical_action_exact':bool(replay_exact),
        'maximum_action_replay_error_m_s2':float(np.max(np.abs(physical-recorded))),
        'all_positions_finite':bool(np.isfinite(positions).all()),
        'all_rotations_finite':bool(np.isfinite(rotations).all()),
        'rotation_determinant_min':float(np.linalg.det(rotations).min()),
        'rotation_determinant_max':float(np.linalg.det(rotations).max()),
        'all_ten_landed':bool(landed[-1].all()),
        'touchdown_times_s':[float(times[np.where(landed[:,i])[0][0]]) for i in range(sim.N)],
        'final_body_height_m':positions[-1,:,2].tolist(),
        'expected_gear_height_m':sim.GEAR_HEIGHT,
        'rollout_sha256':hashlib.sha256((results/'rollout.npz').read_bytes()).hexdigest(),
        'model_sha256':model_hash,
    }
    perturbed = sim.simulate(seed=2027,perturb=True,save=False,model_dir=model_dir) if not args.skip_perturbed else None
    if perturbed is not None:
        if (perturbed['collision_steps'] or perturbed['obstacle_collision_steps']
                or perturbed['landed_aircraft']!=sim.N):
            raise SystemExit('The perturbed mission failed its clearance or landing check.')
    result={
        'checks':checks,
        'perturbed_start_seed_2027':perturbed,
        'scope':'Recorded INT8 mission and C replay.' + (' Additional perturbed start with seed 2027.' if perturbed else ''),
        'physical_variation':'Fixed independent +/-3% masses and +/-8% rotor time constants. Per-aircraft mass/inertia are known to the local controller.',
        'landing_contact':'Simple unilateral landing-gear plane contact with damped horizontal velocity; motors shut down after touchdown. Ground contact is expected and not counted as aircraft/obstacle overlap.',
    }
    (results/'validation_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'checks':checks,'perturbed_summary':{key:perturbed[key] for key in [
        'min_separation_m','min_obstacle_surface_clearance_m','collision_steps','obstacle_collision_steps',
        'formation_rmse_over_time_m','final_formation_rmse_m','landed_aircraft']} if perturbed else None},indent=2))


if __name__=='__main__':
    main()
