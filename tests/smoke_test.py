"""Bounded end-to-end check of the supplied simulation environment.

Run with the project's Python environment. It executes one nominal mission,
the existing C replay/perturbed-run validator, a baked Blender scene, and a
two-second low-resolution MP4. A one-epoch training/export smoke uses a separate
output directory and never replaces the supplied model. No hardware is tested.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def tool(name, explicit=None):
    if explicit:
        return str(Path(explicit).expanduser().resolve())
    if name == 'blender':
        for candidate in [ROOT/'.tools/blender-4.3.2/blender',
                          ROOT/'.tools/blender-4.3.2-linux-x64/blender']:
            if candidate.is_file():
                return str(candidate)
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f'{name} is unavailable; install the documented environment first.')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/qa_smoke')
    parser.add_argument('--blender')
    args = parser.parse_args()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    logs = out/'qa_logs'
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.pop('PYTHONPATH',None)
    env.pop('PYTHONHOME',None)
    for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
        env[key] = '1'
    env.setdefault('LIBGL_ALWAYS_SOFTWARE','1')
    env.setdefault('LP_NUM_THREADS','2')
    started = time.perf_counter()
    commands = []

    def execute(label, command):
        log = logs/f'{label}.log'
        begin = time.perf_counter()
        with log.open('w') as handle:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle,
                                    stderr=subprocess.STDOUT)
        seconds = time.perf_counter()-begin
        commands.append({'label':label,'returncode':result.returncode,
                         'seconds':seconds,'log':str(log.relative_to(out))})
        print(f'{label}: exit {result.returncode} ({seconds:.1f} s)', flush=True)
        if result.returncode:
            raise RuntimeError(f'{label} failed; inspect {log}')

    def launcher(label, *parts):
        execute(label,[sys.executable,str(ROOT/'run.py'),*map(str,parts)])

    launcher('help','--help')
    blender = tool('blender',args.blender or env.get('TINYSWARM_BLENDER'))
    launcher('doctor','doctor','--blender',blender)
    launcher('training_help','train','--help')
    launcher('simulate','simulate','--output-dir',out)
    launcher('validate','validate','--output-dir',out)

    import numpy as np
    expected_sha = json.loads((ROOT/'reference/validation_results.json').read_text())['checks']['rollout_sha256']
    reference_sha_match = hashlib.sha256((out/'rollout.npz').read_bytes()).hexdigest() == expected_sha
    if not reference_sha_match:
        print('Warning: trajectory checksum differs. Checking the numerical reference metrics.', flush=True)
    with np.load(out/'rollout.npz') as current:
        position = current['position'].copy()
        rotation = current['rotation'].copy()
        times = current['t'].copy()
        np.testing.assert_allclose(times, np.arange(1801)/30, atol=1e-12, rtol=0)
        assert len(times)==1801 and abs(float(times[-1])-60.0)<1e-10
        assert np.isfinite(position).all() and np.isfinite(rotation).all()
        assert current['landed'][-1].all(), 'Mission failed to land all aircraft.'
        distances = np.linalg.norm(position[:,:,None,:]-position[:,None,:,:],axis=-1)
        distances[:,np.arange(10),np.arange(10)] = np.inf
        sampled_minimum = float(distances.min())
    metrics = json.loads((out/'metrics.json').read_text())
    validation = json.loads((out/'validation_results.json').read_text())
    reference = json.loads((ROOT/'reference/metrics.json').read_text())
    metric_errors = {key:abs(metrics[key]-reference[key]) for key in (
        'min_separation_m', 'min_obstacle_surface_clearance_m', 'formation_rmse_over_time_m',
        'final_formation_rmse_m', 'wind_peak_error_m', 'max_speed_m_s')}
    assert all(delta < 1e-9 for delta in metric_errors.values()), metric_errors
    assert metrics['collision_steps']==0 and metrics['obstacle_collision_steps']==0
    assert sampled_minimum > 2*metrics['drone_radius_m']
    assert validation['checks']['c_python_int8_exact']
    assert validation['checks']['recorded_physical_action_exact']
    assert validation['checks']['actual_logged_controller_inputs']==15010

    launcher('scene','scene','--output-dir',out,'--blender',blender)
    scene = out/'swarm_scene.blend'
    if not scene.is_file():
        raise RuntimeError('The scene command did not create swarm_scene.blend.')
    inspector = out/'qa_inspect_scene.py'
    inspector.write_text('''import bpy,json,sys,numpy as np
from pathlib import Path
argv=sys.argv[sys.argv.index('--')+1:]
rollout,report=map(Path,argv)
with np.load(rollout) as data:
    positions=data['position']; rotations=data['rotation']
scene=bpy.context.scene
assert (scene.frame_start,scene.frame_end,scene.render.fps)==(1,1800,30)
bodies=[bpy.data.objects[f'Quadrotor_{i:02d}'] for i in range(1,11)]
props=[o for o in bpy.data.objects if o.name.startswith('Rotor_')]
assert len(props)==40
assert all(o.animation_data and o.animation_data.action for o in bodies+props)
pos_error=0.;rot_error=0.
for frame in [1,900,1800]:
    scene.frame_set(frame)
    for j,o in enumerate(bodies):
        pos_error=max(pos_error,float(np.max(np.abs(np.asarray(o.location)-positions[frame-1,j]))))
        rot_error=max(rot_error,float(np.max(np.abs(np.asarray(o.rotation_quaternion.to_matrix())-rotations[frame-1,j]))))
assert pos_error<1e-5 and rot_error<1e-5
scene.frame_set(60); early=np.array([o.rotation_euler.z for o in props])
scene.frame_set(120); moving=np.array([o.rotation_euler.z for o in props])
scene.frame_set(1770); stopped=np.array([o.rotation_euler.z for o in props])
scene.frame_set(1800); final=np.array([o.rotation_euler.z for o in props])
assert np.max(np.abs(moving-early))>1e-3
assert np.max(np.abs(final-stopped))<1e-5
linear=all(k.interpolation=='LINEAR' for o in bodies+props for f in o.animation_data.action.fcurves for k in f.keyframe_points)
assert linear
report.write_text(json.dumps({'frame_start':scene.frame_start,'frame_end':scene.frame_end,
 'fps':scene.render.fps,'bodies':len(bodies),'propellers':len(props),'position_error_m':pos_error,
 'rotation_matrix_error':rot_error,'linear_keyframes':linear,'propellers_stop_after_landing':True},indent=2)+'\\n')
''')
    execute('inspect_scene',[blender,'-b',str(scene),'-t','2','--python-exit-code','1','-P',str(inspector),'--',
                             str(out/'rollout.npz'),str(out/'qa_scene_check.json')])
    launcher('render','render','--output-dir',out,'--seconds','2','--width','640',
             '--height','360','--workers','1','--blender',blender)
    videos = list(out.glob('*.mp4'))
    if len(videos)!=1:
        raise RuntimeError(f'Expected one smoke-test MP4, found {len(videos)}.')
    video = videos[0]
    probe = subprocess.run([tool('ffprobe'),'-v','error','-select_streams','v:0',
                            '-show_entries','stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames:format=duration',
                            '-of','json',str(video)],capture_output=True,text=True,check=True)
    info = json.loads(probe.stdout); stream=info['streams'][0]
    assert (stream['codec_name'],stream['width'],stream['height'],stream['pix_fmt'])==('h264',640,360,'yuv420p')
    assert stream['nb_frames']=='60' and stream['r_frame_rate']=='30/1'
    assert abs(float(info['format']['duration'])-2.0)<.001
    execute('decode_video',[tool('ffmpeg'),'-hide_banner','-loglevel','error','-i',str(video),'-f','null','-'])

    # A small training/export run checks the output path and C export, not flight
    # quality. The supplied, fully trained model must remain unchanged.
    preserved = {path:hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in (ROOT/'model').iterdir()
                 if path.suffix in {'.npz','.json','.c','.h'}}
    launcher('train_small','train','--output-dir',out,'--epochs','1','--samples','1000')
    tiny_manifest = json.loads((out/'trained_model/model_manifest.json').read_text())
    assert tiny_manifest['epochs']==1 and tiny_manifest['training_samples']==1000
    assert tiny_manifest['c_python_exact_match']
    assert all(hashlib.sha256(path.read_bytes()).hexdigest()==digest
               for path,digest in preserved.items()), 'Training modified the supplied model.'

    packages = {name:importlib.metadata.version(name) for name in
                ['numpy','scipy','scikit-learn','Pillow','joblib','threadpoolctl']}
    report = {
        'status':'passed','python':sys.version,'isolated_venv':sys.prefix!=sys.base_prefix,
        'python_packages':packages,'elapsed_seconds':time.perf_counter()-started,
        'reference_rollout_sha256_match':reference_sha_match,
        'reference_metric_absolute_errors':metric_errors,
        'simulated_collision_steps':metrics['collision_steps'],
        'simulated_obstacle_collision_steps':metrics['obstacle_collision_steps'],
        'landed_aircraft':metrics['landed_aircraft'],
        'c_replayed_agent_evaluations':validation['checks']['actual_logged_controller_inputs'],
        'training_io_smoke':{'epochs':tiny_manifest['epochs'],
                             'samples':tiny_manifest['training_samples'],
                             'exported_c_exact':tiny_manifest['c_python_exact_match'],
                             'supplied_model_unchanged':True},
        'baked_scene':json.loads((out/'qa_scene_check.json').read_text()),
        'video':info,'commands':commands,
        'scope':'Native Linux end-to-end test. Docker build, WSL2 host integration, Windows GUI and real flight are not tested here.'
    }
    (out/'qa_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'PASS: {out/"qa_result.json"}',flush=True)


if __name__=='__main__':
    main()
