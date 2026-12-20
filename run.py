#!/usr/bin/env python3
"""Run the trained TinySwarm physics simulation and its Blender visualization."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def executable(name, override=None, required=True):
    env_name='TINYSWARM_'+name.upper()
    candidate=override or os.environ.get(env_name)
    if candidate:
        found=shutil.which(candidate)
        if found:return str(Path(found).resolve())
        path=Path(candidate).expanduser()
        if path.is_file():return str(path.resolve())
        if required:raise RuntimeError(f'{name} was not found at {candidate}')
        return None
    if name=='blender':
        for filename in ['blender','blender.exe']:
            path=ROOT/'.tools'/'blender-4.3.2'/filename
            if path.is_file():return str(path)
    found=shutil.which(name)
    if found:return found
    if name=='blender' and os.name=='nt':
        folder=Path(os.environ.get('ProgramFiles','C:/Program Files'))/'Blender Foundation'
        for path in sorted(folder.glob('Blender */blender.exe'),reverse=True):
            if path.is_file():return str(path)
    if required:raise RuntimeError(f'{name} is missing. Run the environment setup or supply --{name}.')
    return None


def command(argv, env=None):
    print('Running:', ' '.join(str(x) for x in argv),flush=True)
    subprocess.run([str(x) for x in argv],cwd=ROOT,env=env,check=True)


def outputs(args):
    destination=args.output_dir.expanduser().resolve()
    destination.mkdir(parents=True,exist_ok=True)
    return destination


def require_rollout(directory):
    path=directory/'rollout.npz'
    if not path.is_file():raise RuntimeError(f'No rollout at {path}. Run simulate with this output directory first.')
    return path


def model_directory(args, directory, recorded=False):
    if args.model_dir is not None:return args.model_dir.expanduser().resolve()
    metrics=directory/'metrics.json'
    if recorded and metrics.exists():
        metadata=json.loads(metrics.read_text())
        relative=metadata.get('model_directory_relative_to_project')
        if relative and (ROOT/relative).is_dir():return ROOT/relative
        value=metadata.get('model_directory')
        if value and Path(value).is_dir():return Path(value)
    return ROOT/'model'


def doctor(args):
    print('TinySwarm environment check')
    print(f'Python: {sys.version.split()[0]} ({sys.executable})')
    print('Dynamics: custom 6-DoF simulator; visualization: Blender Workbench.')
    missing=[]
    for line in (ROOT/'requirements.txt').read_text().splitlines():
        line=line.strip()
        if not line or line.startswith('#'):continue
        name,pin=line.split('==',1)
        try:installed=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:installed=None
        state='OK' if installed==pin else 'MISSING' if installed is None else 'VERSION DIFFERENCE'
        print(f'{name}: {installed or "not installed"} (pinned {pin}) [{state}]')
        if installed!=pin:missing.append(f'{name}=={pin}')
    for name in ['blender','ffmpeg','ffprobe','gcc']:
        path=executable(name,getattr(args,name,None),required=False)
        print(f'{name}: {path or "not found"}')
        if not path:
            missing.append(name)
        elif name=='blender':
            result=subprocess.run([path,'--version'],capture_output=True,text=True)
            if result.stdout:print(' ',result.stdout.splitlines()[0])
            if result.returncode or not result.stdout.startswith('Blender 4.3.2'):
                missing.append('Blender 4.3.2')
    print('GCC is needed for training export/C validation; Blender + FFmpeg are needed for video rendering.')
    print('Use scene --open to export and open, or view to reopen a saved .blend.')
    if sys.version_info[:2] != (3,12):missing.append('Python 3.12')
    if missing:
        raise RuntimeError('Full setup needs '+', '.join(missing)+'. See environment/README.md.')


def simulate(args):
    out=outputs(args)
    argv=[sys.executable,ROOT/'simulation/dynamics.py','--output-dir',out,
          '--model-dir',model_directory(args,out),'--seed',args.seed]
    if args.perturb:argv.append('--perturb')
    command(argv)
    print(f'Simulation complete: {out / "rollout.npz"}')


def validate(args):
    out=outputs(args);require_rollout(out)
    argv=[sys.executable,ROOT/'simulation/validate.py','--results',out,
          '--model-dir',model_directory(args,out,recorded=True),'--gcc',executable('gcc',args.gcc)]
    if args.skip_perturbed:argv.append('--skip-perturbed')
    command(argv)


def train(args):
    out=outputs(args)
    destination=(args.model_dir.expanduser().resolve() if args.model_dir is not None else out/'trained_model')
    executable('gcc',args.gcc)
    command([sys.executable,ROOT/'train_policy.py','--output-dir',destination,
             '--gcc',executable('gcc',args.gcc),'--epochs',args.epochs,'--samples',args.samples])
    print(f'Trained model: {destination}')
    print('Use simulate --model-dir with this directory to evaluate the new model.')


def headless_environment():
    env=os.environ.copy()
    env.setdefault('LIBGL_ALWAYS_SOFTWARE','1')
    env.setdefault('EGL_PLATFORM','surfaceless')
    return env


def desktop_environment(mode):
    """Configure only the Blender viewer process, leaving the caller's shell alone."""
    env=os.environ.copy()
    if env.get('EGL_PLATFORM')=='surfaceless':
        env.pop('EGL_PLATFORM')
    linux=sys.platform.startswith('linux')
    wsl=linux and ('microsoft' in platform.release().lower() or bool(env.get('WSL_DISTRO_NAME')))
    if mode=='software' or (mode=='auto' and wsl and env.get('DISPLAY')):
        if not linux or not env.get('DISPLAY'):
            raise RuntimeError('Software viewing requires a Linux X11 display. Open the .blend on the host.')
        env.pop('EGL_PLATFORM',None)
        env.update(WAYLAND_DISPLAY='',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='llvmpipe')
        print('Blender viewer: X11 with Mesa software rendering.',flush=True)
    elif linux and not (env.get('DISPLAY') or env.get('WAYLAND_DISPLAY')):
        raise RuntimeError('No graphical display detected. Open the .blend on the host.')
    return env


def view(args):
    destination=args.output_dir.expanduser().resolve()/'swarm_scene.blend'
    if not destination.is_file():
        raise RuntimeError(f'No scene at {destination}. Run scene with the same output directory first.')
    print(f'Saved scene: {destination}',flush=True)
    blender=executable('blender',args.blender)
    env=desktop_environment(args.viewer)
    print('Press Space over the 3D viewport to play or pause.',flush=True)
    viewer=subprocess.Popen([blender,str(destination)],cwd=ROOT,env=env)
    # Catch immediate graphics initialization failures without blocking the demo pipeline.
    try:
        code=viewer.wait(timeout=3)
    except subprocess.TimeoutExpired:
        return
    if code:
        raise RuntimeError(f'Blender exited during startup (code {code}). The scene is saved at {destination}. '
                           'On WSL, try opening it with Blender for Windows or use the render command.')


def scene(args):
    out=outputs(args);rollout=require_rollout(out)
    blender=executable('blender',args.blender)
    destination=out/'swarm_scene.blend'
    argv=[blender,'-b','-t','2','--python-exit-code','1','-P',ROOT/'simulation/blender_scene.py','--',
          '--rollout',rollout,'--mode','scene','--blend-output',destination]
    command(argv,headless_environment())
    if args.open:
        view(args)
    else:
        print(f'Open {destination} in Blender and press Space to replay the baked flight.')


def render(args):
    import numpy as np
    out=outputs(args);rollout=require_rollout(out)
    with np.load(rollout) as data:available=float(data['t'][-1])
    seconds=available if args.seconds is None else min(args.seconds,available)
    if seconds<=0:raise RuntimeError('--seconds must be positive.')
    count=int(round(seconds*30))
    if count<1:raise RuntimeError('--seconds must include at least one video frame.')
    seconds=count/30
    if min(args.width,args.height)<64 or args.width%2 or args.height%2:
        raise RuntimeError('Video dimensions must be even and at least 64 pixels.')
    blender=executable('blender',args.blender)
    ffmpeg=executable('ffmpeg',args.ffmpeg)
    ffprobe=executable('ffprobe',args.ffprobe)
    identity=hashlib.sha256(rollout.read_bytes()+
        (ROOT/'simulation/blender_scene.py').read_bytes()+
        f'{args.width}x{args.height}:{count}'.encode()).hexdigest()[:16]
    job=out/'render'/identity
    command([sys.executable,ROOT/'simulation/render_parallel.py','--rollout',rollout,
             '--output-dir',job,'--blender',blender,'--workers',args.workers,
             '--frames',count,'--width',args.width,'--height',args.height])
    video=out/'swarm_demo.mp4'
    command([sys.executable,ROOT/'simulation/finalize_video.py','--frames',job/'frames/%05d.jpg',
             '--rollout',rollout,'--output',video,'--seconds',seconds,
             '--ffmpeg',ffmpeg,'--ffprobe',ffprobe])
    print(f'Video complete: {video}')


def demo(args):
    simulate(args)
    validate(args)
    scene(args)
    render(args)


def make_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for name,description in [
        ('doctor','Check dependencies and executable paths.'),
        ('simulate','Execute the 60-second learned-controller physics mission.'),
        ('validate','Replay recorded commands in C and run a perturbed-start check.'),
        ('train','Train a new model in outputs/trained_model without changing the supplied model.'),
        ('scene','Export a self-contained animated Blender scene; optionally open it.'),
        ('view','Open an existing swarm_scene.blend without running simulation or scene export.'),
        ('render','Render the recorded state history to a captioned MP4.'),
        ('demo','Simulate, validate, export an animated scene, and render a video.')]:
        item=sub.add_parser(name,help=description,description=description)
        item.add_argument('--output-dir',type=Path,default=ROOT/'outputs')
        item.add_argument('--model-dir',type=Path,default=None)
        for executable_name in ['blender','ffmpeg','ffprobe','gcc']:
            item.add_argument('--'+executable_name,default=None,help=f'Override the {executable_name} executable path.')
        if name in ['simulate','demo']:
            item.add_argument('--seed',type=int,default=20261220)
            item.add_argument('--perturb',action='store_true')
        if name in ['validate','demo']:
            item.add_argument('--skip-perturbed',action='store_true')
        if name in ['scene','demo']:
            item.add_argument('--open',action='store_true',help='Open the saved scene in the local Blender GUI.')
        if name in ['scene','demo','view']:
            item.add_argument('--viewer',choices=['auto','native','software'],default='auto',
                              help='Auto uses software X11 on WSL with DISPLAY. Native uses your desktop settings.')
        if name in ['render','demo']:
            item.add_argument('--workers',type=int,default=2)
            item.add_argument('--seconds',type=float,default=None,help='Render the first N seconds; simulation remains the full mission.')
            item.add_argument('--width',type=int,default=1920)
            item.add_argument('--height',type=int,default=1080)
        if name=='train':
            item.add_argument('--epochs',type=int,default=160)
            item.add_argument('--samples',type=int,default=120000)
        item.set_defaults(function=globals()[name])
    return parser


def main():
    args=make_parser().parse_args()
    try:args.function(args)
    except (RuntimeError,OSError,subprocess.CalledProcessError) as error:
        print(f'ERROR: {error}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
