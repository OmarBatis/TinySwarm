"""Render disjoint frame ranges with Blender, retaining logs and provenance."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rollout', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--blender', default=os.environ.get('TINYSWARM_BLENDER', 'blender'))
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--frames', type=int, default=1800)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=1080)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 16 or args.frames < 1:
        parser.error('Use 1–16 workers and a positive frame count.')
    if min(args.width,args.height)<64 or args.width%2 or args.height%2:
        parser.error('Resolution must be even and at least 64 pixels per dimension.')
    rollout = args.rollout.resolve()
    destination = args.output_dir.resolve()
    script = ROOT/'blender_scene.py'
    identity = {'rollout_sha256':hashlib.sha256(rollout.read_bytes()).hexdigest(),
                'renderer_sha256':hashlib.sha256(script.read_bytes()).hexdigest(),
                'width':args.width,'height':args.height,'frames':args.frames,'fps':30}
    destination.mkdir(parents=True,exist_ok=True)
    manifest = destination/'render_manifest.json'
    frames = destination/'frames'
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        parser.error('This render directory belongs to different data/settings. Use another output directory.')
    if not manifest.exists() and frames.exists() and any(frames.iterdir()):
        parser.error('Existing frames have no provenance manifest. Use an empty output directory.')
    manifest.write_text(json.dumps(identity,indent=2)+'\n')
    frames.mkdir(exist_ok=True)
    workers = min(args.workers,args.frames)
    threads = max(1,min(4,(os.cpu_count() or 2)//workers))
    chunk = math.ceil(args.frames/workers)
    processes = []
    started = time.monotonic()
    try:
        for worker in range(workers):
            begin,end=worker*chunk,min((worker+1)*chunk,args.frames)
            if begin>=end:
                continue
            env=os.environ.copy()
            env.setdefault('LIBGL_ALWAYS_SOFTWARE','1')
            env.setdefault('EGL_PLATFORM','surfaceless')
            env['LP_NUM_THREADS']=str(threads)
            env['OMP_NUM_THREADS']=str(threads)
            command=[args.blender,'-b','-t',str(threads),'--python-exit-code','1','-P',str(script),'--',
                     '--mode','frames','--rollout',str(rollout),'--output',str(frames),
                     '--start',str(begin),'--end',str(end),
                     '--width',str(args.width),'--height',str(args.height)]
            log=(destination/f'worker_{worker}.log').open('w',encoding='utf-8')
            processes.append((subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT),log))
        while True:
            codes=[process.poll() for process,_ in processes]
            state={'elapsed_s':round(time.monotonic()-started,1),
                   'frames':len(list(frames.glob('[0-9][0-9][0-9][0-9][0-9].jpg'))),
                   'total_frames':args.frames,'worker_exit_codes':codes}
            (destination/'progress.json').write_text(json.dumps(state,indent=2)+'\n')
            print(json.dumps(state),flush=True)
            failed=[code for code in codes if code not in (None,0)]
            if failed:
                raise RuntimeError(f'Blender worker failed; see logs in {destination}')
            if all(code is not None for code in codes):
                break
            time.sleep(5)
        missing=[f'{i:05d}.jpg' for i in range(args.frames) if not (frames/f'{i:05d}.jpg').is_file()]
        if missing:
            raise RuntimeError(f'Missing {len(missing)} frames after rendering.')
        print(f'Rendered {args.frames} frames into {frames}',flush=True)
    finally:
        for process,log in processes:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait()
            log.close()


if __name__ == '__main__':
    main()
