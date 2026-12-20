"""Encode the 3D simulation frames with restrained, factual annotations.

No flight trajectory is generated here. The renderer supplies images of the
recorded physics states. All phase boundaries and durations come from the log.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import shutil
import numpy as np

HERE = Path(__file__).resolve().parent


def ass_time(seconds):
    cs = int(round(float(seconds)*100))
    hours, cs = divmod(cs, 360000)
    minutes, cs = divmod(cs, 6000)
    secs, cs = divmod(cs, 100)
    return f'{hours}:{minutes:02d}:{secs:02d}.{cs:02d}'


def make_captions(rollout, destination):
    with np.load(rollout) as data:
        times = data['t']
        stages = data['stage']
        duration = float(times[-1])
        count = data['position'].shape[1]
    header = '''[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,DejaVu Sans,27,&H0027292B,&H0027292B,&HAAFFFFFF,&HFF000000,0,0,0,0,100,100,0,0,1,1,0,7,32,32,26,1
Style: Detail,DejaVu Sans,20,&H00545A60,&H00545A60,&HAAFFFFFF,&HFF000000,0,0,0,0,100,100,0,0,1,1,0,7,32,32,62,1
Style: Clock,DejaVu Sans Mono,23,&H00393E42,&H00393E42,&HAAFFFFFF,&HFF000000,0,0,0,0,100,100,0,0,1,1,0,9,32,32,28,1
Style: Phase,DejaVu Sans,25,&H0027292B,&H0027292B,&H99FFFFFF,&HFF000000,0,0,0,0,100,100,0,0,1,1,0,1,32,32,28,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    events = []
    def event(start, end, style, content):
        events.append(f'Dialogue: 0,{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{content}')
    event(0, duration, 'Title', 'Drone swarm simulation')
    event(0, duration, 'Detail', f'{count} quadrotors  |  Shared INT8 controller')
    labels = {'TAKEOFF':'Takeoff', 'V FORMATION':'V formation',
              'OBSTACLE PASSAGE':'Obstacle passage', 'RING FORMATION':'Ring formation',
              'GRID FORMATION':'Grid formation', 'WIND RECOVERY':'Formation recovery',
              'LANDING':'Landing'}
    changes = np.r_[0, np.nonzero(stages[1:] != stages[:-1])[0]+1, len(times)-1]
    for left, right in zip(changes[:-1], changes[1:]):
        start, end = float(times[left]), float(times[right])
        stage = str(stages[left])
        if end <= start:
            continue
        if stage == 'WIND RECOVERY':
            event(start, 46.5, 'Phase', 'Formation hold')
            event(46.5, 48.5, 'Phase', 'Wind gust')
            event(48.5, end, 'Phase', 'Formation recovery')
        else:
            event(start, end, 'Phase', labels.get(stage, stage.capitalize()))
    for tenth in range(int(round(duration*10))):
        start = tenth/10
        event(start, min(duration, start+.1), 'Clock', f't = {start:04.1f} s')
    destination.write_text(header+'\n'.join(events)+'\n')
    return duration


def main():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--frames', help='FFmpeg pattern, such as frames/frame_%%05d.jpg')
    source.add_argument('--video', help='An already encoded clean intermediate')
    parser.add_argument('--start-number', type=int, default=0)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--rollout', default=str(HERE.parent/'reference'/'rollout.npz'))
    parser.add_argument('--output', default=str(HERE.parent/'outputs'/'swarm_demo.mp4'))
    parser.add_argument('--seconds', type=float, default=None)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--ffprobe', default='ffprobe')
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    subtitle = out.parent/'simulation_labels.ass'
    duration = make_captions(args.rollout, subtitle)
    if args.seconds is not None:
        if args.seconds <= 0:
            parser.error('--seconds must be positive')
        duration = min(duration, args.seconds)
    command = [args.ffmpeg,'-hide_banner','-loglevel','warning','-y']
    if args.frames:
        command += ['-framerate',str(args.fps),'-start_number',str(args.start_number),'-i',str(Path(args.frames).resolve())]
    else:
        command += ['-i',str(Path(args.video).resolve())]
    # Stage only the ASS file under an ASCII basename. FFmpeg's filter parser
    # never sees a drive-letter colon, apostrophe, comma or space-containing path.
    command += ['-vf','ass=captions.ass,scale=in_range=pc:out_range=tv,format=yuv420p', '-t',str(duration),'-r',str(args.fps),'-an',
                '-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p',
                '-color_range','tv','-movflags','+faststart',str(out)]
    with tempfile.TemporaryDirectory(prefix='tinyswarm-captions-') as temp:
        shutil.copyfile(subtitle, Path(temp)/'captions.ass')
        subprocess.run(command, cwd=temp, check=True)
    probe = subprocess.run([args.ffprobe,'-v','error','-select_streams','v:0',
                            '-show_entries','stream=codec_name,profile,width,height,pix_fmt,r_frame_rate,nb_frames:format=duration,size',
                            '-of','json',str(out)],capture_output=True,text=True,check=True)
    info = json.loads(probe.stdout)
    (out.parent/'video_metadata.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))


if __name__ == '__main__':
    main()
