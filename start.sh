#!/usr/bin/env bash
# Simulate, validate and export. Use --headless to keep the viewer closed.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
unset PYTHONPATH PYTHONHOME
show=1
reuse=""
while (( $# )); do
  case "$1" in
    --headless) show=0 ;;
    --reuse)
      if [[ $# -lt 2 ]]; then echo 'Supply the path of a previous TinySwarm setup.' >&2; exit 2; fi
      reuse="$(cd -- "$2" && pwd)"
      shift ;;
    -h|--help)
      echo 'Usage: bash start.sh [--headless] [--reuse /path/to/previous/TinySwarm]'
      echo 'Run the included policy, validate both missions and export the 3D replay.'
      exit 0 ;;
    *) echo "Unknown option: $1. Run bash start.sh --help." >&2; exit 2 ;;
  esac
  shift
done
if [[ -n "$reuse" ]]; then
  py="$reuse/.venv/bin/python"
  export TINYSWARM_BLENDER="$reuse/.tools/blender-4.3.2/blender"
  if [[ ! -x "$py" || ! -x "$TINYSWARM_BLENDER" ]]; then
    echo "Could not find the Python and Blender installation under $reuse." >&2
    echo 'For a fresh install, run bash environment/setup_ubuntu.sh and then bash start.sh.' >&2
    exit 1
  fi
elif [[ -x .venv/bin/python ]]; then
  py="$PWD/.venv/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  py="$VIRTUAL_ENV/bin/python"
else
  echo 'Run bash environment/setup_ubuntu.sh once, then bash start.sh.' >&2
  exit 1
fi
mkdir -p outputs
"$py" -I run.py doctor
echo '[1/3] Simulating 60 seconds of flight with ten quadrotors...'
"$py" -I run.py simulate >outputs/simulation.log
echo '[2/3] Checking the logged actions in C and running the perturbed mission...'
"$py" -I run.py validate >outputs/validation.log
"$py" -I - <<'PY'
import json
from pathlib import Path
m = json.loads(Path('outputs/metrics.json').read_text())
v = json.loads(Path('outputs/validation_results.json').read_text())
print("Recorded run: {landed_aircraft}/{num_drones} landed, minimum centre spacing {min_separation_m:.3f} m, minimum obstacle gap {min_obstacle_surface_clearance_m:.3f} m.".format(**m))
print(f"C replay matched {v['checks']['actual_logged_controller_inputs']:,} evaluations. Both missions passed the sampled clearance checks.")
PY
echo '[3/3] Exporting the recorded flight to outputs/swarm_scene.blend...'
"$py" -I run.py scene
if (( show )) && [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]]; then
  "$py" -I run.py view
else
  echo "Open $PWD/outputs/swarm_scene.blend in Blender 4.3.2 to replay the flight."
fi
