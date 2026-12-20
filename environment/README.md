# Environment setup

## Ubuntu 22.04 or 24.04 on x86-64

Use the Linux filesystem for the project when running under WSL2. Run the installer from the project root as your normal user. The installer uses `sudo` for system packages and needs internet access. Invoke it with Bash in its own process.

```bash
bash environment/setup_ubuntu.sh && bash start.sh
```

Ubuntu 22.04 uses an isolated bootstrap environment with uv to install Python 3.12.16 under `.tools/`. Ubuntu 24.04 uses its distribution Python 3.12. Both create `.venv/`, install the six pinned packages, check their dependencies and install Blender 4.3.2 under `.tools/blender-4.3.2/`. The installer verifies the roughly 369 MB Blender download against its pinned SHA-256 digest before extracting. System packages include GCC, FFmpeg, fonts and graphics libraries.

The installer and launcher clear inherited `PYTHONPATH` and `PYTHONHOME` for their own processes. This keeps packages from a sourced ROS workspace out of the simulation. For manual commands, use a dedicated terminal and run the following from the repository root.

```bash
unset PYTHONPATH PYTHONHOME
source .venv/bin/activate
python -I -m pip check
python run.py doctor
```

If setup stops, read the first error before activating the environment. A missing `.venv/bin/activate` means the environment has not been built in this directory. If a previous Python version occupies `.venv/`, rename that directory to a backup and rerun setup. Keep virtual environments at their original installation paths.

## Reuse an existing installation

If an older project already has a working `.venv/` and `.tools/blender-4.3.2/`, run the following in the new directory. Replace the example path with the existing project root.

```bash
bash start.sh --reuse "$HOME/TinySwarm"
```

Only Python, its packages and Blender come from the older installation. The new folder supplies the code, trained model and local outputs. This option leaves the older project in place. For individual commands in the new folder, use the following shell settings.

```bash
unset PYTHONPATH PYTHONHOME
source "$HOME/TinySwarm/.venv/bin/activate"
export TINYSWARM_BLENDER="$HOME/TinySwarm/.tools/blender-4.3.2/blender"
python run.py doctor
```

## Playback on WSL2

If WSL exposes an X11 display, the launcher automatically uses X11 and Mesa software rendering for the interactive Blender process. This avoids a known failure mode where the scene is saved successfully but the viewer reports `EGL_BAD_MATCH`. Playback speed depends on the CPU.

After activating the environment, use `python run.py view --viewer software` to request that mode explicitly, or `python run.py view --viewer native` to try the desktop defaults. Both open the existing scene. To export without opening a window, use `bash start.sh --headless`. Add `--reuse "$HOME/TinySwarm"` if needed.

If the GUI still closes, run `explorer.exe outputs` from WSL. Open `swarm_scene.blend` with Blender for Windows, or render the MP4 from Linux. A saved scene can be replayed without running the simulation again.

## Headless Docker alternative

The Compose configuration targets Linux AMD64. It mounts the project's `outputs/` folder. Start with Docker and the Compose plugin installed, then run the following commands from the project root.

```bash
mkdir -p outputs
export TINYSWARM_UID="$(id -u)" TINYSWARM_GID="$(id -g)"
docker compose build
docker compose run --rm tinyswarm doctor
docker compose run --rm tinyswarm simulate
docker compose run --rm tinyswarm validate
docker compose run --rm tinyswarm scene
docker compose run --rm tinyswarm render --seconds 3 --width 960 --height 540 --workers 1
```

Open `outputs/swarm_scene.blend` on the host. The image includes a copy of the code and model, so rebuild after editing those files. New trained weights live under the mounted `outputs/` directory.
