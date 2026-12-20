# Publish a tested copy

Run these commands from the extracted directory containing `run.py`, `model/` and `.gitignore`. Use the instructions for a new repository only. If you cloned an existing repository, check `git remote -v` before changing its remotes.

## Check the project locally

Run `bash start.sh` after installation. Review `outputs/metrics.json` and `outputs/validation_results.json`. The optional integration test is `python tests/smoke_test.py` with the project environment activated.

## Prepare the first commit

```bash
git init -b main
git add .
git status --short
git diff --cached --stat
git diff --cached --check
```

The model, C code and reference reports belong in the commit. The downloaded applications, virtual environment, personal settings, compiled shared libraries, videos and generated `outputs/` directory should stay local. Check the staged list before continuing.

```bash
git commit -m "Add TinySwarm simulation, INT8 controller and Blender replay"
```

## Connect an empty GitHub repository

Create an [empty repository on GitHub](https://github.com/new) under the intended account. Choose its visibility. Leave the README, .gitignore and license options unchecked for the initial push. Copy the HTTPS or SSH URL shown by GitHub. Use an authenticated Git client.

```bash
read -r -p "Paste the empty repository URL and press Enter > " repo_url
git remote add origin "$repo_url"
git remote -v
git push -u origin main
```

Verify the README preview, the files in `model/` and the reports in `reference/` on GitHub. No license has been selected for this project. Choose one if you intend to grant reuse rights.
