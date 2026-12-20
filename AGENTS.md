# Installing Live Picker

Use the [README](README.md) for personal use and [SERVER.md](SERVER.md) for a shared workstation. Read [SECURITY.md](SECURITY.md) before exposing a listener. Keep machine-specific settings outside this repository.

## Before installation

- Confirm the intended host, personal or shared use, and CryoSPARC or RELION. Check the operating system, Python version, available disk space, free port and existing services. Preserve running jobs, user data, environments and the previous launcher.
- Use Linux or native Apple silicon macOS with Python 3.11 or 3.12 and `venv`. If necessary, put a suitable interpreter first on PATH. Run as an unprivileged user. For a shared service use a dedicated account. Never install into CryoSPARC's own Python environment.
- For a fresh-install test, use an empty private home directory. The launcher stores environments, verified weights and data under `~/.local/share/live-picker`. Changing only `--root` still reuses the environment and weights. Keep the same home on restart.
- For GPU use, inspect configured devices and current workloads. Match CryoSPARC GPU resource slots to physical cards by PCI address before setting `CUDA_VISIBLE_DEVICES` with approved GPU UUIDs. CUDA, CryoSPARC and `nvidia-smi` indices can differ. Exclude display cards. Leave other workloads alone.

## Install and launch

1. Use `python3 source/portable_picker.py` from the repository, or download the launcher and `SHA256SUMS` from the same [GitHub release](https://github.com/olibclarke/live-picker/releases). Check the launcher's SHA-256 before running it. Keep the first setup online for dependencies and both YOLO checkpoints.
2. Follow the documented command for the chosen mode. Keep `--setup` on subsequent launches. Add `--device cuda` for an NVIDIA GPU. Local files and personal RELION projects on Apple silicon select Metal automatically when supported. Preserve explicit device choices. A quiet dependency install can take several minutes.
3. Personal mode stays on loopback. For shared use, verify the CryoSPARC 5.1.x API address, browser URL, approved network ranges and service account. Use HTTPS with a trusted certificate. Use direct lab HTTP only on an explicitly trusted network with the operator's agreement. A 403 calls for checking the client address and allowlist. Never silently broaden access.
4. Have users enter credentials in their browser or terminal. Never collect passwords, print tokens, or copy account files into a checkout. Enable shared RELION access or self-registration only when requested. Every signed-in user can read the shared RELION folder.

## Verify and hand off

- Verify both weight checks and the startup URL. For shared mode test the sign-in page from an allowed client, the 403 from an excluded client, the license and **Download source**. Check sign-in and **New sample** with an authorized user. With two test accounts verify sample isolation. Report any untested steps.
- Check a small training update and held-out inference before production. A CUDA import alone cannot verify convolution support. Test a small image limit. Confirm the chosen GPUs and output count. Only publish to CryoSPARC or create RELION jobs when authorized.
- Record the version, command, service owner, data location, access scope, URL and restart instructions for the operator. Check that the service survives logout before promising persistent availability. For upgrades, wait for idle, back up the private data, retain the previous launcher and repeat the checks.
- For code changes use the tests and release checks in [CONTRIBUTING.md](CONTRIBUTING.md). Keep the source offer, explicit file manifest and license intact.
