#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 Live Picker contributors. No warranty.
# Use --source source.zip for the editable release and --license for the terms.
"""Start Live Picker on macOS or Linux with python3 live_picker.py --setup.

Uses a private Python environment and verified YOLO models. Start with
--relion DIR for a personal RELION project or use your CryoSPARC v5 account.
"""
import argparse
import base64
from contextlib import contextmanager
from getpass import GetPassWarning, getpass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
import warnings
import zipfile


# The distribution builder inserts the exact same files as the editable tree.
PAYLOAD = None


def cs_version(value):
    match = re.fullmatch(r"v?(5\.\d{1,2})(?:\.\d+)?", value)
    if not match:
        raise argparse.ArgumentTypeError("Use the server's CryoSPARC v5 version, for example 5.1")
    return match[1]


def setup_environment(data, version, *, lab_http=False):
    """Bootstrap once per Python and server minor. No install into the caller's Python."""
    if sys.version_info[:2] not in ((3,11), (3,12)):
        python = shutil.which("python3.11") or shutil.which("python3.12")
        if not python or Path(python).resolve() == Path(sys.executable).resolve():
            raise ValueError("Install Python 3.11 or 3.12 with venv, then repeat the setup command.")
        os.execv(python, [python, "-I", *sys.argv])
    flavor = f"cs{version}" if version else "relion"
    env = data/"envs"/f"py3{sys.version_info.minor}-{flavor}"
    if Path(sys.prefix).resolve() == env.resolve():
        return
    env.mkdir(mode=0o700, parents=True, exist_ok=True)
    if env.is_symlink() or env.stat().st_uid != os.getuid() or env.stat().st_mode & 0o077:
        raise ValueError(f"Use a private, user-owned environment directory at {env}")
    python = str(env/"bin"/"python")
    requirements = ["numpy>=1.26,<3", "Pillow>=10", "torch>=2.3", "torchvision", "scipy>=1.11",
                    "mrcfile>=1.5,<2", "ultralytics==8.3.228"]
    if version:
        requirements.append(f"cryosparc-tools~={version}.0")
    if lab_http:
        requirements.append("PyNaCl>=1.6,<2")
    marker = env/".picker-requirements"
    expected = "\n".join(requirements)
    if not (Path(python).is_file() and marker.is_file() and marker.read_text() == expected):
        print(f"Setting up Live Picker ({flavor}) in {env}", flush=True)
        packages = "PyTorch, Ultralytics and the CryoSPARC client" if version else "PyTorch and Ultralytics"
        print(f"Installing {packages}. This may take several minutes.", flush=True)
        try:
            subprocess.run([sys.executable, "-I", "-m", "venv", str(env)], check=True)
            subprocess.run([python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
                            "install", "--quiet", *requirements], check=True)
            subprocess.run([python, "-I", "-m", "pip", "--disable-pip-version-check", "check"], check=True)
        except subprocess.CalledProcessError:
            raise ValueError("Installation failed. Check Python venv, network access, disk space "
                             "and the server version, then repeat --setup.") from None
        marker.write_text(expected)
    os.execv(python, [python, "-I", *sys.argv])


def prepare_model(label, engine):
    try:
        path = engine.prepare_weights()
    except URLError as exc:
        if isinstance(exc, HTTPError) and exc.code < 500:
            raise
        print(f"{label} download interrupted. Retrying once…", flush=True)
        time.sleep(2)
        path = engine.prepare_weights()
    print(f"{label} weights verified at {path}", flush=True)


@contextmanager
def application():
    if PAYLOAD is None:
        yield Path(__file__).resolve().parent
        return
    digest, encoded = PAYLOAD
    data = base64.b64decode(encoded, validate=True)
    if sha256(data).hexdigest() != digest:
        raise ValueError("Damaged picker archive")
    with TemporaryDirectory(prefix="live-picker-") as tmp, zipfile.ZipFile(io.BytesIO(data)) as archive:
        root = Path(tmp)
        for item in archive.infolist():
            if not re.fullmatch(r"live-picker/(?:source/[a-z0-9_]+\.(?:py|html)|source/tweetnacl\.js|tests/test_[a-z0-9_]+\.py|"
                                r"source/login_(?:ryr1|stomatin|vault)\.webp|"
                                r"docs/screenshots/(?:ryr1|hemoglobin|filaments)\.webp|"
                                r"[A-Z_]+\.md|CITATION\.cff|LICENSE|requirements(?:-encoders)?\.txt|"
                                r"\.gitignore|\.github/workflows/test\.yml)", item.filename):
                raise ValueError("Unexpected picker filename")
            destination = root/item.filename
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with destination.open("xb") as out:
                out.write(archive.read(item))
        yield root/"live-picker"/"source"


def configure(path):
    if path.exists():
        raise ValueError("Configuration exists. Choose a new path with --instance-info.")
    if not sys.stdin.isatty():
        raise ValueError("Use --configure in an interactive terminal.")
    host = input("CryoSPARC host name (without scheme or port): ").strip()
    port = input("Base port [39000]: ").strip() or "39000"
    if not host or any(c in host for c in "/@ :") or not port.isdecimal() or not 1<=int(port)<=65535:
        raise ValueError("Invalid host or port")
    with warnings.catch_warnings():
        # Never let a terminal that cannot disable echo fall back to visible input.
        warnings.simplefilter("error", GetPassWarning)
        try:
            settings = dict(host=host, base_port=int(port), email=input("Email: ").strip(),
                            license=getpass("License ID: ").strip(), password=getpass("Password: "))
        except GetPassWarning:
            raise ValueError("This terminal cannot hide credentials. Use a private terminal.") from None
    if not all(settings.values()):
        raise ValueError("Missing connection setting")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        json.dump(settings, stream)
    print("Created private connection settings. No connection was made.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--configure", action="store_true", help="Legacy setup using a plaintext settings file")
    mode.add_argument("--check", action="store_true", help="Check local imports and settings without connecting")
    mode.add_argument("--test-connection", action="store_true", help="Verify CryoSPARC access and exit without opening a project")
    mode.add_argument("--source", type=Path, metavar="ZIP", help="Save the complete AGPL source archive without installing anything")
    mode.add_argument("--license", action="store_true", help="Show the GNU AGPL v3 license and exit")
    mode.add_argument("--nginx-config", action="store_true", help="Print an HTTPS configuration for a lab server and exit")
    mode.add_argument("--caddy-config", action="store_true", help="Print a Caddy site with automatic HTTPS and exit")
    mode.add_argument("--prepare-yolo", action="store_true",
                      help="Prepare and verify the particle and filament YOLO checkpoints, then exit")
    parser.add_argument("--offline", action="store_true", help="Disable CryoSPARC")
    bridge = parser.add_mutually_exclusive_group()
    bridge.add_argument("--relion", type=Path, metavar="DIR",
                        help="Personal RELION picker for a project or projects folder, no CryoSPARC login")
    bridge.add_argument("--relion-root", type=Path, metavar="DIR",
                        help="Add a RELION project chooser. Shared servers allow read-only access for all signed-in users.")
    server = parser.add_argument_group("Shared workstation")
    server.add_argument("--server", action="store_true", help="Serve per-account pickers (default transport is HTTPS)")
    server.add_argument("--relion-accounts", choices=("login","register"),
                        help="Enable separate RELION-only accounts for --server --relion-root. Choose register for self-service signup or login for existing accounts only.")
    server.add_argument("--lab-http", action="store_true", help="Direct HTTP on a trusted network only. Requires --server, --site and --allow. Session traffic is unencrypted.")
    server.add_argument("--site", help="Picker origin including any port. Use a numeric IP for --lab-http.")
    server.add_argument("--cs-url", help="CryoSPARC 5.1 instance URL (HTTPS or loopback)")
    server.add_argument("--tls-cert", type=Path, help="Full chain certificate path for the proxy")
    server.add_argument("--tls-key", type=Path, help="Private key path for the proxy")
    access = server.add_mutually_exclusive_group()
    access.add_argument("--allow", action="append", metavar="NETWORK",
                        help="Use 'private' for all private IPv4 clients (RFC 1918), or a lab or VPN CIDR. Repeat for additional ranges.")
    access.add_argument("--use-firewall", action="store_true",
                        help="HTTPS proxy configuration only. Omit client IP checks when an existing firewall restricts access to your lab or VPN.")
    server.add_argument("--max-workers", type=int, help="Maximum concurrent user processes (default 3)")
    server.add_argument("--idle-minutes", type=int, help="Browser idle timeout in minutes (default 60)")
    parser.add_argument("--setup", action="store_true", help="Install or reuse a private environment and YOLO weights, sign in and launch")
    parser.add_argument("--cs-version", type=cs_version, help="CryoSPARC server release for --setup (default 5.1)")
    account = parser.add_mutually_exclusive_group()
    account.add_argument("--login", action="store_true", help="Use a fresh CryoSPARC tools login in the terminal")
    account.add_argument("--instance-info", type=Path, help="Use an existing private JSON settings file")
    data = Path.home()/".local"/"share"/"live-picker"
    parser.add_argument("--root", type=Path, help="Persistent private sample directory")
    parser.add_argument("--encoder-weights", type=Path, default=data/"weights")
    parser.add_argument("--socket", type=Path, help="Private Unix socket instead of TCP")
    parser.add_argument("--port", type=int, default=8769, help="Browser loopback port (default 8769)")
    parser.add_argument("--web-url", help="CryoSPARC web base URL for job links")
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    browser = parser.add_mutually_exclusive_group()
    browser.add_argument("--open", action="store_true", help="Open the local browser (automatic with --setup)")
    browser.add_argument("--no-open", action="store_true", help="Print the picker URL without opening the browser")
    forwarded = ("steps","batch-size","encoder-packages","filaments","import-dir",
                 "name","diameter","encoder","training","fields")
    for name in forwarded:
        parser.add_argument("--"+name)
    parser.add_argument("--seed", action="store_true")
    opts = parser.parse_args()
    if opts.relion_accounts and not (opts.server and opts.relion_root):
        parser.error("--relion-accounts requires --server and a shared --relion-root.")
    if opts.relion:
        if opts.server or opts.login or opts.cs_version or opts.instance_info or opts.test_connection or opts.configure:
            parser.error("Use --relion DIR alone for personal use or --relion-root DIR alongside CryoSPARC.")
        opts.relion_root, opts.offline = opts.relion, True
    if opts.relion_root:
        opts.relion_root=opts.relion_root.expanduser().resolve()
        if not opts.relion_root.name or not opts.relion_root.is_dir():
            parser.error("Select an existing RELION project or parent directory.")
    if opts.use_firewall and not (opts.nginx_config or opts.caddy_config):
        parser.error("--use-firewall is only available with --nginx-config or --caddy-config.")
    if opts.lab_http and (not opts.server or opts.socket or opts.open or opts.caddy_config or opts.nginx_config):
        parser.error("--lab-http requires --server and a direct listener. Omit --socket, --open and proxy options.")
    if opts.nginx_config or opts.caddy_config:
        with application() as root:
            sys.path.insert(0, str(root))
            from server_proxy import caddy, nginx
            try:
                generate = caddy if opts.caddy_config else nginx
                config = generate(opts.site, opts.socket, opts.tls_cert, opts.tls_key, opts.allow,
                                  use_firewall=opts.use_firewall)
                if opts.use_firewall:
                    print("Your firewall must restrict this port. Every client that can reach it can open the sign-in page.",
                          file=sys.stderr)
                print(config, end="")
            except ValueError as exc:
                parser.error(str(exc))
        return
    if opts.tls_cert or opts.tls_key or (opts.allow and not opts.lab_http):
        parser.error("Use --nginx-config or --caddy-config to configure TLS and allowed networks.")
    if opts.source or opts.license:
        if PAYLOAD is None:
            parser.error("Use LICENSE and source/build_release.py in the editable checkout.")
        with application() as root:
            if opts.license:
                print((root.parent/"LICENSE").read_text(encoding="utf-8"), end="")
            else:
                try:
                    with opts.source.open("xb") as out:
                        out.write(base64.b64decode(PAYLOAD[1], validate=True))
                except OSError as exc:
                    parser.error(str(exc))
                print(f"Saved source to {opts.source}")
        return
    if (not opts.setup and sys.version_info<(3,11)) or os.name!="posix":
        parser.error("Use Python 3.11 or later on macOS or Linux")
    if opts.socket and opts.open:
        parser.error("Use a forwarded browser with --socket. Omit --open.")
    if not 1<=opts.port<=65535:
        parser.error("Choose a browser port in 1–65535")
    if opts.offline and (opts.configure or (opts.setup and not opts.relion_root) or opts.login or opts.test_connection):
        parser.error("Conflicting offline and connected options")
    if (opts.setup or opts.login) and (opts.check or opts.prepare_yolo or opts.configure):
        parser.error("Run --check, --prepare-yolo or --configure separately from setup and login.")
    if opts.cs_version and not opts.setup:
        parser.error("--cs-version applies to --setup")
    if opts.server:
        if not opts.site or not opts.cs_url:
            parser.error("Server mode requires --site and --cs-url.")
        if opts.lab_http:
            with application() as root:
                sys.path.insert(0, str(root))
                try:
                    from lab_http import settings
                    settings(opts.site, opts.allow)
                except ValueError as exc:
                    parser.error(str(exc))
                finally:
                    sys.path.pop(0)
        elif not opts.socket or not opts.site.startswith("https://"):
            parser.error("Server mode requires an HTTPS --site and --socket. For a trusted network use --lab-http with --allow.")
        if opts.cs_version and opts.cs_version != "5.1":
            parser.error("Server mode requires CryoSPARC 5.1.")
        if (opts.offline or opts.login or opts.instance_info or opts.configure or opts.test_connection
                or opts.check or opts.prepare_yolo or opts.seed or any(getattr(opts,n.replace('-','_')) is not None for n in forwarded)):
            parser.error("Server mode signs in each user in the browser. Omit personal account, import and check options.")
        if opts.max_workers is None:
            opts.max_workers = 3
        if opts.idle_minutes is None:
            opts.idle_minutes = 60
    elif any(v is not None for v in (opts.site,opts.cs_url,opts.max_workers,opts.idle_minutes)):
        parser.error("Use --server for workstation options.")
    os.umask(0o077)
    info = (opts.instance_info or Path.home()/"instance_info.json").expanduser()
    if opts.configure:
        try:
            configure(info)
        except (ValueError,OSError,EOFError) as exc:
            parser.error(str(exc))
        return
    if not opts.offline and not opts.prepare_yolo and opts.instance_info and not info.is_file():
        parser.error("Cannot find the specified --instance-info file.")
    if opts.setup:
        try:
            setup_environment(data, None if opts.offline else (opts.cs_version or "5.1"), lab_http=opts.lab_http)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    with application() as root:
        # Resolve local application imports exclusively from our runtime first.
        sys.path.insert(0,str(root))
        try:
            if opts.prepare_yolo or opts.setup:
                import teach_yolo, filament_yolo
                try:
                    if opts.setup:
                        print(f"Checking YOLO for {opts.device}…", flush=True)
                        teach_yolo._setup(opts.device)
                    prepare_model("Particle", teach_yolo)
                    prepare_model("Filament", filament_yolo)
                except URLError:
                    parser.error("YOLO download failed. Check access to GitHub or install the verified weights locally.")
                except (OSError, ValueError, RuntimeError) as exc:
                    parser.error(f"Could not prepare YOLO11n weights. {exc}")
                if opts.prepare_yolo:
                    return
            if opts.server:
                from cryosparc import __version__
                import server_mode
                if not re.fullmatch(r"v?5\.1(?:\.\d+)?", __version__):
                    parser.error("Server mode requires cryosparc-tools 5.1.x.")
                try:
                    server_mode.serve(opts, opts.root or data/"server")
                except (ValueError, RuntimeError) as exc:
                    parser.error(str(exc))
                return
            import sample_app
            import picker_login
            if not opts.offline:
                from cryosparc.tools import CryoSPARC  # noqa: F401
            if opts.check:
                # Include optional routes and modules only reached during scoring.
                import cryosparc_masks, filament_cnn, filament_yolo, filament_session, mrcfile  # noqa: F401
                import isolation, target_similarity  # noqa: F401
                if opts.relion_root:
                    import relion_bridge, relion_export, relion_job  # noqa: F401
                import teach_app, teach_local, teach_production, teach_templates  # noqa: F401
                import teach_yolo, yolo_production  # noqa: F401
                import species_joint, teach_joint, teach_species, pretrain_setup  # noqa: F401
                if opts.device == "cuda" and not sample_app.torch.cuda.is_available():
                    parser.error("CUDA is unavailable in this environment.")
        except (ImportError, OSError) as exc:
            parser.error(f"{exc}. Check the active environment or use --setup.")
        if opts.offline or opts.login or not info.is_file():
            info = None
        elif info.stat().st_mode & 0o077:
            print("Warning: protect the connection file with chmod 600.",file=sys.stderr)
        if opts.check:
            print("Picker imports passed. " + ("Offline mode." if opts.offline else
                  "CryoSPARC client found. Authentication has not been tested."))
            if opts.relion_root:
                print("RELION — " + (relion_job.unavailable(opts.relion_root) or "Native job registration available."))
            for label,engine in (("Single particles",teach_yolo), ("Filaments",filament_yolo)):
                available, reason = engine.availability(opts.device)
                print(f"{label} — YOLO ready." if available else f"{label} — YOLO unavailable. {reason}")
            return
        if not opts.offline:
            try:
                if info is None:
                    info = picker_login.select_account(renew=opts.login, interactive=opts.login or opts.setup or not opts.test_connection)
                url = picker_login.verify(info)
            except (ValueError, RuntimeError, OSError, EOFError) as exc:
                parser.error(str(exc))
            if opts.test_connection:
                return
            opts.web_url = opts.web_url or url
        folder = opts.root or (data/"relion"/"samples" if opts.offline and opts.relion_root
                               else picker_login.sample_root(data, info))
        print(f"Sample folder {folder}", flush=True)
        args = ["sample_app.py","--root",str(folder),"--port",str(opts.port),
                "--device",opts.device,"--encoder-weights",str(opts.encoder_weights)]
        if not opts.offline:
            args += ["--cryosparc"]
        if opts.relion_root:
            args += ["--relion-root",str(opts.relion_root)]
        if opts.socket:
            args += ["--socket",str(opts.socket.expanduser())]
        if opts.web_url:
            args += ["--web-url",opts.web_url]
        if opts.open or (opts.setup and not opts.no_open and not opts.socket):
            args += ["--open"]
        for flag in forwarded:
            value = getattr(opts,flag.replace("-","_"))
            if value is not None:
                args.extend(["--"+flag,value])
        if opts.seed:
            args += ["--seed"]
        sys.argv = args
        sample_app.main(instance_info=info)


if __name__=="__main__":
    main()
