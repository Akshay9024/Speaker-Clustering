"""Prepare user systemd services without enabling them or changing model code."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

UNITS = ("speaker-counter.service", "speaker-counter-ngrok.service")
MARKER = "# Managed by Speaker Counter deployment"
SYSTEM_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
LOCAL_FILESYSTEMS = {"ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "f2fs", "overlay"}
MODEL_PATH_ENV = ("HF_HOME", "HF_HUB_CACHE", "HF_TOKEN_PATH", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
APP_ENV = (
    "SPK_CONFIG", "SPK_MAX_DURATION_SEC", "SPK_DECODE_TIMEOUT_SEC", "SPK_MAX_PENDING_JOBS",
    "SPK_RETAINED_JOBS", "SPK_JOB_TTL_SEC", "SPK_HEARTBEAT_SEC", "SPK_WORKER_STALE_SEC", "SPK_QUEUE_POLL_SEC",
)


class SetupError(RuntimeError):
    """A preflight failed; messages must never include credential contents."""


@dataclass(frozen=True)
class Deployment:
    """Resolved paths and visitor access for the current speaker deployment."""

    project: Path
    home: Path
    prefix: Path
    python: Path
    ngrok: Path
    state: Path
    workers: int = 3
    public_access: bool = False

    @property
    def config_dir(self) -> Path:
        """Private runtime configuration, separate from synced source."""
        return self.home / ".config/speaker-counter"

    @property
    def environment_file(self) -> Path:
        """Service settings contain token paths, never the token itself."""
        return self.config_dir / "environment"

    @property
    def token_file(self) -> Path:
        """Optional private Hugging Face token read through HF_TOKEN_PATH."""
        return self.config_dir / "huggingface.token"

    @property
    def unit_dir(self) -> Path:
        """The user's service directory; no root-owned configuration is edited."""
        return self.home / ".config/systemd/user"

    @property
    def policy(self) -> Path:
        """Reuse the existing visitor-authentication policy without rewriting it."""
        return self.home / ".config/ngrok/speaker-counter-policy.json"

    @property
    def ngrok_config(self) -> Path:
        """Reuse the existing ngrok configuration and authtoken."""
        return self.home / ".config/ngrok/ngrok.yml"


def positive(value: str) -> int:
    """Validate any positive web-worker count."""
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("workers must be a positive integer") from None
    if parsed < 1:
        raise argparse.ArgumentTypeError("workers must be at least 1")
    return parsed


def unit_quote(value: str, command: bool = False) -> str:
    """Quote one systemd value and escape specifiers and command expansion."""
    if any(character in value for character in ("\n", "\r", "\0")):
        raise SetupError("Paths and settings must fit on one line")
    value = value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    if command:
        value = value.replace("$", "$$")
    return '"' + value + '"'


def unit_path(value: str) -> str:
    """Encode scalar path directives, whose quotes are literal on older systemd."""
    if not Path(value).is_absolute() or value != value.strip() or value.endswith("\\"):
        raise SetupError("Service directory/file paths must be absolute and have no trailing whitespace or backslash")
    if any(character in value for character in ("\n", "\r", "\0")):
        raise SetupError("Service paths must fit on one line")
    return value.replace("%", "%%")


def read_hf_environment(path: Path) -> dict[str, str]:
    """Read supported Hugging Face assignments without sourcing or changing a file."""
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeError) as exc:
        raise SetupError("Could not read the supplied Hugging Face environment file") from exc
    allowed = {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HOME", "HF_HUB_CACHE", "HF_TOKEN_PATH"}
    values: dict[str, str] = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^export\s+", "", line)
        name, separator, assignment = line.partition("=")
        key = name.strip()
        if key not in allowed:
            continue
        if not separator:
            raise SetupError("Use a literal KEY=value assignment for Hugging Face credentials")
        try:
            parts = shlex.split(assignment, comments=True)
        except ValueError as exc:
            raise SetupError("Malformed Hugging Face assignment; credential contents were not printed") from exc
        if len(parts) != 1:
            raise SetupError("Use a single literal KEY=value assignment for Hugging Face credentials")
        value = parts[0]
        if any(c in value for c in ("\n", "\r", "\0")):
            raise SetupError("Invalid Hugging Face assignment")
        if value.startswith("$") or any(marker in value for marker in ("$(", "${", "`")):
            raise SetupError("Shell expansion is not supported in the Hugging Face environment file")
        values[key] = value
    token = (values.get("HF_TOKEN") or values.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        raise SetupError("The supplied environment file must define HF_TOKEN or HUGGING_FACE_HUB_TOKEN")
    values.pop("HUGGING_FACE_HUB_TOKEN", None)
    values["HF_TOKEN"] = token
    return values


def environment_text(values: Mapping[str, str]) -> str:
    """Encode simple EnvironmentFile assignments without shell interpolation."""
    lines = ["# Private Speaker Counter service settings; keep outside the repository."]
    for key, value in values.items():
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key) or any(c in value for c in ("\n", "\r", "\0")):
            raise SetupError("Invalid service environment assignment")
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'{key}="{escaped}"')
    return "\n".join(lines) + "\n"


def read_environment(path: Path) -> dict[str, str]:
    """Read the generated single-line format without executing any shell content."""
    if not path.exists():
        return {}
    if path.is_symlink() or path.stat().st_uid != os.getuid() or stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise SetupError("The service environment must be a private, user-owned regular file (mode 600)")
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            parts = shlex.split(line, comments=False)
        except ValueError as exc:
            raise SetupError("Malformed service environment assignment") from exc
        if len(parts) != 1 or "=" not in parts[0]:
            raise SetupError("Use one KEY=\"value\" assignment per environment line")
        key, value = parts[0].split("=", 1)
        if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key):
            raise SetupError("Invalid service environment name")
        values[key] = value
    if "HF_TOKEN" in values or "NGROK_AUTHTOKEN" in values:
        raise SetupError("Keep credentials in their private token/config files, not the service environment")
    return values


def initial_environment(deployment: Deployment, source: Mapping[str, str], capture: bool) -> dict[str, str]:
    """Keep execution settings and necessary model paths explicit across logins."""
    values = {key: source[key] for key in (*MODEL_PATH_ENV, *APP_ENV) if source.get(key)}
    values.update(
        SPK_WEB_WORKERS=str(deployment.workers), SPK_MAX_UPLOAD_MB="450",
        SPK_CLUSTER_BATCH_SIZE="1", SPK_PREFETCH_DECODE="1", SPK_STATE_DIR=str(deployment.state),
    )
    if capture:
        if not source.get("HF_TOKEN", "").strip():
            raise SetupError("--capture-hf-token requires HF_TOKEN in the current shell")
        values["HF_TOKEN_PATH"] = str(deployment.token_file)
    return values


def render_units(deployment: Deployment, template_dir: Path) -> dict[str, str]:
    """Render the verified current environment's absolute binary paths."""
    tokens = {
        "PROJECT": str(deployment.project), "PYTHON": str(deployment.python),
        "NGROK": str(deployment.ngrok), "NGROK_CONFIG": str(deployment.ngrok_config),
        "ENVIRONMENT_FILE": str(deployment.environment_file),
        "CONDA_PREFIX_ENV": "CONDA_PREFIX=" + str(deployment.prefix),
        "PATH_ENV": "PATH=" + str(deployment.prefix / "bin") + ":" + SYSTEM_PATH,
    }
    rendered: dict[str, str] = {}
    for name in UNITS:
        content = (template_dir / name).read_text()
        content = content.replace("@@TUNNEL_ACCESS@@", "public" if deployment.public_access else "authenticated")
        policy_arguments = "" if deployment.public_access else " --traffic-policy-file " + unit_quote(str(deployment.policy), command=True)
        content = content.replace("@@TRAFFIC_POLICY_ARGS@@", policy_arguments)
        for key, value in tokens.items():
            encoded = unit_path(value) if key in {"PROJECT", "ENVIRONMENT_FILE"} else unit_quote(
                value, command=key in {"PYTHON", "NGROK", "NGROK_CONFIG"}
            )
            content = content.replace("@@" + key + "@@", encoded)
        if re.search(r"@@[A-Z_]+@@", content):
            raise SetupError("Unresolved service template token")
        rendered[name] = content
    return rendered


def require_private_directory(path: Path) -> None:
    """Reject unsafe existing state/config directories without changing their permissions."""
    if path.is_symlink() or (path.exists() and (not path.is_dir() or path.stat().st_uid != os.getuid())):
        raise SetupError(f"Directory must be owned by the current user: {path}")
    if path.exists() and stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise SetupError(f"Directory must be private (mode 700): {path}")


def validate_policy(path: Path) -> None:
    """Require unconditional enforced Basic Auth before reusing a public tunnel."""
    try:
        policy = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise SetupError("The existing ngrok password policy is missing or unreadable") from exc
    rules = policy.get("on_http_request", []) if isinstance(policy, dict) else []
    if isinstance(rules, list):
        for rule in rules[:1]:
            if not isinstance(rule, dict) or rule.get("expressions"):
                continue
            actions = rule.get("actions", [])
            action = actions[0] if isinstance(actions, list) and actions else None
            if not isinstance(action, dict) or action.get("type") != "basic-auth":
                continue
            config = action.get("config", {})
            if not isinstance(config, dict) or config.get("enforce", True) is not True:
                continue
            credentials = config.get("credentials", [])
            if isinstance(credentials, list) and credentials and all(
                isinstance(value, str) and ":" in value and all(value.split(":", 1)) for value in credentials
            ):
                return
    raise SetupError("The existing policy must enforce unconditional visitor Basic Auth; it was not changed")


def filesystem_type(path: Path, mountinfo: Path = Path("/proc/self/mountinfo")) -> str:
    """Identify the containing Linux mount without requiring extra packages."""
    target = path.resolve()
    matches: list[tuple[int, str]] = []
    for line in mountinfo.read_text().splitlines():
        before, separator, after = line.partition(" - ")
        if not separator:
            continue
        mount = re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), before.split()[4])
        if target.is_relative_to(Path(mount)):
            matches.append((len(mount), after.split()[0]))
    if not matches:
        raise SetupError("Could not establish the state directory's filesystem")
    return max(matches)[1]


def pending_jobs(state: Path) -> int:
    """Inspect existing metadata read-only before switching queue directories."""
    database = state / "jobs.sqlite3"
    if not database.exists():
        return 0
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)) as connection:
            return int(connection.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0])
    except sqlite3.Error as exc:
        raise SetupError("Could not inspect the existing queue; stop the app and check its database before switching") from exc


def check_inference_stopped(state: Path) -> None:
    """Probe an existing model-owner lock without creating or altering it."""
    lock = state / "inference.lock"
    if lock.exists():
        with lock.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise SetupError("An inference process is still running; stop the manual app first") from exc
            fcntl.flock(handle, fcntl.LOCK_UN)


def check_cutover(current_state: Path, target_state: Path) -> None:
    """Never strand accepted work by silently changing the state directory."""
    check_inference_stopped(current_state)
    check_inference_stopped(target_state)
    if current_state.resolve() != target_state.resolve() and pending_jobs(current_state):
        raise SetupError("The old queue has pending jobs; finish/drain them before switching to persistent state")


def capture_token(path: Path, token: str) -> None:
    """Save an explicitly requested credential only in a private, non-project file."""
    token = token.strip()
    if not token or any(character in token for character in ("\n", "\r", "\0")):
        raise SetupError("HF_TOKEN must be a nonempty single-line value")
    if path.is_symlink():
        raise SetupError("Refusing to write a token through a symlink")
    if path.exists():
        if path.stat().st_uid != os.getuid() or stat.S_IMODE(path.stat().st_mode) & 0o077:
            raise SetupError("The existing model token file must be private and user-owned")
        if path.read_text().strip() != token:
            raise SetupError("An existing model token differs; it was not overwritten")
        return
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as output:
        output.write(token + "\n")


def check_unit_conflicts(deployment: Deployment, units: Mapping[str, str], replace: bool) -> None:
    """Allow identical reruns; require explicit replacement of managed unit changes."""
    for name, content in units.items():
        destination = deployment.unit_dir / name
        if destination.is_symlink():
            raise SetupError(f"Refusing to overwrite a symlink: {destination}")
        if destination.exists() and destination.read_text() != content:
            if not replace or not destination.read_text().startswith(MARKER):
                raise SetupError(f"Existing service differs: {name}; only managed files may be replaced with --replace")


def write_files(
    deployment: Deployment, units: Mapping[str, str], values: Mapping[str, str],
    capture: bool, replace: bool, token: str | None = None,
) -> None:
    """Install reviewed files without starting, enabling or stopping any service."""
    check_unit_conflicts(deployment, units, replace)
    if deployment.config_dir.resolve().is_relative_to(deployment.project.resolve()):
        raise SetupError("Private service configuration must be outside the project")
    require_private_directory(deployment.config_dir)
    require_private_directory(deployment.state)
    deployment.config_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    deployment.state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if capture:
        if values.get("HF_TOKEN_PATH") != str(deployment.token_file):
            raise SetupError("The private model token path must match the service environment")
        capture_token(deployment.token_file, os.environ.get("HF_TOKEN", "") if token is None else token)
    if not deployment.environment_file.exists():
        descriptor = os.open(deployment.environment_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w") as output:
            output.write(environment_text(values))
    else:
        read_environment(deployment.environment_file)
    deployment.unit_dir.mkdir(parents=True, exist_ok=True)
    for name, content in units.items():
        destination = deployment.unit_dir / name
        if destination.exists() and destination.read_text() == content:
            continue
        descriptor, temporary = tempfile.mkstemp(prefix=".speaker-unit-", dir=deployment.unit_dir)
        try:
            with os.fdopen(descriptor, "w") as output:
                output.write(content)
                os.fchmod(output.fileno(), 0o644)
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)


def command_result(arguments: list[str], timeout: int = 30, environment: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    """Capture tool output so configuration errors cannot spill credentials into logs."""
    try:
        return subprocess.run(arguments, capture_output=True, text=True, timeout=timeout, env=environment, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SetupError(f"Could not run {Path(arguments[0]).name}; no services were started") from exc


def preflight(deployment: Deployment, units: Mapping[str, str], values: Mapping[str, str]) -> None:
    """Check real Linux tools and binaries; do not install or activate services."""
    if sys.platform != "linux" or Path(sys.prefix).name != "speaker":
        raise SetupError("Run this preflight on the Linux GPU server in Conda environment speaker")
    for relative in ("app/serve.py", "app/settings.py", "configs/voxconverse.yaml"):
        if not (deployment.project / relative).is_file():
            raise SetupError(f"Project file is missing: {relative}")
    for executable in (deployment.python, deployment.ngrok):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise SetupError(f"Speaker environment executable is missing: {executable}")
    for tool in ("systemctl", "systemd-analyze", "loginctl"):
        if shutil.which(tool) is None:
            raise SetupError(f"Required system tool is unavailable: {tool}")
    if command_result(["systemctl", "--user", "is-system-running"]).stdout.strip() not in ("running", "degraded", "starting"):
        raise SetupError("The user systemd manager is unavailable")
    require_private_directory(deployment.config_dir)
    require_private_directory(deployment.state)
    kind = filesystem_type(deployment.state)
    if kind not in LOCAL_FILESYSTEMS:
        raise SetupError(f"Choose a persistent local --state-dir; detected filesystem: {kind}")
    if not deployment.public_access:
        validate_policy(deployment.policy)
    if not deployment.ngrok_config.is_file():
        raise SetupError("The existing ngrok configuration is missing")
    if command_result([str(deployment.ngrok), "config", "check", "--config", str(deployment.ngrok_config)]).returncode:
        raise SetupError("ngrok configuration validation failed; credentials were not printed or changed")
    sys.path.insert(0, str(deployment.project))
    try:
        from app.settings import WebSettings

        current_state = WebSettings.from_env().state_dir
    finally:
        sys.path.pop(0)
    check_cutover(current_state, deployment.state)
    for name in UNITS:
        if command_result(["systemctl", "--user", "is-active", name]).stdout.strip() in ("active", "activating", "deactivating"):
            raise SetupError("Stop existing Speaker Counter services before installing changed files")
    for port in (8000, 4040):
        try:
            connection = socket.create_connection(("127.0.0.1", port), timeout=1)
        except ConnectionRefusedError:
            continue
        except OSError as exc:
            raise SetupError(f"Could not establish whether local port {port} is free") from exc
        connection.close()
        raise SetupError(f"Local port {port} is in use; stop the manually launched app/ngrok before cutover")
    environment = {"HOME": str(deployment.home), "PATH": str(deployment.prefix / "bin") + ":" + SYSTEM_PATH, **values}
    gpu = command_result([str(deployment.python), "-B", "-c", "import sys,torch; sys.exit(0 if torch.cuda.is_available() else 1)"], timeout=60, environment=environment)
    if gpu.returncode:
        raise SetupError("The speaker service environment cannot access CUDA; no services were installed")
    with tempfile.TemporaryDirectory(prefix="speaker-systemd-verify-") as directory:
        paths: list[str] = []
        for name, content in units.items():
            path = Path(directory) / name
            path.write_text(content)
            paths.append(str(path))
        verified = command_result(["systemd-analyze", "--user", "verify", *paths])
        if verified.returncode:
            # Unit files contain paths and token-file names, never credential values.
            raise SetupError("systemd unit verification failed:\n" + verified.stderr.strip())
    linger = command_result(["loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value"]).stdout.strip()
    print(f"Preflight passed. Local state filesystem: {kind}. Lingering: {linger or 'unknown'}.")


def main() -> None:
    """Provide a preflight-first installation workflow with no activation side effects."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--install", action="store_true")
    parser.add_argument("--workers", type=positive, default=3)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--public-access", action="store_true", help="Allow visitors without a username/password; omit the visitor authentication policy")
    credentials = parser.add_mutually_exclusive_group()
    credentials.add_argument("--capture-hf-token", action="store_true")
    credentials.add_argument("--hf-env-file", type=Path, help="Read an existing HF_TOKEN assignment without sourcing or modifying the file")
    parser.add_argument("--replace", action="store_true", help="Replace differing managed unit files only; preserve existing environment")
    args = parser.parse_args()
    try:
        project = Path(__file__).resolve().parent.parent
        home = Path.home()
        prefix = Path(sys.prefix)
        checkout = hashlib.sha256(str(project).encode()).hexdigest()[:12]
        environment_file = home / ".config/speaker-counter/environment"
        existing = read_environment(environment_file)
        state = Path(existing.get("SPK_STATE_DIR", str(args.state_dir or Path("/var/tmp") / f"speaker-counter-{os.getuid()}-{checkout}"))).expanduser().resolve()
        if args.state_dir is not None and existing and args.state_dir.expanduser().resolve() != state:
            raise SetupError("Existing service environment selects another state directory; it was preserved")
        deployment = Deployment(
            project, home, prefix, Path(sys.executable), prefix / "bin/ngrok", state,
            args.workers, public_access=args.public_access,
        )
        source = dict(os.environ)
        if args.hf_env_file is not None:
            credential_file = args.hf_env_file.expanduser()
            if not credential_file.is_absolute():
                credential_file = project / credential_file
            source.update(read_hf_environment(credential_file))
        capture = args.capture_hf_token or args.hf_env_file is not None
        values = existing or initial_environment(deployment, source, capture)
        if not Path(values.get("SPK_STATE_DIR", str(state))).is_absolute():
            raise SetupError("SPK_STATE_DIR must be an absolute persistent local path")
        if capture and existing and existing.get("HF_TOKEN_PATH") != str(deployment.token_file):
            raise SetupError("Existing service environment was preserved; configure its HF_TOKEN_PATH explicitly before capturing a token")
        if positive(values.get("SPK_WEB_WORKERS", str(args.workers))) < 1 or values.get("SPK_CLUSTER_BATCH_SIZE", "1") != "1":
            raise SetupError("Use a positive worker count and the validated clustering batch size 1")
        units = render_units(deployment, Path(__file__).parent / "systemd")
        check_unit_conflicts(deployment, units, args.replace)
        print(f"Project: {project}\nSpeaker Python: {deployment.python}\nPersistent state: {state}")
        print(f"Web workers: {values.get('SPK_WEB_WORKERS', '3')}; upload limit: {values.get('SPK_MAX_UPLOAD_MB', '450')} MiB; clustering batch: 1")
        print("Tunnel access:", "public (no visitor username/password)" if deployment.public_access else "authenticated (visitor username/password required)")
        print("HF_TOKEN in current shell:", "yes (capture is optional and explicit)" if os.environ.get("HF_TOKEN") else "no")
        if args.hf_env_file is not None:
            print("Hugging Face credential source: supplied environment file (contents hidden; original file unchanged)")
        print("Existing service environment:", "preserved" if existing else "not installed")
        preflight(deployment, units, values)
        if args.install:
            write_files(deployment, units, values, capture, args.replace, token=source.get("HF_TOKEN"))
            if command_result(["systemctl", "--user", "daemon-reload"]).returncode:
                raise SetupError("Files were installed, but user systemd reload failed; no services were enabled or started")
            print("Installed both user units. No services were enabled or started. Existing ngrok credentials were unchanged.")
        else:
            print("Check only: no service files were installed, enabled or started.")
    except (SetupError, OSError, ValueError, argparse.ArgumentTypeError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
