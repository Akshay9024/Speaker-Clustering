"""Model-free checks for user-service installation, privacy and safe cutover."""

from __future__ import annotations

import argparse
import configparser
import fcntl
import importlib.util
import io
import json
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Mapping
from unittest.mock import patch

_SPEC = importlib.util.spec_from_file_location("speaker_service_setup", Path(__file__).with_name("install_services.py"))
setup = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = setup
_SPEC.loader.exec_module(setup)


class ServiceSetupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.home = self.root / "home"
        self.project = self.root / "project"
        self.prefix = self.root / "speaker"
        self.home.mkdir()
        (self.prefix / "bin").mkdir(parents=True)
        for name in ("app/serve.py", "app/settings.py", "configs/voxconverse.yaml"):
            path = self.project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# test fixture\n")
        for name in ("python", "ngrok"):
            path = self.prefix / "bin" / name
            path.write_text("#!/bin/sh\nexit 0\n")
            path.chmod(0o700)
        self.deployment = setup.Deployment(
            project=self.project, home=self.home, prefix=self.prefix,
            python=self.prefix / "bin/python", ngrok=self.prefix / "bin/ngrok",
            state=self.root / "persistent-state", workers=3,
        )
        self.templates = Path(__file__).parent / "systemd"
        self.units = setup.render_units(self.deployment, self.templates)
        self.values = setup.initial_environment(self.deployment, {}, False)
        self.deployment.policy.parent.mkdir(parents=True)
        self.policy = {"on_http_request": [{"actions": [{
            "type": "basic-auth", "config": {"credentials": ["visitor:test-only-password"], "enforce": True},
        }]}]}
        self.deployment.policy.write_text(json.dumps(self.policy))
        self.deployment.ngrok_config.write_text("version: 3\nauthtoken: test-only-authtoken\n")

    def tearDown(self) -> None:
        self.directory.cleanup()

    def parse(self, name: str) -> configparser.ConfigParser:
        """Inspect repeated systemd keys without treating percent signs as interpolation."""
        parser = configparser.ConfigParser(interpolation=None, strict=False)
        parser.read_string(self.units[name])
        return parser

    def test_units_supervise_correct_binaries_and_restart_all_descendants(self) -> None:
        app = self.parse(setup.UNITS[0])
        tunnel = self.parse(setup.UNITS[1])
        self.assertTrue(app["Service"]["ExecStart"].startswith('"' + str(self.deployment.python) + '"'))
        self.assertIn("-m app.serve --workers ${SPK_WEB_WORKERS}", app["Service"]["ExecStart"])
        self.assertIn("torch.cuda.is_available()", app["Service"]["ExecStartPre"])
        self.assertEqual(app["Service"]["KillMode"], "mixed")
        self.assertEqual(app["Service"]["KillSignal"], "SIGINT")
        self.assertGreater(int(app["Service"]["TimeoutStopSec"]), 30)
        for unit in (app, tunnel):
            self.assertEqual(unit["Service"]["Restart"], "always")
            self.assertEqual(unit["Unit"]["StartLimitIntervalSec"], "0")
            self.assertEqual(unit["Install"]["WantedBy"], "default.target")
        self.assertIn(str(self.deployment.policy), tunnel["Service"]["ExecStart"])
        self.assertIn(str(self.deployment.ngrok_config), tunnel["Service"]["ExecStart"])
        self.assertEqual(tunnel["Unit"]["After"], setup.UNITS[0])
        self.assertNotIn("HF_TOKEN_PATH", self.units[setup.UNITS[1]])
        for unit in (app, tunnel):
            self.assertEqual(unit["Service"]["WorkingDirectory"], str(self.project))
            self.assertTrue(unit["Service"]["WorkingDirectory"].startswith("/"))
        self.assertEqual(app["Service"]["EnvironmentFile"], str(self.deployment.environment_file))

    def test_unit_rendering_quotes_paths_and_escapes_systemd_specifiers(self) -> None:
        deployment = replace(self.deployment, project=self.root / 'project with $cash and %n "quotes"')
        rendered = setup.render_units(deployment, self.templates)[setup.UNITS[0]]
        self.assertIn('$cash', rendered)
        self.assertNotIn('$$cash', rendered)  # WorkingDirectory has no environment expansion.
        self.assertIn("%%n", rendered)
        self.assertIn("WorkingDirectory=" + str(deployment.project).replace("%", "%%") + "\n", rendered)
        self.assertEqual(setup.unit_quote("$PATH", command=True), '"$$PATH"')
        with self.assertRaises(setup.SetupError):
            setup.unit_quote("a\nExecStart=/unwanted")
        with self.assertRaises(setup.SetupError):
            setup.unit_path("relative/path")

    def test_gpu_server_paths_are_rendered_as_absolute_scalar_directives(self) -> None:
        deployment = replace(self.deployment, project=Path("/DATA/mtp2026/Clustering"), home=Path("/home/pm_students"))
        for name, content in setup.render_units(deployment, self.templates).items():
            self.assertIn("WorkingDirectory=/DATA/mtp2026/Clustering\n", content)
            self.assertNotIn('WorkingDirectory="', content)
            if name == setup.UNITS[0]:
                self.assertIn("EnvironmentFile=/home/pm_students/.config/speaker-counter/environment\n", content)
                self.assertNotIn('EnvironmentFile="', content)

    def test_existing_hf_env_file_is_read_without_execution_or_modification(self) -> None:
        token = "hf_test_only_existing_file"
        credential_file = self.project / "speaker.env"
        marker = self.root / "must-not-exist"
        credential_file.write_text(f"# existing file\ntouch {marker}\nexport HF_TOKEN='{token}' # comment\nHF_HOME='/private/model cache'\nUNRELATED_SETTING=keep\n")
        original = credential_file.read_bytes()
        source = setup.read_hf_environment(credential_file)
        self.assertEqual(source["HF_TOKEN"], token)
        self.assertEqual(source["HF_HOME"], "/private/model cache")
        self.assertNotIn("UNRELATED_SETTING", source)
        values = setup.initial_environment(self.deployment, source, True)
        setup.write_files(self.deployment, self.units, values, True, False, token=source["HF_TOKEN"])
        self.assertEqual(self.deployment.token_file.read_text().strip(), token)
        self.assertEqual(credential_file.read_bytes(), original)
        self.assertFalse(marker.exists())
        self.assertNotIn(token, self.deployment.environment_file.read_text())

    def test_hf_env_parse_errors_never_include_credential_values(self) -> None:
        credential_file = self.project / "speaker.env"
        token = "hf_test_only_secret"
        for content in (f'export HF_TOKEN="{token}', f"HF_TOKEN=$({token} command)", "HF_TOKEN=${TOKEN}", "NO_TOKEN=value"):
            credential_file.write_text(content)
            with self.assertRaises(setup.SetupError) as error:
                setup.read_hf_environment(credential_file)
            self.assertNotIn(token, str(error.exception))
        credential_file.write_text(f'HUGGING_FACE_HUB_TOKEN = "{token}"\n')
        self.assertEqual(setup.read_hf_environment(credential_file)["HF_TOKEN"], token)

    def test_all_positive_worker_counts_and_no_accuracy_knob_changes(self) -> None:
        for workers in (1, 2, 3, 8):
            values = setup.initial_environment(replace(self.deployment, workers=workers), {}, False)
            self.assertEqual(values["SPK_WEB_WORKERS"], str(workers))
            self.assertEqual(values["SPK_CLUSTER_BATCH_SIZE"], "1")
            self.assertEqual(values["SPK_MAX_UPLOAD_MB"], "450")
        for value in ("0", "-1", "invalid"):
            with self.assertRaises(argparse.ArgumentTypeError):
                setup.positive(value)
        values = setup.initial_environment(self.deployment, {"SPK_CONFIG": "configs/custom.yaml", "SPK_MAX_DURATION_SEC": "1800"}, False)
        self.assertEqual(values["SPK_CONFIG"], "configs/custom.yaml")
        self.assertEqual(values["SPK_MAX_DURATION_SEC"], "1800")

    def test_environment_round_trip_keeps_dollars_literal_and_never_executes(self) -> None:
        self.deployment.config_dir.mkdir(mode=0o700, parents=True)
        values = {"SPK_STATE_DIR": str(self.root / 'data $HOME %h "quoted"'), "HF_HOME": "$(not-a-command)"}
        self.deployment.environment_file.write_text(setup.environment_text(values))
        self.deployment.environment_file.chmod(0o600)
        self.assertEqual(setup.read_environment(self.deployment.environment_file), values)
        with self.assertRaises(setup.SetupError):
            setup.environment_text({"INVALID": "a\nb"})

    def test_existing_password_policy_requires_auth_before_other_actions(self) -> None:
        setup.validate_policy(self.deployment.policy)
        for policy in (
            {}, {"on_http_request": None},
            {"on_http_request": [{"expressions": ["false"], **self.policy["on_http_request"][0]}]},
            {"on_http_request": [{"actions": [{"type": "terminate"}]}] + self.policy["on_http_request"]},
            {"on_http_request": [{"actions": [{"type": "basic-auth", "config": {"credentials": ["a:b"], "enforce": False}}]}]},
        ):
            self.deployment.policy.write_text(json.dumps(policy))
            with self.assertRaises(setup.SetupError):
                setup.validate_policy(self.deployment.policy)

    def test_public_access_omits_visitor_policy_and_keeps_application_and_agent_config(self) -> None:
        public = replace(self.deployment, public_access=True)
        units = setup.render_units(public, self.templates)
        self.assertEqual(units[setup.UNITS[0]], self.units[setup.UNITS[0]])
        tunnel = units[setup.UNITS[1]]
        self.assertIn("Description=Speaker Counter public ngrok tunnel", tunnel)
        self.assertNotIn("--traffic-policy-file", tunnel)
        self.assertNotIn(str(public.policy), tunnel)
        self.assertIn("--config " + setup.unit_quote(str(public.ngrok_config), command=True), tunnel)
        self.assertIn("Restart=always", tunnel)
        self.assertIn("WantedBy=default.target", tunnel)
        self.assertNotIn("test-only-authtoken", tunnel)
        self.assertFalse(self.deployment.public_access)

    def test_switching_public_access_requires_replace_and_preserves_credentials_and_settings(self) -> None:
        token = "hf_test_only_public_access"
        values = setup.initial_environment(self.deployment, {"HF_TOKEN": token}, True)
        setup.write_files(self.deployment, self.units, values, True, False, token=token)
        environment = self.deployment.environment_file.read_bytes()
        token_file = self.deployment.token_file.read_bytes()
        policy = self.deployment.policy.read_bytes()
        ngrok_config = self.deployment.ngrok_config.read_bytes()
        public = replace(self.deployment, public_access=True)
        units = setup.render_units(public, self.templates)
        with self.assertRaises(setup.SetupError):
            setup.write_files(public, units, values, False, False)
        setup.write_files(public, units, values, False, True)
        self.assertNotIn("--traffic-policy-file", (public.unit_dir / setup.UNITS[1]).read_text())
        self.assertEqual(public.environment_file.read_bytes(), environment)
        self.assertEqual(public.token_file.read_bytes(), token_file)
        self.assertEqual(public.policy.read_bytes(), policy)
        self.assertEqual(public.ngrok_config.read_bytes(), ngrok_config)
        setup.write_files(self.deployment, self.units, values, False, True)
        self.assertEqual((self.deployment.unit_dir / setup.UNITS[1]).read_text(), self.units[setup.UNITS[1]])

    def test_cli_check_and_install_apply_the_explicit_public_access_option(self) -> None:
        templates = self.project / "deploy/systemd"
        templates.mkdir(parents=True)
        for name in setup.UNITS:
            (templates / name).write_text((self.templates / name).read_text())
        for public_access in (False, True):
            for action in ("--check", "--install"):
                with self.subTest(public_access=public_access, action=action):
                    arguments = ["install_services.py", action, "--state-dir", str(self.deployment.state), "--replace"]
                    if public_access:
                        arguments.append("--public-access")
                    output = io.StringIO()
                    with patch.object(sys, "argv", arguments), \
                         patch.object(setup, "__file__", str(self.project / "deploy/install_services.py")), \
                         patch.object(Path, "home", return_value=self.home), \
                         patch.object(sys, "prefix", str(self.prefix)), \
                         patch.object(sys, "executable", str(self.deployment.python)), \
                         patch.object(setup, "preflight") as preflight, \
                         patch.object(setup, "write_files", wraps=setup.write_files) as write_files, \
                         patch.object(setup, "command_result", return_value=subprocess.CompletedProcess([], 0, "", "")) as command, \
                         redirect_stdout(output):
                        setup.main()
                    self.assertEqual(preflight.call_args.args[0].public_access, public_access)
                    self.assertIn("Tunnel access: " + ("public" if public_access else "authenticated"), output.getvalue())
                    if action == "--check":
                        write_files.assert_not_called()
                        command.assert_not_called()
                    else:
                        write_files.assert_called_once()
                        command.assert_called_once_with(["systemctl", "--user", "daemon-reload"])
                        tunnel = (self.deployment.unit_dir / setup.UNITS[1]).read_text()
                        self.assertEqual("--traffic-policy-file" in tunnel, not public_access)

    def test_install_writes_private_settings_and_never_changes_ngrok_credentials(self) -> None:
        policy = self.deployment.policy.read_bytes()
        config = self.deployment.ngrok_config.read_bytes()
        setup.write_files(self.deployment, self.units, self.values, False, False)
        self.assertEqual(stat.S_IMODE(self.deployment.environment_file.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.deployment.state.stat().st_mode), 0o700)
        self.assertEqual(setup.read_environment(self.deployment.environment_file), self.values)
        self.assertEqual(self.deployment.policy.read_bytes(), policy)
        self.assertEqual(self.deployment.ngrok_config.read_bytes(), config)
        self.assertFalse((self.deployment.unit_dir / "default.target.wants").exists())

    def test_repeat_install_preserves_user_settings_and_existing_token(self) -> None:
        setup.write_files(self.deployment, self.units, self.values, False, False)
        changed = {**self.values, "SPK_WEB_WORKERS": "2"}
        self.deployment.environment_file.write_text(setup.environment_text(changed))
        setup.write_files(self.deployment, self.units, self.values, False, False)
        self.assertEqual(setup.read_environment(self.deployment.environment_file)["SPK_WEB_WORKERS"], "2")

    def test_differing_unmanaged_unit_is_never_overwritten(self) -> None:
        self.deployment.unit_dir.mkdir(parents=True)
        unit = self.deployment.unit_dir / setup.UNITS[0]
        unit.write_text("[Service]\nExecStart=/my-existing-service\n")
        for replace_units in (False, True):
            with self.assertRaises(setup.SetupError):
                setup.write_files(self.deployment, self.units, self.values, False, replace_units)
        self.assertIn("my-existing-service", unit.read_text())
        self.assertFalse(self.deployment.environment_file.exists())

    def test_managed_unit_change_requires_explicit_replace(self) -> None:
        setup.write_files(self.deployment, self.units, self.values, False, False)
        changed = dict(self.units)
        changed[setup.UNITS[0]] = changed[setup.UNITS[0]].replace("RestartSec=15", "RestartSec=20")
        with self.assertRaises(setup.SetupError):
            setup.write_files(self.deployment, changed, self.values, False, False)
        setup.write_files(self.deployment, changed, self.values, False, True)
        self.assertIn("RestartSec=20", (self.deployment.unit_dir / setup.UNITS[0]).read_text())

    def test_explicit_token_capture_uses_private_file_and_no_unit_or_env_secret(self) -> None:
        token = "hf_unit_test_only_not_a_real_token"
        values = setup.initial_environment(self.deployment, {"HF_TOKEN": token}, True)
        with patch.dict(os.environ, {"HF_TOKEN": token}):
            setup.write_files(self.deployment, self.units, values, True, False)
        self.assertEqual(self.deployment.token_file.read_text().strip(), token)
        self.assertEqual(stat.S_IMODE(self.deployment.token_file.stat().st_mode), 0o600)
        self.assertNotIn(token, self.deployment.environment_file.read_text())
        self.assertTrue(all(token not in unit for unit in self.units.values()))
        self.assertEqual(setup.read_environment(self.deployment.environment_file)["HF_TOKEN_PATH"], str(self.deployment.token_file))
        with self.assertRaises(setup.SetupError):
            setup.capture_token(self.deployment.token_file, "another-test-only-token")

    def test_symlinks_and_world_readable_environment_are_rejected(self) -> None:
        setup.write_files(self.deployment, self.units, self.values, False, False)
        self.deployment.environment_file.chmod(0o644)
        with self.assertRaises(setup.SetupError):
            setup.read_environment(self.deployment.environment_file)
        self.deployment.environment_file.unlink()
        self.deployment.environment_file.symlink_to(self.deployment.ngrok_config)
        with self.assertRaises(setup.SetupError):
            setup.read_environment(self.deployment.environment_file)

    def test_mount_detection_uses_the_nearest_mount_and_decodes_spaces(self) -> None:
        mountinfo = self.root / "mountinfo"
        local = (self.root / "mounted").resolve()
        network = (self.root / "data disk").resolve()
        escaped_network = str(network).replace(" ", "\\040")
        mountinfo.write_text(f"1 0 8:1 / / rw - ext4 /dev/root rw\n2 1 0:1 / {local} rw - tmpfs tmpfs rw\n3 1 0:2 / {escaped_network} rw - nfs server rw\n")
        self.assertEqual(setup.filesystem_type(local / "queue", mountinfo), "tmpfs")
        self.assertEqual(setup.filesystem_type(network / "queue", mountinfo), "nfs")

    def test_new_state_directory_cannot_strand_pending_jobs(self) -> None:
        old = self.root / "old-state"
        old.mkdir()
        with sqlite3.connect(old / "jobs.sqlite3") as connection:
            connection.execute("CREATE TABLE jobs(status TEXT)")
            connection.execute("INSERT INTO jobs VALUES('queued')")
        before = (old / "jobs.sqlite3").read_bytes()
        with self.assertRaises(setup.SetupError):
            setup.check_cutover(old, self.deployment.state)
        self.assertEqual((old / "jobs.sqlite3").read_bytes(), before)
        setup.check_cutover(old, old)

    def test_a_live_model_owner_prevents_cutover(self) -> None:
        self.deployment.state.mkdir(mode=0o700)
        with (self.deployment.state / "inference.lock").open("wb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(setup.SetupError):
                setup.check_cutover(self.deployment.state, self.deployment.state)
            fcntl.flock(lock, fcntl.LOCK_UN)

    def test_preflight_checks_tools_and_cuda_without_installing_or_starting(self) -> None:
        commands: list[list[str]] = []

        def run(arguments: list[str], timeout: int = 30, environment: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            commands.append(arguments)
            if arguments[:3] == ["systemctl", "--user", "is-system-running"]:
                output = "running\n"
            elif arguments[0] == "loginctl":
                output = "no\n"
            else:
                output = "inactive\n" if "is-active" in arguments else ""
            return subprocess.CompletedProcess(arguments, 0, output, "")

        fake_settings = SimpleNamespace(WebSettings=SimpleNamespace(from_env=lambda: SimpleNamespace(state_dir=self.root / "old")))
        for public_access in (False, True):
            deployment = replace(self.deployment, public_access=public_access)
            with self.subTest(public_access=public_access), \
                 patch.object(sys, "platform", "linux"), patch.object(sys, "prefix", str(self.prefix)), \
                 patch.object(setup, "filesystem_type", return_value="ext4"), \
                 patch.object(setup, "command_result", side_effect=run), \
                 patch.object(setup, "validate_policy", wraps=setup.validate_policy) as validate_policy, \
                 patch.object(setup.shutil, "which", return_value="/usr/bin/tool"), \
                 patch.object(setup.socket, "create_connection", side_effect=ConnectionRefusedError), \
                 patch.dict(sys.modules, {"app.settings": fake_settings}):
                setup.preflight(deployment, setup.render_units(deployment, self.templates), self.values)
                self.assertEqual(validate_policy.call_count, 0 if public_access else 1)
        self.assertTrue(any(command[:3] == ["systemd-analyze", "--user", "verify"] for command in commands))
        self.assertFalse(any(word in command for command in commands for word in ("start", "enable", "stop", "daemon-reload")))
        self.assertFalse(self.deployment.environment_file.exists())
        self.assertFalse(self.deployment.unit_dir.exists())

    def test_captured_token_can_be_used_without_plaintext_token_environment(self) -> None:
        if importlib.util.find_spec("huggingface_hub") is None:
            self.skipTest("The project's existing Hugging Face dependency is not installed")
        token = "hf_unit_test_only_not_a_real_token"
        self.deployment.config_dir.mkdir(mode=0o700, parents=True)
        setup.capture_token(self.deployment.token_file, token)
        environment = dict(os.environ)
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            environment.pop(key, None)
        environment.update(HF_TOKEN_PATH=str(self.deployment.token_file), EXPECTED_TEST_TOKEN=token)
        result = subprocess.run(
            [sys.executable, "-B", "-c", "import os; from huggingface_hub import get_token; assert get_token() == os.environ['EXPECTED_TEST_TOKEN']"],
            env=environment, capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, "The installed Hub library could not read the private test token file")

    def test_native_systemd_verification_when_available(self) -> None:
        if sys.platform != "linux" or setup.shutil.which("systemd-analyze") is None:
            self.skipTest("Native systemd verification runs on the Linux GPU host")
        setup.write_files(self.deployment, self.units, self.values, False, False)
        result = subprocess.run(
            ["systemd-analyze", "--user", "verify", *[str(self.deployment.unit_dir / name) for name in setup.UNITS]],
            capture_output=True, text=True, timeout=30, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
