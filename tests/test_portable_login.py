# SPDX-License-Identifier: AGPL-3.0-only
"""Distribution checks using fake accounts only, with no network access."""
import argparse
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import warnings
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

import cs_bridge
import picker_login as auth
import portable_picker as launcher


class LoginTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.cache = self.home/"auth.json"
        self.one = cs_bridge.Login("https://cryosparc.example.org", "one@example.test")
        self.two = cs_bridge.Login(self.one.url, "two@example.test")
        self.users = {self.one.email: object()}
        self.sdk = Mock()
        self.sdk.base_url = self.one.url
        self.sdk.api.config.get_version.return_value = "v5.1.3"
        self.sdk.api.health.return_value = "OK"
        self.tools = Mock()
        self.tools.CryoSPARC.return_value = self.sdk
        self.auth = Mock()
        self.auth.get_default_auth_config_path.return_value = self.cache
        self.auth.InstanceAuthSessions.load.return_value.root = {self.one.url: SimpleNamespace(root=self.users)}
        self.enterContext(patch.dict(sys.modules, {"cryosparc": SimpleNamespace(__version__="5.1.0"),
                                                 "cryosparc.tools": self.tools, "cryosparc.auth": self.auth}))
        self.enterContext(patch.dict(os.environ, HOME=str(self.home)))
        self.enterContext(patch("builtins.print"))

    def test_concurrent_project_list_and_source_check_preserve_output(self):
        # Force A to finish inside B's connection check, the order that used
        # to leave stdout pointing at A's closed file on the next sample load.
        first, second, release = Event(), Event(), Event()
        def check():
            if not first.is_set():
                first.set()
                if not second.wait(5):
                    raise TimeoutError()
            else:
                second.set()
                if not release.wait(5):
                    raise TimeoutError()
            return "OK"

        self.sdk.find_projects.return_value = []
        self.sdk.api.health.side_effect = check
        self.sdk.test_connection.side_effect = lambda: check() == "OK"
        opts = SimpleNamespace(project="P1", instance_info=self.one)
        filters = warnings.filters
        with patch("sys.stdout", io.StringIO()) as out, ThreadPoolExecutor(2) as pool:
            listing = pool.submit(cs_bridge.list_projects, instance_info=self.one)
            try:
                self.assertTrue(first.wait(5))
                source = pool.submit(cs_bridge.connect, opts)
                self.assertEqual(listing.result(timeout=10), [])
            finally:
                release.set()
            self.assertIs(source.result(timeout=10), self.sdk.find_project.return_value)
            self.assertIs(sys.stdout, out)
            self.assertIs(warnings.filters, filters)
            self.assertIs(cs_bridge.connect(opts), self.sdk.find_project.return_value)
            self.sdk.test_connection.assert_not_called()

    def test_unhealthy_api_stops_before_project_lookup(self):
        self.sdk.api.health.return_value = "unavailable"
        with self.assertRaisesRegex(RuntimeError, "connection failed"):
            cs_bridge.connect(SimpleNamespace(project="P1", instance_info=self.one))
        self.sdk.find_project.assert_not_called()

    def test_reuse_pins_user_and_server_for_subsequent_project_calls(self):
        account = auth.select_account()
        self.assertEqual(account, self.one)
        self.assertEqual(auth.verify(account), self.one.url)
        self.sdk.find_project.assert_not_called()
        self.users[self.two.email] = object()
        cs_bridge.connect(SimpleNamespace(project="P1",instance_info=account))
        self.tools.CryoSPARC.assert_called_with(base_url=self.one.url,email=self.one.email,
                                               password=None,host=None,base_port=None)
        self.sdk.find_project.assert_called_once_with("P1")

    def test_interactive_choice_or_fail_closed(self):
        self.users[self.two.email] = object()
        with self.assertRaisesRegex(ValueError, "Multiple"):
            auth.select_account()
        with patch("sys.stdin.isatty",return_value=True), patch("builtins.input",return_value="2"):
            self.assertEqual(auth.select_account(interactive=True), self.two)
        self.users.clear()
        with self.assertRaisesRegex(ValueError, "No usable"):
            auth.select_account()

    def test_no_shared_sample_folder_across_servers_or_accounts(self):
        roots = {auth.sample_root(self.home,info) for info in
                 [self.one,self.two,cs_bridge.Login(self.one.url+"/other",self.one.email),None]}
        self.assertEqual(len(roots),4)
        self.assertIn(self.home/"samples",roots)
        self.assertNotIn("@",str(roots))

    def test_official_password_prompt_only(self):
        self.users.clear()
        with (patch("sys.stdin.isatty",return_value=True),
              patch("builtins.input", side_effect=[self.one.url+"/browse/P1-W1-J*#job(P1-J1)",self.one.email]),
              patch.object(auth.subprocess,"run",return_value=SimpleNamespace(returncode=0)) as run):
            self.assertEqual(auth.select_account(interactive=True),self.one)
        cmd = run.call_args.args[0]
        self.assertIn("error::getpass.GetPassWarning",cmd)
        self.assertNotIn("--password",cmd)
        self.assertEqual(cmd[-7:],["-m","cryosparc.tools","login","--url",self.one.url,"--email",self.one.email])
        self.assertFalse((self.home/"instance_info.json").exists())

    def test_invalid_token_store_is_not_replaced_and_errors_are_sanitized(self):
        self.auth.InstanceAuthSessions.load.side_effect = ValueError("hidden value")
        with patch.object(auth.subprocess,"run") as run, self.assertRaises(ValueError) as exc:
            auth.select_account(renew=True,interactive=True)
        run.assert_not_called()
        self.assertNotIn("hidden value",str(exc.exception))
        self.tools.CryoSPARC.side_effect = ValueError("hidden value")
        with self.assertRaisesRegex(RuntimeError,"--login") as exc:
            auth.verify(self.one)
        self.assertNotIn("hidden value",str(exc.exception))

    def test_legacy_file_and_no_silent_fallback(self):
        path = self.home/"instance_info.json"
        config = dict(host="cryosparc.example.org",base_port=39000,email=self.one.email,password="fake")
        path.write_text(json.dumps(config))
        self.assertEqual(auth.verify(path),self.one.url)
        self.tools.CryoSPARC.assert_called_once_with(**config)
        path.write_text("{}")
        with self.assertRaisesRegex(RuntimeError,"--instance-info"):
            auth.verify(path)
        self.assertEqual(self.tools.CryoSPARC.call_count,1)

    def test_version_warning_and_invalid_urls(self):
        self.sdk.api.config.get_version.return_value = "v5.0.9"
        with self.assertRaisesRegex(ValueError,"--cs-version 5.0"):
            auth.verify(self.one)
        for url in ["ftp://bad.test","https://user:password@bad.test",self.one.url+"?password=x",
                    self.one.url+"#fragment",self.one.url+":99999","https://bad.test\n"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                auth.server_url(url)

    def test_v50_skips_auto_masks_but_rejects_explicit_masks(self):
        import numpy as np
        self.sdk.api.config.get_version.return_value = "v5.0.9"
        from test_cs_bridge import dataset, job
        data = dataset()
        data["micrograph_blob/shape"][:] = [512,512]
        data["annotation_blob/is_annotated"] = np.ones(2, dtype=bool)
        source = job("J1",data)
        source.load_output = Mock(wraps=source.load_output)
        self.sdk.find_project.return_value.find_job.return_value = source
        options = dict(project="P1",job="J1",folder=None,probe=True,limit=2,
                       training=1,diameter=120,instance_info=self.one)
        review = cs_bridge.export_subset(**options, auto_masks=True)
        self.assertIsNone(review["masks"])
        self.assertIn("5.1", review["mask_warnings"][0])
        self.assertNotIn("annotation_blob",source.load_output.call_args.kwargs["slots"])
        with self.assertRaisesRegex(RuntimeError,"5.1"):
            cs_bridge.export_subset(**options,masks="J1")
        self.sdk.api.config.get_version.return_value = "v4.7.1"
        with self.assertRaisesRegex(RuntimeError,"v5"):
            cs_bridge.client(self.one)


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.home=Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_no_setup_during_offline_or_local_checks(self):
        for args in [["--setup","--check"],["--setup","--offline"],["--login","--check"],
                     ["--login","--instance-info","x"],["--instance-info","missing.json","--setup"],
                     ["--test-connection","--offline"],["--setup","--device","mps"]]:
            with (self.subTest(args=args), patch.object(sys,"argv",["live_picker.py",*args]),
                  patch("sys.stderr",io.StringIO()), patch.object(launcher,"setup_environment") as setup,
                  self.assertRaises(SystemExit)):
                self.addCleanup(os.umask,os.umask(0o077))
                launcher.main()
            setup.assert_not_called()

    def test_private_reusable_installer(self):
        version = namedtuple("Version","major minor")(3,11)
        with (tempfile.TemporaryDirectory() as tmp,patch.object(launcher.sys,"version_info",version),
              patch.object(launcher.os,"execv",side_effect=SystemExit) as launch,
              patch.object(launcher.subprocess,"run") as run,patch("builtins.print"),
              patch.object(launcher,"_compatible_environment",side_effect=lambda env,*a: (env/".picker-requirements").is_file())):
            def install(cmd,check):
                if "venv" in cmd:
                    executable = Path(cmd[-1])/"bin"/"python"
                    executable.parent.mkdir()
                    executable.touch()
            run.side_effect=install
            for minor in ["5.1","5.1","5.0"]:
                with self.assertRaises(SystemExit):
                    launcher.setup_environment(Path(tmp),minor)
            self.assertEqual(launch.call_count,3)
            commands = [call.args[0] for call in run.call_args_list if "install" in call.args[0]]
            self.assertEqual(len(commands),2)
            for minor,cmd in zip(["5.1","5.0"],commands):
                self.assertIn("cryosparc-tools~="+minor+".0",cmd)
                self.assertIn("ultralytics==8.3.228",cmd)
                self.assertNotIn("coremltools==9.0",cmd)
                self.assertTrue(Path(cmd[0]).is_relative_to(tmp))
            with (patch.object(sys,'platform','darwin'), patch('platform.machine',return_value='arm64'),
                  patch('platform.mac_ver',return_value=('14.0',))):
                for device,enabled in [(None,'1'),('cpu','1'),(None,'0')]:
                    with patch.dict(os.environ,LIVE_PICKER_NEURAL_ENGINE=enabled), self.assertRaises(SystemExit):
                        launcher.setup_environment(Path(tmp),None,device=device)
            commands = [call.args[0] for call in run.call_args_list if "install" in call.args[0]]
            self.assertEqual(len(commands),4)
            self.assertIn("coremltools==9.0",commands[2])
            self.assertIn("numpy>=1.26,<2.4",commands[2])
            self.assertNotIn("coremltools==9.0",commands[3])

    def test_compatible_environment_rejects_a_dangling_interpreter(self):
        import platform, sysconfig, venv
        with tempfile.TemporaryDirectory() as tmp:
            env=Path(tmp)/'env'
            env.mkdir(mode=0o700)
            venv.EnvBuilder(symlinks=True,with_pip=False).create(env)
            (env/".picker-requirements").write_text("test")
            tag=f"{sysconfig.get_platform()} {platform.machine()} {sys.implementation.cache_tag}"
            self.assertTrue(launcher._compatible_environment(env,"test",tag))
            self.assertFalse(launcher._compatible_environment(env,"test","other-arch"))
            python=env/"bin/python"
            python.unlink()
            python.symlink_to(env/"removed")
            self.assertFalse(launcher._compatible_environment(env,"test",tag))

    def test_unsupported_mac_fails_before_install(self):
        with patch.object(sys,'platform','darwin'),patch('platform.machine',return_value='x86_64'), patch('subprocess.run') as run:
            with self.assertRaisesRegex(ValueError,'Rosetta'):
                launcher.setup_environment(self.home,'5.1')
            run.assert_not_called()

    def test_unusable_checkpoints_are_not_ready(self):
        with patch.dict(os.environ, LIVE_PICKER_YOLO_WEIGHTS=str(self.home/'missing.pt'),
                        LIVE_PICKER_FILAMENT_WEIGHTS=str(self.home/'empty.npz')):
            (self.home/'empty.npz').touch()
            with self.assertRaisesRegex(ValueError,'Single particles.*Filaments'):
                launcher.check_models('cpu')

    def test_version_and_retry(self):
        self.assertEqual(launcher.cs_version("v5.1.3"),"5.1")
        for version in ["4.7","5.xxx","5.1/../other"]:
            with self.assertRaises(argparse.ArgumentTypeError):
                launcher.cs_version(version)
        engine=Mock()
        engine.prepare_weights.side_effect=[URLError("down"),"ok"]
        with patch("time.sleep"), patch("builtins.print"):
            launcher.prepare_model("Test",engine)
        self.assertEqual(engine.prepare_weights.call_count,2)
        engine.prepare_weights.side_effect=ValueError("checksum")
        with self.assertRaisesRegex(ValueError,"checksum"):
            launcher.prepare_model("Test",engine)
        self.assertEqual(engine.prepare_weights.call_count,3)
