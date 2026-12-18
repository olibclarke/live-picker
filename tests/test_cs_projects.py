# SPDX-License-Identifier: AGPL-3.0-only
"""The project chooser must see exactly the signed-in user's projects."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import cs_bridge


class ProjectListTests(unittest.TestCase):
    @patch.object(cs_bridge, "client")
    def test_paginated_controllers_return_only_numeric_ids_and_titles(self, client):
        # The SDK returns an iterator, with pages of ten projects.
        def projects():
            for n in range(12, 0, -1):
                yield SimpleNamespace(uid=f"P{n}", title=f" Sample {n} Å ", dir="/private")
            yield SimpleNamespace(uid="P3", title="Sample 3 Å")
            yield SimpleNamespace(uid="P13", title=None)
            yield SimpleNamespace(uid="bad", title="invalid")

        find = Mock(return_value=projects())
        client.return_value = SimpleNamespace(find_projects=find), "v5.1.0"
        result = cs_bridge.list_projects()
        self.assertEqual(result, [
            {"project": f"P{n}", "title": f"Sample {n} Å"} for n in range(1, 13)
        ] + [{"project": "P13", "title": ""}])
        client.assert_called_once_with(Path.home() / "instance_info.json")
        find.assert_called_once_with()

    @patch.object(cs_bridge, "client")
    def test_never_caches_another_accounts_projects(self, client):
        first = cs_bridge.Login("https://example.test", "one@example.test")
        second = cs_bridge.Login("https://example.test", "two@example.test")
        a = SimpleNamespace(uid="P1", title="First")
        b = SimpleNamespace(uid="P1", title="Other")
        client.side_effect = [
            (SimpleNamespace(find_projects=lambda: iter([a])), "v5.1.0"),
            (SimpleNamespace(find_projects=lambda: iter([b])), "v5.1.0"),
            (SimpleNamespace(find_projects=lambda: iter([])), "v5.1.0"),
        ]
        self.assertEqual(cs_bridge.list_projects(instance_info=first), [{"project": "P1", "title": "First"}])
        self.assertEqual(cs_bridge.list_projects(instance_info=second), [{"project": "P1", "title": "Other"}])
        self.assertEqual(cs_bridge.list_projects(instance_info=first), [])
        self.assertEqual(client.call_args_list, [call(first), call(second), call(first)])

    @patch.object(cs_bridge, "client")
    def test_failed_next_page_exposes_no_server_detail_or_partial_results(self, client):
        def projects():
            yield SimpleNamespace(uid="P1", title="Unused")
            raise RuntimeError("private detail")

        client.return_value = SimpleNamespace(find_projects=projects), "v5.1.0"
        with self.assertRaisesRegex(RuntimeError, "Could not list CryoSPARC projects") as error:
            cs_bridge.list_projects()
        self.assertNotIn("private detail", str(error.exception))
        self.assertTrue(error.exception.__suppress_context__)

    @patch.dict(os.environ, LIVE_PICKER_SERVER_WORKER="1")
    def test_worker_without_login_never_uses_personal_credentials(self):
        with self.assertRaisesRegex(RuntimeError, "session unavailable"):
            cs_bridge.list_projects()


if __name__ == "__main__":
    unittest.main()
