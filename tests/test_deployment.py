"""Offline deployment contract tests; no cloud calls or credentials."""

import json
import os
import unittest
from unittest.mock import patch

from deploy.render_ecs_task import render
from serve import configured_port


class DeploymentTests(unittest.TestCase):
    def test_default_and_platform_port(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(configured_port(), 8000)
        with patch.dict(os.environ, {"PORT": "8080"}):
            self.assertEqual(configured_port(), 8080)

    def test_invalid_port_rejected(self):
        for port in ("zero", "0", "-1", "65536"):
            with self.subTest(port=port), patch.dict(os.environ, {"PORT": port}):
                with self.assertRaises(ValueError):
                    configured_port()

    def test_ecs_task_template(self):
        # Fictional identifiers exercise the template locally.
        task = render("123456789012.dkr.ecr.ap-south-1.amazonaws.com/titanic:demo",
                      "arn:aws:iam::123456789012:role/example", "ap-south-1", "/ecs/demo")
        container = task["containerDefinitions"][0]
        self.assertEqual(task["networkMode"], "awsvpc")
        self.assertEqual(task["requiresCompatibilities"], ["FARGATE"])
        self.assertNotIn("taskRoleArn", task)
        self.assertTrue(container["readonlyRootFilesystem"])
        self.assertEqual(container["user"], "10001:10001")
        self.assertEqual(container["portMappings"][0]["containerPort"], 8000)
        self.assertEqual(container["portMappings"][0]["containerPort"],
                         int(container["environment"][0]["value"]))
        self.assertEqual(container["healthCheck"]["command"],
                         ["CMD", "python", "serve.py", "--healthcheck"])
        self.assertNotIn("${", json.dumps(task))
        with self.assertRaises(ValueError):
            render("", "example", "ap-south-1", "/ecs/demo")


if __name__ == "__main__":
    unittest.main()
