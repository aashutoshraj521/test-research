import json
import subprocess
import sys
import unittest


class CLITests(unittest.TestCase):
    def invoke(self, *args, bare=False):
        interpreter = [sys.executable, "-S"] if bare else [sys.executable]
        return subprocess.run([*interpreter, "-m", "viper_osr", *args],
                              capture_output=True, text=True, check=False)

    def test_validate_profiles_without_ml_libraries_or_data(self):
        for name in ("ViPER-released-reference", "VIT-E01", "VIT-E02", "VIT-A01", "VIT-A02"):
            result = self.invoke("validate-config", name, bare=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(json.loads(result.stdout)["training_authorized_by_default"])

    def test_training_checks_authorization_before_loading_ml_libraries(self):
        result = self.invoke("train", "VIT-E01", "--manifest", "absent", bare=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--authorize-training", result.stderr)
        result = self.invoke("train", "VIT-A01", "--authorize-training", bare=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--authorize-ablation", result.stderr)

    def test_missing_manifest_is_reported(self):
        result = self.invoke("validate-data", "VIT-E01")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Missing instance manifest", result.stderr)

    def test_imports_do_not_access_network(self):
        code = """import socket, sys
def network(*args, **kwargs):
    raise AssertionError('unexpected network access')
socket.create_connection = network
socket.socket.connect = network
import viper_osr.config, viper_osr.data, viper_osr.engine, viper_osr.metrics
import viper_osr.model, viper_osr.objective, viper_osr.semantic
from viper_osr.model import build_model
build_model(dict(model='vit_base_patch16_224', resolution=224, initialization='random',
                 prompt_tokens=10, prompt_dropout=0, position_mode='released'), 2)
"""
        result = subprocess.run([sys.executable, "-c", code], check=False,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
