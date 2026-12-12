import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from app import parse_args
from src.inference import default_adapter, PROJECT_ROOT

class PortableTests(unittest.TestCase):
    def test_default_adapter_paths(self):
        self.assertEqual(default_adapter("abstract"), PROJECT_ROOT / "models" / "pegasus-v1")
        self.assertEqual(default_adapter("metadata"), PROJECT_ROOT / "models" / "pegasus-v2")

    def test_app_defaults(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("pegasus-v1", "pegasus-v2"):
                directory = root / name
                directory.mkdir()
                for file in ("adapter_config.json", "adapter_model.safetensors"):
                    (directory / file).touch()
            with patch("app.default_adapter", side_effect=lambda mode: root / ("pegasus-v1" if mode == "abstract" else "pegasus-v2")):
                args = parse_args([])
            self.assertEqual(args.v1, root / "pegasus-v1")
            self.assertEqual(args.v2, root / "pegasus-v2")
            self.assertEqual(args.device, "auto")
