"""Test checkpoint publication using temporary weights and release metadata."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import install_model as installer
from torch_unet import UNet3D


def write_json(path, data):
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


class InstallerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exports = tempfile.TemporaryDirectory(prefix="knee_checkpoint_exports_")
        cls.addClassCleanup(cls.exports.cleanup)
        cls.training_run = Path(cls.exports.name) / "cartilage_run"
        folder = cls.training_run / "checkpoints"
        folder.mkdir(parents=True)
        cls.source = folder / "best.pt"
        model = UNet3D(1, 3, (16, 32, 64, 128, 128), (2, 2, 2, 1), 0)
        torch.save(model.state_dict(), cls.source)
        cls.entry = {
            "checkpoint": "best.pt", "sha256": installer.sha256(cls.source), "epoch": 7,
            "source_checkpoint": "/private/training/path/best.pt",
            "inference": {"Network": "UNet2", "Unet_res_no": 0, "out_channel": 3,
                          "num_echos": 1, "specific_echos": [0], "crop_size": 16,
                          "window_size": 8, "normalize": True, "z_score": True},
        }
        write_json(folder / "manifest.json", {"schema_version": 1, "models": [cls.entry]})

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="knee_install_test_")
        self.addCleanup(temp.cleanup)
        self.app = Path(temp.name) / "release"
        self.cart = self.app / "weights/cartilage"
        self.joint = self.app / "weights/joint"
        for count, folder in ((3, self.cart), (5, self.joint)):
            folder.mkdir(parents=True)
            entry = dict(self.entry, checkpoint="original.pt", sha256="a" * 64,
                         inference=dict(self.entry["inference"], out_channel=count))
            write_json(folder / "manifest.json", {
                "schema_version": 1, "models": [entry], "default_checkpoint": "original.pt",
            })
            (folder / "SHA256SUMS").write_text(f"{'a' * 64}  original.pt\n", encoding="utf-8")
        self.release = self.app / "release_manifest.json"
        write_json(self.release, {"schema_version": 1, "supported_model_count": 2})
        self.files = [self.release, *(folder / name for folder in (self.cart, self.joint)
                                      for name in ("manifest.json", "SHA256SUMS"))]
        (self.app / "SHA256SUMS").write_text(
            "".join(f"{installer.sha256(file)}  {file.relative_to(self.app).as_posix()}\n" for file in self.files),
            encoding="utf-8",
        )

    def args(self, *flags, name="updated"):
        return ["--task", "cartilage", "--run-dir", str(self.training_run), "--name", name, *flags]

    def read(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_install_from_cli_then_promote_with_matching_checksums(self):
        runner = installer.RUNNER_DIR.relative_to(ROOT)
        for filename in ("install_model.py", "torch_unet.py", "gpu_runtime.py",
                         runner / "inference_single.py", runner / "model_catalog.py"):
            target = self.app / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / filename, target)
        subprocess.run([sys.executable, "-B", str(self.app / "install_model.py"), *self.args()],
                       cwd=self.app.parent, capture_output=True, text=True, check=True)
        self.assertEqual(self.read(self.cart / "manifest.json")["default_checkpoint"], "original.pt")
        target = self.cart / "updated.pt"
        self.assertEqual(installer.sha256(target), self.entry["sha256"])

        with patch("torch.cuda.is_available", side_effect=AssertionError("CUDA must not be queried")):
            installer.install(installer.parser().parse_args(self.args("--make-default")), self.app)
        catalog = self.read(self.cart / "manifest.json")
        self.assertEqual(catalog["default_checkpoint"], "updated.pt")
        self.assertEqual(len(catalog["models"]), 2)
        self.assertNotIn("source_checkpoint", catalog["models"][-1])
        self.assertIn(f"{self.entry['sha256']}  updated.pt", (self.cart / "SHA256SUMS").read_text())
        release = self.read(self.release)
        self.assertEqual(release["default_cartilage_model"], "weights/cartilage/updated.pt")
        self.assertEqual(release["default_meniscus_model"], "weights/joint/original.pt")
        self.assertEqual(release["supported_model_count"], 3)
        for line in (self.app / "SHA256SUMS").read_text().splitlines():
            checksum, name = line.split("  ", 1)
            self.assertEqual(checksum, installer.sha256(self.app / name))

    def test_install_explicit_joint_epoch_leaves_cartilage_default(self):
        folder = self.app.parent / "joint_checkpoints"
        folder.mkdir()
        checkpoint = folder / "epoch_007.pt"
        model = UNet3D(1, 5, (16, 32, 64, 128, 128), (2, 2, 2, 1), 0)
        torch.save(model.state_dict(), checkpoint)
        entry = dict(self.entry, checkpoint=checkpoint.name, sha256=installer.sha256(checkpoint),
                     inference=dict(self.entry["inference"], out_channel=5))
        write_json(folder / "manifest.json", {"schema_version": 1, "models": [entry]})
        args = installer.parser().parse_args(["--task", "meniscus", "--model-path", str(checkpoint),
                                              "--name", "joint_v2", "--make-default"])
        target = installer.install(args, self.app)
        self.assertEqual(target, (self.joint / "joint_v2.pt").resolve())
        self.assertEqual(installer.sha256(target), entry["sha256"])
        release = self.read(self.release)
        self.assertEqual(release["default_meniscus_model"], "weights/joint/joint_v2.pt")
        self.assertEqual(release["default_cartilage_model"], "weights/cartilage/original.pt")

    def test_replace_required_even_with_checkpoint_missing_locally(self):
        args = self.args(name="original.pt")
        with self.assertRaises(FileExistsError):
            installer.install(installer.parser().parse_args(args), self.app)
        installer.install(installer.parser().parse_args([*args, "--replace"]), self.app)
        self.assertEqual(installer.sha256(self.cart / "original.pt"), self.entry["sha256"])
        self.assertEqual(self.read(self.release)["supported_model_count"], 2)

    def test_write_failure_rolls_back_binary_and_metadata(self):
        sums = self.app / "SHA256SUMS"
        before = {file: file.read_bytes() for file in [*self.files, sums]}
        actual_replace = installer.os.replace

        def fail_release_sums(source, target):
            if target == sums:
                raise OSError("simulated release checksum write failure")
            return actual_replace(source, target)

        with patch.object(installer.os, "replace", side_effect=fail_release_sums):
            with self.assertRaisesRegex(OSError, "checksum write failure"):
                installer.install(installer.parser().parse_args(self.args("--make-default")), self.app)
        self.assertEqual(before, {file: file.read_bytes() for file in before})
        self.assertFalse((self.cart / "updated.pt").exists())
        self.assertFalse(list((self.app / "weights").glob(".install*")))


if __name__ == "__main__":
    unittest.main()
