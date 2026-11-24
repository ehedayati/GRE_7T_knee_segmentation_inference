#!/usr/bin/env python3
"""Install an exported training checkpoint into the knee segmentation release."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
RUNNER_DIR = ROOT / "verified_meniscus_and_cartilage_models_2026-11-11"
sys.path.insert(0, str(RUNNER_DIR))

from model_catalog import FALLBACKS, ROLE_FOLDERS, default_checkpoint, read_catalog

MODEL_SUFFIXES = (".pt", ".pth", ".ckpt")


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=ROLE_FOLDERS, required=True)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="Training run with a checkpoints/ folder")
    source.add_argument("--model-path", type=Path, help="Exported checkpoint with adjacent manifest.json")
    cli.add_argument("--checkpoint", help="With --run-dir, choose best (default), last, or an epoch filename")
    cli.add_argument("--name", help="Name in the Networks menu, optionally ending in .pt")
    cli.add_argument("--replace", action="store_true", help="Replace a checkpoint already using this name")
    cli.add_argument("--make-default", action="store_true", help="Make this the default for its role")
    return cli


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_checkpoint(args):
    if args.model_path is not None:
        if args.checkpoint is not None:
            raise ValueError("--checkpoint requires --run-dir")
        path = args.model_path.expanduser()
    else:
        filename = args.checkpoint if args.checkpoint is not None else "best"
        if not filename or filename in (".", "..") or re.search(r"[/\\]", filename) or Path(filename).name != filename:
            raise ValueError("--checkpoint must be a filename in checkpoints/")
        if not filename.lower().endswith(MODEL_SUFFIXES):
            filename += ".pt"
        path = args.run_dir.expanduser() / "checkpoints" / filename

    # Keep the exported filename for its adjacent manifest, including for symlinks.
    if path.suffix.lower() not in MODEL_SUFFIXES:
        raise ValueError("Choose an exported .pt, .pth or .ckpt checkpoint")
    return path.absolute()


def source_entry(path, task):
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    catalog = read_catalog(path.parent)
    entry = next((item for item in catalog["models"] if item["checkpoint"] == path.name), None)
    if entry is None:
        raise ValueError(f"{path.name} has no entry in {path.parent / 'manifest.json'}")
    if not isinstance(entry.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
        raise ValueError("Source manifest needs the exported checkpoint's SHA-256")

    config = entry.get("inference")
    expected_classes = 3 if task == "cartilage" else 5
    if not isinstance(config, dict) or config.get("Network") not in ("UNet", "UNet2") or config.get("out_channel") != expected_classes:
        raise ValueError(f"{task} requires a UNet or UNet2 with {expected_classes} output classes")
    echoes = config.get("specific_echos")
    if (
        not isinstance(echoes, list) or not echoes or any(type(index) is not int or index < 0 for index in echoes)
        or len(set(echoes)) != len(echoes) or config.get("num_echos") != len(echoes)
    ):
        raise ValueError("Invalid echo indices or count in the source manifest")
    for field, minimum in (("Unet_res_no", 0), ("crop_size", 1), ("window_size", 1)):
        if type(config.get(field)) is not int or config[field] < minimum:
            raise ValueError(f"Invalid {field} in the source manifest")
    for field in ("normalize", "z_score"):
        if type(config.get(field)) is not bool:
            raise ValueError(f"Source manifest needs an explicit {field} setting")
    return entry


def installed_name(args, source, checksum):
    if args.name is not None:
        stem = args.name.removesuffix(".pt")
    else:
        label = args.run_dir.name if args.run_dir else source.parent.name
        stem = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{args.task}_{label}_{source.stem}_{checksum[:8]}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", stem):
        raise ValueError("--name must be a filename without spaces or directory separators")
    return stem + ".pt"


@contextmanager
def installation_lock(weights):
    lock = weights / ".install.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"Installation locked at {lock}. Check for another installer before clearing a stale lock.") from error
    try:
        yield
    finally:
        lock.rmdir()


class RollbackError(RuntimeError):
    """Keep the staging folder if any backup could not be restored."""


def commit_files(stage, replacements):
    backups = {}
    for target in replacements:
        if target.exists():
            backup = stage / f"backup_{len(backups)}_{target.name}"
            shutil.copyfile(target, backup)
            backups[target] = backup
    written = []
    try:
        for target, prepared in replacements.items():
            os.replace(prepared, target)
            written.append(target)
    except BaseException as error:
        failed = []
        for target in reversed(written):
            try:
                if target in backups:
                    os.replace(backups[target], target)
                else:
                    target.unlink()
            except OSError as restore_error:
                failed.append(str(restore_error))
        if failed:
            raise RollbackError(f"Could not restore {', '.join(failed)}. Backups are in {stage}.") from error
        raise


def stage_metadata(stage, package, folder, task, catalog):
    role_manifest = stage / "manifest.json"
    role_manifest.write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8", newline="\n")
    for entry in catalog["models"]:
        checksum = entry.get("sha256")
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError(f"Invalid catalog checksum for {entry['checkpoint']}")
    role_sums = stage / "checkpoint_sums"
    role_sums.write_text("".join(f"{item['sha256']}  {item['checkpoint']}\n" for item in catalog["models"]),
                         encoding="utf-8", newline="\n")

    release_path = package / "release_manifest.json"
    release = json.loads(release_path.read_text(encoding="utf-8"))
    release["supported_model_count"] = len(catalog["models"])
    for role, directory in ROLE_FOLDERS.items():
        role_folder = package / "weights" / directory
        if role == task:
            checkpoint = folder / catalog["default_checkpoint"]
        else:
            release["supported_model_count"] += len(read_catalog(role_folder)["models"])
            checkpoint = default_checkpoint(role_folder, FALLBACKS[role])
        release[f"default_{role}_model"] = checkpoint.relative_to(package).as_posix()
    release_manifest = stage / release_path.name
    release_manifest.write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8", newline="\n")

    replacements = {folder / "manifest.json": role_manifest, folder / "SHA256SUMS": role_sums,
                    release_path: release_manifest}
    checksums = package / "SHA256SUMS"
    rows = dict((name, digest) for digest, name in
                (line.split("  ", 1) for line in checksums.read_text(encoding="utf-8").splitlines() if line))
    for path, staged in replacements.items():
        rows[path.relative_to(package).as_posix()] = sha256(staged)
    release_sums = stage / "release_sums"
    release_sums.write_text("".join(f"{rows[name]}  {name}\n" for name in sorted(rows)),
                            encoding="utf-8", newline="\n")
    replacements[checksums] = release_sums
    return replacements


def install(args, package=ROOT):
    source = source_checkpoint(args)
    entry = source_entry(source, args.task)
    checksum = entry["sha256"]
    name = installed_name(args, source, checksum)

    package = package.resolve()
    weights = package / "weights"
    folder = weights / ROLE_FOLDERS[args.task]
    target = folder / name
    with installation_lock(weights):
        catalog = read_catalog(folder)
        current_default = default_checkpoint(folder, FALLBACKS[args.task]).name
        old_entry = next((item for item in catalog["models"] if item["checkpoint"] == name), None)
        has_target = target.exists()
        if target.is_symlink() or (has_target and not target.is_file()):
            raise ValueError(f"Choose a different --name. The target is not a regular checkpoint: {target}")
        copy_needed = not has_target or sha256(target) != checksum
        entry_changed = old_entry is not None and (
            old_entry["sha256"] != checksum or old_entry["inference"] != entry["inference"]
        )
        if (entry_changed or (has_target and copy_needed)) and not args.replace:
            raise FileExistsError(f"{name} already has different weights or settings. Choose another --name or pass --replace.")

        stage = weights / f".install-{uuid4().hex}"
        stage.mkdir()
        retain = False
        try:
            prepared = stage / name
            shutil.copyfile(source, prepared)
            if sha256(prepared) != checksum:
                raise ValueError("Copied checkpoint SHA-256 differs from the source manifest. Choose a completed export.")
            import torch
            from inference_single import load_model
            load_model(SimpleNamespace(**entry["inference"]), prepared, torch.device("cpu"))

            # Keep release metadata portable and preserve catalog order.
            model = {key: entry[key] for key in ("epoch", "validation_dice", "recorded_mean_dice", "inference") if key in entry}
            model.update(checkpoint=name, name=Path(name).stem, sha256=checksum, bytes=prepared.stat().st_size)
            if old_entry is None:
                catalog["models"].append(model)
            elif entry_changed:
                catalog["models"][catalog["models"].index(old_entry)] = model
            catalog["default_checkpoint"] = name if args.make_default else current_default

            replacements = {target: prepared} if copy_needed else {}
            replacements.update(stage_metadata(stage, package, folder, args.task, catalog))
            commit_files(stage, replacements)
        except RollbackError:
            retain = True
            raise
        finally:
            if not retain:
                resolved = stage.resolve()
                if resolved.parent != weights.resolve() or not resolved.name.startswith(".install-"):
                    raise RuntimeError(f"Unexpected installation staging location: {resolved}")
                shutil.rmtree(resolved)

    print(f"Installed {target}")
    print(f"Default {args.task} checkpoint: {catalog['default_checkpoint']}")
    print("Reload the UI to refresh Networks.")
    return target


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        install(args)
    except Exception as error:
        cli.exit(1, f"Model installation failed: {error}\n")


if __name__ == "__main__":
    main()
