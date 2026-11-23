"""Standalone model catalogs and default selection; standard library only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROLE_FOLDERS={'cartilage':'cartilage','meniscus':'joint'}
FALLBACKS={'cartilage':'cartilage_only.pt','meniscus':'joint_unet_4echo_five_losses.pt'}


def safe_checkpoint_path(folder,name):
    folder=Path(folder).resolve()
    if not isinstance(name,str) or not name or Path(name).name!=name or '/' in name or '\\' in name:
        raise ValueError('Catalog checkpoint must be a filename, not a path')
    path=(folder/name).resolve()
    if path.parent!=folder:
        raise ValueError('Catalog checkpoint must stay inside its weights directory')
    return path


def read_catalog(folder):
    with (Path(folder)/'manifest.json').open(encoding='utf-8') as handle:
        catalog=json.load(handle)
    if catalog.get('schema_version')!=1 or not isinstance(catalog.get('models'),list):
        raise ValueError('Expected a schema-version-1 model catalog')
    names=[entry['checkpoint'] for entry in catalog['models']]
    if len(names)!=len(set(names)):
        raise ValueError('Duplicate checkpoint filenames in model catalog')
    for name in names:safe_checkpoint_path(folder,name)
    return catalog


def default_checkpoint(folder,fallback):
    folder=Path(folder).resolve()
    if not (folder/'manifest.json').is_file():
        return safe_checkpoint_path(folder,fallback)
    catalog=read_catalog(folder)
    names=[entry['checkpoint'] for entry in catalog['models']]
    name=catalog.get('default_checkpoint')
    if name is None:
        name=fallback if fallback in names else (names[0] if names else fallback)
    if name not in names:
        raise ValueError('Default checkpoint is missing from its model catalog')
    return safe_checkpoint_path(folder,name)


def main():
    parser=argparse.ArgumentParser(description='Print the standalone package default checkpoint path')
    parser.add_argument('--task',choices=ROLE_FOLDERS,required=True)
    parser.add_argument('--package-dir',type=Path,default=HERE.parent)
    args=parser.parse_args()
    try:
        path=default_checkpoint(args.package_dir/'weights'/ROLE_FOLDERS[args.task],FALLBACKS[args.task])
        if not path.is_file():raise FileNotFoundError(f'Checkpoint not found: {path}')
        print(path)
    except Exception as error:parser.exit(1,f'Model catalog: {error}\n')


if __name__=='__main__':main()
