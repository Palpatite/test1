"""Locate compact seed filenames while accepting older grid/layout names."""
from pathlib import Path


def seed_grid(directory):
    directory = Path(directory)
    compact = directory/(directory.name+'.json')
    return compact if compact.is_file() else directory/'grid.json'


def seed_image(directory):
    directory = Path(directory)
    compact = directory/(directory.name+'.png')
    return compact if compact.is_file() else directory/'layout.png'


def compact_seed_files(directory):
    directory = Path(directory)
    if directory.name.startswith('随机') and directory.name[2:].isdigit():
        for old, suffix in (('grid.json', '.json'), ('layout.png', '.png')):
            source, target = directory/old, directory/(directory.name+suffix)
            if source.is_file():
                if target.exists():
                    raise FileExistsError(target)
                source.rename(target)
