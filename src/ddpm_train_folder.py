import os

from pathlib import Path


def prepare_train_folder(image_paths: list[Path], train_folder: Path) -> None:

    train_folder.mkdir(parents=True, exist_ok=True)

    for path in image_paths:

        dst = train_folder / path.name

        if dst.exists():
            if path.samefile(dst):
                continue
            
            raise FileExistsError(f"Destination {dst} exists and does not reference {path}.")

        os.link(path, dst)

    actual_files = {path.name.lower() for path in train_folder.iterdir()}
    expected_files = {path.name.lower() for path in image_paths}

    missing_files = expected_files - actual_files
    extra_files = actual_files - expected_files

    if actual_files != expected_files:
        raise ValueError(f"Actual files are different from expected files. \nMissing files: {missing_files} \nExtra files: {extra_files}")
    