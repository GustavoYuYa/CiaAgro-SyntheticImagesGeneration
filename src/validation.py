from pathlib import Path


def validate_images(image_paths: list[Path], num: int) -> None:

    if len(image_paths) != num:
        raise ValueError(f"image_path size -- {len(image_paths)} and num -- {num} don't match.")

    for image_path in image_paths:

        if not image_path.is_file():
            raise FileNotFoundError(f"{image_path} is not a file / doesn't exist.")

    unique_paths = set(image_paths)

    if len(unique_paths) != len(image_paths):
        raise ValueError(f"Duplicated paths")

    unique_names = {path.name.lower() for path in image_paths}

    if len(unique_names) != len(image_paths):
        raise ValueError("Different source files have the same destination filename.")
        