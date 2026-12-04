from pathlib import Path

def load_manifest(manifest_path):

    with manifest_path.open("r", encoding="utf8") as f:
        relative_paths = [
            Path(line.strip())
            for line in f
            if line.strip()
        ]

    return relative_paths
