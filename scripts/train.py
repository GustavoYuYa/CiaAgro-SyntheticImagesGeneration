import argparse
import yaml
import shutil
import gc
import torch

from pathlib import Path

from src.ddpm_manifest import load_manifest
from src.ddpm_train_folder import prepare_train_folder
from src.validation import validate_images
from src.model import build_model
from src.trainer import train_ddpm
from utils.seed import set_seed


def main():

    parser = argparse.ArgumentParser(
        description="DDPM model training"
    )

    parser.add_argument("--dataset-root", type=Path, default=Path(r"D:\CiaAgro2026\dataset_huggingface\filtered_cropped_images\Normal"))
    parser.add_argument("--split-root", type=Path, default=Path(r"D:\CiaAgro2026\CiaAgro-SyntheticImagesGeneration\trainset_split"))
    parser.add_argument("--save-models", type=Path, default=Path(r"D:\CiaAgro2026\CiaAgro-SyntheticImagesGeneration\checkpoints_v2"))
    # Alterar o endereço default de train-folder
    parser.add_argument("--train-folder", type=Path, default=Path(r"C:\GitHub_CiaAgro\DDPM-ImageGeneration\train_imgs_folder"))
    parser.add_argument("--config", type=Path, default=Path("configs/ddpm.yaml"))
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    classes = config["experiments"]["classes"]
    nums = config["dataset_sizes"]

    for classe in classes:

        print(f"Training DDPM -- class: {classe}\n")

        for num in nums:

            manifest_path = args.split_root / classe / f"{num}.txt"

            relative_paths = load_manifest(manifest_path)

            image_paths = [
                args.dataset_root / relative_path
                for relative_path in relative_paths
            ]

            validate_images(image_paths, num)

            train_folder = args.train_folder / classe / str(num)
        

            prepare_train_folder(image_paths, train_folder)

            save_folder = args.save_models / classe / str(num)
            save_folder.mkdir(parents=True, exist_ok=True)

            shutil.copy2(args.config, save_folder / "config.txt")

            shutil.copy2(manifest_path, save_folder / "manifest.txt")

            set_seed(config["seed"])

            diffusion = build_model(config)

            try:
                success = train_ddpm(diffusion, config, train_folder, save_folder)

            finally:
                del diffusion
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if success:
                print(f"\nTrain finished: class -- {classe} and num -- {num}\n")
            else:
                print(f"\nTrain failed: class -- {classe} and num -- {num}\n")

if __name__ == "__main__":
    main()
