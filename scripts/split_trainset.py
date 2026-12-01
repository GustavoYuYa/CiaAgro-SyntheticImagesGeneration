
from pathlib import Path

import argparse
import os
import pandas as pd
import random

SEED = 42

target_classes = [
    "Microsphaera_diffusa",
    "Peronospora_manshurica",
    "Phakopsora_pachyrhizi"
]

target_sizes = [100, 300, 500, 700, 1000]


def main():

    parser = argparse.ArgumentParser(
        description="Split the train set on the desired proportion"
    )

    parser.add_argument("--split-metadata", type=Path, required=True)
    parser.add_argument("--split-save", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("C:/GitHub_CiaAgro/dataset_huggingface"))

    args = parser.parse_args()

    md = []
    pm = []
    pp = []
    
    metadata = pd.read_csv(args.split_metadata)
    train_metadata = metadata.loc[metadata["split"]=="train"]

    for _, line in train_metadata.iterrows():

        rel_path = line["path"]
        path = os.path.join(Path(args.dataset_root), Path(rel_path))

        if (line["label"] == 0):
             md.append(path)
        elif (line["label"] == 1):
            pm.append(path)
        elif (line["label"] == 2):
            pp.append(path)
        else:
            raise Exception(f"Invalid label: {line['label']}")

    print(f"Microsphaera_diffusa: {len(md)} -- Peronospora_manshurica: {len(pm)} -- Phakopsora_pachyrhizi: {len(pp)}")

    if(len(md) < max(target_sizes) or len(pm) < max(target_sizes) or len(pp) < max(target_sizes)):
        raise Exception("There aren't enough images")
    
    md.sort()
    pm.sort()
    pp.sort()

    rng = random.Random(SEED)
    rng.shuffle(md)
    rng.shuffle(pm)
    rng.shuffle(pp)

    all_images = [md, pm, pp]

    for idx in range(0, len(all_images)):

        split_folder = os.path.join(Path(args.split_save), Path(target_classes[idx]))
        os.makedirs(split_folder, exist_ok=True)

        for num in target_sizes:

            selected = all_images[idx][:num]
            output_file = os.path.join(split_folder, Path(f"{num}.txt"))

            with open(output_file, "w", encoding="utf8") as f:

                for filename in selected:
                    f.write(filename + "\n")
        

if __name__ == "__main__":
    main()