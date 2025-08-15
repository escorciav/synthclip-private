"""Script used to upload dataset to Hugging Face Hub.

Tip: Using SynthCI-30M hack? Split your archive (e.g., Zip files) into 5G
chunks to avoid issues with large files.
"""
import json
import shutil
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi, Repository

DEFAULT_DATADIR = Path("/scratch2/datasets/flux-boreal")
DEFAULT_DATASET_INDEX = DEFAULT_DATADIR / "3m.csv"


def HACKY_CHECK(local_dir, dataset_index_file=DEFAULT_DATASET_INDEX):
    """Check if the dataset index is already in the local directory."""
    if dataset_index_file.exists() and dataset_index_file == DEFAULT_DATASET_INDEX:
        former_dataset_info = local_dir / "data" / "train" / "dataset_info.json"
        if not former_dataset_info.exists():
            return False

        with open(former_dataset_info, "r") as f:
            dataset_info = json.load(f)
        checksums = dataset_info.get("download_checksums", {})
        if isinstance(checksums.get(dataset_index_file), dict):
            return True
    else:
        return False

    return False

def main(repo_name, data_index, img_archive, local_dir=None,
         commit_msg="Add dataset and images tar"):
    if local_dir is None:
        local_dir = Path(repo_name).name
    if not isinstance(img_archive, (list, tuple)):
        img_archive = [img_archive]

    api = HfApi()
    repo_url = api.create_repo(
        repo_id=repo_name,
        repo_type="dataset",
        exist_ok=True,
    )

    repo = Repository(local_dir=local_dir, clone_from=repo_url)
    dataset_path = Path(repo.local_dir)
    dataset_path.mkdir(parents=True, exist_ok=True)
    repo.git_pull()

    # (maybe) Load your dataset, save the dataset to the repository
    import ipdb; ipdb.set_trace()
    if isinstance(data_index, Path) and data_index.exists():
        if HACKY_CHECK(Path(repo.local_dir), data_index):
            print(f"Data index already exists, sync & track skipped.")
        else:
            data_index_local = Path(repo.local_dir) / data_index.name
            if not data_index_local.exists():
                # Necessary to copy the data index file to the local repo directory?
                shutil.copy(data_index, data_index_local)
                print(f"{data_index} moved onto {repo.local_dir}")
            data_files = {"train": data_index.name}
            if data_index.name != "3m.csv":
                data_files = data_index
            dataset = load_dataset('csv', data_files=data_files, delimiter='\t')
            dataset.save_to_disk(dataset_path)
            print(f"Maybe dumped as parquet?")
    elif isinstance(data_index, pd.DataFrame):
        dataset = data_index
        dataset.save_to_disk(dataset_path)
        print(f"Maybe dumped as parquet?")
    else:
        raise ValueError(f"Data index file {data_index} does not exist.")

    if all(map(lambda x: x.exists(), img_archive)):
        for file_i in img_archive:
            shutil.move(file_i, repo.local_dir)
        print(f"{img_archive} moved onto {repo.local_dir}")
    else:
        raise ValueError(f"{img_archive} not found, images won't be uploaded")

    repo.git_add(auto_lfs_track=True)
    repo.git_commit(commit_msg)
    repo.git_push()


if __name__ == "__main__":
    import pandas as pd

    repo_name = "escorciav/synthcix-3m_br"
    data_dir = DEFAULT_DATADIR
    local_dir = Path('/scratch2/datasets/synthcix-3m_br')
    for data_index_name, img_prefix_wildcard, commit_msg in [
        # ('3m.csv', local_dir / 'flux-boreal.zip.part-*', 'Add boreal 3m'),
        ('dev_cfg-2.5.csv', 'dev_cfg-2.5.zip.part-*', 'Add dev1 cfg:2.5'),
        ('cfg-2.csv', 'cfg-2.zip.part-*', 'Add boreal cfg:2'),
        ('dev_cfg-3.5.csv', 'dev_cfg-3.5.zip.part-*', 'Add dev1 cfg:3.5'),
        ]:
        print(f'Processing {data_index_name} with images {img_prefix_wildcard}')
        data_index = data_dir / data_index_name
        img_archive = list(data_dir.glob(img_prefix_wildcard))
        data_index = pd.read_csv(data_index, sep='\t', header=None)
        print(data_index.head())
        expected_columns = ["filename", "caption_idx", "img_idx", "seed", "width", "height"]
        if len(data_index.columns) == len(expected_columns):
            data_index.columns = expected_columns
        else:
            raise ValueError(f"Data index csv: {data_index} does not have the expected format. Expected {len(expected_columns)} columns, got {len(df.columns)}.")
        main(repo_name, data_index, img_archive, local_dir, commit_msg)
        print(f'Dataset and images tar uploaded to {repo_name}')
