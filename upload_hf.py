"""Script used to upload dataset to Hugging Face Hub.

Tip: Using SynthCI-30M hack? Split your archive (e.g., Zip files) into 5G
chunks to avoid issues with large files.
"""
import json
import shutil
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi, Repository

def HACKY_CHECK(local_dir):
    former_dataset_info = local_dir / "data" / "train"/ "dataset_info.json"
    if not former_dataset_info.exists():
        return False

    with open(former_dataset_info, "r") as f:
        dataset_info = json.load(f)
    checksums = dataset_info.get("download_checksums", {})
    if isinstance(checksums.get("/scratch2/datasets/flux-boreal/3m.csv"), dict):
        return True

    return False

def main(repo_name, data_index, img_archive, local_dir=None):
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

    # (maybe) Load your dataset, save the dataset to the repository    
    if data_index.exists():
        if HACKY_CHECK(Path(repo.local_dir)):
            print(f"Data index already exists, sync & track skipped.")
        else:
            shutil.move(str(data_index), repo.local_dir)
            print(f"{data_index} moved onto {repo.local_dir}")
            dataset = load_dataset('csv', data_files={'train': data_index.name}, delimiter='\t')
            dataset.save_to_disk(dataset_path)
            print(f"maybe dumped as parquet")
    else:
        raise ValueError(f"Data index file {data_index} does not exist.")

    if all(map(lambda x: x.exists(), img_archive)):
        for file_i in img_archive:
            shutil.move(file_i, repo.local_dir)
        print(f"{img_archive} moved onto {repo.local_dir}")
    else:
        raise ValueError(f"{img_archive} not found, images won't be uploaded")

    repo.git_add(auto_lfs_track=True)
    # Is the 2nd time the one?
    repo.git_commit("Add dataset and images tar")
    repo.git_push()


if __name__ == "__main__":
    repo_name = "escorciav/synthcix-3m_br"
    data_index = Path('/scratch2/datasets/flux-boreal/3m.csv')
    img_archive = list(
        Path('/scratch2/datasets/flux-boreal').glob('flux-boreal.zip.part-*'))
    local_dir = Path('/scratch2/datasets/synthcix-3m_br')
    main(repo_name, data_index, img_archive, local_dir)
    print(f"Dataset and images tar uploaded to {repo_name}")