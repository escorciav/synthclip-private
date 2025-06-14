from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("VisualCloze/Graph200K",
    cache_dir='/scratch1/users/v.castillo/cache',
    split=["train", "test"],
)

import ipdb; ipdb.set_trace()
