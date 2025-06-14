CONDA_ENV="clip-bench"
if conda env list | grep -q "$CONDA_ENV"; then
    echo "Activating conda env $CONDA_ENV..."
    # source ~/install/bin/miniconda3/bin/activate
    conda activate clip-bench
else
    echo "Conda env $CONDA_ENV not found, not activating a 💩"
fi
if ! python -c "import clip_benchmark" 2>/dev/null && [ -d clip-benchmark ]; then export PYTHONPATH=$PYTHONPATH:$PWD/clip-benchmark; fi

##############################################################################
# SynthCLIP, G-Synth-Scaling in sugarcrepe benchmark
# https://github.com/hammoudhasan/SynthCLIP/issues/6#issuecomment-2462621316
##############################################################################
#!/bin/bash

# Define the model and pretrained settings
# model="ViT-B-16"
# model_name=vitb16-oai
# pretrained="openai"
# model_name=vitb16-scaling-syn-real
# pretrained="logs/scaling_syn_real/371M.pt"
# model_name=vitb16-scaling-syn
# pretrained="logs/scaling_syn/371M.pt"
# dataset_root="/home/SERILOCAL/v.castillo/datasets/coco"
# SugarCrepe the tasks by default all, i.e., --task=auto
# tasks=("add_att" "add_obj" "replace_att" "replace_obj" "replace_rel" "swap_att" "swap_obj")

# Construct the dataset and output paths
# dataset="sugar_crepe"
# dataset="sugar_crepe/$task"
# output="${model_name}_{dataset}.json"

# Run the command
# clip_benchmark eval --model $model --pretrained $pretrained \
#   --dataset=$dataset --output=$output --dataset_root $dataset_root
# Debugging
# python -m ipdb clip-benchmark/clip_benchmark/cli.py eval --model_type synthclip --pretrained $pretrained --dataset=$dataset --output=$output --dataset_root $dataset_root --num_workers 0

##############################################################################
# model & dataset txt-files benchmarking
##############################################################################

# clip_benchmark eval \
#     --pretrained_model ./models-1.txt \
#     --dataset ./datasets-1.txt \
#     --dataset_root "./root/{dataset}" \
#     --model_type auto \
#     --output "debug/{dataset}{pretrained}{model}{language}{task}.json"

# sugar_crepe/add_att
# sugar_crepe/add_obj
# sugar_crepe/replace_att
# sugar_crepe/replace_obj
# sugar_crepe/replace_rel
# sugar_crepe/swap_att
# sugar_crepe/swap_obj
mkdir -p week3
python -m ipdb -c continue clip-benchmark/clip_benchmark/cli.py eval \
    --pretrained_model ./models-1.txt \
    --dataset ./datasets-1.txt \
    --dataset_root "./root/{dataset}" \
    --model_type auto --skip_existing \
    --output "week3/{dataset}_{pretrained_full_path}_{model}_{language}_{task}.json"

python -m ipdb -c continue clip-benchmark/clip_benchmark/cli.py build week3/*.json --output week3/summary_3m.csv

# Debugging
# python -m ipdb clip-benchmark/clip_benchmark/cli.py eval \
#     --pretrained_model ./models.txt \
#     --dataset ./datasets.txt \
#     --dataset_root "./root/{dataset}" \
#     --model_type auto \
#     --output "aja_{dataset}_{task}_{model}_{pretrained}.json"
    # "dataset}{pretrained}{model}{language}{task}.json'"
