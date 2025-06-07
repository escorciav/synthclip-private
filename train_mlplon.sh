exec 1> >(tee -a "training_$(date +%Y%m%d_%H%M%S).log")
exec 2>&1
set -x
[ -z "$HOME_HAA" ] && HOME_HAA=/gpfs-volume/haa-volume/users/v.castillo
WORKDIR=$HOME_HAA/projects/synthclip
num_gpus=8
batch_size="256 --update-freq 2"  # V100:32GB
DATASET=flux-boreal-3m  # choices are: flux-boreal-{0.3,3}m,synthci-30-{0.3,3}m,cc{3,12}m,...
export ROOT_DATA_PATH=/gpfs-volume/ba-volume/datasets
export IMAGENET_VAL_ROOT=/gpfs-volume/ba-volume/y.ouali/imagenet/val
# MODEL_CACHE_PATH=/fss-me/model-zoo
LOG_DIR=$WORKDIR/slip_logs
EXP_NAME=vitb16-synthclip-scratch-fxb3m
TRAIN_DATA_PARAMS="--dataset $DATASET"
# Default?
TRAIN_PARAMS="--workers 6 --epochs 40 --warmup-epochs 1 --batch-size $batch_size --lr 5e-4 --wd 0.5"
WANDB="--wandb"
# Debug
# TRAIN_PARAMS="--workers 6 --epochs 1 --warmup-epochs 1 --batch-size $batch_size --lr 5e-4 --wd 0.5"
# WANDB=""
WANDB_KEY=$HOME_HAA/.netrc

echo Setting up conda environment...
set +x
if [ -f "$HOME_HAA/activate_synthclip.sh" ]; then
    source "$HOME_HAA/activate_synthclip.sh"
elif [ -d ~/miniconda3 ]; then
    source ~/miniconda3/bin/activate
    conda activate synthclip-train
else
    echo "No conda environment found. Please set up the environment first." 
    exit 1
fi
conda info
cd $WORKDIR/Training || { echo "Cannot access $WORKDIR/Training"; exit 1; }
# wadbn setup
[ ! -f ~/.netrc ] && [ -f "$WANDB_KEY" ] && ln -s "$WAND_KEY" ~/.netrc
[ -z "$WORKDIR" ] && export WANDB_MODE=offline

# if [[ -n $CCXM_SUFIX ]]; then
#     echo "CCXM_SUFIX: $CCXM_SUFIX"
# fi
# CC12M
# CCxM_PATH=$ROOT_DATA_PATH"/cc12m/{000000000..000010503}.tar"
# CCxM_NUM_SAMPLES=10500000
# CC3M
# CCxM_PATH=$ROOT_DATA_PATH"/cc3m${CCXM_SUFIX}/{000000000..000002876}.tar"
# CCxM_NUM_SAMPLES=2876999
# TRAIN_DATA_PARAMS="--train-data $CCxM_PATH --train-num-samples $CCxM_NUM_SAMPLES --dataset-type webdataset --resume $MODEL_CACHE_PATH/synthclip-30m/checkpoint_best.pt"
# EXP_NAME=vitb16-synthclip-ft
# TRAIN_PARAMS="--epochs 5 --lr-start 1e-6 --lr 5e-6 --lr-end 1e-7 --resume-only-weights 1 $batch_size"
# 8x RTX 2080 Ti (debuggin multiprocessing)
# TRAIN_PARAMS="--epochs 1 --lr-start 1e-6 --lr 5e-6 --lr-end 1e-7 --resume-only-weights 1 --batch-size 64"

# SynthCI. Short version - dataset helper handles all the config
# TRAIN_DATA_PARAMS="--dataset synthci-30-3m"

set -x
torchrun --nnodes=1 --nproc_per_node $num_gpus main.py \
    $TRAIN_DATA_PARAMS $TRAIN_PARAMS \
    --output-dir $LOG_DIR/$EXP_NAME $WANDB
    # --output-dir $LOG_DIR/$(date +%Y-%m-%d-%H-%M-%S)_$EXP_NAME --save-images

# Debug
# CUDA_VISIBLE_DEVICES=0 python -m ipdb main.py \
#     $TRAIN_DATA_PARAMS $TRAIN_PARAMS $VAL_DATA_PARAMS \
#     --resume $MODEL_CACHE_PATH/synthclip-30m/checkpoint_best.pt \
#     --output-dir $LOG_DIR/debug_$EXP_NAME\
#     --batch-size 64 # -j 0
