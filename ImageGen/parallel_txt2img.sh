# Parallel execution of txt2img.py with different shard indices over multiple GPUs
# Usage: ./parallel_txt2img.sh [GPU_IDs...] [SHARD_IDs...]
if [ "$#" -eq 0 ]; then
  gpu_ids=(0 1 2 3 4 5 6 7)  # Default to 8 GPUs: 0-7
  shard_idxs=(0 1 2 3 4 5 6 7)
else
  # Split args into GPU IDs and SHARD_IDs
  # Example: ./parallel_txt2img.sh 0 1 2 3 -- 10 11 12 13
  args=("$@")
  split_idx=0
  for i in "${!args[@]}"; do
    if [ "${args[$i]}" == "--" ]; then
      split_idx=$i
      break
    fi
  done
  if [ "$split_idx" -gt 0 ]; then
    gpu_ids=("${args[@]:0:$split_idx}")
    shard_idxs=("${args[@]:$((split_idx+1))}")
  else
    gpu_ids=("${args[@]}")
    shard_idxs=("${!gpu_ids[@]}") # default: shard_idx matches gpu index
  fi
fi

csv_file="/scratch2/datasets/flux-boreal/3m.csv"
out_dir="/scratch2/datasets/flux-boreal/dev_cfg-3.5"
cfg="--guidance_scale 3.5"
lora=""
extra_args="--reuse_seed --print_freq 1500"
set -x
for idx in "${!gpu_ids[@]}"; do
  gpu_id="${gpu_ids[$idx]}"
  shard_idx="${shard_idxs[$idx]:-$idx}" # fallback to idx if not enough shard_idxs
  CUDA_VISIBLE_DEVICES=$gpu_id python ImageGen/txt2img.py --shard_idx $shard_idx \
    --csv_file $csv_file \
    --out_dir $out_dir \
    $extra_args $lora $cfg &
done
wait

# To check running processes for a specific shard index (e.g., 3):
# ps aux | grep 'txt2img.py' | grep -- '--shard_idx 3'
# To get pid kill processes for a specific shard index (e.g., 3):
# ps aux | grep 'txt2img.py' | grep -- '--shard_idx 3' | awk '{print $2}'
# for i in {0..7}; do ps aux | grep 'txt2img.py' | grep -- "--shard_idx $i" | awk '{print $2}' | xargs kill; done
# To force kill processes for a specific shard index (e.g., 3):
# ps aux | grep 'txt2img.py' | grep -- '--shard_idx 3' | awk '{print $2}' | xargs kill -9

# One-liner unix command to list *.webp in a directory
# find $out_dir -type f -name "*.webp" | wc -l
# To count the number of .webp files and .txt files in the output directory
# out_dir=dev_cfg-2.5; find $out_dir -type f -name "*.webp" | wc -l; wc -l $out_dir/*.txt

# select random files from a directory
# find $out_dir -type f -name "*.webp" | shuf -n 10 | xargs -I {} echo "file: {}"
