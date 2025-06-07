import argparse
import warnings
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

# from config import HF_TOKEN

MODELS_BY_STAGE = {
    "generation": {
        "default": "black-forest-labs/FLUX.1-schnell",
        "choices": [
            "black-forest-labs/FLUX.1-schnell",
            "black-forest-labs/FLUX.1-dev"
        ]
    },
}

warnings.filterwarnings("ignore",
                        message="The following part of your input was truncated because CLIP can only handle sequences up to 77 tokens")


def create_pipe(args):
    # generator = torch.Generator(device="cuda").manual_seed(args.seed)
    if args.model_name in ["black-forest-labs/FLUX.1-schnell",
                           "black-forest-labs/FLUX.1-dev"]:
        from diffusers import FluxPipeline
        import logging
        # Set the logging level to ERROR to suppress WARNING messages
        logging.getLogger("diffusers").setLevel(logging.ERROR)

        pipe = FluxPipeline.from_pretrained(args.model_name,
                                            torch_dtype=torch.bfloat16,
                                            # token=HF_TOKEN,
                                            # device_map="balanced",
                                            cache_dir=args.cache_dir)
        settings = {
            "num_images_per_prompt":args.num_images_per_prompt,
            "max_sequence_length":512,
            "width": args.width, "height": args.height,
        }
        if args.model_name in "black-forest-labs/FLUX.1-schnell":
            settings.update({"guidance_scale": args.guidance_scale if hasattr(args, 'guidance_scale') else 0.,
                             "num_inference_steps":4,
                             "max_sequence_length":256})

        if args.lora in ["kudzueye/boreal-flux-dev-v2"]:
            pipe.load_lora_weights(args.lora)
            pipe.fuse_lora(lora_scale=args.lora_scale)

        pipe.to("cuda")
    else:
        raise NotImplementedError

    if args.lora is not None:
        pipe.load_lora_weights(args.lora)
        pipe.fuse_lora(lora_scale=args.lora_scale)

    pipe.set_progress_bar_config(disable=True)

    return pipe, settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, **MODELS_BY_STAGE["generation"])
    parser.add_argument("--guidance_scale", type=float, default=2.0)
    parser.add_argument("--lora", type=str, default=None)
    parser.add_argument("--lora_scale", type=float, default=0.8)
    parser.add_argument("--num_images_per_prompt", type=int, default=1)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--cache_dir", type=str, default='/scratch1/users/v.castillo/cache')
    parser.add_argument("--csv_file", type=Path, default='3m.csv')
    parser.add_argument("--csv_caption_key", default="caption", type=str)
    parser.add_argument("--csv_separator", default="\t", type=str)
    parser.add_argument("--shard_size", type=int, default=10)  # default=300000)
    # parser.add_argument("--shard_idx", type=int, required=True)
    parser.add_argument("--shard_idx", type=int, default=0)
    parser.add_argument("--out_dir", type=Path, default="/scratch1/users/v.castillo/DELETE")
    args = parser.parse_args()

    pipe, settings = create_pipe(args)

    # Setup paths
    outdir = Path(args.out_dir)
    outdir.mkdir(exist_ok=True, parents=True)
    progress_file = outdir / f"progress_{args.shard_idx}.txt"

    # Load progress
    processed = set()
    if progress_file.exists():
        processed = set(progress_file.read_text().splitlines())

    # Process shard
    df = pd.read_csv(args.csv_file, sep=args.csv_separator)
    start_idx = args.shard_idx * args.shard_size
    end_idx = min(start_idx + args.shard_size, len(df))
    shard = df.iloc[start_idx:end_idx]

    toc = []
    for caption_idx, row in tqdm(shard.iterrows(), total=len(shard),
                                 desc=f"Processing shard {args.shard_idx}"):
        prompt = row[args.csv_caption_key]
        # prompt_hash = str(hash(prompt))

        if caption_idx in processed:
            continue

        # Generate images
        seed = int(time.time())
        tic = time.time()
        generator = torch.Generator(device="cuda").manual_seed(seed)
        images = pipe(
            **settings,
            generator=generator,
            prompt=prompt,
        ).images

        # Save images
        for idx, img in enumerate(images):
            quality_kwargs = dict(quality=100, method=6, lossless=True)  # WebP quality settings
            img.save(outdir / f"{caption_idx}_{idx}_{seed}.webp",
                     **quality_kwargs)
        toc.append(time.time() - tic)

        # Update progress
        with open(progress_file, 'a') as f:
            f.write(f"{caption_idx}\n")

    toc = torch.Tensor(toc)
    print(f"{toc.mean().item():.2f}+-{toc.std().item():.2f} seconds per image")

if __name__ == "__main__":
    main()
