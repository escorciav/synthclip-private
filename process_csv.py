import pandas as pd
import argparse
import math


def sample_csv(main_csv, output_csv, n=300000, ref_csv=None, filter=False, image_path_cols=["image_path"]):
    df = pd.read_csv(main_csv, sep='\t')
    # Find the first matching image_path column in main and ref
    main_img_col = next((col for col in image_path_cols if col in df.columns), None)
    if ref_csv:
        ref_df = pd.read_csv(ref_csv, sep='\t')
        ref_img_col = next((col for col in image_path_cols if col in ref_df.columns), None)
        if filter:
            if main_img_col is None or ref_img_col is None:
                raise ValueError(f"Both main-csv and ref-csv must have one of these columns: {image_path_cols}")
            sampled_df = df[~df[main_img_col].isin(ref_df[ref_img_col])]
            sampled_df = sampled_df.sample(n=n, random_state=42)
        else:
            if 'caption_idx' not in ref_df.columns:
                raise ValueError("ref-csv must have a 'caption_idx' column")
            if 'caption_idx' in df.columns:
                sampled_df = df[df['caption_idx'].isin(ref_df['caption_idx'])]
            else:
                sampled_df = df.iloc[ref_df['caption_idx']]
    else:
        sampled_df = df.sample(n=n, random_state=42)
    sampled_df.to_csv(output_csv, sep='\t', index=False)


def merge_csv(main_csv, ref_csv, output_csv, main_ratio=0.5, total_ratio=1.0, image_path_cols=["image_path"]):
    df_main = pd.read_csv(main_csv, sep='\t')
    df_ref = pd.read_csv(ref_csv, sep='\t')
    # Harmonize image_path column names
    main_img_col = next((col for col in image_path_cols if col in df_main.columns), None)
    ref_img_col = next((col for col in image_path_cols if col in df_ref.columns), None)
    if main_img_col is None or ref_img_col is None:
        raise ValueError(f"Both main-csv and ref-csv must have one of these columns: {image_path_cols}")
    if main_img_col != ref_img_col:
        df_ref = df_ref.rename(columns={ref_img_col: main_img_col})
    # Optionally, could use image_path_cols for deduplication or future logic
    main_n = int(len(df_main) * main_ratio)
    total_n = int(len(df_main) * total_ratio)
    ref_n = total_n - main_n
    main_sample = df_main.sample(n=main_n, random_state=42)
    ref_sample = df_ref.sample(n=ref_n, random_state=42)
    merged = pd.concat([main_sample, ref_sample], ignore_index=True)
    merged = merged.sample(frac=1, random_state=42).reset_index(drop=True)
    merged.to_csv(output_csv, sep='\t', index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)

    # Sample mode
    parser_sample = subparsers.add_parser("sample", help="Sample rows from main CSV")
    parser_sample.add_argument("main_csv", help="Path to main CSV file")
    parser_sample.add_argument("output_csv", help="Path to output CSV file")
    parser_sample.add_argument("--ref-csv", help="Optional: reference CSV file with caption_idx column")
    parser_sample.add_argument("--n", type=int, default=300000, help="Number of random samples (default: 300000)")
    parser_sample.add_argument("--filter", action='store_true', 
                              help="If set, remove image_path in the reference CSV from the main CSV based. Then, sample")
    parser_sample.add_argument("--image-path-cols", nargs="+", default=["image_path"],
                              help="Possible column names for image path (default: image_path)")

    # Merge mode
    parser_merge = subparsers.add_parser("merge", help="Merge main and ref CSVs by ratio")
    parser_merge.add_argument("main_csv", help="Path to main CSV file")
    parser_merge.add_argument("ref_csv", help="Path to reference CSV file")
    parser_merge.add_argument("output_csv", help="Path to output CSV file")
    parser_merge.add_argument("--main-ratio", type=float, default=0.5, help="Fraction of main_csv to use (default: 0.5)")
    parser_merge.add_argument("--total-ratio", type=float, default=1.0, help="Total output size as a multiple of main_csv (default: 1.0)")
    parser_merge.add_argument("--image-path-cols", nargs="+", default=["image_path"],
                              help="Possible column names for image path (default: image_path)")

    args = parser.parse_args()

    if args.mode == "sample":
        sample_csv(args.main_csv, args.output_csv, args.n, args.ref_csv, args.filter, args.image_path_cols)
    elif args.mode == "merge":
        merge_csv(args.main_csv, args.ref_csv, args.output_csv, args.main_ratio, args.total_ratio, args.image_path_cols)