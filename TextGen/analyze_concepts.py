import pandas as pd
import argparse
import os
import json
from collections import Counter
import matplotlib.pyplot as plt
from subprocess import run
from pathlib import Path
from tqdm import tqdm


def prepare_captions(captions_csv, mapping_csv, output_dir):
    """Prepare captions from CSV files for analysis."""
    print("Reading and preparing captions...")
    
    # Read the CSVs
    captions_df = pd.read_csv(captions_csv, delimiter='\t')
    mapping_df = pd.read_csv(mapping_csv, delimiter='\t', dtype={'caption_idx': int})
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create synthetic_captions folder structure
    captions_dir = os.path.join(output_dir, 'synthetic_captions')
    os.makedirs(captions_dir, exist_ok=True)
    
    # Write captions to files in batches of 10000
    batch_size = 10000
    total_captions = len(mapping_df)
    
    for i in tqdm(range(0, total_captions, batch_size)):
        batch = mapping_df.iloc[i:i + batch_size]
        batch_captions = captions_df.iloc[batch['caption_idx']]['caption'].values
        
        # Write batch to JSON instead of TXT
        filename = f"captions_{i//batch_size}.json"
        with open(os.path.join(captions_dir, filename), 'w') as f:
            # Convert numpy array to list for JSON serialization
            json.dump(batch_captions.tolist(), f)
    
    return captions_dir

def analyze_concept_distribution(analyzed_folder, metadata_path, output_dir):
    """Analyze and visualize concept distribution."""
    print("Analyzing concept distribution...")
    
    # Load metadata
    with open(metadata_path) as f:
        metadata = json.load(f)
    
    # Count concept occurrences across all files
    concept_counts = Counter()
    
    # Process each JSON file in the analyzed folder
    for json_file in Path(analyzed_folder).glob('*.json'):
        with open(json_file) as f:
            analyzed = json.load(f)
            # analyzed is now a list of [text, concept_ids] pairs
            for _, concept_ids in analyzed:
                # Convert concept IDs to actual concepts using metadata
                concepts = [metadata[idx] for idx in concept_ids]
                for concept in concepts:
                    concept_counts[concept] += 1
    
    # Create DataFrame for visualization
    df = pd.DataFrame.from_dict(concept_counts, orient='index', columns=['count'])
    df.sort_values('count', ascending=False, inplace=True)
    
    # Plot distribution
    plt.figure(figsize=(15, 8))
    df['count'].plot(kind='bar')
    plt.title('Concept Distribution in Captions')
    plt.xlabel('Concepts')
    plt.ylabel('Frequency')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'concept_distribution.png'))
    
    # Save distribution to CSV
    df.to_csv(os.path.join(output_dir, 'concept_distribution.csv'))
    
    return df

def main():
    parser = argparse.ArgumentParser(description='Analyze concept distribution in captions')
    parser.add_argument('--captions_csv', 
                       default='/scratch1/datasets/SynthCI-30/3m.csv',
                       help='Path to the main captions CSV')
    parser.add_argument('--mapping_csv', 
                       default='/scratch2/datasets/flux-schnell/800k.csv',
                       help='Path to the mapping CSV')
    parser.add_argument('--metadata_json', 
                       default='metadata.json',
                       help='Path to the concept bank metadata.json')
    parser.add_argument('--output_dir', 
                       default='concept_analysis',
                       help='Output directory')
    parser.add_argument('--num_processes', 
                       default=8, 
                       type=int,
                       help='Number of processes for parallel processing')
    
    args = parser.parse_args()
    
    # Create main output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Step 1: Prepare captions
    captions_dir = prepare_captions(args.captions_csv, args.mapping_csv, args.output_dir)
    
    # Step 2: Run substring matching (with caching)
    analyzed_dir = os.path.join(args.output_dir, 'synthetic_captions_with_count')
    if os.path.exists(analyzed_dir) and any(Path(analyzed_dir).glob('*.json')):
        print("Using cached substring matching results...")
    else:
        print("\nRunning substring matching...")
        result = run([
            'python', 'substr_matching.py',
            '--synthetic_captions_folder', captions_dir,
            '--captions_with_count_folder', analyzed_dir,
            '--metadata_filepath', args.metadata_json,
            '--num_processes', str(args.num_processes)
        ], capture_output=True, text=True)
        
        if result.returncode != 0:
            print("Error running substr_matching.py:")
            print(result.stderr)
            raise RuntimeError("Substring matching failed")
    
    # Step 3: Analyze and visualize distribution
    df = analyze_concept_distribution(analyzed_dir, args.metadata_json, args.output_dir)
    
    print(f"\nAnalysis complete! Results saved in {args.output_dir}")
    print("\nTop 10 most frequent concepts:")
    print(df.head(10))

if __name__ == '__main__':
    main()