import json
import os
import csv
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

# Define environment categories
CATEGORIES = {
    'Locomotion': ['Walker-v0', 'BridgeWalker-v0', 'BidirectionalWalker-v0', 'UpStepper-v0', 'GapJumper-v0'],
    'Object Manipulation': ['Carrier-v0', 'Carrier-v1', 'Pusher-v0', 'Pusher-v1'],
    'Climbing & Balancing': ['Climber-v0', 'Jumper-v0', 'Balancer-v0']
}

def load_json_file(filepath: str) -> Dict:
    """Load a JSON file and return its contents."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: File not found - {filepath}")
        return None
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON in file - {filepath}")
        return None

def calculate_consistency(results1: List[Dict], results2: List[Dict]) -> float:
    """
    Calculate consistency between two evaluation runs.
    Consistency = percentage of questions with the same predicted answer.
    """
    if len(results1) != len(results2):
        print(f"Warning: Results have different lengths: {len(results1)} vs {len(results2)}")
        # Use the minimum length
        min_len = min(len(results1), len(results2))
        results1 = results1[:min_len]
        results2 = results2[:min_len]
    
    same_answers = 0
    total = len(results1)
    
    for r1, r2 in zip(results1, results2):
        if r1.get('question_id') == r2.get('question_id'):
            if r1.get('predicted_answer') == r2.get('predicted_answer'):
                same_answers += 1
    
    return (same_answers / total) * 100 if total > 0 else 0

def extract_accuracy(metadata: Dict) -> float:
    """Extract accuracy from metadata (handles both string and float formats)."""
    accuracy = metadata.get('accuracy', 0)
    if isinstance(accuracy, str):
        return float(accuracy.strip('%'))
    return float(accuracy) if accuracy else 0

def process_environment(env_name: str, difficulty: str, result_dir1: str, result_dir2: str) -> Tuple[float, float]:
    """
    Process results for a specific environment and difficulty level.
    Returns: (average_accuracy, consistency)
    """
    # Try multiple file path patterns
    possible_paths = [
        # Pattern 1: env_name/env_name_difficulty_results.json
        (os.path.join(result_dir1, env_name, f"{env_name}_{difficulty}_results.json"),
         os.path.join(result_dir2, env_name, f"{env_name}_{difficulty}_results.json")),
        # Pattern 2: env_name_difficulty_results.json (flat structure)
        (os.path.join(result_dir1, f"{env_name}_{difficulty}_results.json"),
         os.path.join(result_dir2, f"{env_name}_{difficulty}_results.json")),
    ]
    
    file1, file2 = None, None
    for path1, path2 in possible_paths:
        if os.path.exists(path1) and os.path.exists(path2):
            file1, file2 = path1, path2
            break
    
    if not file1 or not file2:
        print(f"Warning: Missing files for {env_name} ({difficulty})")
        return None, None
    
    # Load both JSON files
    data1 = load_json_file(file1)
    data2 = load_json_file(file2)
    
    if not data1 or not data2:
        return None, None
    
    # Extract accuracies
    accuracy1 = extract_accuracy(data1.get('metadata', {}))
    accuracy2 = extract_accuracy(data2.get('metadata', {}))
    
    # Calculate average accuracy
    avg_accuracy = (accuracy1 + accuracy2) / 2
    
    # Calculate consistency
    consistency = calculate_consistency(data1.get('results', []), data2.get('results', []))
    
    return avg_accuracy, consistency

def generate_summary_table(result_dir1: str, result_dir2: str, output_csv: str, verbose: bool = True):
    """
    Generate summary table with accuracy and consistency metrics.
    """
    # Prepare data structure
    summary_data = []
    
    # Process each category
    for category, environments in CATEGORIES.items():
        category_easy_accuracy = []
        category_hard_accuracy = []
        category_easy_consistency = []
        category_hard_consistency = []
        
        if verbose:
            print(f"\nProcessing {category}...")
        
        # Process each environment in the category
        for env_name in environments:
            if verbose:
                print(f"  - {env_name}...", end=" ")
            
            # Process easy difficulty
            easy_acc, easy_cons = process_environment(env_name, 'easy', result_dir1, result_dir2)
            
            # Process hard difficulty
            hard_acc, hard_cons = process_environment(env_name, 'hard', result_dir1, result_dir2)
            
            if easy_acc is not None and hard_acc is not None:
                summary_data.append({
                    'Category': category,
                    'Task Name': env_name,
                    'Easy Accuracy': easy_acc,
                    'Hard Accuracy': hard_acc,
                    'Easy Consistency': easy_cons,
                    'Hard Consistency': hard_cons
                })
                
                category_easy_accuracy.append(easy_acc)
                category_hard_accuracy.append(hard_acc)
                category_easy_consistency.append(easy_cons)
                category_hard_consistency.append(hard_cons)
                
                if verbose:
                    print("✓")
            else:
                if verbose:
                    print("✗ (missing data)")
        
        # Add category average
        if category_easy_accuracy:
            summary_data.append({
                'Category': category,
                'Task Name': 'Average',
                'Easy Accuracy': sum(category_easy_accuracy) / len(category_easy_accuracy),
                'Hard Accuracy': sum(category_hard_accuracy) / len(category_hard_accuracy),
                'Easy Consistency': sum(category_easy_consistency) / len(category_easy_consistency),
                'Hard Consistency': sum(category_hard_consistency) / len(category_hard_consistency)
            })
    
    # Calculate overall average
    all_easy_acc = [row['Easy Accuracy'] for row in summary_data if row['Task Name'] != 'Average']
    all_hard_acc = [row['Hard Accuracy'] for row in summary_data if row['Task Name'] != 'Average']
    all_easy_cons = [row['Easy Consistency'] for row in summary_data if row['Task Name'] != 'Average']
    all_hard_cons = [row['Hard Consistency'] for row in summary_data if row['Task Name'] != 'Average']
    
    if all_easy_acc:
        summary_data.append({
            'Category': 'Average',
            'Task Name': '',
            'Easy Accuracy': sum(all_easy_acc) / len(all_easy_acc),
            'Hard Accuracy': sum(all_hard_acc) / len(all_hard_acc),
            'Easy Consistency': sum(all_easy_cons) / len(all_easy_cons),
            'Hard Consistency': sum(all_hard_cons) / len(all_hard_cons)
        })
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_csv) or '.', exist_ok=True)
    
    # Write to CSV
    with open(output_csv, 'w', newline='') as csvfile:
        fieldnames = ['Category', 'Task Name', 'Easy Accuracy', 'Hard Accuracy', 
                      'Easy Consistency', 'Hard Consistency']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for row in summary_data:
            # Format values to 2 decimal places
            row['Easy Accuracy'] = f"{row['Easy Accuracy']:.2f}"
            row['Hard Accuracy'] = f"{row['Hard Accuracy']:.2f}"
            row['Easy Consistency'] = f"{row['Easy Consistency']:.2f}"
            row['Hard Consistency'] = f"{row['Hard Consistency']:.2f}"
            writer.writerow(row)
    
    print(f"\n✓ Summary table saved to: {output_csv}")
    
    # Print the table for verification
    if verbose:
        print("\n" + "="*100)
        print("Summary Table:")
        print("="*100)
        print(f"{'Category':<25} {'Task Name':<25} {'Easy Acc':<10} {'Hard Acc':<10} {'Easy Cons':<11} {'Hard Cons':<10}")
        print("-" * 100)
        for row in summary_data:
            print(f"{row['Category']:<25} {row['Task Name']:<25} {row['Easy Accuracy']:<10} {row['Hard Accuracy']:<10} {row['Easy Consistency']:<11} {row['Hard Consistency']:<10}")
        print("="*100)

def main():
    parser = argparse.ArgumentParser(
        description='Process GPT evaluation results and generate summary statistics',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python process_evaluation_results_cli.py -d1 ./round1 -d2 ./round2 -o results.csv
  python process_evaluation_results_cli.py --dir1 /path/to/result1 --dir2 /path/to/result2
        """
    )
    
    parser.add_argument('-d1', '--dir1', required=True,
                        help='Path to first evaluation result directory')
    parser.add_argument('-d2', '--dir2', required=True,
                        help='Path to second evaluation result directory')
    parser.add_argument('-o', '--output', default='gpt5_evaluation_summary.csv',
                        help='Output CSV file path (default: gpt5_evaluation_summary.csv)')
    parser.add_argument('-q', '--quiet', action='store_true',
                        help='Suppress verbose output')
    
    args = parser.parse_args()
    
    # Validate directories
    if not os.path.exists(args.dir1):
        print(f"Error: Directory not found: {args.dir1}")
        return 1
    
    if not os.path.exists(args.dir2):
        print(f"Error: Directory not found: {args.dir2}")
        return 1
    
    # Generate the summary table
    generate_summary_table(args.dir1, args.dir2, args.output, verbose=not args.quiet)
    
    return 0

if __name__ == "__main__":
    exit(main())