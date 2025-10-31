#!/usr/bin/env python3
"""
Analyze robot structure QA data across multiple environment folders.
Simplified version that processes all folders and outputs success rates only.
Modified to classify results by easy/hard categories.
"""

import json
import os
import argparse
from pathlib import Path
from collections import defaultdict
import sys


def count_actuators(robot_structure):
    """Count the number of actuators (type 3 and 4) in a robot structure."""
    actuator_count = 0
    for row in robot_structure:
        for cell in row:
            if cell == 3.0 or cell == 4.0:
                actuator_count += 1
    return actuator_count


def process_question(question_data):
    """Process a single question and determine if more actuators = better performance."""
    choices = question_data['choices']
    correct_answer = question_data['correct_answer']
    
    # Count actuators in each choice
    actuators_choice_0 = count_actuators(choices[0])
    actuators_choice_1 = count_actuators(choices[1])
    
    # Determine which choice has more actuators
    if actuators_choice_0 > actuators_choice_1:
        more_actuators_choice = 0
    elif actuators_choice_1 > actuators_choice_0:
        more_actuators_choice = 1
    else:
        more_actuators_choice = None  # Equal actuators
    
    # Check if more actuators = correct answer
    if more_actuators_choice is None:
        return None  # Can't determine when equal
    else:
        return more_actuators_choice == correct_answer


def process_json_file(file_path):
    """Process a single JSON file and return success statistics."""
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    total = 0
    correct = 0
    
    for question_data in data:
        result = process_question(question_data)
        if result is not None:  # Only count decidable cases
            total += 1
            if result:
                correct += 1
    
    if total == 0:
        return None
    
    success_rate = (correct / total) * 100
    return {
        'total': total,
        'correct': correct,
        'success_rate': success_rate
    }


def should_process_file(file_path):
    """Check if file should be processed based on filtering rules."""
    file_name = file_path.name
    
    # Ignore files with _repeat.json
    if '_repeat.json' in file_name:
        return False
    
    # Ignore files with worse_ in the name
    if 'worse_' in file_name.lower() or '_worse' in file_name.lower():
        return False
    
    # Only process .json files
    if not file_name.endswith('.json'):
        return False
    
    return True


def get_file_category(file_name):
    """Determine if a file is 'easy' or 'hard' based on filename."""
    file_name_lower = file_name.lower()
    if '_easy_' in file_name_lower or 'easy2' in file_name_lower:
        return 'easy'
    elif '_hard_' in file_name_lower or 'hard2' in file_name_lower:
        return 'hard'
    return None


def process_environment_folder(folder_path, results_dict):
    """Process all valid JSON files in an environment folder."""
    env_name = folder_path.name
    
    # Find all JSON files to process
    json_files = [f for f in folder_path.glob('*.json') if should_process_file(f)]
    
    if not json_files:
        return None
    
    print(f"\n  Processing {env_name}:")
    
    folder_results = {
        'total_questions': 0,
        'total_correct': 0,
        'files_processed': 0,
        'file_details': [],
        # Add category tracking
        'easy': {
            'total_questions': 0,
            'total_correct': 0,
            'files_processed': 0,
            'success_rate': 0.0,
            'file_details': []
        },
        'hard': {
            'total_questions': 0,
            'total_correct': 0,
            'files_processed': 0,
            'success_rate': 0.0,
            'file_details': []
        }
    }
    
    for json_file in sorted(json_files):
        # Determine if this is easy or hard
        category = get_file_category(json_file.name)
        
        print(f"    - {json_file.name}", end='')
        if category:
            print(f" [{category}]", end='')
        
        try:
            file_stats = process_json_file(json_file)
            if file_stats:
                # Update overall stats
                folder_results['total_questions'] += file_stats['total']
                folder_results['total_correct'] += file_stats['correct']
                folder_results['files_processed'] += 1
                folder_results['file_details'].append({
                    'file': json_file.name,
                    'success_rate': round(file_stats['success_rate'], 2),
                    'category': category
                })
                
                # Update category-specific stats
                if category in ['easy', 'hard']:
                    folder_results[category]['total_questions'] += file_stats['total']
                    folder_results[category]['total_correct'] += file_stats['correct']
                    folder_results[category]['files_processed'] += 1
                    folder_results[category]['file_details'].append({
                        'file': json_file.name,
                        'success_rate': round(file_stats['success_rate'], 2)
                    })
                
                print(f" ... {file_stats['success_rate']:.1f}%")
            else:
                print(" ... no decidable cases")
        except Exception as e:
            print(f" ... error: {e}")
    
    if folder_results['total_questions'] > 0:
        folder_results['overall_success_rate'] = round(
            (folder_results['total_correct'] / folder_results['total_questions']) * 100, 2
        )
        
        # Calculate success rates for categories
        for category in ['easy', 'hard']:
            if folder_results[category]['total_questions'] > 0:
                folder_results[category]['success_rate'] = round(
                    (folder_results[category]['total_correct'] / 
                     folder_results[category]['total_questions']) * 100, 2
                )
        
        results_dict[env_name] = folder_results
        return folder_results
    
    return None


def save_results(results_dict, output_dir):
    """Save all results to a single comprehensive summary file."""
    summary_file = output_dir / 'actuator_analysis_summary.json'
    
    # Calculate overall statistics
    total_questions = sum(env['total_questions'] for env in results_dict.values())
    total_correct = sum(env['total_correct'] for env in results_dict.values())
    
    # Calculate category-specific overall statistics
    easy_total_questions = sum(env['easy']['total_questions'] for env in results_dict.values())
    easy_total_correct = sum(env['easy']['total_correct'] for env in results_dict.values())
    hard_total_questions = sum(env['hard']['total_questions'] for env in results_dict.values())
    hard_total_correct = sum(env['hard']['total_correct'] for env in results_dict.values())
    
    summary_data = {
        'analysis_type': 'Actuator Count vs Performance Correlation',
        'total_environments': len(results_dict),
        'total_questions_analyzed': total_questions,
        'overall_success_rate': round((total_correct / total_questions) * 100, 2) if total_questions > 0 else 0,
        'category_summary': {
            'easy': {
                'total_questions': easy_total_questions,
                'total_correct': easy_total_correct,
                'overall_success_rate': round((easy_total_correct / easy_total_questions) * 100, 2) if easy_total_questions > 0 else 0
            },
            'hard': {
                'total_questions': hard_total_questions,
                'total_correct': hard_total_correct,
                'overall_success_rate': round((hard_total_correct / hard_total_questions) * 100, 2) if hard_total_questions > 0 else 0
            }
        },
        'environment_results': {}
    }
    
    # Add detailed results for each environment
    for env_name, env_data in sorted(results_dict.items()):
        summary_data['environment_results'][env_name] = {
            'success_rate': env_data['overall_success_rate'],
            'total_questions': env_data['total_questions'],
            'total_correct': env_data['total_correct'],
            'files_processed': env_data['files_processed'],
            'easy': {
                'success_rate': env_data['easy']['success_rate'],
                'total_questions': env_data['easy']['total_questions'],
                'total_correct': env_data['easy']['total_correct'],
                'files_processed': env_data['easy']['files_processed']
            },
            'hard': {
                'success_rate': env_data['hard']['success_rate'],
                'total_questions': env_data['hard']['total_questions'],
                'total_correct': env_data['hard']['total_correct'],
                'files_processed': env_data['hard']['files_processed']
            },
            'file_breakdown': {}
        }
        
        # Add individual file results
        for file_detail in env_data['file_details']:
            summary_data['environment_results'][env_name]['file_breakdown'][file_detail['file']] = {
                'success_rate': file_detail['success_rate'],
                'category': file_detail.get('category', 'unknown')
            }
    
    # Add a quick reference section with just success rates
    summary_data['quick_reference'] = {
        'overall': {},
        'easy': {},
        'hard': {}
    }
    
    for env_name, env_data in sorted(results_dict.items()):
        summary_data['quick_reference']['overall'][env_name] = env_data['overall_success_rate']
        summary_data['quick_reference']['easy'][env_name] = env_data['easy']['success_rate']
        summary_data['quick_reference']['hard'][env_name] = env_data['hard']['success_rate']
    
    with open(summary_file, 'w') as f:
        json.dump(summary_data, f, indent=2)
    
    # Also save a simplified CSV for easy viewing
    csv_file = output_dir / 'actuator_analysis_summary.csv'
    with open(csv_file, 'w') as f:
        f.write('Environment,Overall_Success_Rate(%),Easy_Success_Rate(%),Hard_Success_Rate(%),Total_Questions,Easy_Questions,Hard_Questions,Files_Processed\n')
        for env_name, env_data in sorted(results_dict.items()):
            f.write(f'{env_name},{env_data["overall_success_rate"]},{env_data["easy"]["success_rate"]},{env_data["hard"]["success_rate"]},')
            f.write(f'{env_data["total_questions"]},{env_data["easy"]["total_questions"]},{env_data["hard"]["total_questions"]},{env_data["files_processed"]}\n')
        f.write(f'\nOVERALL,{summary_data["overall_success_rate"]},')
        f.write(f'{summary_data["category_summary"]["easy"]["overall_success_rate"]},')
        f.write(f'{summary_data["category_summary"]["hard"]["overall_success_rate"]},')
        f.write(f'{total_questions},{easy_total_questions},{hard_total_questions},{len(results_dict)}\n')
    
    return summary_data


def print_summary_table(results_dict):
    """Print a simple summary table."""
    print("\n" + "="*100)
    print("SUMMARY: Actuator Count vs Performance Success Rates (by Category)")
    print("="*100)
    
    # Calculate overall stats
    total_questions = sum(env['total_questions'] for env in results_dict.values())
    total_correct = sum(env['total_correct'] for env in results_dict.values())
    
    # Calculate category stats
    easy_total_questions = sum(env['easy']['total_questions'] for env in results_dict.values())
    easy_total_correct = sum(env['easy']['total_correct'] for env in results_dict.values())
    hard_total_questions = sum(env['hard']['total_questions'] for env in results_dict.values())
    hard_total_correct = sum(env['hard']['total_correct'] for env in results_dict.values())
    
    if total_questions > 0:
        overall_rate = (total_correct / total_questions) * 100
        print(f"\nOVERALL SUCCESS RATE: {overall_rate:.2f}%")
        print(f"Total Questions Analyzed: {total_questions}")
        print(f"Total Environments: {len(results_dict)}")
        
        if easy_total_questions > 0:
            easy_overall_rate = (easy_total_correct / easy_total_questions) * 100
            print(f"\nEASY Category Overall: {easy_overall_rate:.2f}% ({easy_total_questions} questions)")
        
        if hard_total_questions > 0:
            hard_overall_rate = (hard_total_correct / hard_total_questions) * 100
            print(f"HARD Category Overall: {hard_overall_rate:.2f}% ({hard_total_questions} questions)")
    
    print(f"\n{'Environment':<30} {'Overall':<12} {'Easy':<12} {'Hard':<12} {'Questions':<12}")
    print("-" * 80)
    
    for env_name in sorted(results_dict.keys()):
        env_data = results_dict[env_name]
        overall = f"{env_data['overall_success_rate']:.1f}%"
        easy = f"{env_data['easy']['success_rate']:.1f}%" if env_data['easy']['success_rate'] > 0 else "N/A"
        hard = f"{env_data['hard']['success_rate']:.1f}%" if env_data['hard']['success_rate'] > 0 else "N/A"
        print(f"{env_name:<30} {overall:<12} {easy:<12} {hard:<12} {env_data['total_questions']:<12}")
    
    print("="*100)


def main():
    """Main function to process all environment folders."""
    parser = argparse.ArgumentParser(
        description='Analyze robot QA data across multiple environment folders with easy/hard categorization'
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        default='PATH_TO_ENVIRONMENTS',
        help='Parent directory containing environment folders'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='multi_env_results',
        help='Output directory for results'
    )
    
    args = parser.parse_args()
    
    # Setup directories
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' does not exist!")
        sys.exit(1)
    
    # Find all environment folders
    env_folders = [d for d in input_dir.iterdir() if d.is_dir()]
    
    if not env_folders:
        print(f"Error: No subdirectories found in '{input_dir}'")
        sys.exit(1)
    
    print(f"Found {len(env_folders)} environment folders to process")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Filtering: Ignoring *_repeat.json and worse_* files")
    print(f"Categorizing: Classifying files as 'easy' or 'hard' based on filename")
    
    # Process each environment folder
    results_dict = {}
    
    for folder in sorted(env_folders):
        result = process_environment_folder(folder, results_dict)
        if result:
            easy_rate = result['easy']['success_rate'] if result['easy']['success_rate'] > 0 else 0
            hard_rate = result['hard']['success_rate'] if result['hard']['success_rate'] > 0 else 0
            print(f"    ✓ {folder.name}: Overall={result['overall_success_rate']:.1f}% Easy={easy_rate:.1f}% Hard={hard_rate:.1f}%")
        else:
            print(f"    ✗ {folder.name}: No valid data found")
    
    if not results_dict:
        print("\nError: No data was processed successfully!")
        sys.exit(1)
    
    # Save results
    print(f"\nSaving results to {output_dir}...")
    summary_data = save_results(results_dict, output_dir)
    
    # Print summary
    print_summary_table(results_dict)
    
    print(f"\nResults saved:")
    print(f"  - Summary file: actuator_analysis_summary.json")
    print(f"  - CSV file: actuator_analysis_summary.csv")
    print(f"  - Environments analyzed: {len(results_dict)}")
    print("\nProcessing complete!")


if __name__ == '__main__':
    main()