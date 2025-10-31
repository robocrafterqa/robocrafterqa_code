import json
import argparse
import os
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# This mapping helps convert between numeric indices and letters.
ANSWER_DICT = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D',
    "A": 0, "B": 1, "C": 2, "D": 3
}

def load_and_prepare_questions(file_path):
    """Load and prepare questions from a JSON file."""
    with open(file_path, 'r') as file:
        questions = json.load(file)

    # Combine additional descriptions with the main question.
    for q in questions:
        combined_description = (
            f"{q['task_description']} "
            f"{q['structure_description']} "
            f"{q['actuation_description']}"
        )
        # Append the combined description to the question text.
        q["question"] = q['question'] + " " + combined_description

    return questions

def format_qa_pairs(questions, include_letter_format=True):
    """
    Format questions into QA pairs.
    
    Args:
        questions: List of question dictionaries
        include_letter_format: If True, answer is "A", "B", etc. If False, answer is the actual choice text
    
    Returns:
        List of QA pair dictionaries
    """
    qa_pairs = []
    
    for q in tqdm(questions, desc="Formatting QA pairs"):
        # Format choices as text
        choices_text = "\n".join([f"{ANSWER_DICT[i]}: {choice}" for i, choice in enumerate(q["choices"])])
        
        # Create the full question with choices
        full_question = f"Respond with only the letter choice for this question. {q['question']}\n\nChoices:\n{choices_text}"
        
        # Get the correct answer
        correct_answer_index = q["correct_answer"]
        
        if include_letter_format:
            # Answer is just the letter (A, B, C, or D)
            answer = ANSWER_DICT[correct_answer_index]
        else:
            # Answer is the full text of the correct choice
            answer = q["choices"][correct_answer_index]
        
        qa_pair = {
            "question": full_question,
            "answer": answer,
            "metadata": {
                "question_id": q.get("question_id", None),
                "correct_answer_index": correct_answer_index,
                "num_choices": len(q["choices"])
            }
        }
        
        qa_pairs.append(qa_pair)
    
    return qa_pairs

def split_and_save_dataset(qa_pairs, output_dir, env_name, args, train_ratio=0.8, random_seed=42):
    """
    Split QA pairs into training and validation sets and save them.
    
    Args:
        qa_pairs: List of QA pair dictionaries
        output_dir: Directory to save the output files
        env_name: Environment name for file naming
        args: Arguments containing mode, num_choices, etc.
        train_ratio: Ratio of training data (default 0.8)
        random_seed: Random seed for reproducibility
    """
    # Split the data
    train_data, val_data = train_test_split(
        qa_pairs, 
        train_size=train_ratio, 
        random_state=random_seed,
        shuffle=True
    )
    
    # Create filenames
    base_name = f"{env_name}_QA_{args.description}_{args.mode}_{args.num_choices}_{args.recur}"
    train_file = os.path.join(output_dir, f"{base_name}_train.json")
    val_file = os.path.join(output_dir, f"{base_name}_val.json")
    full_file = os.path.join(output_dir, f"{base_name}_full.json")
    
    # Save training set
    with open(train_file, 'w') as f:
        json.dump(train_data, f, indent=2)
    print(f"Saved {len(train_data)} training examples to {train_file}")
    
    # Save validation set
    with open(val_file, 'w') as f:
        json.dump(val_data, f, indent=2)
    print(f"Saved {len(val_data)} validation examples to {val_file}")
    
    # Also save the full dataset for reference
    with open(full_file, 'w') as f:
        json.dump(qa_pairs, f, indent=2)
    print(f"Saved {len(qa_pairs)} total examples to {full_file}")
    
    # Save dataset statistics
    stats = {
        "total_examples": len(qa_pairs),
        "train_examples": len(train_data),
        "val_examples": len(val_data),
        "train_ratio": train_ratio,
        "random_seed": random_seed,
        "env_name": env_name,
        "description": args.description,
        "mode": args.mode,
        "num_choices": args.num_choices,
        "recur": args.recur
    }
    
    stats_file = os.path.join(output_dir, f"{base_name}_stats.json")
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Saved dataset statistics to {stats_file}")

def main():
    parser = argparse.ArgumentParser(description="Generate QA pairs from multiple-choice questions and split into train/val sets.")
    parser.add_argument("--env_id", type=str, required=True, 
                       help="Specify an environment ID to run a single environment, or 'all' for all environments.")
    parser.add_argument("--num_choices", type=int, choices=[2, 4], default=2, 
                       help="Number of choices per question (2 or 4).")
    parser.add_argument("--mode", type=str, choices=["easy", "hard"], default="easy", 
                       help="Difficulty level of the questions. Easy choices will have larger differences in reward values.")
    parser.add_argument("--description", type=str, choices=["better", "worse"], default="better", 
                       help="Ask LLMs to pick better or worse performance choices.")
    parser.add_argument("--recur", type=str, choices=["repeat", "norepeat"], default="norepeat", 
                       help="Whether include repeated structure in questions")
    parser.add_argument("--data_dir", type=str, default="PATH_TO/data/saved_questions", 
                       help="Path to the question folder.")
    parser.add_argument("--output_dir", type=str, default="PATH_TO/data/saved_qa_pairs", 
                       help="Output path for the generated QA pairs JSON.")
    parser.add_argument("--train_ratio", type=float, default=0.8, 
                       help="Ratio of training data (default 0.8)")
    parser.add_argument("--random_seed", type=int, default=42, 
                       help="Random seed for train/val split (default 42)")
    parser.add_argument("--answer_format", type=str, choices=["letter", "text"], default="letter",
                       help="Format of answer: 'letter' for A/B/C/D, 'text' for full choice text")
    
    args = parser.parse_args()
    
    env_list = ["Walker-v0", "BridgeWalker-v0", "BidirectionalWalker-v0", "Jumper-v0", 
                "Balancer-v0", "UpStepper-v0", "GapJumper-v0", "Carrier-v0", 
                "Carrier-v1", "Pusher-v0", "Pusher-v1", "Climber-v0"]

    env_names = env_list if args.env_id == "all" else [args.env_id]
    
    for env_name in env_names:
        print(f"\nProcessing environment: {env_name}")
        
        # Load questions
        source_qa_path = os.path.join(
            args.data_dir, 
            f"{env_name}/{env_name}_QA_{args.description}_{args.mode}_{args.num_choices}_{args.recur}.json"
        )
        
        if not os.path.exists(source_qa_path):
            print(f"Warning: File not found - {source_qa_path}, skipping...")
            continue
        
        questions = load_and_prepare_questions(source_qa_path)
        print(f"Loaded {len(questions)} questions from {source_qa_path}")
        
        # Format as QA pairs
        include_letter = (args.answer_format == "letter")
        qa_pairs = format_qa_pairs(questions, include_letter_format=include_letter)
        
        # Create output directory
        output_env_dir = os.path.join(args.output_dir, env_name)
        os.makedirs(output_env_dir, exist_ok=True)
        
        # Split and save datasets
        split_and_save_dataset(
            qa_pairs, 
            output_env_dir, 
            env_name, 
            args, 
            train_ratio=args.train_ratio, 
            random_seed=args.random_seed
        )
        
        print(f"Completed processing for {env_name}")
    
    print("\nAll environments processed successfully!")

if __name__ == "__main__":
    main()