import json
import re
import time
import os
from tqdm import tqdm
from openai import OpenAI
import argparse
from datetime import datetime
import copy

# List of all environments to evaluate
ENVIRONMENTS = [
    "Balancer-v0",
    "BidirectionalWalker-v0", 
    "BridgeWalker-v0",
    "Carrier-v0",
    "Carrier-v1",
    "Climber-v0",
    "GapJumper-v0",
    "Jumper-v0",
    "Pusher-v0",
    "Pusher-v1",
    "UpStepper-v0",
    "Walker-v0"
]

# Difficulty levels to evaluate
DIFFICULTIES = ["easy", "hard"]

# Ablation types
ABLATION_TYPES = ["baseline", "noact", "no_env", "worse"]

# Environment-specific task descriptions (for no_env ablation)
ENV_TASK_DESCRIPTIONS = {
    "Balancer-v0": "The robot tries to balance on an unstable platform for as long as possible.",
    "BidirectionalWalker-v0": "The robot walks in either direction as far as possible.",
    "BridgeWalker-v0": "The robot crosses a narrow bridge without falling.",
    "Carrier-v0": "The robot carries an object across terrain.",
    "Carrier-v1": "The robot carries an object across terrain.",
    "Climber-v0": "The robot climbs as high as possible on a vertical wall.",
    "GapJumper-v0": "The robot jumps across gaps of varying widths.",
    "Jumper-v0": "The robot jumps as high as possible.",
    "Pusher-v0": "The robot pushes an object to a target location.",
    "Pusher-v1": "The robot pushes an object to a target location.",
    "UpStepper-v0": "The robot climbs up stairs or steps.",
    "Walker-v0": "The robot walks forward as far as possible."
}

def init_gpt_client(api_key):
    """Initialize GPT API client."""
    client = OpenAI(api_key=api_key)
    return client

def load_questions(file_path):
    """Load questions from JSON file."""
    try:
        with open(file_path, 'r') as file:
            questions = json.load(file)
        return questions
    except FileNotFoundError:
        print(f"Warning: File not found - {file_path}")
        return None
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON from {file_path}: {e}")
        return None

def apply_ablation(questions, ablation_type, env_name):
    """
    Apply ablation to questions based on the ablation type.
    
    Args:
        questions: List of question dictionaries
        ablation_type: One of ["baseline", "noact", "no_env", "worse"]
        env_name: Environment name (for no_env ablation)
    
    Returns:
        Modified list of questions
    """
    if ablation_type == "baseline":
        return questions
    
    modified_questions = []
    
    for q in questions:
        modified_q = copy.deepcopy(q)
        question_text = modified_q["question"]
        
        if ablation_type == "noact":
            # Remove the controller sentence
            controller_sentence = "The robot's controller is optimized to maximize task performance by actuating its structure through precise deformation."
            question_text = question_text.replace(controller_sentence, "")
            # Clean up extra whitespace
            question_text = re.sub(r'\s+', ' ', question_text).strip()
            question_text = re.sub(r'\n\s*\n', '\n', question_text)
            modified_q["question"] = question_text
            
        elif ablation_type == "no_env":
            # Remove the task-specific description sentence
            if env_name in ENV_TASK_DESCRIPTIONS:
                task_description = ENV_TASK_DESCRIPTIONS[env_name]
                question_text = question_text.replace(task_description, "")
                # Clean up extra whitespace
                question_text = re.sub(r'\s+', ' ', question_text).strip()
                question_text = re.sub(r'\n\s*\n', '\n', question_text)
                modified_q["question"] = question_text
            else:
                print(f"Warning: No task description found for {env_name}")
            
        elif ablation_type == "worse":
            # Change "perform better" to "perform worse"
            question_text = question_text.replace("perform better", "perform worse")
            question_text = question_text.replace("will perform better", "will perform worse")
            modified_q["question"] = question_text
            
            # Flip the answer (for binary choice questions)
            num_choices = modified_q.get("metadata", {}).get("num_choices", 2)
            if num_choices == 2:
                # Flip A <-> B
                if modified_q["answer"] == "A":
                    modified_q["answer"] = "B"
                    modified_q["metadata"]["correct_answer_index"] = 1
                elif modified_q["answer"] == "B":
                    modified_q["answer"] = "A"
                    modified_q["metadata"]["correct_answer_index"] = 0
            else:
                print(f"Warning: Cannot flip answer for {num_choices} choices (only binary supported)")
        
        modified_questions.append(modified_q)
    
    return modified_questions

def extract_answer_from_response(raw_output):
    """
    Extracts the final answer letter from the model's response.
    Handles various response formats.
    """
    raw_output = raw_output.strip()
    
    # First, try to find just a single letter response
    if len(raw_output) == 1 and raw_output.upper() in ['A', 'B', 'C', 'D']:
        return raw_output.upper()
    
    # Look for "The answer is X" pattern
    match = re.search(r"[Tt]he answer is\s+([A-Da-d])", raw_output)
    if match:
        return match.group(1).upper()
    
    # Look for patterns like "Answer: X" or "X:" at the beginning
    match = re.search(r"^[Aa]nswer:\s*([A-Da-d])", raw_output)
    if match:
        return match.group(1).upper()
    
    # Look for a letter followed by colon at the start
    match = re.search(r"^([A-Da-d]):", raw_output)
    if match:
        return match.group(1).upper()
    
    # Look for any standalone letter
    match = re.search(r"\b([A-Da-d])\b", raw_output)
    if match:
        return match.group(1).upper()
    
    return None  # If no valid answer is found

def evaluate_questions(client, questions, model="gpt-4o", use_batch=False, batch_size=20):
    """
    Evaluates multiple-choice questions.
    Can run in single mode or batch mode.
    """
    results = []
    correct_count = 0
    
    if use_batch:
        # Batch mode evaluation
        total_batches = (len(questions) + batch_size - 1) // batch_size
        
        for batch_start in tqdm(range(0, len(questions), batch_size), 
                               total=total_batches, 
                               desc="Processing batches"):
            batch_questions = questions[batch_start:batch_start + batch_size]
            
            # Construct batch prompt
            prompt = "Answer each of the following multiple-choice questions with ONLY the letter of your choice (A, B, C, or D). "
            prompt += "Provide your answers as a Python list of letters in order.\n\n"
            
            for i, q in enumerate(batch_questions, 1):
                prompt += f"Question {i}:\n{q['question']}\n\n"
            
            prompt += f"Return ONLY a Python list with {len(batch_questions)} letter answers, like ['A', 'B', 'A', ...]. No other text."
            
            while True:
                try:
                    response = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    
                    raw_output = response.choices[0].message.content.strip()
                    
                    # Try to parse the response as a Python list
                    try:
                        # Remove any markdown code block markers if present
                        raw_output = raw_output.replace("```python", "").replace("```", "").strip()
                        
                        # Evaluate the list
                        import ast
                        answer_list = ast.literal_eval(raw_output)
                        
                        if not isinstance(answer_list, list):
                            raise ValueError("Response is not a list")
                        
                        # Process each answer
                        for i, (predicted, question) in enumerate(zip(answer_list, batch_questions)):
                            predicted_answer = str(predicted).upper().strip()
                            correct_answer = question["answer"].upper()
                            
                            is_correct = (predicted_answer == correct_answer)
                            correct_count += int(is_correct)
                            
                            result_dict = {
                                "question_id": batch_start + i + 1,
                                "predicted_answer": predicted_answer,
                                "correct_answer": correct_answer,
                                "is_correct": is_correct
                            }
                            
                            results.append(result_dict)
                        
                    except (SyntaxError, ValueError) as parse_error:
                        print(f"Error parsing batch response, falling back to single mode: {parse_error}")
                        # Fall back to individual processing for this batch
                        for i, question in enumerate(batch_questions):
                            # Process individually
                            retry_count = 0
                            while retry_count < 3:
                                try:
                                    single_response = client.chat.completions.create(
                                        model=model,
                                        messages=[{"role": "user", "content": question["question"]}]
                                    )
                                    single_output = single_response.choices[0].message.content
                                    predicted_answer = extract_answer_from_response(single_output)
                                    correct_answer = question["answer"].upper()
                                    
                                    is_correct = (predicted_answer == correct_answer) if predicted_answer else False
                                    correct_count += int(is_correct)
                                    
                                    result_dict = {
                                        "question_id": batch_start + i + 1,
                                        "predicted_answer": predicted_answer if predicted_answer else "Error",
                                        "correct_answer": correct_answer,
                                        "is_correct": is_correct
                                    }
                                    results.append(result_dict)
                                    break
                                except Exception as e:
                                    retry_count += 1
                                    if retry_count >= 3:
                                        results.append({
                                            "question_id": batch_start + i + 1,
                                            "predicted_answer": "Error",
                                            "correct_answer": question["answer"].upper(),
                                            "is_correct": False
                                        })
                                    else:
                                        time.sleep(3)
                    
                    break  # Exit retry loop on success
                    
                except Exception as e:
                    if "rate_limit" in str(e).lower():
                        print(f"Rate limit hit, waiting 60 seconds...")
                        time.sleep(60)
                        continue
                    else:
                        print(f"API Error: {e}")
                        time.sleep(3)
                        continue
    
    else:
        # Single mode evaluation
        for idx, q in enumerate(tqdm(questions, desc="Evaluating questions")):
            retry_count = 0
            while retry_count < 3:
                try:
                    response = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": q["question"]}]
                    )
                    
                    raw_output = response.choices[0].message.content
                    predicted_answer = extract_answer_from_response(raw_output)
                    correct_answer = q["answer"].upper()
                    
                    is_correct = (predicted_answer == correct_answer) if predicted_answer else False
                    correct_count += int(is_correct)
                    
                    result_dict = {
                        "question_id": idx + 1,
                        "predicted_answer": predicted_answer if predicted_answer else "Error",
                        "correct_answer": correct_answer,
                        "is_correct": is_correct,
                        "raw_response": raw_output
                    }
                    
                    results.append(result_dict)
                    break
                    
                except Exception as e:
                    retry_count += 1
                    if retry_count >= 3:
                        results.append({
                            "question_id": idx + 1,
                            "predicted_answer": "Error",
                            "correct_answer": q["answer"].upper(),
                            "is_correct": False
                        })
                    else:
                        if "rate_limit" in str(e).lower():
                            print(f"Rate limit hit, waiting 60 seconds...")
                            time.sleep(60)
                        else:
                            print(f"API error, retrying in 3 seconds...")
                            time.sleep(3)
    
    # Calculate final accuracy
    accuracy = (correct_count / len(questions)) * 100 if questions else 0
    
    return results, accuracy, correct_count

def save_results(results, output_path, env_name, difficulty, ablation_type, accuracy, correct_count, total_count):
    """Save evaluation results with metadata."""
    output_data = {
        "metadata": {
            "environment": env_name,
            "difficulty": difficulty,
            "ablation_type": ablation_type,
            "total_questions": total_count,
            "correct_answers": correct_count,
            "accuracy": f"{accuracy:.2f}%",
            "evaluation_time": datetime.now().isoformat()
        },
        "results": results
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

def save_ablated_questions(questions, output_path, env_name, difficulty, ablation_type):
    """Save the ablated questions for inspection."""
    output_data = {
        "metadata": {
            "environment": env_name,
            "difficulty": difficulty,
            "ablation_type": ablation_type,
            "total_questions": len(questions),
            "created_time": datetime.now().isoformat()
        },
        "questions": questions
    }
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)

def evaluate_all_environments(client, base_path, output_dir, model="gpt-4o", 
                             use_batch=False, batch_size=20, ablation_types=None,
                             save_ablated=False):
    """
    Evaluate all environments for both easy and hard difficulties with ablations.
    """
    if ablation_types is None:
        ablation_types = ABLATION_TYPES
    
    # Create main output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Summary statistics
    summary = {
        "evaluation_time": datetime.now().isoformat(),
        "model": model,
        "ablation_types": ablation_types,
        "environments": {}
    }
    
    # Process each environment
    for env_name in ENVIRONMENTS:
        print(f"\n{'='*60}")
        print(f"Processing Environment: {env_name}")
        print(f"{'='*60}")
        
        # Create environment subfolder
        env_output_dir = os.path.join(output_dir, env_name)
        os.makedirs(env_output_dir, exist_ok=True)
        
        env_results = {}
        
        # Process each difficulty level
        for difficulty in DIFFICULTIES:
            print(f"\nProcessing {difficulty} validation set...")
            
            # Construct input file path
            input_filename = f"{env_name}_QA_better_{difficulty}_2_norepeat_val.json"
            input_path = os.path.join(base_path, env_name, input_filename)
            
            # Check if file exists
            if not os.path.exists(input_path):
                print(f"Warning: File not found - {input_path}")
                print(f"Skipping {env_name} - {difficulty}")
                env_results[difficulty] = {
                    "status": "file_not_found",
                    "file_path": input_path
                }
                continue
            
            # Load original questions
            original_questions = load_questions(input_path)
            if original_questions is None:
                print(f"Error loading questions from {input_path}")
                env_results[difficulty] = {
                    "status": "load_error",
                    "file_path": input_path
                }
                continue
            
            print(f"Loaded {len(original_questions)} questions")
            
            # Process each ablation type
            difficulty_results = {}
            for ablation_type in ablation_types:
                print(f"\n  Ablation: {ablation_type}")
                
                # Apply ablation
                questions = apply_ablation(original_questions, ablation_type, env_name)
                
                # Optionally save ablated questions
                if save_ablated:
                    ablated_q_filename = f"{env_name}_{difficulty}_{ablation_type}_questions.json"
                    ablated_q_path = os.path.join(env_output_dir, ablated_q_filename)
                    save_ablated_questions(questions, ablated_q_path, env_name, difficulty, ablation_type)
                    print(f"  Saved ablated questions to: {ablated_q_path}")
                
                # Evaluate questions
                try:
                    results, accuracy, correct_count = evaluate_questions(
                        client, questions, model=model, use_batch=use_batch, batch_size=batch_size
                    )
                    
                    # Save results
                    output_filename = f"{env_name}_{difficulty}_{ablation_type}_results.json"
                    output_path = os.path.join(env_output_dir, output_filename)
                    
                    save_results(results, output_path, env_name, difficulty, ablation_type,
                               accuracy, correct_count, len(questions))
                    
                    print(f"  Results saved to: {output_path}")
                    print(f"  Accuracy: {accuracy:.2f}% ({correct_count}/{len(questions)})")
                    
                    # Add to summary
                    difficulty_results[ablation_type] = {
                        "status": "success",
                        "accuracy": f"{accuracy:.2f}%",
                        "correct": correct_count,
                        "total": len(questions),
                        "output_file": output_path
                    }
                    
                except Exception as e:
                    print(f"  Error evaluating {env_name} - {difficulty} - {ablation_type}: {e}")
                    difficulty_results[ablation_type] = {
                        "status": "evaluation_error",
                        "error": str(e)
                    }
            
            env_results[difficulty] = difficulty_results
        
        # Add environment results to summary
        summary["environments"][env_name] = env_results
    
    # Save summary
    summary_path = os.path.join(output_dir, "ablation_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Ablation Study Complete!")
    print(f"Summary saved to: {summary_path}")
    print(f"{'='*60}")
    
    # Print summary statistics
    print("\nSummary Statistics:")
    for env_name, env_data in summary["environments"].items():
        print(f"\n{env_name}:")
        for difficulty, difficulty_data in env_data.items():
            if isinstance(difficulty_data, dict) and "status" not in difficulty_data:
                print(f"  {difficulty}:")
                for ablation_type, results in difficulty_data.items():
                    if results["status"] == "success":
                        print(f"    {ablation_type}: {results['accuracy']} ({results['correct']}/{results['total']})")
                    else:
                        print(f"    {ablation_type}: {results['status']}")
            elif isinstance(difficulty_data, dict):
                print(f"  {difficulty}: {difficulty_data['status']}")

def main():
    parser = argparse.ArgumentParser(description="Ablation study for GPT evaluation.")
    parser.add_argument("--base_path", type=str, required=True, 
                       help="Base path to the saved_qa_pairs directory")
    parser.add_argument("--output_dir", type=str, default="eval_gpt_ablation_results",
                       help="Output directory for results (default: eval_gpt_ablation_results)")
    parser.add_argument("--api_key", type=str, required=True, 
                       help="OpenAI API key")
    parser.add_argument("--model", type=str, default="gpt-4o", 
                       help="Model to use (e.g., gpt-4o, gpt-4o-mini, o1)")
    parser.add_argument("--batch_mode", action="store_true", 
                       help="Enable batch mode for faster evaluation")
    parser.add_argument("--batch_size", type=int, default=20, 
                       help="Number of questions per batch (only with --batch_mode)")
    parser.add_argument("--single_env", type=str, default=None,
                       help="Evaluate only a single environment (for testing)")
    parser.add_argument("--single_difficulty", type=str, choices=["easy", "hard"], default=None,
                       help="Evaluate only a single difficulty level (for testing)")
    parser.add_argument("--ablations", type=str, nargs='+', 
                       choices=ABLATION_TYPES, default=ABLATION_TYPES,
                       help="Which ablations to run (default: all)")
    parser.add_argument("--save_ablated", action="store_true",
                       help="Save the ablated questions to files for inspection")
    
    args = parser.parse_args()
    
    # Initialize GPT API client
    client = init_gpt_client(args.api_key)
    
    # Override environments list if single_env specified
    if args.single_env:
        global ENVIRONMENTS
        ENVIRONMENTS = [args.single_env]
        print(f"Testing mode: Only evaluating {args.single_env}")
    
    # Override difficulties if single_difficulty specified
    if args.single_difficulty:
        global DIFFICULTIES
        DIFFICULTIES = [args.single_difficulty]
        print(f"Testing mode: Only evaluating {args.single_difficulty} difficulty")
    
    print(f"Running ablations: {args.ablations}")
    
    # Run evaluation
    evaluate_all_environments(
        client=client,
        base_path=args.base_path,
        output_dir=args.output_dir,
        model=args.model,
        use_batch=args.batch_mode,
        batch_size=args.batch_size,
        ablation_types=args.ablations,
        save_ablated=args.save_ablated
    )

if __name__ == "__main__":
    main()