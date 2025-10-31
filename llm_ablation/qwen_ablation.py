import os
import json
import torch
import argparse
from typing import Dict, List, Optional, Union
from pathlib import Path
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig
)
import time
from datetime import datetime
from collections import defaultdict
import random
import re


class QwenAblationInference:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        use_4bit: bool = False,
        use_8bit: bool = False,
        device: str = "cuda",
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
        ablation_type: str = None
    ):
        """
        Initialize Qwen inference engine for ablation study.
        
        Args:
            model_name: Name of the Qwen model from HuggingFace
            use_4bit: Use 4-bit quantization
            use_8bit: Use 8-bit quantization
            device: Device to use (cuda/cpu)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            do_sample: Whether to use sampling
            ablation_type: Type of ablation ('noact', 'noenv', 'worse', or None for original)
        """
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample
        self.ablation_type = ablation_type
        
        # Load model and tokenizer
        self.setup_model_and_tokenizer(use_4bit, use_8bit)
        
    def setup_model_and_tokenizer(self, use_4bit: bool, use_8bit: bool):
        """Setup model and tokenizer."""
        
        print(f"Loading model: {self.model_name}")
        if self.ablation_type:
            print(f"Ablation type: {self.ablation_type}")
        print("="*60)
        
        # Load tokenizer
        print("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="right"
        )
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Quantization config
        quantization_config = None
        torch_dtype = "auto"
        
        if use_4bit and use_8bit:
            raise ValueError("Cannot use both 4-bit and 8-bit quantization simultaneously")
        
        if use_4bit:
            print("Using 4-bit quantization...")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )
            torch_dtype = None
        elif use_8bit:
            print("Using 8-bit quantization...")
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                bnb_8bit_compute_dtype=torch.float16,
            )
            torch_dtype = None
        else:
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        
        # Load model
        print("Loading model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quantization_config,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True,
            torch_dtype=torch_dtype
        )
        
        self.model.eval()
        
        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model loaded successfully!")
        print(f"Total parameters: {total_params:,}")
        print(f"Device: {self.device}")
        if use_4bit:
            print("Quantization: 4-bit")
        elif use_8bit:
            print("Quantization: 8-bit")
        else:
            print("Quantization: None (using fp16/fp32)")
        print("="*60)
    
    def extract_environment_description(self, question: str) -> tuple:
        """
        Extract the environment description sentence from the question.
        
        Returns:
            tuple: (environment_sentence, remaining_question)
        """
        # The environment description is typically the third sentence
        # It follows the pattern describing what the robot does in the environment
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', question)
        
        # Find the sentence that describes the task/environment
        # It's typically after "Respond with only the letter choice for this question."
        # and "Which of the following robot structures will perform better in the X environment?"
        # The third sentence often describes what the robot does
        
        env_sentence = None
        env_sentence_idx = None
        
        # Common patterns for environment descriptions
        env_patterns = [
            r"The robot (climbs|walks|carries|balances|pushes|manipulates)",
            r"The robot\'s objective is",
            r"The task requires the robot to",
        ]
        
        for idx, sentence in enumerate(sentences):
            for pattern in env_patterns:
                if re.search(pattern, sentence, re.IGNORECASE):
                    env_sentence = sentence
                    env_sentence_idx = idx
                    break
            if env_sentence:
                break
        
        if env_sentence:
            # Reconstruct question without this sentence
            remaining_sentences = sentences[:env_sentence_idx] + sentences[env_sentence_idx+1:]
            remaining_question = ' '.join(remaining_sentences)
            return env_sentence, remaining_question
        
        # If no environment sentence found, return None and original question
        return None, question
    
    def apply_ablation(self, question: str, answer: str) -> tuple:
        """
        Apply ablation modification to the question and answer.
        
        Args:
            question: Original question text
            answer: Original answer (e.g., 'A', 'B')
        
        Returns:
            tuple: (modified_question, modified_answer)
        """
        if self.ablation_type is None:
            return question, answer
        
        modified_question = question
        modified_answer = answer
        
        if self.ablation_type == "noact":
            # Remove the controller optimization sentence
            controller_sentence = "The robot's controller is optimized to maximize task performance by actuating its structure through precise deformation."
            modified_question = modified_question.replace(controller_sentence, "").strip()
            # Clean up extra spaces
            modified_question = re.sub(r'\s+', ' ', modified_question)
            
        elif self.ablation_type == "noenv":
            # Remove the environment description sentence
            env_sentence, remaining = self.extract_environment_description(question)
            if env_sentence:
                modified_question = remaining
                # Clean up extra spaces
                modified_question = re.sub(r'\s+', ' ', modified_question)
        
        elif self.ablation_type == "worse":
            # Change "perform better" to "perform worse"
            modified_question = modified_question.replace("perform better", "perform worse")
            modified_question = modified_question.replace("will perform better", "will perform worse")
            
            # Flip the answer
            # For binary choices (A/B), flip A<->B
            # For more choices, this is more complex
            answer_map = {
                'A': 'B',
                'B': 'A',
                'C': 'D',  # Assuming if there are C/D options
                'D': 'C'
            }
            modified_answer = answer_map.get(answer.upper(), answer)
        
        return modified_question, modified_answer
    
    def generate_response(
        self, 
        question: str,
        system_prompt: str = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        do_sample: Optional[bool] = None
    ) -> str:
        """
        Generate response for a single question.
        
        Args:
            question: The question to answer
            system_prompt: Optional custom system prompt
            max_new_tokens: Override default max tokens
            temperature: Override default temperature
            top_p: Override default top_p
            do_sample: Override default sampling
        
        Returns:
            Generated response text
        """
        # Use defaults if not specified
        max_new_tokens = max_new_tokens or self.max_new_tokens
        temperature = temperature or self.temperature
        top_p = top_p or self.top_p
        do_sample = do_sample if do_sample is not None else self.do_sample
        
        # Default system prompt
        if system_prompt is None:
            system_prompt = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant that answers questions accurately."
        
        # Create message format
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
        
        # Apply chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize input
        model_inputs = self.tokenizer([text], return_tensors="pt")
        if self.device == "cuda":
            model_inputs = model_inputs.to(self.model.device)
        
        # Generate response
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                top_p=top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Extract generated tokens only (exclude input)
        generated_ids = [
            output_ids[len(input_ids):] 
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        # Decode response
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return response
    
    def batch_inference(
        self,
        questions: List[Union[str, Dict]],
        show_progress: bool = True,
        save_results: Optional[str] = None
    ) -> List[Dict]:
        """
        Run batch inference on multiple questions.
        
        Args:
            questions: List of questions (strings or dicts with 'question' key)
            show_progress: Show progress bar
            save_results: Path to save results JSON
        
        Returns:
            List of results with questions and responses
        """
        results = []
        
        # Process questions
        question_list = []
        for q in questions:
            if isinstance(q, str):
                question_list.append({"question": q})
            elif isinstance(q, dict) and "question" in q:
                question_list.append(q)
            else:
                print(f"Skipping invalid question: {q}")
        
        # Run inference
        iterator = tqdm(question_list, desc=f"Processing ({self.ablation_type or 'original'})") if show_progress else question_list
        
        for item in iterator:
            question = item["question"]
            original_answer = item.get("expected_answer", None)
            
            # Apply ablation to question and answer
            modified_question, modified_answer = self.apply_ablation(question, original_answer)
            
            try:
                # Generate response
                start_time = time.time()
                response = self.generate_response(modified_question)
                elapsed_time = time.time() - start_time
                
                # Store result
                result = {
                    "original_question": question,
                    "modified_question": modified_question,
                    "response": response,
                    "elapsed_time": elapsed_time,
                    "model": self.model_name,
                    "ablation_type": self.ablation_type or "original"
                }
                
                # Add expected answer info
                if original_answer:
                    result["original_answer"] = original_answer
                    result["expected_answer"] = modified_answer
                
                # Add any additional metadata from input
                for key, value in item.items():
                    if key not in ["question", "expected_answer"]:
                        result[key] = value
                
                results.append(result)
                
            except Exception as e:
                print(f"Error processing question: {e}")
                result = {
                    "original_question": question,
                    "modified_question": modified_question,
                    "response": f"Error: {str(e)}",
                    "elapsed_time": 0,
                    "model": self.model_name,
                    "ablation_type": self.ablation_type or "original",
                    "error": True
                }
                if original_answer:
                    result["original_answer"] = original_answer
                    result["expected_answer"] = modified_answer
                results.append(result)
        
        # Save results if requested
        if save_results:
            with open(save_results, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {save_results}")
        
        return results
    
    def evaluate_on_dataset(
        self,
        dataset_path: str,
        max_samples: Optional[int] = None,
        save_results: Optional[str] = None,
        filter_environment: Optional[str] = None
    ) -> Dict:
        """
        Evaluate model on a dataset file with ablation.
        
        Args:
            dataset_path: Path to JSON dataset file
            max_samples: Maximum number of samples to evaluate
            save_results: Path to save evaluation results
            filter_environment: Filter to specific environment (e.g., 'Climber-v0')
        
        Returns:
            Evaluation statistics and results
        """
        print(f"\n{'='*60}")
        print(f"Model Evaluation with Ablation: {self.ablation_type or 'ORIGINAL'}")
        print(f"{'='*60}")
        print(f"Model: {self.model_name}")
        print(f"Dataset: {dataset_path}")
        
        # Load dataset
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
        # Filter by environment if specified
        if filter_environment:
            # Extract environment from question text
            filtered_data = []
            for item in data:
                if filter_environment in item["question"]:
                    filtered_data.append(item)
            data = filtered_data
            print(f"Filtered to environment: {filter_environment}")
        
        # Limit samples if requested
        if max_samples:
            data = data[:max_samples]
        
        print(f"Total samples to evaluate: {len(data)}")
        print(f"{'='*60}")
        
        # Prepare questions
        questions = []
        for item in data:
            q = {"question": item["question"]}
            if "answer" in item:
                q["expected_answer"] = item["answer"]
            if "environment" in item:
                q["environment"] = item["environment"]
            if "difficulty" in item:
                q["difficulty"] = item["difficulty"]
            if "metadata" in item:
                q["metadata"] = item["metadata"]
            questions.append(q)
        
        # Run batch inference
        results = self.batch_inference(questions, show_progress=True)
        
        # Calculate statistics
        stats = self.calculate_statistics(results)
        
        # Display statistics
        self.display_statistics(stats)
        
        # Save results if requested
        if save_results:
            output = {
                "model": self.model_name,
                "ablation_type": self.ablation_type or "original",
                "dataset": dataset_path,
                "filter_environment": filter_environment,
                "timestamp": datetime.now().isoformat(),
                "statistics": stats,
                "results": results
            }
            with open(save_results, 'w') as f:
                json.dump(output, f, indent=2)
            print(f"\nEvaluation results saved to: {save_results}")
        
        return {"statistics": stats, "results": results}
    
    def calculate_statistics(self, results: List[Dict]) -> Dict:
        """Calculate evaluation statistics."""
        stats = {
            "model": self.model_name,
            "ablation_type": self.ablation_type or "original",
            "total_samples": len(results),
            "avg_response_time": sum(r["elapsed_time"] for r in results) / len(results) if results else 0,
            "total_time": sum(r["elapsed_time"] for r in results),
            "errors": sum(1 for r in results if r.get("error", False))
        }
        
        # Calculate accuracy if expected answers are provided
        if results and "expected_answer" in results[0]:
            correct = 0
            for r in results:
                if r.get("error", False):
                    r["correct"] = False
                    continue
                
                # Check if expected answer is in response (case-insensitive)
                expected = r["expected_answer"].lower()
                response = r["response"].lower()
                
                # Check for multiple choice answers (A, B, C, D)
                if len(expected) == 1 and expected in 'abcd':
                    # Look for the letter followed by ) or .
                    patterns = [
                        f"{expected})",
                        f"{expected}",
                        f"{expected}.",
                        f"({expected})",
                        f"answer is {expected}",
                        f"answer: {expected}",
                        f"correct answer is {expected}"
                    ]
                    r["correct"] = any(pattern in response for pattern in patterns)
                else:
                    # For other answers, check if it's contained in response
                    r["correct"] = expected in response
                
                if r["correct"]:
                    correct += 1
            
            stats["accuracy"] = correct / len(results)
            stats["correct_count"] = correct
        
        # Group by environment if available
        if results and "environment" in results[0]:
            env_stats = defaultdict(lambda: {"count": 0, "correct": 0, "time": 0, "errors": 0})
            for r in results:
                env = r.get("environment", "unknown")
                env_stats[env]["count"] += 1
                env_stats[env]["time"] += r["elapsed_time"]
                if r.get("error", False):
                    env_stats[env]["errors"] += 1
                elif "correct" in r and r["correct"]:
                    env_stats[env]["correct"] += 1
            
            stats["environment_stats"] = dict(env_stats)
        
        # Group by difficulty if available
        if results and "difficulty" in results[0]:
            diff_stats = defaultdict(lambda: {"count": 0, "correct": 0, "time": 0, "errors": 0})
            for r in results:
                diff = r.get("difficulty", "unknown")
                diff_stats[diff]["count"] += 1
                diff_stats[diff]["time"] += r["elapsed_time"]
                if r.get("error", False):
                    diff_stats[diff]["errors"] += 1
                elif "correct" in r and r["correct"]:
                    diff_stats[diff]["correct"] += 1
            
            stats["difficulty_stats"] = dict(diff_stats)
        
        return stats
    
    def display_statistics(self, stats: Dict):
        """Display evaluation statistics in a formatted way."""
        print("\n" + "="*60)
        print(f"Evaluation Results - Ablation: {stats['ablation_type']}")
        print("="*60)
        
        print(f"Model: {stats['model']}")
        print(f"Ablation Type: {stats['ablation_type']}")
        print(f"Total Samples: {stats['total_samples']}")
        print(f"Average Response Time: {stats['avg_response_time']:.3f} seconds")
        print(f"Total Time: {stats['total_time']:.2f} seconds")
        if stats['errors'] > 0:
            print(f"Errors: {stats['errors']}")
        
        if "accuracy" in stats:
            print(f"\n{'='*60}")
            print(f"Overall Accuracy: {stats['accuracy']:.2%} ({stats['correct_count']}/{stats['total_samples']})")
            print(f"{'='*60}")
        
        if "environment_stats" in stats:
            print("\nPer-Environment Statistics:")
            print("-" * 40)
            for env, env_stat in sorted(stats["environment_stats"].items()):
                acc = env_stat["correct"] / env_stat["count"] if env_stat["count"] > 0 else 0
                avg_time = env_stat["time"] / env_stat["count"] if env_stat["count"] > 0 else 0
                err_str = f" | Errors: {env_stat['errors']}" if env_stat["errors"] > 0 else ""
                print(f"{env:20s}: {acc:.1%} ({env_stat['correct']}/{env_stat['count']}) | {avg_time:.3f}s{err_str}")
        
        if "difficulty_stats" in stats:
            print("\nPer-Difficulty Statistics:")
            print("-" * 40)
            for diff, diff_stat in sorted(stats["difficulty_stats"].items()):
                acc = diff_stat["correct"] / diff_stat["count"] if diff_stat["count"] > 0 else 0
                avg_time = diff_stat["time"] / diff_stat["count"] if diff_stat["count"] > 0 else 0
                err_str = f" | Errors: {diff_stat['errors']}" if diff_stat["errors"] > 0 else ""
                print(f"{diff:10s}: {acc:.1%} ({diff_stat['correct']}/{diff_stat['count']}) | {avg_time:.3f}s{err_str}")


def compare_ablations(results_paths: Dict[str, str], output_path: str = None):
    """
    Compare results across different ablation types.
    
    Args:
        results_paths: Dictionary mapping ablation type to results file path
        output_path: Optional path to save comparison results
    """
    # Load all results
    all_results = {}
    for ablation_type, path in results_paths.items():
        with open(path, 'r') as f:
            all_results[ablation_type] = json.load(f)
    
    print("\n" + "="*80)
    print("Ablation Study Comparison")
    print("="*80)
    
    # Overall comparison
    print("\nOverall Performance:")
    print("-"*80)
    print(f"{'Ablation Type':<20} {'Accuracy':>15} {'Avg Time (s)':>15} {'Samples':>12}")
    print("-"*80)
    
    for ablation_type in sorted(all_results.keys()):
        result = all_results[ablation_type]
        stats = result.get("statistics", {})
        
        acc = stats.get("accuracy", 0)
        avg_time = stats.get("avg_response_time", 0)
        samples = stats.get("total_samples", 0)
        
        print(f"{ablation_type:<20} {acc:>14.1%} {avg_time:>15.3f} {samples:>12}")
    
    print("="*80)
    
    # Save comparison if requested
    if output_path:
        comparison = {
            "results": all_results,
            "timestamp": datetime.now().isoformat()
        }
        with open(output_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        print(f"\nComparison saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Qwen Model Inference with Ablation Study Support")
    
    # Model arguments
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                       help="Qwen model name from HuggingFace")
    parser.add_argument("--use_4bit", action="store_true",
                       help="Use 4-bit quantization")
    parser.add_argument("--use_8bit", action="store_true",
                       help="Use 8-bit quantization")
    
    # Ablation arguments
    parser.add_argument("--ablation_type", type=str, choices=["noact", "noenv", "worse", None],
                       default=None,
                       help="Type of ablation to apply (noact: remove controller sentence, noenv: remove environment description, worse: flip 'better' to 'worse')")
    parser.add_argument("--run_all_ablations", action="store_true",
                       help="Run all ablation types sequentially")
    parser.add_argument("--filter_environment", type=str,
                       help="Filter dataset to specific environment (e.g., 'Climber-v0')")
    
    # Inference mode
    parser.add_argument("--mode", type=str, choices=["evaluate", "compare"],
                       default="evaluate",
                       help="Inference mode")
    
    # Input arguments
    parser.add_argument("--dataset", type=str,
                       help="Dataset file for 'evaluate' mode")
    parser.add_argument("--max_samples", type=int,
                       help="Maximum samples to evaluate")
    
    # Comparison mode
    parser.add_argument("--compare_results", type=str, nargs='+',
                       help="List of result files to compare")
    
    # Generation parameters
    parser.add_argument("--max_new_tokens", type=int, default=100,
                       help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95,
                       help="Top-p sampling")
    parser.add_argument("--no_sample", action="store_true",
                       help="Use greedy decoding instead of sampling")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="./ablation_results",
                       help="Directory to save results")
    parser.add_argument("--save_results", type=str,
                       help="Specific path to save results (overrides output_dir)")
    
    args = parser.parse_args()
    
    # Handle comparison mode separately
    if args.mode == "compare":
        if not args.compare_results or len(args.compare_results) < 2:
            print("Error: --compare_results requires at least 2 result files")
            return
        
        # Create mapping from filenames
        results_paths = {}
        for path in args.compare_results:
            # Try to extract ablation type from filename
            ablation_type = "unknown"
            for abl in ["original", "noact", "noenv", "worse"]:
                if abl in path.lower():
                    ablation_type = abl
                    break
            results_paths[ablation_type] = path
        
        compare_ablations(results_paths, args.save_results)
        return
    
    # Create output directory if needed
    if not args.save_results:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # Run evaluation
    if args.mode == "evaluate":
        if not args.dataset:
            print("Error: --dataset required for evaluate mode")
            return
        
        if args.run_all_ablations:
            # Run original + all ablations
            ablation_types = [None, "noact", "noenv", "worse"]
            all_results = {}
            
            for ablation in ablation_types:
                print(f"\n{'#'*80}")
                print(f"Running ablation: {ablation or 'ORIGINAL'}")
                print(f"{'#'*80}\n")
                
                # Initialize inference engine
                engine = QwenAblationInference(
                    model_name=args.model_name,
                    use_4bit=args.use_4bit,
                    use_8bit=args.use_8bit,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    do_sample=not args.no_sample,
                    ablation_type=ablation
                )
                
                # Determine output path
                ablation_name = ablation or "original"
                if args.filter_environment:
                    env_name = args.filter_environment.replace("-", "_").lower()
                    output_path = os.path.join(args.output_dir, f"results_{env_name}_{ablation_name}.json")
                else:
                    output_path = os.path.join(args.output_dir, f"results_{ablation_name}.json")
                
                # Run evaluation
                evaluation = engine.evaluate_on_dataset(
                    args.dataset,
                    max_samples=args.max_samples,
                    save_results=output_path,
                    filter_environment=args.filter_environment
                )
                
                all_results[ablation_name] = output_path
            
            # Compare all results
            print(f"\n{'#'*80}")
            print("Comparing all ablations...")
            print(f"{'#'*80}\n")
            
            compare_path = os.path.join(args.output_dir, "ablation_comparison.json")
            compare_ablations(all_results, compare_path)
            
        else:
            # Run single ablation
            print("="*60)
            print(f"Qwen Model Evaluation - Ablation: {args.ablation_type or 'ORIGINAL'}")
            print("="*60)
            
            engine = QwenAblationInference(
                model_name=args.model_name,
                use_4bit=args.use_4bit,
                use_8bit=args.use_8bit,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=not args.no_sample,
                ablation_type=args.ablation_type
            )
            
            # Determine output path
            if args.save_results:
                output_path = args.save_results
            else:
                ablation_name = args.ablation_type or "original"
                if args.filter_environment:
                    env_name = args.filter_environment.replace("-", "_").lower()
                    output_path = os.path.join(args.output_dir, f"results_{env_name}_{ablation_name}.json")
                else:
                    output_path = os.path.join(args.output_dir, f"results_{ablation_name}.json")
            
            evaluation = engine.evaluate_on_dataset(
                args.dataset,
                max_samples=args.max_samples,
                save_results=output_path,
                filter_environment=args.filter_environment
            )


if __name__ == "__main__":
    main()