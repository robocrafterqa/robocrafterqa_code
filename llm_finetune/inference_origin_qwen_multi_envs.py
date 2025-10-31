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


class QwenVanillaInference:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        use_4bit: bool = False,
        use_8bit: bool = False,
        device: str = "cuda",
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True
    ):
        """
        Initialize vanilla Qwen inference engine for baseline evaluation.
        
        Args:
            model_name: Name of the Qwen model from HuggingFace
            use_4bit: Use 4-bit quantization
            use_8bit: Use 8-bit quantization
            device: Device to use (cuda/cpu)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            do_sample: Whether to use sampling
        """
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample
        
        # Load model and tokenizer
        self.setup_model_and_tokenizer(use_4bit, use_8bit)
        
    def setup_model_and_tokenizer(self, use_4bit: bool, use_8bit: bool):
        """Setup vanilla model and tokenizer."""
        
        print(f"Loading vanilla model: {self.model_name}")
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
        
        # Default system prompt for vanilla model
        if system_prompt is None:
            # Use a generic system prompt since model is not fine-tuned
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
    
    def interactive_mode(self):
        """Run interactive question-answering mode."""
        print("\n" + "="*60)
        print("Vanilla Model Interactive Mode (Baseline)")
        print("="*60)
        print(f"Model: {self.model_name}")
        print("Enter questions (type 'quit' to exit, 'clear' to clear history)")
        print("-"*60)
        
        conversation_history = []
        
        while True:
            question = input("\n🤖 Question: ").strip()
            
            if question.lower() == 'quit':
                print("Goodbye!")
                break
            
            if question.lower() == 'clear':
                conversation_history = []
                print("Conversation history cleared.")
                continue
            
            if not question:
                continue
            
            # Generate response
            start_time = time.time()
            response = self.generate_response(question)
            elapsed_time = time.time() - start_time
            
            # Store in history
            conversation_history.append({
                "question": question,
                "response": response,
                "time": elapsed_time
            })
            
            # Display response
            print(f"\n💡 Response: {response}")
            print(f"⏱️  Time: {elapsed_time:.2f} seconds")
    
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
        iterator = tqdm(question_list, desc="Processing questions") if show_progress else question_list
        
        for item in iterator:
            question = item["question"]
            
            try:
                # Generate response
                start_time = time.time()
                response = self.generate_response(question)
                elapsed_time = time.time() - start_time
                
                # Store result
                result = {
                    "question": question,
                    "response": response,
                    "elapsed_time": elapsed_time,
                    "model": self.model_name,
                    "type": "vanilla"
                }
                
                # Add any additional metadata from input
                for key, value in item.items():
                    if key not in ["question"]:
                        result[key] = value
                
                results.append(result)
                
            except Exception as e:
                print(f"Error processing question: {e}")
                result = {
                    "question": question,
                    "response": f"Error: {str(e)}",
                    "elapsed_time": 0,
                    "model": self.model_name,
                    "type": "vanilla",
                    "error": True
                }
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
        save_results: Optional[str] = None
    ) -> Dict:
        """
        Evaluate vanilla model on a dataset file.
        
        Args:
            dataset_path: Path to JSON dataset file
            max_samples: Maximum number of samples to evaluate
            save_results: Path to save evaluation results
        
        Returns:
            Evaluation statistics and results
        """
        print(f"\n{'='*60}")
        print("Vanilla Model Evaluation (Baseline)")
        print(f"{'='*60}")
        print(f"Model: {self.model_name}")
        print(f"Dataset: {dataset_path}")
        
        # Load dataset
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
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
                "model_type": "vanilla",
                "dataset": dataset_path,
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
            "model_type": "vanilla",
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
                # This is a simple check - you may want to customize this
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
        print("Vanilla Model Evaluation Results")
        print("="*60)
        
        print(f"Model: {stats['model']}")
        print(f"Type: {stats['model_type']}")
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


def get_sample_robotics_questions():
    """Get sample robotics questions for testing vanilla model."""
    return [
        # Walker questions
        "What is the optimal strategy for the Walker-v0 environment to maintain balance while moving forward?",
        "In Walker-v0, which joints should be prioritized for stable locomotion: hip, knee, or ankle?",
        "How should the Walker agent respond when detecting it's tilting backward?",
        
        # Balancer questions
        "What is the primary objective in the Balancer-v0 environment?",
        "How can the Balancer agent recover from an extreme tilt angle?",
        "What role does angular velocity play in the Balancer-v0 control strategy?",
        
        # General robotics questions
        "Explain the difference between position control and torque control in robotic joints.",
        "What are the key observations needed for bipedal locomotion control?",
        "How does reward shaping affect learning efficiency in locomotion tasks?",
        
        # Multiple choice style
        "Which action is most appropriate when the Walker's center of mass is too far forward? A) Increase hip flexion B) Extend knee joint C) Lean backward D) Increase ankle torque",
        "In the Carrier environment, what is the primary challenge? A) Balance B) Speed C) Object manipulation D) Energy efficiency",
    ]


def compare_with_finetuned(vanilla_results: str, finetuned_results: str, output_path: str = None):
    """
    Compare vanilla model results with fine-tuned model results.
    
    Args:
        vanilla_results: Path to vanilla model results JSON
        finetuned_results: Path to fine-tuned model results JSON
        output_path: Optional path to save comparison results
    """
    # Load results
    with open(vanilla_results, 'r') as f:
        vanilla = json.load(f)
    
    with open(finetuned_results, 'r') as f:
        finetuned = json.load(f)
    
    # Extract statistics
    vanilla_stats = vanilla.get("statistics", {})
    finetuned_stats = finetuned.get("statistics", {})
    
    print("\n" + "="*80)
    print("Model Comparison: Vanilla vs Fine-tuned")
    print("="*80)
    
    # Overall comparison
    print("\nOverall Performance:")
    print("-"*40)
    print(f"{'Metric':<25} {'Vanilla':>15} {'Fine-tuned':>15} {'Improvement':>15}")
    print("-"*40)
    
    # Accuracy
    if "accuracy" in vanilla_stats and "accuracy" in finetuned_stats:
        v_acc = vanilla_stats["accuracy"]
        f_acc = finetuned_stats["accuracy"]
        improvement = ((f_acc - v_acc) / v_acc * 100) if v_acc > 0 else 0
        print(f"{'Accuracy':<25} {v_acc:>14.1%} {f_acc:>14.1%} {improvement:>14.1f}%")
    
    # Response time
    v_time = vanilla_stats.get("avg_response_time", 0)
    f_time = finetuned_stats.get("avg_response_time", 0)
    time_diff = ((f_time - v_time) / v_time * 100) if v_time > 0 else 0
    print(f"{'Avg Response Time (s)':<25} {v_time:>14.3f} {f_time:>14.3f} {time_diff:>14.1f}%")
    
    # Environment comparison
    if "environment_stats" in vanilla_stats and "environment_stats" in finetuned_stats:
        print("\nPer-Environment Accuracy Comparison:")
        print("-"*40)
        print(f"{'Environment':<20} {'Vanilla':>15} {'Fine-tuned':>15} {'Improvement':>15}")
        print("-"*40)
        
        all_envs = set(vanilla_stats["environment_stats"].keys()) | set(finetuned_stats["environment_stats"].keys())
        
        for env in sorted(all_envs):
            v_env = vanilla_stats["environment_stats"].get(env, {"correct": 0, "count": 1})
            f_env = finetuned_stats["environment_stats"].get(env, {"correct": 0, "count": 1})
            
            v_acc = v_env["correct"] / v_env["count"] if v_env["count"] > 0 else 0
            f_acc = f_env["correct"] / f_env["count"] if f_env["count"] > 0 else 0
            improvement = ((f_acc - v_acc) / v_acc * 100) if v_acc > 0 else 0
            
            print(f"{env:<20} {v_acc:>14.1%} {f_acc:>14.1%} {improvement:>14.1f}%")
    
    # Difficulty comparison
    if "difficulty_stats" in vanilla_stats and "difficulty_stats" in finetuned_stats:
        print("\nPer-Difficulty Accuracy Comparison:")
        print("-"*40)
        print(f"{'Difficulty':<20} {'Vanilla':>15} {'Fine-tuned':>15} {'Improvement':>15}")
        print("-"*40)
        
        all_diffs = set(vanilla_stats["difficulty_stats"].keys()) | set(finetuned_stats["difficulty_stats"].keys())
        
        for diff in sorted(all_diffs):
            v_diff = vanilla_stats["difficulty_stats"].get(diff, {"correct": 0, "count": 1})
            f_diff = finetuned_stats["difficulty_stats"].get(diff, {"correct": 0, "count": 1})
            
            v_acc = v_diff["correct"] / v_diff["count"] if v_diff["count"] > 0 else 0
            f_acc = f_diff["correct"] / f_diff["count"] if f_diff["count"] > 0 else 0
            improvement = ((f_acc - v_acc) / v_acc * 100) if v_acc > 0 else 0
            
            print(f"{diff:<20} {v_acc:>14.1%} {f_acc:>14.1%} {improvement:>14.1f}%")
    
    print("="*80)
    
    # Save comparison if requested
    if output_path:
        comparison = {
            "vanilla": vanilla_stats,
            "finetuned": finetuned_stats,
            "timestamp": datetime.now().isoformat()
        }
        with open(output_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        print(f"\nComparison saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Vanilla Qwen Model Inference for Baseline Evaluation")
    
    # Model arguments
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                       help="Qwen model name from HuggingFace")
    parser.add_argument("--use_4bit", action="store_true",
                       help="Use 4-bit quantization")
    parser.add_argument("--use_8bit", action="store_true",
                       help="Use 8-bit quantization")
    
    # Inference mode
    parser.add_argument("--mode", type=str, choices=["interactive", "single", "batch", "evaluate", "demo", "compare"],
                       default="interactive",
                       help="Inference mode")
    
    # Input arguments
    parser.add_argument("--question", type=str,
                       help="Single question for 'single' mode")
    parser.add_argument("--questions_file", type=str,
                       help="JSON file with questions for 'batch' mode")
    parser.add_argument("--dataset", type=str,
                       help="Dataset file for 'evaluate' mode")
    parser.add_argument("--max_samples", type=int,
                       help="Maximum samples to evaluate")
    
    # Comparison mode
    parser.add_argument("--vanilla_results", type=str,
                       help="Path to vanilla model results for comparison")
    parser.add_argument("--finetuned_results", type=str,
                       help="Path to fine-tuned model results for comparison")
    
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
    parser.add_argument("--save_results", type=str,
                       help="Path to save results")
    
    args = parser.parse_args()
    
    # Handle comparison mode separately
    if args.mode == "compare":
        if not args.vanilla_results or not args.finetuned_results:
            print("Error: --vanilla_results and --finetuned_results required for compare mode")
            return
        
        compare_with_finetuned(
            args.vanilla_results,
            args.finetuned_results,
            args.save_results
        )
        return
    
    # Initialize inference engine
    print("="*60)
    print("Vanilla Qwen Model Baseline Evaluation")
    print("="*60)
    
    engine = QwenVanillaInference(
        model_name=args.model_name,
        use_4bit=args.use_4bit,
        use_8bit=args.use_8bit,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=not args.no_sample
    )
    
    # Run inference based on mode
    if args.mode == "interactive":
        engine.interactive_mode()
    
    elif args.mode == "single":
        if not args.question:
            print("Error: --question required for single mode")
            return
        
        print(f"\nQuestion: {args.question}")
        start_time = time.time()
        response = engine.generate_response(args.question)
        elapsed_time = time.time() - start_time
        
        print(f"\nResponse: {response}")
        print(f"\nTime: {elapsed_time:.2f} seconds")
    
    elif args.mode == "batch":
        if args.questions_file:
            # Load questions from file
            with open(args.questions_file, 'r') as f:
                questions = json.load(f)
        else:
            # Use demo questions
            print("No questions file provided, using demo questions...")
            questions = get_sample_robotics_questions()
        
        results = engine.batch_inference(
            questions,
            show_progress=True,
            save_results=args.save_results
        )
        
        print(f"\nProcessed {len(results)} questions")
        if args.save_results:
            print(f"Results saved to: {args.save_results}")
    
    elif args.mode == "evaluate":
        if not args.dataset:
            print("Error: --dataset required for evaluate mode")
            return
        
        evaluation = engine.evaluate_on_dataset(
            args.dataset,
            max_samples=args.max_samples,
            save_results=args.save_results
        )
    
    elif args.mode == "demo":
        print("\nRunning demo with sample robotics questions...")
        questions = random.sample(get_sample_robotics_questions(), 5)
        
        for i, question in enumerate(questions, 1):
            print(f"\n{'='*60}")
            print(f"Demo Question {i}/{len(questions)}")
            print(f"{'='*60}")
            print(f"Q: {question}")
            
            start_time = time.time()
            response = engine.generate_response(question)
            elapsed_time = time.time() - start_time
            
            print(f"\nA: {response}")
            print(f"\nTime: {elapsed_time:.2f} seconds")
        
        print(f"\n{'='*60}")
        print("Demo completed!")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()