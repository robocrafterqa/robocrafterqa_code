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
from peft import PeftModel
import time
from datetime import datetime
from collections import defaultdict
import random


class QwenInference:
    def __init__(
        self,
        model_path: str,
        base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        is_merged_model: bool = False,
        use_lora_adapters: bool = True,
        use_4bit: bool = False,
        device: str = "cuda",
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True
    ):
        """
        Initialize Qwen inference engine.
        
        Args:
            model_path: Path to fine-tuned model or LoRA adapters
            base_model_name: Base model name if using LoRA adapters
            is_merged_model: Whether the model is already merged (not using LoRA)
            use_lora_adapters: Whether to load LoRA adapters
            use_4bit: Use 4-bit quantization
            device: Device to use (cuda/cpu)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            do_sample: Whether to use sampling
        """
        self.model_path = model_path
        self.base_model_name = base_model_name
        self.is_merged_model = is_merged_model
        self.use_lora_adapters = use_lora_adapters
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample
        
        # Load model and tokenizer
        self.setup_model_and_tokenizer(use_4bit)
        
    def setup_model_and_tokenizer(self, use_4bit: bool):
        """Setup model and tokenizer with appropriate configuration."""
        
        print("Loading tokenizer...")
        if self.is_merged_model:
            # Load tokenizer from merged model path
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                padding_side="right"
            )
        else:
            # Load tokenizer from base model
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.base_model_name,
                trust_remote_code=True,
                padding_side="right"
            )
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Quantization config
        bnb_config = None
        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )
        
        print("Loading model...")
        if self.is_merged_model:
            # Load merged model directly
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                quantization_config=bnb_config,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                torch_dtype=torch.float16 if not use_4bit else None
            )
        else:
            # Load base model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                quantization_config=bnb_config,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                torch_dtype=torch.float16 if not use_4bit else None
            )
            
            if self.use_lora_adapters:
                # Load LoRA adapters
                print(f"Loading LoRA adapters from {self.model_path}...")
                lora_path = Path(self.model_path)
                
                # Check for different possible LoRA locations
                if (lora_path / "lora_adapters").exists():
                    lora_path = lora_path / "lora_adapters"
                
                self.model = PeftModel.from_pretrained(
                    self.model,
                    str(lora_path),
                    device_map="auto" if self.device == "cuda" else None
                )
        
        self.model.eval()
        print("Model loaded successfully!")
    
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
            system_prompt = "You are a helpful assistant that answers multiple choice questions accurately about robotics and reinforcement learning environments."
        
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
        inputs = self.tokenizer(text, return_tensors="pt")
        if self.device == "cuda":
            inputs = inputs.to("cuda")
        
        # Generate response
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                top_p=top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode response
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the assistant's response
        if "assistant" in response:
            response = response.split("assistant")[-1].strip()
        
        return response
    
    def interactive_mode(self):
        """Run interactive question-answering mode."""
        print("\n" + "="*60)
        print("Interactive Inference Mode")
        print("="*60)
        print("Enter your questions (type 'quit' to exit, 'clear' to clear history)")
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
            
            # Generate response
            start_time = time.time()
            response = self.generate_response(question)
            elapsed_time = time.time() - start_time
            
            # Store result
            result = {
                "question": question,
                "response": response,
                "elapsed_time": elapsed_time
            }
            
            # Add any additional metadata from input
            for key, value in item.items():
                if key not in ["question"]:
                    result[key] = value
            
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
        Evaluate model on a dataset file.
        
        Args:
            dataset_path: Path to JSON dataset file
            max_samples: Maximum number of samples to evaluate
            save_results: Path to save evaluation results
        
        Returns:
            Evaluation statistics and results
        """
        print(f"\nEvaluating on dataset: {dataset_path}")
        
        # Load dataset
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
        # Limit samples if requested
        if max_samples:
            data = data[:max_samples]
        
        print(f"Total samples to evaluate: {len(data)}")
        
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
            "total_samples": len(results),
            "avg_response_time": sum(r["elapsed_time"] for r in results) / len(results) if results else 0,
            "total_time": sum(r["elapsed_time"] for r in results),
        }
        
        # Calculate accuracy if expected answers are provided
        if results and "expected_answer" in results[0]:
            correct = 0
            for r in results:
                # Simple exact match - you can customize this
                if r["expected_answer"].lower() in r["response"].lower():
                    correct += 1
                    r["correct"] = True
                else:
                    r["correct"] = False
            
            stats["accuracy"] = correct / len(results)
            stats["correct_count"] = correct
        
        # Group by environment if available
        if results and "environment" in results[0]:
            env_stats = defaultdict(lambda: {"count": 0, "correct": 0, "time": 0})
            for r in results:
                env = r.get("environment", "unknown")
                env_stats[env]["count"] += 1
                env_stats[env]["time"] += r["elapsed_time"]
                if "correct" in r and r["correct"]:
                    env_stats[env]["correct"] += 1
            
            stats["environment_stats"] = dict(env_stats)
        
        # Group by difficulty if available
        if results and "difficulty" in results[0]:
            diff_stats = defaultdict(lambda: {"count": 0, "correct": 0, "time": 0})
            for r in results:
                diff = r.get("difficulty", "unknown")
                diff_stats[diff]["count"] += 1
                diff_stats[diff]["time"] += r["elapsed_time"]
                if "correct" in r and r["correct"]:
                    diff_stats[diff]["correct"] += 1
            
            stats["difficulty_stats"] = dict(diff_stats)
        
        return stats
    
    def display_statistics(self, stats: Dict):
        """Display evaluation statistics in a formatted way."""
        print("\n" + "="*60)
        print("Evaluation Statistics")
        print("="*60)
        
        print(f"Total Samples: {stats['total_samples']}")
        print(f"Average Response Time: {stats['avg_response_time']:.3f} seconds")
        print(f"Total Time: {stats['total_time']:.2f} seconds")
        
        if "accuracy" in stats:
            print(f"\nOverall Accuracy: {stats['accuracy']:.2%} ({stats['correct_count']}/{stats['total_samples']})")
        
        if "environment_stats" in stats:
            print("\nPer-Environment Statistics:")
            print("-" * 40)
            for env, env_stat in sorted(stats["environment_stats"].items()):
                acc = env_stat["correct"] / env_stat["count"] if env_stat["count"] > 0 else 0
                avg_time = env_stat["time"] / env_stat["count"] if env_stat["count"] > 0 else 0
                print(f"{env:20s}: {acc:.1%} ({env_stat['correct']}/{env_stat['count']}) | {avg_time:.3f}s")
        
        if "difficulty_stats" in stats:
            print("\nPer-Difficulty Statistics:")
            print("-" * 40)
            for diff, diff_stat in sorted(stats["difficulty_stats"].items()):
                acc = diff_stat["correct"] / diff_stat["count"] if diff_stat["count"] > 0 else 0
                avg_time = diff_stat["time"] / diff_stat["count"] if diff_stat["count"] > 0 else 0
                print(f"{diff:10s}: {acc:.1%} ({diff_stat['correct']}/{diff_stat['count']}) | {avg_time:.3f}s")


def get_sample_robotics_questions():
    """Get sample robotics questions for testing."""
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


def main():
    parser = argparse.ArgumentParser(description="Qwen Multi-Environment Model Inference")
    
    # Model arguments
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to fine-tuned model or LoRA adapters")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct",
                       help="Base model name (if using LoRA)")
    parser.add_argument("--merged_model", action="store_true",
                       help="Model is already merged (not using LoRA)")
    parser.add_argument("--no_lora", action="store_true",
                       help="Don't load LoRA adapters")
    parser.add_argument("--use_4bit", action="store_true",
                       help="Use 4-bit quantization")
    
    # Inference mode
    parser.add_argument("--mode", type=str, choices=["interactive", "single", "batch", "evaluate", "demo"],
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
    
    # Initialize inference engine
    print("="*60)
    print("Qwen Multi-Environment Inference")
    print("="*60)
    
    engine = QwenInference(
        model_path=args.model_path,
        base_model_name=args.base_model,
        is_merged_model=args.merged_model,
        use_lora_adapters=not args.no_lora,
        use_4bit=args.use_4bit,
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