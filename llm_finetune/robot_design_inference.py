import os
import json
import torch
import argparse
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


# Define all 12 environments from the image
ENVIRONMENTS = [
    {
        "task": "Walker-v0",
        "objective": "Walk as far as possible on flat terrain."
    },
    {
        "task": "BridgeWalker-v0", 
        "objective": "Walk far as possible on a soft rope bridge."
    },
    {
        "task": "UpStepper-v0",
        "objective": "Climb up stairs of varying lengths."
    },
    {
        "task": "BidirectionalWalker-v0",
        "objective": "Walk bidirectionally towards changing goals."
    },
    {
        "task": "Carrier-v1",
        "objective": "Carry a box to a table and place it on the table."
    },
    {
        "task": "Pusher-v1",
        "objective": "Push or drag a box initialized behind it in the forward direction."
    },
    {
        "task": "Balancer-v0",
        "objective": "The robot is initialized on top of a thin pole and balances on it."
    },
    {
        "task": "Jumper-v0",
        "objective": "Jump as high as possible in place on flat terrain."
    },
    {
        "task": "GapJumper-v0",
        "objective": "Traverse a series of spaced-out platforms all at the same height."
    },
    {
        "task": "Pusher-v0",
        "objective": "Push a box initialized in front of it."
    },
    {
        "task": "Carrier-v0",
        "objective": "Catch a box initialized above the robot and carry it as far as possible."
    },
    {
        "task": "Climber-v0",
        "objective": "Climb as high as possible on a vertical wall."
    }
]


class SimplifiedRobotDesignInference:
    """Simplified inference for generating robot designs without parsing."""
    
    def __init__(
        self,
        model_path: str,
        base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        is_merged_model: bool = False,
        use_lora_adapters: bool = True,
        use_4bit: bool = False,
        device: str = "cuda",
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True
    ):
        """Initialize the inference engine."""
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
        """Setup model and tokenizer."""
        print("Loading tokenizer...")
        if self.is_merged_model:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                padding_side="right"
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.base_model_name,
                trust_remote_code=True,
                padding_side="right"
            )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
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
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                quantization_config=bnb_config,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                torch_dtype=torch.float16 if not use_4bit else None
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                quantization_config=bnb_config,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                torch_dtype=torch.float16 if not use_4bit else None
            )
            
            if self.use_lora_adapters:
                print(f"Loading LoRA adapters from {self.model_path}...")
                lora_path = Path(self.model_path)
                
                if (lora_path / "lora_adapters").exists():
                    lora_path = lora_path / "lora_adapters"
                
                self.model = PeftModel.from_pretrained(
                    self.model,
                    str(lora_path),
                    device_map="auto" if self.device == "cuda" else None
                )
        
        self.model.eval()
        print("Model loaded successfully!")
    
    def generate_single_response(self, task: str, objective: str) -> dict:
        """
        Generate a single robot design response without parsing.
        
        Returns:
            Dictionary with task info and raw response
        """
        # Construct the prompt
        question = f"""Design a 5x5 robot for the {task} task. The robot should {objective}

The robot should be represented as a 5x5 material matrix. The entries of the material matrix are integers corresponding to a voxel type from the set:
- 0: Empty voxel
- 1: Rigid voxel  
- 2: Soft voxel
- 3: Horizontal Actuator voxel
- 4: Vertical Actuator voxel

The robot structure MUST be fully connected. This means all non-empty voxels (values 1-4) must form a single connected component where any non-empty voxel can be reached from any other non-empty voxel through a path of adjacent non-empty voxels. Adjacent means horizontally or vertically neighboring (not diagonal). A disconnected robot with separate parts will not function.

The robot's controller is optimized to maximize task performance by actuating its structure through precise deformation.

Also limited your design to use at most 5 actuator voxels (values 3 or 4) in total.

Please provide ONLY the 5x5 matrix in the following format:
[[row1], [row2], [row3], [row4], [row5]]

For example:
[[0,1,1,1,0],
 [1,3,2,3,1],
 [1,2,4,2,1],
 [1,3,2,3,1],
 [0,1,1,1,0]]"""
        
        system_prompt = """You are an expert robot designer specializing in soft robotics and evolutionary design. 
When designing robots, you consider locomotion principles, structural stability, and actuator placement for optimal performance.
Always respond with ONLY the 5x5 matrix, no additional explanation."""
        
        # Create messages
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
        
        # Tokenize
        inputs = self.tokenizer(text, return_tensors="pt")
        if self.device == "cuda":
            inputs = inputs.to("cuda")
        
        # Generate
        start_time = time.time()
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.do_sample,
                top_p=self.top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract assistant response if present
        # if "assistant" in full_response:
        #     response = full_response.split("assistant")[-1].strip()
        # else:
        #     response = full_response
        
        generation_time = time.time() - start_time
        
        return {
            "task": task,
            "objective": objective,
            "response": full_response,
            "generation_time": generation_time,
            "timestamp": datetime.now().isoformat()
        }
    
    def generate_multiple_responses(
        self, 
        task: str, 
        objective: str, 
        num_responses: int = 10
    ) -> list:
        """
        Generate multiple responses for a single environment.
        
        Args:
            task: Environment name
            objective: Task objective
            num_responses: Number of responses to generate
            
        Returns:
            List of response dictionaries
        """
        responses = []
        
        print(f"\nGenerating {num_responses} designs for {task}")
        print(f"Objective: {objective}")
        print("-" * 60)
        
        for i in range(num_responses):
            print(f"  Generating design {i+1}/{num_responses}...", end="")
            
            response = self.generate_single_response(task, objective)
            response["design_id"] = i + 1
            responses.append(response)
            
            print(f" Done ({response['generation_time']:.2f}s)")
        
        return responses
    
    def process_all_environments(
        self,
        environments: list = None,
        num_responses_per_env: int = 10,
        output_dir: str = "robot_designs"
    ):
        """
        Process all environments and save results.
        
        Args:
            environments: List of environment configs (uses default if None)
            num_responses_per_env: Number of responses per environment
            output_dir: Directory to save JSON files
        """
        if environments is None:
            environments = ENVIRONMENTS
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        print("="*70)
        print(f"Processing {len(environments)} Environments")
        print(f"Generating {num_responses_per_env} responses per environment")
        print(f"Output directory: {output_dir}")
        print("="*70)
        
        all_results = {}
        
        for env_config in environments:
            task = env_config["task"]
            objective = env_config["objective"]
            
            # Generate responses for this environment
            responses = self.generate_multiple_responses(
                task=task,
                objective=objective,
                num_responses=num_responses_per_env
            )
            
            # Save to individual file
            env_filename = os.path.join(output_dir, f"{task}_designs.json")
            with open(env_filename, 'w') as f:
                json.dump({
                    "task": task,
                    "objective": objective,
                    "num_responses": len(responses),
                    "generation_date": datetime.now().isoformat(),
                    "responses": responses
                }, f, indent=2)
            
            print(f"  Saved to: {env_filename}")
            
            all_results[task] = responses
        
        # Save summary file
        summary_file = os.path.join(output_dir, "all_environments_summary.json")
        with open(summary_file, 'w') as f:
            json.dump({
                "num_environments": len(environments),
                "num_responses_per_environment": num_responses_per_env,
                "total_responses": len(environments) * num_responses_per_env,
                "generation_date": datetime.now().isoformat(),
                "environments": [env["task"] for env in environments],
                "results": all_results
            }, f, indent=2)
        
        print("\n" + "="*70)
        print("SUMMARY")
        print("="*70)
        print(f"Total environments processed: {len(environments)}")
        print(f"Total responses generated: {len(environments) * num_responses_per_env}")
        print(f"All results saved to: {output_dir}/")
        print(f"Summary file: {summary_file}")


def main():
    parser = argparse.ArgumentParser(description="Batch Robot Design Generation")
    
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
    
    # Generation settings
    parser.add_argument("--num_responses", type=int, default=10,
                       help="Number of responses per environment (default: 10)")
    parser.add_argument("--output_dir", type=str, default="robot_designs",
                       help="Output directory for JSON files")
    
    # Generation parameters
    parser.add_argument("--max_new_tokens", type=int, default=250,
                       help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95,
                       help="Top-p sampling")
    parser.add_argument("--no_sample", action="store_true",
                       help="Use greedy decoding")
    
    # Environment selection
    parser.add_argument("--environments", type=str, nargs='+',
                       help="Specific environments to process (default: all 12)")
    
    args = parser.parse_args()
    
    # Initialize engine
    print("="*70)
    print("Batch Robot Design Generator")
    print("="*70)
    
    engine = SimplifiedRobotDesignInference(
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
    
    # Filter environments if specified
    if args.environments:
        selected_envs = [env for env in ENVIRONMENTS if env["task"] in args.environments]
        if not selected_envs:
            print(f"Warning: No matching environments found for: {args.environments}")
            print(f"Available: {[env['task'] for env in ENVIRONMENTS]}")
            return
    else:
        selected_envs = ENVIRONMENTS
    
    # Process all environments
    engine.process_all_environments(
        environments=selected_envs,
        num_responses_per_env=args.num_responses,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()