import os
import json
import argparse
import time
from datetime import datetime
from openai import OpenAI
from tqdm import tqdm


# Define all 12 environments from the original script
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


class ChatGPTRobotDesignGenerator:
    """Generate robot designs using ChatGPT API."""
    
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        temperature: float = 0.7,
        max_tokens: int = 250
    ):
        """Initialize the ChatGPT client."""
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        print("="*70)
        print("ChatGPT Robot Design Generator Initialized")
        print(f"Model: {model}")
        print(f"Temperature: {temperature}")
        print(f"Max Tokens: {max_tokens}")
        print("="*70)
    
    def generate_single_response(self, task: str, objective: str, retry_count: int = 3) -> dict:
        """
        Generate a single robot design response using ChatGPT.
        
        Args:
            task: Environment name
            objective: Task objective
            retry_count: Number of retries on failure
            
        Returns:
            Dictionary with task info and raw response
        """
        # Construct the prompt (keeping the exact same format as the local model)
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
        
        # Try to generate response with retries
        for attempt in range(retry_count):
            try:
                start_time = time.time()
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages
                )
                
                generation_time = time.time() - start_time
                full_response = response.choices[0].message.content.strip()
                
                return {
                    "task": task,
                    "objective": objective,
                    "response": full_response,
                    "generation_time": generation_time,
                    "timestamp": datetime.now().isoformat(),
                    "model": self.model
                }
                
            except Exception as e:
                if "rate_limit" in str(e).lower():
                    wait_time = 60 if attempt < retry_count - 1 else 0
                    if wait_time > 0:
                        print(f"\n  Rate limit hit, waiting {wait_time} seconds...")
                        time.sleep(wait_time)
                else:
                    wait_time = 3 if attempt < retry_count - 1 else 0
                    if wait_time > 0:
                        print(f"\n  API error: {e}, retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                
                if attempt == retry_count - 1:
                    # Return error result on final failure
                    return {
                        "task": task,
                        "objective": objective,
                        "response": f"ERROR: {str(e)}",
                        "generation_time": 0,
                        "timestamp": datetime.now().isoformat(),
                        "model": self.model,
                        "error": True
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
        
        for i in tqdm(range(num_responses), desc=f"  Generating designs"):
            response = self.generate_single_response(task, objective)
            response["design_id"] = i + 1
            responses.append(response)
            
            # Small delay to avoid rate limiting
            if i < num_responses - 1:  # Don't wait after the last one
                time.sleep(0.5)
        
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
            
            # Save to individual file (same format as original)
            env_filename = os.path.join(output_dir, f"{task}_designs.json")
            with open(env_filename, 'w') as f:
                json.dump({
                    "task": task,
                    "objective": objective,
                    "num_responses": len(responses),
                    "generation_date": datetime.now().isoformat(),
                    "model": self.model,
                    "responses": responses
                }, f, indent=2)
            
            print(f"  Saved to: {env_filename}")
            
            all_results[task] = responses
        
        # Save summary file (same format as original)
        summary_file = os.path.join(output_dir, "all_environments_summary.json")
        with open(summary_file, 'w') as f:
            json.dump({
                "num_environments": len(environments),
                "num_responses_per_environment": num_responses_per_env,
                "total_responses": len(environments) * num_responses_per_env,
                "generation_date": datetime.now().isoformat(),
                "model": self.model,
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
    parser = argparse.ArgumentParser(description="ChatGPT Robot Design Generation")
    
    # API arguments
    parser.add_argument("--api_key", type=str, required=True,
                       help="OpenAI API key")
    parser.add_argument("--model", type=str, default="gpt-5",
                       help="ChatGPT model to use (default: gpt-5)")
    
    # Generation settings
    parser.add_argument("--num_responses", type=int, default=10,
                       help="Number of responses per environment (default: 10)")
    parser.add_argument("--output_dir", type=str, default="robot_designs_chatgpt",
                       help="Output directory for JSON files")
    
    # Generation parameters
    parser.add_argument("--max_tokens", type=int, default=250,
                       help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Sampling temperature")
    
    # Environment selection
    parser.add_argument("--environments", type=str, nargs='+',
                       help="Specific environments to process (default: all 12)")
    
    args = parser.parse_args()
    
    # Initialize generator
    print("="*70)
    print("ChatGPT Robot Design Generator")
    print("="*70)
    
    generator = ChatGPTRobotDesignGenerator(
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens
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
    generator.process_all_environments(
        environments=selected_envs,
        num_responses_per_env=args.num_responses,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()