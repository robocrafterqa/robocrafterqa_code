from stable_baselines3 import PPO
import os
import shutil
import sys
from pathlib import Path
import evogym.envs
import gymnasium as gym
import json
import argparse
from typing import List, Optional, Dict, Any
from stable_baselines3.common.env_util import make_vec_env
import numpy as np
from datetime import datetime

sys.path.insert(0, os.path.join(Path(__file__).parents[1], "examples"))
from ppo.args import add_ppo_args
from ppo.run import run_ppo

# Define structures for each environment
ENVIRONMENT_STRUCTURES = {
    # "Walker-v0": [
    #     [[0,0,2,4,1],[2,3,2,2,0],[0,0,2,1,4],[0,2,4,1,4],[0,2,2,0,0]],
    #     [[2,0,1,2,2],[1,1,1,2,0],[2,2,4,0,0],[4,2,4,0,0],[3,0,4,0,0]],
    #     [[0,1,2,2,1],[0,1,2,0,1],[1,2,1,2,4],[4,2,4,0,0],[0,4,4,0,0]],
    #     [[0,1,2,2,1],[0,1,2,0,1],[0,3,1,2,4],[0,2,4,0,0],[2,4,4,0,0]],
    #     [[2,1,1,2,0],[0,1,2,2,4],[2,0,4,0,0],[4,2,4,0,0],[3,0,0,0,0]],
    #     [[2,1,2,1,2],[0,1,3,2,2],[0,0,4,0,0],[4,2,4,0,0],[3,0,0,0,0]],
    #     [[0,0,0,0,0],[0,0,0,0,4],[0,0,3,2,1],[0,0,2,2,0],[0,2,4,3,3]],
    #     [[0,0,2,1,0],[0,2,1,0,0],[2,4,1,0,1],[1,1,0,3,4],[4,3,2,1,2]],
    #     [[2,2,1,3,1],[4,1,1,1,2],[0,2,4,0,0],[4,2,4,0,0],[1,0,0,0,0]],
    #     [[0,0,1,1,2],[0,3,2,2,1],[0,0,3,1,4],[0,0,4,0,4],[0,0,2,0,0]],
    # ],
    # Add structures for other environments here as needed
    "Balancer-v0": [],
    "BidirectionalWalker-v0": [],
    "BridgeWalker-v0": [],
    "Carrier-v0":  [
        # [[0,1,2,0,2],[0,1,2,2,1],[2,4,0,4,0],[3,2,2,3,0],[0,3,0,2,1]],
        # [[0,1,0,2,0],[0,1,0,2,0],[0,4,2,1,3],[4,1,2,2,4],[3,2,0,0,1]],
        # [[0,2,0,1,2],[0,2,0,2,1],[4,1,2,3,0],[2,0,3,3,0],[4,2,1,4,1]],
        # [[1,2,3,2,4],[0,2,1,2,4],[2,1,4,0,0],[0,1,1,0,0],[0,1,4,0,0]],
        # [[0,0,3,0,2],[0,2,2,3,4],[0,0,4,0,0],[2,1,1,0,0],[0,1,4,0,0]],
        # [[2,2,0,0,3],[0,2,1,2,1],[0,0,4,0,0],[3,2,4,0,0],[0,2,4,0,0]],
        # [[2,1,3,2,2],[1,1,2,2,4],[0,0,4,2,4],[2,1,1,0,0],[1,1,4,0,0]],
        # [[0,0,2,0,4],[0,0,4,2,4],[0,0,4,0,0],[2,1,1,0,0],[2,4,1,0,0]],
        # [[0,2,3,2,1],[0,2,1,0,4],[1,4,1,0,0],[1,2,4,0,0],[3,0,0,0,0]],
        # [[0,3,4,1,1],[1,4,4,0,0],[0,0,4,0,0],[2,2,1,0,0],[0,1,0,0,0]],
        [[0,0,0,0,0],[1,2,0,0,0],[0,1,0,0,3],[4,4,1,2,4],[0,0,0,0,4]],
        [[2,0,0,0,0],[1,0,0,0,0],[1,1,0,2,0],[4,4,1,4,0],[0,0,4,2,0]],
    ],
    "Carrier-v1": [],
    "Climber-v0": [],
    "GapJumper-v0": [],
    "Jumper-v0": [],
    "Pusher-v0": [
        # [[0,0,0,0,0],[2,2,0,0,0],[2,0,0,1,3],[3,2,3,4,2],[3,4,0,2,0]],
        # [[2,1,2,1,2],[0,2,3,3,0],[0,2,0,1,3],[2,2,4,0,0],[2,4,0,0,0]],
        # [[2,1,2,0,4],[2,0,0,1,1],[2,1,0,4,0],[0,3,1,3,2],[3,2,0,2,4]],
        # [[4,4,0,4,0],[0,1,4,1,0],[2,2,4,0,0],[2,1,0,0,0],[2,0,0,0,0]],
        # [[2,1,2,0,1],[1,0,0,1,4],[1,2,1,4,3],[4,0,2,3,0],[2,2,0,2,1]],
        # [[0,1,0,0,0],[0,3,1,2,1],[3,1,0,0,1],[1,2,2,0,4],[1,4,2,2,4]],
        # [[0,0,0,1,4],[2,1,2,2,4],[1,2,2,0,0],[0,4,0,0,0],[2,4,3,1,2]],
        # [[1,2,0,2,4],[0,1,2,3,0],[2,2,4,0,0],[2,1,4,3,0],[2,0,0,0,0]],
        # [[4,4,0,4,0],[0,1,0,1,0],[2,2,4,1,0],[1,1,3,0,0],[2,0,0,0,0]],
        # [[0,3,2,0,0],[2,2,0,0,0],[1,4,4,1,0],[3,4,1,1,1],[1,0,1,1,0]],
        [[0,0,0,0,0],[1,2,2,1,0],[0,1,0,2,0],[4,1,4,1,1],[0,0,0,4,4]],
        [[0,0,0,0,0],[1,2,0,0,0],[0,4,2,3,1],[0,4,4,1,1],[0,0,0,0,4]],
    ],
    "Pusher-v1": [],
    "UpStepper-v0": [],
}

def generate_connections(body: np.ndarray) -> np.ndarray:
    """
    Generate connections for a given body structure.
    This is a simple implementation - you may need to adjust based on your needs.
    """
    # Create a simple connection matrix based on adjacency
    h, w = body.shape
    connections = []
    
    for i in range(h):
        for j in range(w):
            if body[i, j] != 0:  # If there's a voxel here
                # Check neighbors
                if j < w-1 and body[i, j+1] != 0:  # Right neighbor
                    connections.append([i*w+j, i*w+j+1])
                if i < h-1 and body[i+1, j] != 0:  # Bottom neighbor
                    connections.append([i*w+j, (i+1)*w+j])
    
    if len(connections) > 0:
        return np.array(connections).T
    else:
        return np.array([[],[]], dtype=int)

def eval_policy(
    model: PPO,
    body: np.ndarray,
    env_name: str,
    n_evals: int = 1,
    n_envs: int = 1,
    connections: Optional[np.ndarray] = None,
    render_mode: Optional[str] = None,
    deterministic_policy: bool = True,
    seed: int = 42,
    verbose: bool = False,
) -> List[float]:
    """
    Evaluate the controller for the robot in the environment.
    Returns the result of `n_evals` evaluations.
    """
    
    def run_evals(n: int) -> List[float]:
        """Run `n` evaluations in parallel."""
        vec_env = make_vec_env(env_name, n_envs=n, seed=seed, env_kwargs={
            'body': body,
            'connections': connections,
            "render_mode": render_mode,
        })
        
        rewards = []
        obs = vec_env.reset()
        cum_done = np.array([False]*n)
        
        while not np.all(cum_done):
            action, _states = model.predict(obs, deterministic=deterministic_policy)
            obs, reward, done, info = vec_env.step(action)
            
            if verbose:
                for i, (d, cd) in enumerate(zip(done, cum_done)):
                    if d and not cd:
                        print(f"  Environment {i} terminated after {len(rewards)} steps")
            
            cum_done = np.logical_or(cum_done, done)
            reward[cum_done] = 0
            rewards.append(reward)
            
        vec_env.close()
        
        rewards = np.asarray(rewards)
        return np.sum(rewards, axis=0)
    
    rewards = []
    for i in range(np.ceil(n_evals/n_envs).astype(int)):
        rewards.extend(run_evals(min(n_envs, n_evals - i*n_envs)))
    
    return rewards

def train_and_evaluate_structure(
    structure_idx: int,
    body: np.ndarray,
    #connections: np.ndarray,
    env_name: str,
    args: argparse.Namespace,
    model_save_dir: str,
    #structure_save_dir: str,
) -> Dict[str, Any]:
    """
    Train and evaluate a single structure.
    """
    print(f"\n{'='*60}")
    print(f"Training structure {structure_idx} for {env_name}")
    print(f"Body shape: {body.shape}")
    print(f"{'='*60}")
    
    # Create save paths for this structure
    model_save_name = f"{env_name}_structure_{structure_idx}"
    
    # Train the controller
    try:
        best_reward = run_ppo(
            args=args,
            body=body,
            #connections=connections,
            env_name=env_name,
            model_save_dir=model_save_dir,
            model_save_name=model_save_name,
        )
    except Exception as e:
        print(f"Error training structure {structure_idx}: {e}")
        return {
            "structure_idx": structure_idx,
            "training_reward": None,
            "eval_rewards": [],
            "mean_eval_reward": None,
            "std_eval_reward": None,
            "error": str(e)
        }
    
    # Load the trained model and evaluate
    # model = PPO.load(os.path.join(model_save_dir, model_save_name))
    # eval_rewards = eval_policy(
    #     model=model,
    #     body=body,
    #     connections=connections,
    #     env_name=env_name,
    #     n_evals=5,  # Evaluate 5 times for more robust results
    #     n_envs=1,
    #     render_mode=None,  # Set to "rgb_array" if you want to render
    #     verbose=False,
    # )
    
    # mean_reward = np.mean(eval_rewards)
    # std_reward = np.std(eval_rewards)
    
    # print(f"Structure {structure_idx} - Training reward: {best_reward:.2f}")
    # print(f"Structure {structure_idx} - Eval reward: {mean_reward:.2f} ± {std_reward:.2f}")
    
    # # Save the structure
    # np.savez(
    #     os.path.join(structure_save_dir, f"{env_name}_structure_{structure_idx}.npz"),
    #     body,
    #     connections
    # )
    
    return {
        "structure_idx": structure_idx,
        "best_reward": float(best_reward),
        #"eval_rewards": [float(r) for r in eval_rewards],
        #"mean_eval_reward": float(best_reward),
        #"std_eval_reward": float(std_reward),
        "body": body.tolist(),
        #"connections": connections.tolist() if connections is not None else None,
    }

def evaluate_all_structures(
    env_name: str,
    structures: List[np.ndarray],
    args: argparse.Namespace,
    save_dir: str,
) -> Dict[str, Any]:
    """
    Evaluate all structures for a given environment.
    """
    print(f"\n{'#'*60}")
    print(f"Evaluating {len(structures)} structures for {env_name}")
    print(f"{'#'*60}")
    
    # Create directories
    env_save_dir = os.path.join(save_dir, env_name)
    model_save_dir = os.path.join(env_save_dir, "controllers")
    structure_save_dir = os.path.join(env_save_dir, "structures")
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(structure_save_dir, exist_ok=True)
    
    results = []
    best_result = None
    best_reward = -float('inf')
    
    for idx, structure_list in enumerate(structures):
        # Convert to numpy array
        body = np.array(structure_list)
        
        # Generate connections (you may need to adjust this based on your needs)
        #connections = generate_connections(body)
        
        # Train and evaluate
        result = train_and_evaluate_structure(
            structure_idx=idx,
            body=body,
            #connections=connections,
            env_name=env_name,
            args=args,
            model_save_dir=model_save_dir,
            #structure_save_dir=structure_save_dir,
        )
        
        results.append(result)
        
        # Track best
        if result["best_reward"] is not None and result["best_reward"] > best_reward:
            best_reward = result["best_reward"]
            best_result = result
    
    # Save summary results
    summary = {
        "environment": env_name,
        "num_structures": len(structures),
        "timestamp": datetime.now().isoformat(),
        "best_structure": best_result,
        "all_results": results,
        "training_args": vars(args),
    }
    
    # Save results to JSON
    results_file = os.path.join(env_save_dir, "evaluation_results.json")
    with open(results_file, "w") as f:
        json.dump(summary, f, indent=4)
    
    print(f"\n{'='*60}")
    print(f"Results saved to: {results_file}")
    if best_result:
        print(f"Best structure: {best_result['structure_idx']} with reward: {best_reward:.2f}")
    print(f"{'='*60}")
    
    # Copy best controller to a special location
    if best_result:
        best_model_src = os.path.join(
            model_save_dir, 
            f"{env_name}_structure_{best_result['structure_idx']}.zip"
        )
        best_model_dst = os.path.join(env_save_dir, "best_controller.zip")
        if os.path.exists(best_model_src):
            shutil.copy(best_model_src, best_model_dst)
            print(f"Best controller saved to: {best_model_dst}")
    
    return summary

def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description='Evaluate multiple structures across EvoGym environments')
    parser.add_argument(
        "--env-names", 
        nargs='+',
        default=["Pusher-v0", "Carrier-v0"], 
        type=str, 
        help="List of environment names to evaluate (default: Walker-v0)"
    )
    parser.add_argument(
        "--save-dir", 
        default="multi_structure_eval_realworld", 
        type=str, 
        help="Parent directory to save all results (default: multi_structure_eval)"
    )
    parser.add_argument(
        "--exp-name", 
        default="experiment_1", 
        type=str, 
        help="Name of experiment (default: experiment_1)"
    )
    parser.add_argument(
        "--overwrite", 
        action="store_true", 
        help="Overwrite existing experiment without asking"
    )
    
    # Add PPO-specific arguments
    add_ppo_args(parser)
    args = parser.parse_args()
    
    # Manage directories
    exp_dir = os.path.join(args.save_dir, args.exp_name)
    if os.path.exists(exp_dir):
        if not args.overwrite:
            print(f'Experiment directory already exists: {exp_dir}')
            print("Delete and override? (y/n): ", end="")
            ans = input()
            if ans.lower() != "y":
                exit()
        shutil.rmtree(exp_dir)
    
    os.makedirs(exp_dir, exist_ok=True)
    
    # Overall results
    all_env_results = {}
    
    # Process each environment
    for env_name in args.env_names:
        if env_name not in ENVIRONMENT_STRUCTURES:
            print(f"Warning: No structures defined for {env_name}, skipping...")
            continue
        
        structures = ENVIRONMENT_STRUCTURES[env_name]
        if len(structures) == 0:
            print(f"Warning: No structures available for {env_name}, skipping...")
            continue
        
        # Evaluate all structures for this environment
        env_results = evaluate_all_structures(
            env_name=env_name,
            structures=structures,
            args=args,
            save_dir=exp_dir,
        )
        
        all_env_results[env_name] = env_results
    
    # Save overall summary
    overall_summary_file = os.path.join(exp_dir, "overall_summary.json")
    with open(overall_summary_file, "w") as f:
        json.dump({
            "experiment_name": args.exp_name,
            "timestamp": datetime.now().isoformat(),
            "environments_evaluated": list(all_env_results.keys()),
            "results_by_environment": all_env_results,
        }, f, indent=4)
    
    print(f"\n{'#'*60}")
    print(f"All evaluations complete!")
    print(f"Overall summary saved to: {overall_summary_file}")
    print(f"{'#'*60}")
    
    # Print summary table
    print("\n=== SUMMARY TABLE ===")
    print(f"{'Environment':<25} {'Best Structure':<15} {'Best Reward':<15}")
    print("-" * 55)
    for env_name, results in all_env_results.items():
        if results["best_structure"]:
            best_idx = results["best_structure"]["structure_idx"]
            best_reward = results["best_structure"]["best_reward"]
            print(f"{env_name:<25} {best_idx:<15} {best_reward:<15.2f}")
        else:
            print(f"{env_name:<25} {'N/A':<15} {'N/A':<15}")

if __name__ == "__main__":
    main()