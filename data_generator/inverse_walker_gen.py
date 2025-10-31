import os
import json
import argparse
import sys
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
import evogym.envs
from evogym import WorldObject
from tqdm import tqdm
from copy import deepcopy

sys.path.insert(0, os.path.join(Path(__file__).parents[1], "examples"))
from ppo.args import add_ppo_args
from ppo.run import run_ppo

from gymnasium.envs.registration import register

register(
    id = 'InverseWalker-v0',
    entry_point = 'evogym.envs.inverse_walk:InverseWalkerEnvClass',
    max_episode_steps = 1000
)

def ppo_question_prepare(args, original_questions_path, output_file):
    """
    Evaluate the PPO model.
    
    Args:
        args (argparse.Namespace): Parsed arguments.
        env_name (str): Name of the environment.
        model_save_dir (str): Path to the directory where the model is saved.
        model_save_name (str): Name of the saved model.
    """
    # Load original questions
    with open(original_questions_path, 'r') as file:
        questions = json.load(file)
        
    new_questions = deepcopy(questions[:500])
    for i, question in tqdm(enumerate(new_questions)):
        robot_structures = [np.array(choice) for choice in question["choices"]]  
    
        # Train
        rob_0_reward = run_ppo(
            args=args,
            body=robot_structures[0],
            env_name=f"Inverse{args.env_id}",
            model_save_dir=f"PATH_TO/saved_data/test_ga_Inverse{args.env_id}",
            model_save_name=f"{i}_{0}",
        )
        
        rob_1_reward = run_ppo(
            args=args,
            body=robot_structures[1],
            env_name=f"Inverse{args.env_id}",
            model_save_dir=f"PATH_TO/saved_data/test_ga_Inverse{args.env_id}",
            model_save_name=f"{i}_{1}",
        )
        
        # Update question fields
        question["reward"] = [rob_0_reward, rob_1_reward]  # Store new rewards
        question["correct_answer"] = 0 if rob_0_reward > rob_1_reward else 1  # Choose the better-performing structure
        question["task_description"] = "The robot walks as far as possible to the left on flat terrain."

    # Save the modified questions to a new file
    with open(output_file, 'w') as file:
        json.dump(new_questions, file, indent=4)

    print(f"Modified questions saved to {output_file}")

if __name__ == "__main__":    
    
    # Args
    parser = argparse.ArgumentParser(description="Inverse Question Generation")    
    parser.add_argument("--env_id", type=str, required=True, help="Specify an environment ID to run a single environment, or 'all' for all environments.")
    parser.add_argument("--num_choices", type=int, choices=[2, 4], default=2, help="Number of choices per question (2 or 4).")
    parser.add_argument("--mode", type=str, choices=["easy", "hard"], default="easy", help="difficulty level of the questions. Easy choices will have larger differences in reward values.")
    parser.add_argument("--description", type=str, choices=["better", "worse"], default="better", help="ask LLMs to pick better or worse performance choices.")
    parser.add_argument("--recur", type=str, choices=["repeat", "norepeat"], default="norepeat", help="Whether include repeated structure in questions")
    parser.add_argument("--times", type=int, choices=[1, 2, 3], default=1, help="The number of times of answers.")
    parser.add_argument("--data_dir", type=str, default="PATH_TO/saved_questions", help="Path to the question folder.")
    parser.add_argument("--output_dir", type=str, default="PATH_TO/saved_questions", help="Output path for the generated answer JSON.")
    add_ppo_args(parser)
    args = parser.parse_args()
    env_names = [args.env_id]
    
    for env_name in env_names:
        source_QA_path = os.path.join(args.data_dir, f"{env_name}/{env_name}_QA_{args.description}_{args.mode}_{args.num_choices}_{args.recur}.json")
        output_env_dir = os.path.join(args.data_dir, f"Inverse{env_name}")
        os.makedirs(output_env_dir, exist_ok=True)
        # Evaluate questions 
        output_question_path = os.path.join(output_env_dir, f"Inverse{env_name}_QA_{args.description}_{args.mode}_{args.num_choices}_{args.recur}.json")
        ppo_question_prepare(args, source_QA_path, output_question_path)