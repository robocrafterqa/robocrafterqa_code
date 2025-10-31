import gymnasium as gym
import evogym.envs
from evogym import sample_robot
from PIL import Image
import os
import numpy as np

if __name__ == '__main__':
    body = np.array([
        [1.0, 0.0, 0.0, 3.0, 2.0],
        [2.0, 1.0, 1.0, 1.0, 4.0],
        [3.0, 0.0, 4.0, 0.0, 0.0],
        [2.0, 2.0, 4.0, 0.0, 0.0],
        [3.0, 0.0, 4.0, 0.0, 0.0]
    ])
    env = gym.make('Walker-v0', body=body,  render_mode="rgb_array")
    env.reset()

    for i in range(10000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if i % 2 == 0:
            frame = env.render()
            Image.fromarray(frame).save(f'PATH_TO/saved_frames/frame_{i}.png')
                        
        if terminated or truncated:
            break

    env.close()
