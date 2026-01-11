import os
import json
import time
import gymnasium as gym
from env.custom_hopper import *

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor


def main():
    MODEL_PATH = "./models/ppo_source_final.zip"
    ENV_NAME = "CustomHopper-target-v0"
    EVAL_EPISODES = 50
    RESULT_DIR = "./results"
    os.makedirs(RESULT_DIR, exist_ok=True)

    assert os.path.exists(MODEL_PATH), f"Missing model: {MODEL_PATH}"

    env = Monitor(gym.make(ENV_NAME))
    model = PPO.load(MODEL_PATH)

    mean_reward, std_reward = evaluate_policy(
        model, env, n_eval_episodes=EVAL_EPISODES, deterministic=True
    )

    print(f"[source->target] over {EVAL_EPISODES} episodes:")
    print(f"Mean return = {mean_reward:.2f}, Std = {std_reward:.2f}")

    ts = time.strftime("%Y%m%d-%H%M%S")
    out_path = os.path.join(RESULT_DIR, f"ppo_source_to_target_eval_{ts}.json")
    with open(out_path, "w") as f:
        json.dump({
            "training_model": MODEL_PATH,
            "test_env": ENV_NAME,
            "eval_episodes": EVAL_EPISODES,
            "mean_return": mean_reward,
            "std_return": std_reward
        }, f, indent=4)

    print("Saved to:", out_path)
    env.close()


if __name__ == "__main__":
    main()
