import os
import time
import json
import gymnasium as gym
from env.custom_hopper import *

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor



def main():
    # =========================
    # Config
    # =========================
    LR = 3e-4
    GAMMA = 0.99
    N_STEPS = 2048
    NET_ARCH = [64, 64]
    
    ENV_NAME = "CustomHopper-target-v0"
    EXP_NAME = "ppo_target"
    TOTAL_STEPS = 1_000_000
    EVAL_EPISODES = 50

    MODEL_DIR = "./models"
    CHECKPOINT_DIR = "./checkpoints"
    LOG_DIR = "./ppo_hopper_tensorboard"
    RESULT_DIR = "./results"

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    print("CWD:", os.getcwd())
    print("Training on:", ENV_NAME)

    # =========================
    # Environment
    # =========================
    env = gym.make(ENV_NAME)
    env = Monitor(env)
    # =========================
    # Model
    # =========================
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=LR,
        gamma=GAMMA,
        n_steps=N_STEPS,
        policy_kwargs=dict(net_arch=dict(pi=NET_ARCH, vf=NET_ARCH)),
        verbose=1,
        device="cpu",
        tensorboard_log=os.path.join(LOG_DIR, EXP_NAME),
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path=CHECKPOINT_DIR,
        name_prefix=EXP_NAME
    )

    timestamp = time.strftime("%Y%m%d-%H%M%S")

    # =========================
    # Training
    # =========================
    try:
        model.learn(total_timesteps=TOTAL_STEPS, callback=checkpoint_callback)
    except KeyboardInterrupt:
        print("\n[KeyboardInterrupt] Ctrl+C detected.")

        interrupted_model_path = os.path.join(
            MODEL_DIR, f"{EXP_NAME}_INTERRUPTED_{timestamp}"
        )
        model.save(interrupted_model_path)
        print(f"Model saved to: {interrupted_model_path}.zip")

        env.close()
        return

    # =========================
    # Save final model
    # =========================
    final_model_path = os.path.join(MODEL_DIR, f"{EXP_NAME}_final")
    model.save(final_model_path)
    print(f"TRAINING FINISHED. Model saved to: {final_model_path}.zip")

    # =========================
    # Evaluation (REQUIRED for Task 2.3)
    # =========================
    mean_reward, std_reward = evaluate_policy(
        model,
        env,
        n_eval_episodes=EVAL_EPISODES,
        deterministic=True
    )

    print(f"Evaluation over {EVAL_EPISODES} episodes:")
    print(f"Mean return = {mean_reward:.2f}, Std = {std_reward:.2f}")

    # Save results to file
    result_data = {
        "environment": ENV_NAME,
        "model": final_model_path,
        "eval_episodes": EVAL_EPISODES,
        "mean_return": mean_reward,
        "std_return": std_reward
    }

    result_path = os.path.join(
        RESULT_DIR, f"{EXP_NAME}_eval_{timestamp}.json"
    )

    with open(result_path, "w") as f:
        json.dump(result_data, f, indent=4)

    print(f"Evaluation results saved to: {result_path}")

    env.close()


if __name__ == "__main__":
    main()
