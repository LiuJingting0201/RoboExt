import os
import time
import json
import itertools
import statistics
import gymnasium as gym
from env.custom_hopper import *

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy


def make_env(env_id: str):
    return Monitor(gym.make(env_id))


def run_one(lr: float, gamma: float, seed: int, total_steps: int, n_eval: int):
    # Train on SOURCE
    train_env = make_env("CustomHopper-source-v0")
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=lr,
        gamma=gamma,
        n_steps=2048,  # fixed
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),  # fixed
        verbose=0,
        device="cpu",
        seed=seed,
    )
    model.learn(total_timesteps=total_steps)
    train_env.close()

    # Evaluate on TARGET (source->target)
    eval_env = make_env("CustomHopper-target-v0")
    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=n_eval, deterministic=True)
    eval_env.close()

    return float(mean_r), float(std_r)


def summarize(means):
    mean_over_seeds = statistics.mean(means)
    std_over_seeds = statistics.pstdev(means) if len(means) > 1 else 0.0
    return mean_over_seeds, std_over_seeds


def main():
    os.makedirs("./results", exist_ok=True)

    TOTAL_STEPS = 200_000   # bump to 300_000 if ranking is noisy
    N_EVAL = 50
    SEEDS = [0, 1, 2]       # solid; change to [0,1] if too slow

    lrs = [1e-4, 3e-4, 1e-3]
    gammas = [0.98, 0.99, 0.995]

    print(f"Ablation over lr×gamma: {len(lrs)}×{len(gammas)} = {len(lrs)*len(gammas)} configs")
    print(f"Seeds: {SEEDS}  | Steps/run: {TOTAL_STEPS} | Eval episodes: {N_EVAL}")
    print("Fixed: n_steps=2048, net=[64,64]")
    print("Selection metric: source->target mean return (avg over seeds)\n")

    per_seed = []
    summary = []

    cfg_id = 0
    for lr, gamma in itertools.product(lrs, gammas):
        cfg_id += 1
        means = []
        print(f"=== cfg{cfg_id:02d} | lr={lr:g} gamma={gamma} ===")
        for s in SEEDS:
            t0 = time.time()
            mean_r, std_r = run_one(lr, gamma, s, TOTAL_STEPS, N_EVAL)
            dt = time.time() - t0
            per_seed.append({
                "lr": lr,
                "gamma": gamma,
                "seed": s,
                "train_steps": TOTAL_STEPS,
                "eval_env": "source->target",
                "eval_episodes": N_EVAL,
                "mean_return": mean_r,
                "std_return": std_r,
                "wall_time_sec": dt
            })
            means.append(mean_r)
            print(f"  seed={s}: {mean_r:.2f} ± {std_r:.2f} (time {dt:.1f}s)")

        mean_over, std_over = summarize(means)
        summary.append({
            "lr": lr,
            "gamma": gamma,
            "seeds": SEEDS,
            "train_steps": TOTAL_STEPS,
            "metric": "source->target mean_return",
            "mean_over_seeds": mean_over,
            "std_over_seeds": std_over
        })
        print(f"  => across seeds: {mean_over:.2f} ± {std_over:.2f}\n")

    # rank
    summary_sorted = sorted(summary, key=lambda x: x["mean_over_seeds"], reverse=True)
    best = summary_sorted[0]

    ts = time.strftime("%Y%m%d-%H%M%S")
    out_path = f"./results/ablate_lr_gamma_{ts}.json"
    with open(out_path, "w") as f:
        json.dump({"per_seed": per_seed, "summary": summary_sorted}, f, indent=4)

    best_path = f"./results/best_lr_gamma_{ts}.json"
    with open(best_path, "w") as f:
        json.dump(best, f, indent=4)

    print("Saved:", out_path)
    print("Best saved:", best_path)

    print("\nTop-5 configs:")
    for i, r in enumerate(summary_sorted[:5], start=1):
        print(f"{i}) lr={r['lr']}, gamma={r['gamma']}: {r['mean_over_seeds']:.2f} ± {r['std_over_seeds']:.2f}")


if __name__ == "__main__":
    main()
