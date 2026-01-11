import os
import time
import json
import gymnasium as gym

from env.custom_hopper import *
from env.UDR_WRAPPER import UDRMassWrapper

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.evaluation import evaluate_policy


# =========================
# fix CFG05
# =========================
CFG05 = dict(
    learning_rate=3e-4,
    gamma=0.99,
    n_steps=2048,
    net_arch=[64, 64],
)


def make_udr_env(base_env_id: str, scale_low: float, scale_high: float, seed: int):
    
    env = gym.make(base_env_id)
    env = UDRMassWrapper(
        env,
        body_names=("thigh", "leg", "foot"),
        scale_low=scale_low,
        scale_high=scale_high,
        seed=seed,
    )
    env = Monitor(env)
    return env


def eval_model(model: PPO, env_id: str, n_eval: int = 50):
    env = Monitor(gym.make(env_id))
    mean_r, std_r = evaluate_policy(model, env, n_eval_episodes=n_eval, deterministic=True)
    env.close()
    return float(mean_r), float(std_r)


def train_one_run(range_name: str,
                  scale_low: float,
                  scale_high: float,
                  seed: int,
                  train_steps: int,
                  eval_episodes: int,
                  base_env_id: str,
                  log_root: str,
                  model_dir: str,
                  ckpt_dir: str,
                  results_dir: str):
    
    exp_tag = f"udr_{range_name}_seed{seed}"
    timestamp = time.strftime("%Y%m%d-%H%M%S")

    # ---- dirs
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(log_root, exist_ok=True)

    # ---- env
    env = make_udr_env(base_env_id, scale_low, scale_high, seed=seed)

    # ---- model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=CFG05["learning_rate"],
        gamma=CFG05["gamma"],
        n_steps=CFG05["n_steps"],
        policy_kwargs=dict(net_arch=dict(pi=CFG05["net_arch"], vf=CFG05["net_arch"])),
        verbose=0,
        device="cpu",
        tensorboard_log=os.path.join(log_root, exp_tag),
        seed=seed,
    )

    ckpt = CheckpointCallback(
        save_freq=100_000,
        save_path=ckpt_dir,
        name_prefix=exp_tag
    )

    # ---- train
    t0 = time.time()
    interrupted = False
    try:
        model.learn(total_timesteps=train_steps, callback=ckpt)
    except KeyboardInterrupt:
        interrupted = True

    train_time = time.time() - t0

    # ---- save model
    if interrupted:
        model_path = os.path.join(model_dir, f"{exp_tag}_INTERRUPTED_{timestamp}")
    else:
        model_path = os.path.join(model_dir, f"{exp_tag}_final_{timestamp}")

    model.save(model_path)

    # ---- eval
    s_mean, s_std = eval_model(model, "CustomHopper-source-v0", n_eval=eval_episodes)
    t_mean, t_std = eval_model(model, "CustomHopper-target-v0", n_eval=eval_episodes)

    env.close()

    # ---- save json
    out = {
        "range_name": range_name,
        "seed": seed,
        "train_env": base_env_id,
        "udr": {
            "type": "mass",
            "bodies": ["thigh", "leg", "foot"],
            "scale_low": scale_low,
            "scale_high": scale_high
        },
        "cfg05": CFG05,
        "train_steps": train_steps,
        "eval_episodes": eval_episodes,
        "model_path": model_path + ".zip",
        "interrupted": interrupted,
        "train_time_sec": float(train_time),
        "eval_source": {"mean": s_mean, "std": s_std},
        "eval_target": {"mean": t_mean, "std": t_std},
    }

    out_path = os.path.join(results_dir, f"{exp_tag}_eval_{timestamp}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=4)

    print(f"  seed={seed} | S->S {s_mean:.2f}±{s_std:.2f} | S->T {t_mean:.2f}±{t_std:.2f} | {train_time:.1f}s")
    return out


def mean_std(vals):
    if len(vals) == 0:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    var = sum((x - m) ** 2 for x in vals) / len(vals)
    return float(m), float(var ** 0.5)


def main():
    
    BASE_ENV_ID = "CustomHopper-source-v0"

    
    TRAIN_STEPS = 1_000_000
    EVAL_EPISODES = 50

    
    SEEDS = [0, 1, 2] 

   
    UDR_RANGES = [
        ("R1_narrow", 0.9, 1.1),
        ("R2_mid",    0.8, 1.2),
        ("R3_wide",   0.6, 1.4),
        
    ]

    MODEL_DIR = "./models"
    CKPT_DIR = "./checkpoints"
    LOG_DIR = "./ppo_hopper_tensorboard/udr_ablation"
    RESULTS_DIR = "./results"

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Task3 UDR Range Ablation")
    print(f"Fixed cfg05: lr={CFG05['learning_rate']}, gamma={CFG05['gamma']}, n_steps={CFG05['n_steps']}, net={CFG05['net_arch']}")
    print(f"Train steps per run: {TRAIN_STEPS} | Eval episodes: {EVAL_EPISODES}")
    print(f"Ranges: {len(UDR_RANGES)} | Seeds: {len(SEEDS)} => total runs = {len(UDR_RANGES)*len(SEEDS)}")
    print("Selection metric: mean S->T across seeds (higher is better)\n")

    all_runs = []
    range_summaries = []

    for (rname, low, high) in UDR_RANGES:
        print(f"=== {rname} | mass scale [{low}, {high}] ===")
        t_means = []
        s_means = []
        for sd in SEEDS:
            out = train_one_run(
                range_name=rname,
                scale_low=low,
                scale_high=high,
                seed=sd,
                train_steps=TRAIN_STEPS,
                eval_episodes=EVAL_EPISODES,
                base_env_id=BASE_ENV_ID,
                log_root=LOG_DIR,
                model_dir=MODEL_DIR,
                ckpt_dir=CKPT_DIR,
                results_dir=RESULTS_DIR
            )
            all_runs.append(out)
            s_means.append(out["eval_source"]["mean"])
            t_means.append(out["eval_target"]["mean"])

        t_mean, t_std = mean_std(t_means)  # std across seeds（不是 episode std）
        s_mean, s_std = mean_std(s_means)

        summary = {
            "range_name": rname,
            "scale_low": low,
            "scale_high": high,
            "train_steps": TRAIN_STEPS,
            "eval_episodes": EVAL_EPISODES,
            "seeds": SEEDS,
            "source_mean_over_seeds": s_mean,
            "source_std_over_seeds": s_std,
            "target_mean_over_seeds": t_mean,
            "target_std_over_seeds": t_std,
        }
        range_summaries.append(summary)

        print(f"  => across seeds | S->S mean={s_mean:.2f} std={s_std:.2f} | S->T mean={t_mean:.2f} std={t_std:.2f}\n")

    # 选 best（按 target_mean_over_seeds）
    best = max(range_summaries, key=lambda x: x["target_mean_over_seeds"])

    ts = time.strftime("%Y%m%d-%H%M%S")
    full_path = os.path.join(RESULTS_DIR, f"udr_range_ablation_{ts}.json")
    best_path = os.path.join(RESULTS_DIR, f"udr_best_range_{ts}.json")

    payload = {
        "task": "Task3 UDR range ablation",
        "timestamp": ts,
        "cfg05": CFG05,
        "base_env": BASE_ENV_ID,
        "train_steps_per_run": TRAIN_STEPS,
        "eval_episodes": EVAL_EPISODES,
        "ranges": range_summaries,
        "runs": all_runs,
        "selection_metric": "target_mean_over_seeds (S->T mean across seeds)",
        "best": best,
    }

    with open(full_path, "w") as f:
        json.dump(payload, f, indent=4)

    with open(best_path, "w") as f:
        json.dump(best, f, indent=4)

    print("Saved full ablation:", full_path)
    print("Saved BEST range:", best_path)
    print("\nTop ranges (by S->T mean_over_seeds):")
    ranked = sorted(range_summaries, key=lambda x: x["target_mean_over_seeds"], reverse=True)
    for i, r in enumerate(ranked, 1):
        print(f"{i}) {r['range_name']} [{r['scale_low']},{r['scale_high']}] : "
              f"{r['target_mean_over_seeds']:.2f} ± {r['target_std_over_seeds']:.2f}")


if __name__ == "__main__":
    main()
