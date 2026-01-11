import numpy as np
import gymnasium as gym

class UDRMassWrapper(gym.Wrapper):
    """
    Uniform Domain Randomization on link masses.
    Randomizes selected body masses at every reset().
    NOTE: Do NOT randomize torso mass.
    """

    def __init__(self, env, body_names=("thigh", "leg", "foot"), scale_low=0.8, scale_high=1.2, seed=None):
        super().__init__(env)
        self.body_names = body_names
        self.scale_low = scale_low
        self.scale_high = scale_high
        self.rng = np.random.default_rng(seed)

        # Cache nominal masses
        mujoco_model = self.env.unwrapped.model
        self._body_name2id = {name: mujoco_model.body(name).id for name in body_names}
        self._nominal_masses = {name: float(mujoco_model.body_mass[self._body_name2id[name]]) for name in body_names}

    def reset(self, **kwargs):
        mujoco_model = self.env.unwrapped.model

        # Randomize masses BEFORE env.reset()
        for name in self.body_names:
            bid = self._body_name2id[name]
            nominal = self._nominal_masses[name]
            scale = self.rng.uniform(self.scale_low, self.scale_high)
            mujoco_model.body_mass[bid] = nominal * scale

        obs, info = self.env.reset(**kwargs)

        info["udr_masses"] = {name: float(mujoco_model.body_mass[self._body_name2id[name]]) for name in self.body_names}
        return obs, info

