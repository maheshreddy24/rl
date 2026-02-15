
import time
import numpy as np

from dm_control import suite
from shimmy.dm_control_compatibility import DmControlCompatibilityV0

from stable_baselines3 import PPO


def make_env(render=False):
    dm_env = suite.load("cartpole", "swingup")

    if render:
        return DmControlCompatibilityV0(
            dm_env,
            render_mode="human"
        )
    else:
        return DmControlCompatibilityV0(dm_env)


if __name__ == "__main__":

    # --------- TRAIN ENV ----------
    env = make_env(render=False)

    start = time.time()

    model = PPO(
        "MultiInputPolicy",   # DM Control gives dict observation
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        n_epochs=10,
        clip_range=0.2,
    )

    # --------- TRAIN ----------
    model.learn(total_timesteps=1_000_000)

    print("\n======================================")
    print("Training time:", time.time() - start)
    print("======================================\n")

    model.save("ppo_cartpole_swingup")

    env.close()

    print("Training finished!")

    # =====================================
    # 🎬 VISUALISE TRAINED POLICY
    # =====================================

    print("Starting visualization...")

    render_env = make_env(render=True)

    obs, info = render_env.reset()

    for _ in range(2000):
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = render_env.step(action)

        # Slow down for visibility (optional)
        time.sleep(0.01)

        if terminated or truncated:
            obs, info = render_env.reset()

    render_env.close()

    print("Visualization finished!")
