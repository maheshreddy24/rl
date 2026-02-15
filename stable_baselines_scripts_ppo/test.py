import time
from dm_control import suite
from shimmy.dm_control_compatibility import DmControlCompatibilityV0
from stable_baselines3 import PPO

def make_env():
    dm_env = suite.load("cartpole", "swingup")
    return DmControlCompatibilityV0(
        dm_env,
        render_mode="human"
    )


if __name__ == "__main__":

    # Create env
    env = make_env()

    # Load trained model
    model = PPO.load("ppo_cartpole_swingup")  # <-- your saved name

    obs, info = env.reset()

    for _ in range(5000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        time.sleep(0.01)

        if terminated or truncated:
            obs, info = env.reset()

    env.close()
