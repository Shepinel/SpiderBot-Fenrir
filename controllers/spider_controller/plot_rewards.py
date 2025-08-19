# plot_rewards

import os
import pickle
import matplotlib.pyplot as plt

NUM_LEGS = 8

def load_rewards(leg_id):
    path = f"rewards_leg{leg_id}.json"
    if not os.path.exists(path):
        print(f"[WARN] Missing reward data for leg {leg_id}")
        return []
    with open(path, 'rb') as f:
        return pickle.load(f)

def moving_average(data, window_size=20):
    # Extract only the reward part if data contains tuples
    rewards = [r[1] if isinstance(r, tuple) else r for r in data]
    if len(rewards) < window_size:
        return rewards
    return [
        sum(rewards[i:i+window_size]) / window_size
        for i in range(len(rewards) - window_size + 1)
    ]


def plot_all_rewards():
    plt.figure(figsize=(12, 6))
    
    for i in range(NUM_LEGS):
        rewards = load_rewards(i)
        if not rewards:
            continue
        smoothed = moving_average(rewards, window_size=20)
        plt.plot(smoothed, label=f"Leg {i}")

    plt.title("Smoothed Reward per Leg")
    plt.xlabel("Training Step")
    plt.ylabel("Reward")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_all_rewards()


