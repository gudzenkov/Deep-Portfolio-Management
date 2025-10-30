import marimo

__generated_with = "0.16.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import warnings
    warnings.filterwarnings("ignore")

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from src.environments.environment import CryptoEnvironment
    from src.agents.deep_rl_agent import DeepRLAgent
    from src.routines.strategy_helpers import top_n_performers
    from src.utils.visualization import create_gif_from_images
    return (
        CryptoEnvironment,
        DeepRLAgent,
        create_gif_from_images,
        mo,
        np,
        plt,
        top_n_performers,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""# Configuration""")
    return


@app.cell
def _(CryptoEnvironment, DeepRLAgent, top_n_performers):
    N_ASSETS = 15
    env = CryptoEnvironment()

    # Select top performing assets
    ASSETS = top_n_performers(env.data, n=N_ASSETS, method='sharpe')
    N_ASSETS = len(ASSETS)
    agent = DeepRLAgent(N_ASSETS)
    print(f"Selected {N_ASSETS} top assets: {ASSETS}")

    # Training parameters
    window_size = 180
    episode_count = 50
    batch_size = 32
    rebalance_period = 90
    return (
        ASSETS,
        N_ASSETS,
        agent,
        batch_size,
        env,
        episode_count,
        rebalance_period,
        window_size,
    )


@app.cell
def _(
    ASSETS,
    N_ASSETS,
    agent,
    batch_size,
    env,
    episode_count,
    np,
    plt,
    rebalance_period,
    window_size,
):
    # Training Loop
    for e in range(episode_count):
        agent.is_eval = False
        data_length = len(env.data)

        returns_history = []
        returns_history_equal = []
        rewards_history = []
        equal_rewards = []
        actions_to_show = []

        print("Episode " + str(e) + "/" + str(episode_count), 'epsilon', agent.epsilon)

        s = env.get_state(np.random.randint(window_size+1, data_length-window_size-1), window_size)
        total_profit = 0

        for t in range(window_size, data_length, rebalance_period):
            date1 = t-rebalance_period

            s_ = env.get_state(t, window_size)
            action = agent.act(s_)

            actions_to_show.append(action[0])

            weighted_returns, reward = env.get_reward(action[0], date1, t)
            weighted_returns_equal, reward_equal = env.get_reward(
                np.ones(agent.portfolio_size) / agent.portfolio_size, date1, t)

            rewards_history.append(reward)
            equal_rewards.append(reward_equal)
            returns_history.extend(weighted_returns)
            returns_history_equal.extend(weighted_returns_equal)

            done = True if t == data_length else False
            agent.memory4replay.append((s, s_, action, reward, done))

            if len(agent.memory4replay) >= batch_size:
                agent.expReplay(batch_size)
                agent.memory4replay = []

            s = s_

        rl_result = np.array(returns_history).cumsum()
        equal_result = np.array(returns_history_equal).cumsum()

        fig1 = plt.figure(figsize = (12, 2))
        plt.plot(rl_result, color = 'black', ls = '-')
        plt.plot(equal_result, color = 'grey', ls = '--')
        plt.title(f'Episode {e} - Cumulative Returns')
        plt.legend(['RL Agent', 'Equal Weight'])

        fig2 = plt.figure(figsize = (12, 2))
        for a in actions_to_show:
            plt.bar(np.arange(N_ASSETS), a, color = 'grey', alpha = 0.25)
            plt.xticks(np.arange(N_ASSETS), ASSETS, rotation='vertical')
        plt.title(f'Episode {e} - Portfolio Allocations')
    return returns_history, returns_history_equal


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""# Evaluating agent""")
    return


@app.cell
def _(returns_history, returns_history_equal):
    result_equal_vis = returns_history_equal
    result_rl_vis = returns_history
    return result_equal_vis, result_rl_vis


@app.cell
def _(np, plt, result_equal_vis, result_rl_vis):
    plt.figure(figsize=(12, 6))
    plt.plot(np.array(result_equal_vis).cumsum(), label='Equal Weight', color='grey', linestyle='--')
    plt.plot(np.array(result_rl_vis).cumsum(), label='RL Agent', color='black')
    plt.title('Final Comparison: Cumulative Returns')
    plt.xlabel('Time Steps')
    plt.ylabel('Cumulative Returns')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.gca()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""# Making GIFs""")
    return


@app.cell
def _():
    name = 'rl'
    return


@app.cell
def _(create_gif_from_images):
    create_gif_from_images('./images_crypto/rl', 'rl', './images_crypto/rl_gif.gif', duration=0.5)
    return


if __name__ == "__main__":
    app.run()
