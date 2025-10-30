import marimo

__generated_with = "0.16.1"
app = marimo.App()


@app.cell
def _():
    import warnings
    warnings.filterwarnings("ignore")

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from src.environments.environment import CryptoEnvironment
    from src.agents.agent import HRPAgent, SmoothingAgent
    from src.utils.utils import top_n_performers, sharpe

    return (
        np, pd, plt, warnings,
        CryptoEnvironment, HRPAgent, SmoothingAgent,
        top_n_performers, sharpe
    )


@app.cell
def _(CryptoEnvironment, top_n_performers):
    # Configuration
    N_ASSETS = 26
    WINDOW_FIT = 30
    WINDOW_HOLD = 7
    env = CryptoEnvironment('./data/portfolio.csv')

    # Select top performing assets
    ASSETS = top_n_performers(env.data, n=N_ASSETS, method='sharpe')
    N_ASSETS = len(ASSETS)  # Update to actual number of selected assets
    print(f"Selected {N_ASSETS} top assets: {ASSETS}")
    return N_ASSETS, WINDOW_FIT, WINDOW_HOLD, env


@app.cell
def _(N_ASSETS):
    from src.agents.agent import HRPAgent, SmoothingAgent

    # Initialize agents
    agent_hrp = HRPAgent(N_ASSETS)
    agent_smooth = SmoothingAgent(N_ASSETS)
    return agent_hrp, agent_smooth


@app.cell
def _(N_ASSETS, WINDOW_FIT, WINDOW_HOLD, agent_hrp, agent_smooth, env, np):
    actions_equal, actions_hrp, actions_smooth = [], [], []
    result_equal, result_hrp, result_smooth = [], [], []

    for i in range(WINDOW_FIT, len(env.data), WINDOW_HOLD):

        state = env.get_state(i, WINDOW_FIT, is_cov_matrix=False)

        action_equal = np.ones(N_ASSETS) / N_ASSETS
        action_hrp = agent_hrp.act(state)
        action_smooth = agent_smooth.act(state)

        state_action = env.get_state(i+WINDOW_HOLD, WINDOW_HOLD, is_cov_matrix=False)

        r = np.dot(state_action, action_equal)
        result_equal.append(r.tolist())
        actions_equal.append(action_equal)

        r = np.dot(state_action, action_hrp)
        result_hrp.append(r.tolist())
        actions_hrp.append(action_hrp)

        r = np.dot(state_action, action_smooth)
        result_smooth.append(r.tolist())
        actions_smooth.append(action_smooth)
    return actions_hrp, result_equal, result_hrp, result_smooth


@app.cell
def _(result_equal, result_hrp, result_smooth):
    result_equal_vis = [item for sublist in result_equal for item in sublist]
    result_hrp_vis = [item for sublist in result_hrp for item in sublist]
    result_smooth_vis = [item for sublist in result_smooth for item in sublist]
    return result_equal_vis, result_hrp_vis


@app.cell
def _(np, plt, result_equal_vis, result_hrp_vis):
    plt.figure(figsize = (12, 3))
    plt.plot(np.array(result_equal_vis).cumsum(), label = 'Benchmark', color = 'black')
    plt.plot(np.array(result_hrp_vis).cumsum(), label = 'HRP', color = 'red')
    # plt.plot(np.array(result_smooth_vis).cumsum(), label = 'Forecasting', color = 'blue')
    plt.legend()
    plt.show()
    return


@app.cell
def _(np, result_equal_vis, result_hrp_vis, sharpe):
    print(sharpe(np.array(result_equal_vis).cumsum()))
    print(sharpe(np.array(result_hrp_vis).cumsum()))
    # print(sharpe(np.array(result_smooth_vis).cumsum()))
    return


@app.cell
def _(N_ASSETS, actions_hrp, env, np, plt):
    plt.figure(figsize = (12, 3))
    for a in actions_hrp:
        plt.bar(np.arange(N_ASSETS), a, color = 'grey', alpha = 0.25)
        plt.xticks(np.arange(N_ASSETS), env.data.columns, rotation='vertical')
    plt.show()
    return


if __name__ == "__main__":
    app.run()
