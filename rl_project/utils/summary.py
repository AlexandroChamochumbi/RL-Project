import pandas as pd


def make_summary_table(dfs, n_rounds):
    """Create a summary DataFrame with final cumulative reward and regret per agent.

    Parameters
    ----------
    dfs : dict
        {agent_name: DataFrame}
    n_rounds : int

    Returns
    -------
    pd.DataFrame
        Columns: Agent, Mean_Cum_Reward, Std_Cum_Reward, Mean_Regret, Std_Regret
    """
    rows = []
    for name, df in dfs.items():
        last = df[df["step"] == n_rounds]
        cum_reward = last.groupby("seed")["cum_reward"].mean()
        regret = last.groupby("seed")["regret"].mean()
        rows.append({
            "Agent": name,
            "Mean_Cum_Reward": round(cum_reward.mean(), 2),
            "Std_Cum_Reward": round(cum_reward.std(), 2),
            "Mean_Regret": round(regret.mean(), 2),
            "Std_Regret": round(regret.std(), 2),
        })
    return pd.DataFrame(rows)
