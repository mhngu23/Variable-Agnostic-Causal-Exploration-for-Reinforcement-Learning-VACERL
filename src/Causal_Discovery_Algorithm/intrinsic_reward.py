GOAL_REWARD = 1


def create_intrinsic_reward(configuration, depths):
    """
    Causal intrinsic reward of every node of the causal tree, except for the root:
        r_causal(o, a) = r_g - (d - 1) * r_0, with r_0 = alpha * (r_g / h)

    depths: (dict) The depth d of each node. The root (the goal-reaching step) has depth 0. It gets no
    intrinsic reward, because the environment already gives r_g when it is executed.
    """
    height = max(depths.values())
    if height == 0:
        return {}
    r_0 = configuration["reward"] * (GOAL_REWARD / height)

    return {node: GOAL_REWARD - (depth - 1) * r_0 for node, depth in depths.items() if depth > 0}


def create_subgoal_probability(depths):
    """
    Probability of sampling each node of the causal tree, except for the root, as a subgoal:
        P(i) = (1 / d_i) / sum_i (1 / d_i)
    """
    inverse_depths = {node: 1 / depth for node, depth in depths.items() if depth > 0}
    total = sum(inverse_depths.values())
    return {node: value / total for node, value in inverse_depths.items()}


def create_intrinsic_reward_attention_only(configuration, dict_attention):
    """
    Intrinsic reward of the ATTENTION baseline: r_bonus(o, a) = alpha * a_s(o, a)
    """
    return {step: configuration["reward"] * value[0] for step, value in dict_attention.items()}
