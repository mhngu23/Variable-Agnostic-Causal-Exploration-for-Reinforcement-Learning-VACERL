import torch
import numpy as np

import src.Causal_Discovery_Algorithm.utils as utils
import src.Causal_Discovery_Algorithm.intrinsic_reward as IR
import src.Causal_Discovery_Algorithm.Attention.transformer_with_attention as transformer_with_attention
import src.Causal_Discovery_Algorithm.AutoEncoder.image_encoder as image_encoder
from src.Causal_Discovery_Algorithm.step_similarity import StepMatcher, load_encoder
from src.Causal_Discovery_Algorithm.Causality.structure_causal_graph import SCM

import copy

if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')

FROZEN_LAKE_ENV = ["4x4FL", "8x8FL", "4x4FL_noisy_TV", "8x8FL_noisy_TV"]

MH_ENV = ["MH_1", "MH_2", "MH_3", "MH_4", "MH_5", "MH_6", "MH_7", "MH_8", "MH_9", "MH_10"]

R_ENV = ["R_1", "R_2", "R_3", "R_4", "R_5", "R_6"]

ACTION = {
        0:[1, 0, 0, 0, 0, 0, 0],
        1:[0, 1, 0, 0, 0, 0, 0],
        2:[0, 0, 1, 0, 0, 0, 0],
        3:[0, 0, 0, 1, 0, 0, 0],
        4:[0, 0, 0, 0, 1, 0, 0],
        5:[0, 0, 0, 0, 0, 1, 0],
        6:[0, 0, 0, 0, 0, 0, 1],
        }

MH_ACTION = {
        0:[1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        1:[0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        2:[0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        3:[0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        4:[0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        5:[0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
        6:[0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        7:[0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
        8:[0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
        9:[0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        10:[0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
        11:[0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
        }

def get_action(env, configuration, policy=None, ob=None):
    if policy is None:
        if configuration["env_name"] in FROZEN_LAKE_ENV or configuration["env_name"] in MH_ENV:
            return torch.randint(0, env.action_space.n, (1,)).item()
        elif configuration["env_name"] in R_ENV:
            return np.random.uniform(low=-1.0, high=1.0, size=(4,))
        elif "noisy" in configuration["env_name"]:
            # The last action is watching the TV
            return torch.randint(0, env.action_space.n, (1,))
        else:
            return torch.randint(0, env.action_space.n-1, (1,))

def intervention_sampling(env, configuration, obs_pos_mapping, episode_number = 0, previous_record_episode = None, policy=None):
    """
    This function returns an episode from intervention sampling. 
    If an episode is completed successfully (assuming we know where is the goal) -> return episode for further analysis.
    Can test if the episode is not terminate successfully as well.
    """
    episode = []
    image_mapping = {}
    obs_pos_mapping = {}
    extend_image_buffer = []

    # Reset environment
    if configuration["env_name"] not in MH_ENV and configuration["env_name"] not in R_ENV:
        ob, _ = env.reset(seed=1)
    else:
        if configuration["env_name"] in MH_ENV:
            ob = env.reset()
            ob = ob["colors"]
        elif configuration["env_name"] in R_ENV:
            ob = env.reset(seed=0)
            achieved_goal = ob[0]["achieved_goal"]
            ob = ob[0]["observation"]

    done = False
    count = 0
    truncated = False

    while done is False:
        action = get_action(env, configuration)
        if configuration["env_name"] in FROZEN_LAKE_ENV:
            next_ob, rew, done, truncated, _ = env.step(action)
        elif configuration["env_name"] in MH_ENV:
            ob_before_flatten = copy.deepcopy(ob)
            extend_image_buffer.append(ob_before_flatten)
            next_ob, rew, done, _ = env.step(action)
            if count == 500:
                truncated = True
            next_ob = next_ob["colors"]
        elif configuration["env_name"] in R_ENV:
            ob_before_flatten = copy.deepcopy(ob)
            extend_image_buffer.append(ob_before_flatten)
            next_ob, rew, done, truncated, _ = env.step(action)
            next_achieved_goal = copy.deepcopy(next_ob["achieved_goal"])
            next_ob = next_ob["observation"]

        else:
            agent_pos = env.get_agent_position()
            agent_frame = env.get_frame()
            ob_before_flatten = copy.deepcopy(ob)
            extend_image_buffer.append(ob_before_flatten)
            next_ob, rew, done, truncated, _ = env.step(action)
        
        count += 1
     
        if configuration["env_name"] in FROZEN_LAKE_ENV:
            step = (ob, action)
            if rew == 1 and previous_record_episode is not None:
                step = previous_record_episode[-1]
        elif configuration["env_name"] in MH_ENV:
            ob = ob.flatten()
            action = MH_ACTION.get(int(action))
            step = np.concatenate((ob, action)).tolist()
            if rew == 1 and previous_record_episode is not None:
                step = previous_record_episode[-1]
        elif configuration["env_name"] in R_ENV:
            step = np.concatenate((ob, action)).tolist()
            key = tuple(torch.tensor(step).detach().numpy())
            # tuple(step.detach().numpy())
            obs_pos_mapping[key] = next_achieved_goal
            if rew == 0 and previous_record_episode is not None:
                step = previous_record_episode[-1]  
        else:
            ob = ob.flatten()
            original_action = action
            action = ACTION.get(int(action))
            step = np.concatenate((ob[:147], action)).tolist()
            
            if env.is_goal and previous_record_episode is not None:
                step = previous_record_episode[-1]

            # Only activate if we need to plot attention -> Comment out otherwise
            obs_pos_mapping[tuple(step)] = [agent_pos, original_action]

            # Only activate if we need to record image dataframe
            image_mapping[tuple(step)] = [agent_frame, count, episode_number, ob_before_flatten]
        
        episode.append(step)

        if done or truncated:
            if hasattr(env, "is_goal"):
                if env.is_goal:
                    if previous_record_episode is None:
                        previous_record_episode = episode
                        return episode, image_mapping, obs_pos_mapping, previous_record_episode, extend_image_buffer, count
                    else:
                        if episode[-1] == previous_record_episode[-1]:      
                            return episode, image_mapping, obs_pos_mapping, previous_record_episode, extend_image_buffer, count
                        else:
                            return None, None, None, previous_record_episode, None, count
                else:
                    if previous_record_episode is None:          
                        return None, None, None, None, None, count
                    else:
                        return None, None, None, previous_record_episode, None, count      
            else:
                if configuration["env_name"] not in R_ENV:
                    if rew == 1:
                        if previous_record_episode is None:
                            previous_record_episode = episode
                            return episode, image_mapping, obs_pos_mapping, previous_record_episode, extend_image_buffer, count
                        else:
                            if episode[-1] == previous_record_episode[-1]:      
                                return episode, image_mapping, obs_pos_mapping, previous_record_episode, extend_image_buffer, count
                            else:
                                return None, None, None, previous_record_episode, None, count
                    else:
                        if previous_record_episode is None:          
                            return None, None, None, None, None, count
                        else:
                            return None, None, None, previous_record_episode, None, count
                else:
                    print(rew)
                    if rew == 0:
                        if previous_record_episode is None:
                            previous_record_episode = episode
                            return episode, image_mapping, obs_pos_mapping, previous_record_episode, extend_image_buffer, count
                        else:
                            if episode[-1] == previous_record_episode[-1]:      
                                return episode, image_mapping, obs_pos_mapping, previous_record_episode, extend_image_buffer, count
                            else:
                                return None, None, None, previous_record_episode, None, count
                    else:
                        if previous_record_episode is None:          
                            return None, None, None, None, None, count
                        else:
                            return None, None, None, previous_record_episode, None, count
        else:
            ob = next_ob

def select_crucial_steps(index, configuration, data_storage, model_dict):
    """
    Phase 1, crucial step detection. Returns S_COAS and the buffer B* that only contains the steps in S_COAS.

    S_COAS is sorted from the lowest to the highest attention score, followed by the goal-reaching step.
    Each episode of B* is a pair (steps, indexes), with indexes the positions I(o, a) of the steps in S_COAS.
    """
    buffer = data_storage["replay_buffer"]
    env_name = configuration["env_name"]
    goal_step = tuple(buffer[0][-1]) # All episodes in the buffer share the same goal-reaching step

    dict_attention, model_dict = transformer_with_attention.train_attention(buffer, model_dict, env_name, configuration["attention_lr"], configuration["train_datetime"], configuration["algorithm"], configuration["number_attended_item"])

    encoder = load_encoder(configuration, model_dict)
    matcher = StepMatcher(env_name, configuration["state_diff_attention"], encoder)

    # Take the top-M steps, skipping the ones that are similar to a step with a higher score
    S_COAS = []
    for step, _ in sorted(dict_attention.items(), key=lambda item: item[1][0], reverse=True):
        if len(S_COAS) == configuration["number_attended_item"]:
            break
        if step == goal_step:
            continue
        features = matcher.featurize(step)
        if matcher.index(step, features) is None:
            matcher.add(step, features)
            S_COAS.append(step)

    # Reorder from the lowest to the highest score, with the goal-reaching step at the end
    number_of_steps = len(S_COAS)
    S_COAS = S_COAS[::-1] + [goal_step]
    dict_attention = {step: dict_attention[step] for step in S_COAS[:-1]}

    filtered_buffer = []
    for episode in buffer:
        steps, indexes = [], []
        for step in episode[:-1]:
            rank = matcher.index(step)
            if rank is not None:
                steps.append(step)
                indexes.append(number_of_steps - 1 - rank)
        filtered_buffer.append((steps + [goal_step], indexes + [number_of_steps]))

    utils.write_output_attention(index, configuration, S_COAS, data_storage, dict_attention)

    return filtered_buffer, S_COAS, model_dict, dict_attention

def discover_causality(configuration, filtered_buffer, S_COAS, wand_reward_run):
    """
    Phase 2, causal structure discovery: alternate between training the functional and the structural parameter.
    Returns sigmoid(eta) and the adjacency matrix, where entry [i][j] is the edge from cause j to effect i.
    """
    scm = SCM(configuration, len(S_COAS), filtered_buffer, DEVICE)

    for i in range(configuration["alteration_index"]):
        print(f"This is the {i} iteration")
        scm.train_f(wand_reward_run)
        scm.train_s(wand_reward_run)

    graph = scm.get_graph(configuration["causality_threshold"])

    return torch.sigmoid(scm.eta).tolist(), graph.tolist()

def extract_causal_tree(edges, S_COAS):
    """
    Phase 3, causal tree extraction. Starting from the goal-reaching step (the last element of S_COAS), recursively
    add the parental steps of each node.

    To avoid cycles, an edge is removed if the attention score of the cause is higher than that of its effect. S_COAS
    is sorted by score and the goal comes last, so only the parental steps that come before the node are kept.

    Returns the causes of each node, and the depth of each node (the root has depth 0), both from the root down.
    """
    root = len(S_COAS) - 1
    causal_tree = {}
    depths = {S_COAS[root]: 0}
    queue = [root]
    while queue:
        i = queue.pop(0)
        causes = [j for j in range(i) if edges[i][j] == 1]
        causal_tree[S_COAS[i]] = [S_COAS[j] for j in causes]
        for j in causes:
            if S_COAS[j] not in depths:
                depths[S_COAS[j]] = depths[S_COAS[i]] + 1
                queue.append(j)

    return causal_tree, depths

def discover_subgoal_hierarchy(index, env, data_storage, configuration, model_dict, wand_reward_run = None, policy=None):
    """
    This function performs the causal discovery algorithm.
    """
    # SAMPLING BLOCK
    previous_record_episode = None
    step = 0
    episode_number = 0
    if index == 0:
        while step < int(configuration["head_timestep"]):
            # if configuration["env_name"] not in R_ENV:
            episode, image_mapping, obs_pos_mapping, previous_record_episode, extend_image_buffer, count = intervention_sampling(env, configuration, data_storage["obs_pos_mapping"], episode_number, previous_record_episode)            
            step += count
            episode_number += 1
            print(step)
            if episode is not None:
                data_storage = utils.update_buffer(configuration, data_storage, episode, extend_image_buffer, image_mapping, obs_pos_mapping)
                print("Length of replay buffer", len(data_storage["replay_buffer"]))
            else: 
                print("Length of replay buffer", len(data_storage["replay_buffer"]))
                continue
    
    print("length replay buffer", len(data_storage["replay_buffer"]))

    # Nothing can be learned until there is a successful trajectory with at least 2 steps
    if not any(len(episode) > 1 for episode in data_storage["replay_buffer"]):
        wand_reward_run.finish()
        return {}, model_dict

    # VAE BLOCK
    if configuration["env_name"] not in FROZEN_LAKE_ENV and configuration["env_name"] not in R_ENV:
        print(f"\n--------------------------Begin training VAE-----------------------------------------------")
        model_dict = image_encoder.train_encoder(model_dict, data_storage["image_encoding_buffer"], configuration["env_name"],  configuration["algorithm"], configuration["train_datetime"])

    # ATTENTION BLOCK
    print(f"\n--------------------------Begin training ATTENTION-----------------------------------------------")
    filtered_buffer, S_COAS, model_dict, dict_attention = select_crucial_steps(index, configuration, data_storage, model_dict)
    print(f"This is the length of replay buffer {len(filtered_buffer)}")

    if configuration["algorithm"] == "ATTENTION":
        intrinsic_reward = IR.create_intrinsic_reward_attention_only(configuration, dict_attention)
        wand_reward_run.finish()
        return intrinsic_reward, model_dict
    
    # CAUSAL DISCOVERY BLOCK
    print(f"\n--------------------------Begin training causality discovery-----------------------------------------------")
    edge_params_before, edge_params_after = discover_causality(configuration, filtered_buffer, S_COAS, wand_reward_run)
    wand_reward_run.finish()

    causal_graph, depths = extract_causal_tree(edge_params_after, S_COAS)
    intrinsic_reward = IR.create_intrinsic_reward(configuration, depths)
    data_storage["subgoal_probability"] = IR.create_subgoal_probability(depths)

    if configuration["algorithm"] == "HAC_U_loop_CG" or configuration["algorithm"] == "HAC_U_CG":
        causal_graph_obs_pos = {}
        keys = list(causal_graph.keys())
        for key in keys:
            connected_vertices = []
            node = data_storage["obs_pos_mapping"].get(key)
            items = causal_graph.get(key) 
            for item in items:
                connected_vertices.append(data_storage["obs_pos_mapping"].get(item))
            try:
                causal_graph_obs_pos[tuple(node)] = connected_vertices 
            except:
                continue

    utils.write_output_causal_discovery(index, configuration, edge_params_before, edge_params_after, causal_graph, intrinsic_reward, data_storage)

    data_storage["image_mapping"] = {}

    if configuration["algorithm"] == "HAC_U_loop_CG" or configuration["algorithm"] == "HAC_U_CG":
        return intrinsic_reward, model_dict, causal_graph_obs_pos
    else:
        return intrinsic_reward, model_dict





    
    