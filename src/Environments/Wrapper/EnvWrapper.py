import copy
import math
import operator
from functools import reduce

import gym as gym2
import numpy as np
from gymnasium import spaces
from gymnasium.core import ObservationWrapper, Wrapper

import src.Causal_Discovery_Algorithm.utils as utils
from src.Causal_Discovery_Algorithm.step_similarity import StepMatcher, load_encoder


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

class CausalReward:
    """
    Final intrinsic reward: r_causal^+ = (1 / sqrt(n)) * r_causal

    n is the number of times that the crucial step has been encountered. The counts are kept in data_storage, so they
    carry over when the causal graph is reconstructed.
    """

    def __init__(self, intrinsic_reward, configuration, model_dict, data_storage):
        self.nodes = list(intrinsic_reward.keys())
        self.rewards = list(intrinsic_reward.values())
        self.count = data_storage["step_count"]
        encoder = load_encoder(configuration, model_dict) if self.nodes else None
        self.matcher = StepMatcher(configuration["env_name"], configuration["state_diff_policy"], encoder, self.nodes)

    def compute(self, step):
        index = self.matcher.index(step)
        if index is None:
            return 0
        node = self.nodes[index]
        self.count[node] = self.count.get(node, 0) + 1
        return self.rewards[index] / math.sqrt(self.count[node])


class SuccessRecorder:
    """
    Add the successful trajectories, collected while training the policy, to the buffer B.
    """

    def __init__(self, configuration, data_storage):
        self.configuration = configuration
        self.data_storage = data_storage
        self.clear()

    def clear(self):
        self.episode = []
        self.images = []
        self.image_mapping = {}
        self.obs_pos_mapping = {}

    def record(self, step, image=None):
        self.episode.append(step)
        if image is not None:
            self.images.append(copy.deepcopy(image))

    def end_episode(self, is_success):
        if is_success:
            if self.data_storage["replay_buffer"] != []:
                # All episodes share the same goal-reaching step
                self.episode[-1] = self.data_storage["replay_buffer"][0][-1]
            utils.update_buffer(self.configuration, self.data_storage, self.episode, self.images, self.image_mapping, self.obs_pos_mapping)
        self.clear()


class CausalBonusFL(Wrapper):
    """
    Adds the causal intrinsic reward to the FrozenLake environments
    """

    def __init__(self, env, intrinsic_reward, configuration, model_dict, data_storage):
        super().__init__(env)
        self.causal_reward = CausalReward(intrinsic_reward, configuration, model_dict, data_storage)
        self.recorder = SuccessRecorder(configuration, data_storage)

    def reset(self, *, seed=None, options=None):
        self.previous_obs, info = self.env.reset(seed=seed, options=options)
        self.recorder.clear()
        return self.previous_obs, info

    def step(self, action):
        step = (int(self.previous_obs), int(action))
        self.previous_obs, reward, terminated, truncated, info = self.env.step(int(action))

        self.recorder.record(step)
        if terminated or truncated:
            self.recorder.end_episode(reward == 1)

        return self.previous_obs, reward + self.causal_reward.compute(step), terminated, truncated, info


class CausalBonus(Wrapper):
    """
    Adds the causal intrinsic reward to the MiniGrid environments
    """

    def __init__(self, env, intrinsic_reward, configuration, model_dict, data_storage):
        super().__init__(env)
        self.causal_reward = CausalReward(intrinsic_reward, configuration, model_dict, data_storage)
        self.recorder = SuccessRecorder(configuration, data_storage)

    def reset(self, *, seed=None, options=None):
        self.previous_obs, info = self.env.reset(seed=seed, options=options)
        self.recorder.clear()
        return self.previous_obs, info

    def step(self, action):
        action_vector = ACTION.get(int(action))
        step = np.concatenate((self.previous_obs.flatten(), action_vector)).tolist()
        self.recorder.record(step, self.previous_obs)
        self.recorder.obs_pos_mapping[tuple(step)] = [self.env.get_wrapper_attr("get_agent_position")(), action_vector]

        self.previous_obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated or truncated:
            self.recorder.end_episode(reward == 1)

        return self.previous_obs, reward + self.causal_reward.compute(step), terminated, truncated, info


class CausalBonusMH(gym2.Wrapper):
    """
    Adds the causal intrinsic reward to the MiniHack environments
    """

    def __init__(self, env, intrinsic_reward, configuration, model_dict, data_storage):
        super().__init__(env)
        self.causal_reward = CausalReward(intrinsic_reward, configuration, model_dict, data_storage)
        self.recorder = SuccessRecorder(configuration, data_storage)

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        self.previous_obs = obs["colors"]
        self.recorder.clear()
        return obs

    def step(self, action):
        step = np.concatenate((self.previous_obs.flatten(), MH_ACTION.get(int(action)))).tolist()
        self.recorder.record(step, self.previous_obs)

        obs, reward, terminated, info = self.env.step(action)
        self.previous_obs = obs["colors"]

        if terminated:
            self.recorder.end_episode(reward == 1)

        return obs, reward + self.causal_reward.compute(step), terminated, info


class CausalSubgoalR(Wrapper):
    """
    Provides the nodes of the causal tree as subgoals for HRL in the robotic environments
    """

    def __init__(self, env, data_storage):
        super().__init__(env)
        self.data_storage = data_storage
        probability = data_storage["subgoal_probability"]
        # The subgoal is the position that is achieved by executing the step
        self.subgoals = [data_storage["obs_pos_mapping"][node] for node in probability]
        self.probability = list(probability.values())

    def has_causal_subgoal(self):
        return len(self.subgoals) > 0

    def sample_causal_subgoal(self):
        return self.subgoals[np.random.choice(len(self.subgoals), p=self.probability)]


class FlatObsWrapper_ImageOnly(ObservationWrapper):
    def __init__(self, env, maxStrLen=96):
        super().__init__(env)

        imgSpace = env.observation_space.spaces["image"]
        imgSize = reduce(operator.mul, imgSpace.shape, 1)
        
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(imgSize,),
            dtype="uint8",
        )
        
    def observation(self, obs):
        return obs["image"].flatten()
