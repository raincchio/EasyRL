import ray
from collections import OrderedDict
from env_utils import env_produce
from networks import TanhGaussianPolicy, TanhNormal
import torch

import numpy as np


class MdpPathCollector(object):
    def __init__(
            self,
            env,
            max_num_epoch_paths_saved=None,
            render=False,
            render_kwargs=None,
            device=None
    ):

        # The class state which we do not expect to mutate
        if render_kwargs is None:
            render_kwargs = {}
        self._render = render
        self._render_kwargs = render_kwargs
        self._max_num_epoch_paths_saved = max_num_epoch_paths_saved

        self.device = device

        # The class mutable internal state
        self._env = env
        # self._epoch_paths = deque(maxlen=self._max_num_epoch_paths_saved)
        self._num_steps_total = 0
        self._num_paths_total = 0

    def collect_expl_episodes(
            self,
            policy,
            max_path_length,
            num_steps,
    ):
        episodes = []
        num_steps_collected = 0
        while num_steps_collected < num_steps:
            max_path_length_this_loop = min(  # Do not go over num_steps
                max_path_length,
                num_steps - num_steps_collected,
            )

            episode = rollout(
                self._env,
                policy,
                max_path_length=max_path_length_this_loop,
                device= self.device
            )
            episode_len = len(episode['actions'])
            num_steps_collected += episode_len
            episodes.append(episode)
        self._num_paths_total += len(episodes)
        self._num_steps_total += num_steps_collected
        # self._epoch_paths.extend(episodes)
        return episodes



    # def get_epoch_paths(self):
    #     return self._epoch_paths

    # def end_epoch(self):
    #     self._epoch_paths = deque(maxlen=self._max_num_epoch_paths_saved)

    def get_diagnostics(self):
        # path_lens = [len(path['actions']) for path in self._epoch_paths]
        stats = OrderedDict([
            ('num steps total', self._num_steps_total),
            ('num paths total', self._num_paths_total),
        ])
        return stats

@ray.remote(num_cpus=1)
class RemoteMdpPathCollector(MdpPathCollector):

    def __init__(self,
                 domain_name, env_seed,
                 max_num_epoch_paths_saved=None,
                 render=False,
                 render_kwargs=None,
                 device=None
                 ):

        # torch.set_num_threads(1)

        env = env_produce(domain_name, env_seed)
        obs_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]

        self._policy = TanhGaussianPolicy(obs_dim=obs_dim, action_dim=action_dim, hidden_sizes=[256, 256])

        super().__init__(env,
                         max_num_epoch_paths_saved=max_num_epoch_paths_saved,
                         render=render,
                         render_kwargs=render_kwargs,
                         device=device
                         )

    def async_collect_new_paths(self,
                                pol_state_dict,
                                episode_nums=3,
                                max_path_length=1000,
                                device=None):

        self._policy.load_state_dict(pol_state_dict)

        episodes = []
        for _ in range(episode_nums):
            episode = rollout(self._env, self._policy, max_path_length=1000, eval_=True, device='cpu')
            episodes.append(episode)
        return episodes
        # self._epoch_paths.extend(episodes)


def rollout(
        env,
        policy,
        max_path_length=np.inf,
        eval_=False,
        render=False,
        render_kwargs=None,
        device=None
):
    """
    The following value for the following keys will be a 2D array, with the
    first dimension corresponding to the time dimension.
     - observations
     - actions
     - rewards
     - next_observations
     - terminals

    The next two elements will be lists of dictionaries, with the index into
    the list being the index into the time
     - agent_infos
     - env_infos
    """
    if render_kwargs is None:
        render_kwargs = {}
    observations = []
    actions = []
    rewards = []
    terminals = []
    env_infos = []
    o = env.reset()
    next_o = None
    path_length = 0
    if render:
        env.render(**render_kwargs)

    while path_length < max_path_length:
        o_tensor = torch.tensor(o.reshape(1, -1), dtype=torch.float, device=device)
        mean, std = policy.forward(o_tensor)
        if eval_:
            action = torch.tanh(mean).detach()
        else:
            tanh_normal = TanhNormal(mean, std)
            action = tanh_normal.sample(return_pretanh_value=False)
        a = action.cpu().numpy()[0]

        next_o, r, d, env_info = env.step(a)
        observations.append(o)
        rewards.append(r)
        terminals.append(d)
        actions.append(a)
        env_infos.append(env_info)
        path_length += 1

        if d:
            break
        o = next_o
        if render:
            env.render(**render_kwargs)

    actions = np.array(actions)
    if len(actions.shape) == 1:
        actions = np.expand_dims(actions, 1)
    observations = np.array(observations)
    if len(observations.shape) == 1:
        observations = np.expand_dims(observations, 1)
        next_o = np.array([next_o])
    next_observations = np.vstack(
        (
            observations[1:, :],
            np.expand_dims(next_o, 0)
        )
    )
    # print(path_length)
    return dict(
        observations=observations,
        actions=actions,
        rewards=np.array(rewards).reshape(-1, 1),
        next_observations=next_observations,
        terminals=np.array(terminals).reshape(-1, 1),
        env_infos=env_infos,
    )

