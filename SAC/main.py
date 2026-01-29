import os
import argparse

import random
import numpy as np
import torch

from env_utils import env_produce

from component.replay_buffer import ReplayBuffer

from component.path_collector import MdpPathCollector, RemoteMdpPathCollector

from component.framework import Framework

from sac import Trainer


import ray

ray.init(
    # If true, then output from all of the worker processes on all nodes will be directed to the driver.
    # log_to_driver=True,
    # The amount of memory (in bytes)
    num_cpus=1,
    object_store_memory=int(5e8),  # 1g
    _redis_max_memory=int(5e8)  # 1g
)

variant = dict(
    layer_size=256,
    replay_buffer_size=int(1E6),
    algorithm_kwargs=dict(
        num_episodes=5,
        num_trains_per_train_loop=1000,  # default 1000
        num_expl_steps_per_train_loop=1000,  # default 1000
        min_num_steps_before_training=25000,
        max_path_length=1000,
        batch_size=256,
    ),
    trainer_kwargs=dict(
        discount=0.99,
        soft_target_tau=5e-3,
        target_update_period=1,
        policy_lr=3E-4,
        qf_lr=3E-4,
        reward_scale=1,
    ),
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--algo', type=str, default='sac')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    parser.add_argument('--env', type=str, default='Humanoid-v4')
    parser.add_argument('--task', type=str, default='test')
    parser.add_argument('--batch_size', type=int, default=256)

    # Training param default
    parser.add_argument('--num_expl_steps_per_train_loop',
                        type=int, default=1000)
    parser.add_argument('--num_trains_per_train_loop', type=int, default=1000)

    args = parser.parse_args()

    # reproduce start
    torch.set_num_threads(1)
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
    # reproduce end


    expl_env = env_produce(args.env, args.seed)

    obs_dim = expl_env.observation_space.low.size
    action_dim = expl_env.action_space.low.size

    # Get producer function for policy and value functions

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    expl_path_collector = MdpPathCollector(
        expl_env,
        device=device
    )
    remote_eval_path_collector = RemoteMdpPathCollector.remote(
        args.env, args.seed+100
    )

    replay_buffer = ReplayBuffer(
        variant['replay_buffer_size'],
        obs_dim=obs_dim,
        action_dim=action_dim
    )


    trainer = Trainer(
        obs_dim=obs_dim,
        action_dim=action_dim,
        device=device,
    )

    algorithm = Framework(
        trainer=trainer,
        exploration_data_collector=expl_path_collector,
        remote_eval_data_collector=remote_eval_path_collector,
        replay_buffer=replay_buffer,
    )
    # algo dir
    algo_dir = args.algo
    if args.task:
        algo_dir = algo_dir + '_' + args.task
    # complete dir
    data_dir = os.path.expanduser("~") + "/experiments/" + algo_dir
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    # file dir
    file_name = f"{args.env}_seed_{args.seed}"
    f = open(data_dir + '/{}'.format(file_name), 'w')
    log = ['eval_reward', 'expl_reward', 'value', 'be_error']
    f.write(",".join(log) + '\n')

    algorithm.train(f)
