import numpy as np
import time

from component.replay_buffer import ReplayBuffer
from component.path_collector import MdpPathCollector, RemoteMdpPathCollector

import ray


class Framework(object):
    def __init__(
            self,
            trainer,
            exploration_data_collector: MdpPathCollector,
            remote_eval_data_collector:RemoteMdpPathCollector,
            replay_buffer: ReplayBuffer,
            batch_size=256,
            max_path_length=1000,
            num_epochs=1000,
            num_eval_episodes=5,
            num_expl_steps_per_train_loop=1000,
            num_trains_per_train_loop=1000,
            min_num_steps_before_training=25e3,

    ):
        super().__init__()

        """
        The class state which should not mutate
        """
        self.batch_size = batch_size
        self.max_path_length = max_path_length
        self.num_epochs = num_epochs
        self.num_eval_episodes = num_eval_episodes
        self.num_trains_per_train_loop = num_trains_per_train_loop

        self.num_expl_steps_per_train_loop = num_expl_steps_per_train_loop
        self.min_num_steps_before_training = min_num_steps_before_training

        self.trainer = trainer

        self.expl_data_collector = exploration_data_collector
        self.remote_eval_data_collector = remote_eval_data_collector
        self.replay_buffer = replay_buffer

    def train(self, f):

        # Fill the replay buffer to a minimum before training start

        if self.replay_buffer.num_steps_can_sample() < self.min_num_steps_before_training:
            # init_expl_paths = \
            expl_paths = self.expl_data_collector.collect_expl_episodes(
                self.trainer.policy,
                self.max_path_length,
                self.min_num_steps_before_training,
            )

            self.replay_buffer.add_paths(expl_paths)

        start_time = time.time()

        # min_num_steps_before_training=25e3
        # num_epochs=1000
        # num_expl_steps_per_train_loop=1000
        # num_trains_per_train_loop = 1000
        # total step = num_epochs* num_expl_steps_per_train_loop = 1M
        # total training step = (1000-25)*1000
        for epoch in range(25, self.num_epochs):

            remote_eval_obj_id = self.remote_eval()

            expl_paths = self.expl_data_collector.collect_expl_episodes(
                self.trainer.policy,
                self.max_path_length,
                self.num_expl_steps_per_train_loop,

            )

            self.replay_buffer.add_paths(expl_paths)

            for _ in range(self.num_trains_per_train_loop):
                train_data = self.replay_buffer.random_batch(
                    self.batch_size)
                value, be_error = self.trainer.train(train_data, _, self.num_trains_per_train_loop)

            eval_paths = ray.get([remote_eval_obj_id])[0]

            expl_reward = np.mean([sum(path["rewards"]) for path in expl_paths])

            eval_reward = np.mean([sum(path["rewards"]) for path in eval_paths])
            print(
                f"Epoch:{epoch} eval: {eval_reward:.2f} expl: {expl_reward:.2f} value: {value:.2f} be: {be_error:.2f}  time:{round((time.time() - start_time) / 60., 2)} min(s)")
            log = [eval_reward, expl_reward, value, be_error]
            f.write(",".join(map(str, log)) + '\n')
            f.flush()
    def remote_eval(self):
        pol_state_dict = {k: v.clone().cpu() for k, v in self.trainer.policy.state_dict().items()}

        remote_eval_obj_id = self.remote_eval_data_collector.async_collect_new_paths.remote(
            pol_state_dict=pol_state_dict,
            episode_nums=self.num_eval_episodes,
        )
        return remote_eval_obj_id