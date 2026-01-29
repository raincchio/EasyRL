#!/home/chenxing/miniconda3/envs/Plot/bin/python3

import numpy as np
import os

DOMAINS = ['Humanoid-v4','Ant-v4', 'HalfCheetah-v4', 'Walker2d-v4', 'Swimmer-v4', 'Hopper-v4', 'Reacher-v4', 'HumanoidStandup-v4']
# DOMAINS = ['Ant-v4']

path_prefixs = [
                # './',
    "/home/xchen/Experiments/mrt_old_best_res/",
#     "/home/xchen/Experiments/TD7_mrt/mrt/",
# "/home/xchen/Experiments/TD7_mrt/mrt-a-b/",
# "/home/xchen/Experiments/TD7_mrt/mrt-a/",
# "/home/xchen/Experiments/TD7_mrt/mrt-b/"
]

for path_prefix in path_prefixs:
    for domain in DOMAINS:
        for seed in range(1, 7):
            path = path_prefix+'mrt_'+domain+'_'+str(seed)+'.npy'
            if os.path.exists(path):
                # data = np.genfromtxt(path, delimiter=',', names=True, dtype=float)
                # data = np.array(data.tolist())
                data = np.load(path)
                format_data = data.mean(-1)
                format_data = format_data[25:]
                save_path = os.path.join(path_prefix, domain+'_seed_'+str(seed))
                # os.makedirs(save_path,exist_ok=True)
                np.savetxt(save_path, format_data, delimiter=',', header='eval_reward')
                # os.remove("demofile.txt")


print('finish!')