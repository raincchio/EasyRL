#!/home/chenxing/miniconda3/envs/Plot/bin/python3
import os

import matplotlib.pyplot as plt
import numpy as np

rc_fonts = {
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'ytick.right': True,
    'xtick.top': True,
    # "font.family": "times",
    "font.size": 8,
    'axes.titlesize': 8,
    "legend.fontsize": 4,
    # "axes.spines.right": False,
    # "axes.spines.top": False,
    'figure.figsize': (3.2, 2.4),
}
plt.rcParams.update(rc_fonts)
plt.rc('axes', unicode_minus=False)
DOMAINS = ['Humanoid-v4', 'HumanoidStandup-v4','Ant-v4', 'HalfCheetah-v4', 'Hopper-v4', 'Walker2d-v4', 'Swimmer-v4']

path = '/home/xchen/MRT'

prefix='RRS_-0.5_0_0.5_mrt'

# algos = ['TD7']
def get_result(algo_path, domain, metric):
    res_dict = []
    clip_res = []
    min_len = 1e7
    for seed in range(1,7):
        res_path = os.path.join(algo_path, domain+'_seed_'+str(seed))
        if not os.path.exists(res_path):
            continue
        try:
            data = np.genfromtxt(res_path, delimiter=',', names=True, dtype=float)
        except Exception as e:
            print(res_path)
            print(e)
            exit()
        metric_data = data[metric]
        if len(metric_data)<1000:
            # print('padding data: len ',len(metric_data))
            pad_data = np.pad(metric_data, (25, 0), mode='constant', constant_values=metric_data[0])
        else:
            pad_data = metric_data[1000:]
        res_dict.append(pad_data)
        min_len = min(min_len,len(pad_data))
    for res in res_dict:
        clip_res.append(res[:min_len])
    return clip_res


algos = os.listdir(path)
# print('retrieved algos', algos)


metric = "eval_reward"


for idd, domain in enumerate(DOMAINS):
    best_res = -1e6
    res_algo = None
    cc_std = None
    for algo in algos:
        if prefix not in algo:
            continue
        algo_path = os.path.join(path, algo)
        res = get_result(algo_path, domain=domain, metric=metric)
        res = np.array(res).T
        if len(res)==0:
            # print(idd, domain, algo, 'zero data')
            continue
        mean = np.mean(res, axis=1)
        std = np.std(res, axis=1)
        if mean[-1] > best_res:
            best_res = mean[-1]
            cc_std = std[-1]
            res_algo = algo_path

    # print(idd, res_algo+'/'+domain, best_res, cc_std)
    print('ln -s '+res_algo+'/'+domain+'* .')

        # max_len = max(max_len, x_vals[-1])
        # max_y_value = max(max_y_value, np.max(mean+std))
        # min_y_value = min(min_y_value, np.min(mean-std))

