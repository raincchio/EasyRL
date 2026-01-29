#!/home/chenxing/miniconda3/envs/Plot/bin/python3
import os

import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ['Humanoid-v4', 'HumanoidStandup-v4','Ant-v4', 'HalfCheetah-v4', 'Hopper-v4', 'Swimmer-v4']

path = '/home/xchen/MRT'

algos = ['TD7','TD7_MRT','RRS','RRS_MRT','TD3','TD3_MRT']
algo_label = {
    'TD7':'TD7',
    'RRS':'RRS',
    'TD7_MRT':'TD7+MRT',
    'RRS_MRT':'RRS+MRT',
    'TD3':'TD3',
    'TD3_MRT':'TD3+MRT',
}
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


metric = "eval_reward"

def sci(num):
    return round(num, 2)

print('{} & 0.2M & 0.4M & 0.6M & 0.8M & 1M \\\\'.format('timesteps(M)'))

for idd, domain in enumerate(DOMAINS):

    print('\\midrule')
    first = True
    for algo in algos:
        algo_path = os.path.join(path, algo)
        res = get_result(algo_path, domain=domain, metric=metric)
        res = np.array(res).T
        if len(res)==0:
            continue
        mean = np.mean(res, axis=1)
        std = np.std(res, axis=1)
        if first:
            print('\multirow{6}{*}{(A)}'+'& {} & {} $\pm$ {} & {} $\pm$ {} & {} $\pm$ {} & {} $\pm$ {} & {} $\pm$ {} \\\\'.format(
                algo_label[algo],
                sci(mean[200]), sci(std[200]),
                sci(mean[400]), sci(std[400]),
                sci(mean[600]), sci(std[600]),
                sci(mean[800]), sci(std[800]),
                sci(mean[-1]), sci(std[-1]),
                )
                  )
            first=False
        else:
            print('& {} & {} $\pm$ {} & {} $\pm$ {} & {} $\pm$ {} & {} $\pm$ {} & {} $\pm$ {} \\\\'.format(algo_label[algo],
                                                                             sci(mean[200]), sci(std[200]),
                                                                              sci(mean[400]), sci(std[400]),
                                                                              sci(mean[600]), sci(std[600]),
                                                                              sci(mean[800]), sci(std[800]),
                                                                              sci(mean[-1]), sci(std[-1]),
                                                                              )
              )
    print('\\midrule')
    # print(idd, res_algo+'/'+domain, best_res, cc_std)
    # print('ln -s '+res_algo+'/'+domain+'* .')

        # max_len = max(max_len, x_vals[-1])
        # max_y_value = max(max_y_value, np.max(mean+std))
        # min_y_value = min(min_y_value, np.min(mean-std))

