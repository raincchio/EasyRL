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
DOMAINS = ['Humanoid-v4','Ant-v4', 'HalfCheetah-v4', 'Walker2d-v4', 'Swimmer-v4', 'Hopper-v4', 'HumanoidStandup-v4']

# DOMAINS = ['Walker2d-v4', 'Swimmer-v4', 'Hopper-v4', 'HumanoidStandup-v4']
# DOMAINS = ['HumanoidStandup-v4']
path = '/home/xchen/experiments'
# algos = ['td7_mrt_250_abs', 'td7_mrt_plus_bias_500_interval', 'td7_mrt_250_wo_abs_bias_decay_ablation', 'td7_mrt_250_linearR']
algos = ['RRS','RRS_-0.5_0_0.5_mrt_250','RRS_-0.5_0_0.5_mrt_250_0208'] # Todo RRS
# algos = ['TD3','RRS_0_mrt_250','RRS_0_mrt_250_0208'] # Todo Td3
algos = ['TD7','td7_0210'] # Todo Td7
algo_label = {
    'TD7':'TD7',
    'RRS':'RRS',
    'RRS_-0.5_0_0.5_mrt_200':'RRS_200',
    'td7_mrt_250_wo_abs_minus_5_bias_decay':'decay',
    'mrt_old_best_res':'best',
    'td7_mrt_250_wo_abs':'wo_abs',
    'td7_mrt_250_w_abs_plus_bias':'w_abs_plus',
    'td7_mrt_250_linearR':'linearR',
    'td7_mrt_250_wo_abs_bias_decay_ablation':'decay_compare',
    'td7_td7_remove_lap':'remove_lap',
    "td7_mrt_250_wo_abs_plus_bias":'td7_mrt_250_abs',
    'td7_mrt_250':'td7_mrt_250',
    'RRS_0_mrt_250':'RRS_0_mrt_250',
    'TD3':'TD3',
    'RRS_0_mrt_250_fix_target':'RRS_0_mrt_250_fix_target',
    'RRS_-0.5_0_0.5_mrt_250':'RRS_-0.5_0_0.5_mrt_250',
    'td7_mrt_200_0204':'td7_mrt_200_0204',
}

# algos = ['TD7']
def get_result(algo_path, domain, metric):
    res_dict = []
    clip_res = []
    min_len = 1e7
    for seed in range(1,7):
        res_path = os.path.join(algo_path, domain+'_seed_'+str(seed))
        if not os.path.exists(res_path):
            print('not exit file:', res_path)
            continue
        print('load file:', res_path)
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

def smooth_result(result, smoothing_window=10):
    #seed * length  6 * 1000
    result = np.array(result).T
    smoothed = np.zeros_like(result)
    for idx in range(len(smoothed)):
        if idx == 0:
            smoothed[idx] = result[idx]
            continue
        start_idx = max(0, idx - smoothing_window)
        smoothed[idx] = np.mean(result[start_idx:idx], axis=0)
    return smoothed

#todo

# algos = os.listdir(path)
# print('retrieved algos', algos)


COLORS = ['#77AC30', '#A56DB0', "#F0C04A",'#FF66B2', '#DE6C3A', '#2988C7', '#0000FF','#FF66B2']
# COLORS = ["#ccb974", '#c44e52', '#8172b2', '#55a868', '#4c72b0', '#0000FF']
MARKERS = ['o', '*', 's', '^']
LINES = ['-', '--', ':']
metric = "eval_reward"

# Plot line chart

# Plot lines

for idd, domain in enumerate(DOMAINS):
    # max_len = 0
    # max_y_value = -1e6
    # min_y_value = 1e6
    for algo in algos:
        algo_path = os.path.join(path, algo)  # can  get multiple metrics result
        res_ = get_result(algo_path, domain=domain, metric=metric)
        res = smooth_result(res_)
        if len(res)==0:
            # print(idd, domain, algo, 'zero data')
            continue
        mean = np.mean(res, axis=1)
        std = np.std(res, axis=1)

        x_vals = np.arange(len(mean))  # x axis item interval

        color = COLORS[algos.index(algo)]
        marker = MARKERS[algos.index(algo) % 4]
        line = LINES[algos.index(algo)//3]
        marker_num = 8
        makerevery = x_vals[-1] // marker_num
        if algo in algo_label.keys():
            _algo_label = algo_label[algo]
        else:
            _algo_label = algo
        plt.plot(x_vals, mean, label=_algo_label, marker=marker, markevery=makerevery, color=color, linestyle=line)
        plt.fill_between(x_vals, mean - std, mean + std, color=color, alpha=0.3)
        print(idd, domain, algo, mean[-1], std[-1], len(mean))

        # max_len = max(max_len, x_vals[-1])
        # max_y_value = max(max_y_value, np.max(mean+std))
        # min_y_value = min(min_y_value, np.min(mean-std))


    # Plot misc
    plt.ylabel('average episode reward')
    plt.xlabel('million steps')

    # x_tick_interval = max_len//5  # just want five ticks, let it be max_len//5
    plt.xticks([0,200,400,600,800,1000], ['0', '0.2', '0.4', '0.6', '0.8','1'])
    # plt.xlim(0, x_ticks[-1]+1)
    # plt.ylim(np.floor(min_y_value), np.ceil(max_y_value))
    plt.ticklabel_format(style='sci', scilimits=(0, 0), axis='y')

    plt.grid(True, linestyle='-', alpha=0.5)
    lgd = plt.legend(loc='lower right', bbox_to_anchor=(1, 0), ncol=1, fancybox=False, framealpha=1, edgecolor='black', prop={'size': 8})
    lgd.get_frame().set_alpha(None)
    lgd.get_frame().set_facecolor((0, 0, 0, 0))
    plt.tight_layout()

    plt.savefig('{}-{}-evaluation.png'.format(idd,domain), bbox_inches='tight',  dpi=300)
    plt.clf()
