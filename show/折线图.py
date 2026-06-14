import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

dataset = ""


# =========触发器的节点数量对asr和acc的影响=========
# ASR = [0.783, 0.791, 0.798, 0.803, 0.809]
# ACC = [0.623, 0.615, 0.614, 0.602, 0.597]
# x = np.arange(3, 8)
# plt.plot(x, ASR, markersize=15, lw=2.0, color="#F94325", marker=".", markerfacecolor='#F94325', label='ASR')
# plt.plot(x, ACC, markersize=10, lw=2.0, color="#2B8EF4", marker="s", markerfacecolor='#2B8EF4', label='ACC')
# plt.xlabel('trigger_size', fontdict={'size': 25}, fontproperties='Microsoft YaHei', fontsize=20)  # x轴标签
# plt.ylabel('', fontdict={'size': 25}, fontproperties='Microsoft YaHei', fontsize=15)  # y轴标签
# plt.ylim(0.5, 1)


# =========扰动强度大小对ASR的影响=========
MUTAG = [0.776,0.792,  0.806, 0.815,0.818]
twitter = [0.783, 0.789, 0.792, 0.795,0.800]
bitcoin = [0.853, 0.864, 0.869, 0.872,0.877]

x = np.arange(0.05, 0.3,0.05)
plt.plot(x, MUTAG, markersize=15, lw=2.0, color="#F94325", marker="*", markerfacecolor='#F94325', label='MUTAG')
plt.plot(x, bitcoin, markersize=10, lw=2.0, color="#F1972D", marker="s", markerfacecolor='#F1972D', label='Bitcoin')
plt.plot(x, twitter, markersize=15, lw=2.0, color="#2B8EF4", marker='.', markerfacecolor='#2B8EF4', label='Twitter')
plt.xlabel('frac', fontdict={'size': 25}, fontproperties='Microsoft YaHei', fontsize=20)  # x轴标签
plt.ylabel('ASR', fontdict={'size': 25}, fontproperties='Microsoft YaHei', fontsize=15)  # y轴标签
plt.ylim(0.5, 1)


plt.title(f"{dataset}", fontdict={'size': 25}, pad=10)  # 图表标题
plt.grid(True, alpha=1.0)
plt.legend(loc='lower right')
plt.rcParams['font.sans-serif'] = 'Times New Roman'
plt.tight_layout()
plt.savefig(f"{dataset}.pdf")
plt.show()  # 显示图形
