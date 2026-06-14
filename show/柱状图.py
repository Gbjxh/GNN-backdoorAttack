import matplotlib.pyplot as plt
import numpy as np

# 方法名称
dataset = "twitter"

# --------------1--------------
methods = ["INF", "ER", "SW","PA"]

# --------------2--------------
# methods = ["MUTAG", "twitter", "bitcoin"]

# 指标值
# --------------1--------------
clean_acc = [0.639,0.639,0.639,0.639]
backdoor_acc = [0.617,0.592,0.600,0.608]
ASR = [0.766,0.743,0.723,0.745]

# --------------2--------------
# ESP = [0.09,0.03,0.07]
# ER = [0.17,0.05,0.13]
# SW = [0.15,0.04,0.10]
# PA = [0.11,0.03,0.08]

# 设置柱状图参数
x = np.arange(len(methods))  # x轴的位置
width = 0.15  # 每根柱子的宽度

# 画图
fig, ax = plt.subplots()
# --------------1--------------
ax.bar(x - 1.5*width, clean_acc, width, label='clean_acc', color="#0FE0E7",hatch='//')
ax.bar(x - 0.5*width, backdoor_acc, width, label='backdoor_acc', color="#F591F6")
ax.bar(x + 0.5*width, ASR, width, label='ASR', color="#F8F522",hatch='--')

# --------------2--------------
# ax.bar(x - 1.5 * width, ESP, width, label='ESP', color="#E91E63")
# ax.bar(x - 0.5 * width, ER, width, label='ER', color="#F8F522",hatch='++')
# ax.bar(x + 0.5 * width, PA, width, label='PA', color="#0FE0E7",hatch='--')
# ax.bar(x + 1.5 * width, SW, width, label='SW', color="#0FE789",hatch='//')
# ax.bar(x + 2.5 * width, Dynamic_trigger, width, label='Dynamic_trigger', color="#F591F6")


# 设置标签和标题
# ax.set_ylabel('Accuracy', fontdict={'size': 25})
ax.set_title(f"{dataset}", fontdict={'size': 30}, pad=10)
ax.set_xticks(x)
ax.set_xticklabels(methods, fontdict={'size': 15})
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

# 显示图形
plt.legend(loc='upper right')
plt.ylim(0.5, 1.0)
plt.rcParams['font.sans-serif'] = 'Times New Roman'
plt.tight_layout()
plt.savefig(f"{dataset}.pdf")
plt.show()
