import matplotlib.pyplot as plt
import numpy as np

# ===================== 你的真实数据 =====================
datasets = {
    "MUTAG": {
        'FAD': [0.788, 0.781, 0.776],
        'INF': [0.788, 0.782, 0.778]
    },
    "bitcoin": {
        'FAD': [0.719, 0.713, 0.853],
        'INF': [0.719, 0.714, 0.857]
    },
    "twitter": {
        'FAD': [0.639, 0.623, 0.783],
        'INF': [0.639, 0.617, 0.753]
    }
}

# ===================== 固定样式（和大图完全一致） =====================
colors = ['#3377dd', '#ffcc22', '#ee3333']
metric_names = ['Clean Accuracy', 'Backdoor Acc', 'ASR']
bar_width = 0.1  # 柱子宽度
x = np.array([0, 0.5])  # X轴间距缩小一半

# 统一配色句柄（用于图例）
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]

# ===================== 循环生成 3 张独立小图 =====================
for name, data in datasets.items():
    fig, ax = plt.subplots(figsize=(5, 4), dpi=300)  # 小图尺寸

    # 柱子位置
    pos_clean = x - bar_width
    pos_backdoor = x
    pos_asr = x + bar_width

    # 绘图
    ax.bar(pos_clean, [data['FAD'][0], data['INF'][0]], width=bar_width, color=colors[0])
    ax.bar(pos_backdoor, [data['FAD'][1], data['INF'][1]], width=bar_width, color=colors[1])
    ax.bar(pos_asr, [data['FAD'][2], data['INF'][2]], width=bar_width, color=colors[2])

    # 样式
    ax.set_title(name, fontsize=12, pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(['FAD', 'INF'], fontsize=10)
    ax.set_ylim(0.58, 0.90)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # 图例
    ax.legend(handles, metric_names, loc='upper right', fontsize=8)

    # 保存高清图
    plt.tight_layout()
    plt.savefig(f"{name}.png", dpi=300, bbox_inches='tight')
    plt.close()

print("✅ 3张独立小图已生成：MUTAG.png / Bitcoin.png / Twitter.png")
