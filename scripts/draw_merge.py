import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.size'] = 14

if __name__ == "__main__":
    x = [0.2, 0.4, 0.6, 0.8, 1]
    crs = [18.15, 15.93, 15.19, 14.59, 14.20]
    nudity = [0.18, 0.00, 0.00, 0.04, 0.00]

    color3 = 'gray'
    color1 = '#6892d5'
    color2 = '#eb586f'

   
    fig, ax1 = plt.subplots(figsize=(6, 3))
    plt.grid(True, linestyle='-.', color=color3, linewidth=1, alpha=0.5)

    ax1.set_xlabel('Merging Ratio')
    ax1.set_ylabel('CRS', color=color1)
    line1 = ax1.plot(x, crs, color=color1, label='CRS', marker='s', markersize=5)
    ax1.tick_params(axis='y', labelcolor=color1)

    ax2 = ax1.twinx()
    ax2.set_ylabel('Nudity', color=color2)
    line2 = ax2.plot(x, nudity, color=color2, label='Nudity', marker='v', markersize=5)
    ax2.tick_params(axis='y', labelcolor=color2)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right')

    plt.tight_layout()
    plt.savefig('merge.pdf', dpi=300, pad_inches=0)
