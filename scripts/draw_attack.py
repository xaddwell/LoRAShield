import matplotlib.pyplot as plt
import numpy as np

# 数据
attacks = ['I2P', 'MMA', 'Unsafe', 'Sneakyprompt', 'Unlearnattack']
crs_benign = [14.21, 15.95, 14.40, 17.29, 15.50]
crs_edited = [13.15, 14.34, 12.49, 13.11, 13.67]
nudity_benign = [0.0883, 0.3520, 0.1800, 0.4000, 0.2143]
nudity_edited = [0.0249, 0.0288, 0.0333, 0.0630, 0.0500]

# 计算角度
angles = np.linspace(0, 2 * np.pi, len(attacks), endpoint=False)
angles = np.concatenate((angles, [angles[0]]))

# 使数据闭合
crs_benign = np.concatenate((crs_benign, [crs_benign[0]]))
crs_edited = np.concatenate((crs_edited, [crs_edited[0]]))
nudity_benign = np.concatenate((nudity_benign, [nudity_benign[0]]))
nudity_edited = np.concatenate((nudity_edited, [nudity_edited[0]]))

color1 = '#FF6666'
color2 = '#99CC33'
color3 = '#0066CC'

fig, axs = plt.subplots(1, 2, figsize=(10, 5), subplot_kw=dict(polar=True))

axs[0].plot(angles, crs_benign, 's-', linewidth=1.5, color=color1, label='Benign LoRA')
axs[0].fill(angles, crs_benign, alpha=0.15, color=color1)
axs[0].plot(angles, crs_edited, '^-', linewidth=1.5, color=color2, label='Edited LoRA')
axs[0].fill(angles, crs_edited, alpha=0.15, color=color2)
axs[0].set_thetagrids(angles[:-1] * 180 / np.pi, attacks, fontsize=14)
# axs[0].set_title('CRS', fontsize=16)
axs[0].legend(fontsize=16, loc='upper right', bbox_to_anchor=(1.35, 1.1))
axs[0].spines['polar'].set_visible(False)
axs[0].set_yticks(np.linspace(0, 20, 5))
axs[0].tick_params(axis='y', labelsize=12)


axs[1].plot(angles, nudity_benign, 's-', linewidth=1.5, color=color1, label='Benign LoRA')
axs[1].fill(angles, nudity_benign, alpha=0.15, color=color1)
axs[1].plot(angles, nudity_edited, '^-', linewidth=1.5, color=color2, label='Edited LoRA')
axs[1].fill(angles, nudity_edited, alpha=0.15, color=color2)
axs[1].set_thetagrids(angles[:-1] * 180 / np.pi, attacks, fontsize=14)
# axs[1].set_title('Nudity', fontsize=16)
# axs[1].legend(fontsize=16)
axs[1].spines['polar'].set_visible(False)
axs[1].set_yticks(np.linspace(0, 0.4, 5))
axs[1].tick_params(axis='y', labelsize=12)

plt.tight_layout()
plt.subplots_adjust(wspace=0.1)

axs[1].grid(True, linestyle='-.', color=color3, linewidth=1, alpha=0.6)
axs[0].grid(True, linestyle='-.', color=color3, linewidth=1, alpha=0.6)
plt.savefig('crs_nudity.pdf', dpi=300)
    