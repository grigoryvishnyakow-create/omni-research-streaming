import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import matplotlib.pyplot as plt
import numpy as np
from src.core import ttfa_ms

# Бюджет (n=1 токен до первого пакета)
stages = ['Чанк\n(Аудио)', 'Энкодер', 'Prefill', 'Шаг (1 токен)', 'Кодек', 'Сеть']
values = [80, 20, 60, 1.25, 10, 30]

# Симуляция: что если Prefill ускорить через кэш (например, с 60 до 10 мс)
values_cached = [80, 20, 10, 1.25, 10, 30]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Waterfall Chart (Падение бюджета)
cumulative = np.cumsum([0] + values)
ax1.bar(stages, values, bottom=cumulative[:-1], color='#3b82f6', alpha=0.8)
ax1.set_ylabel('Время, мс')
ax1.set_title(f'Стандартный бюджет TTFA = {sum(values):.1f} мс')
for i, v in enumerate(values):
    ax1.text(i, cumulative[i] + v/2, f'+{v}', ha='center', va='center', color='white', fontweight='bold')

# Сравнение с кэшем
x = np.arange(len(stages))
width = 0.35
ax2.bar(x - width/2, values, width, label='Без кэша', color='#ef4444')
ax2.bar(x + width/2, values_cached, width, label='С Prefix Cache', color='#10b981')
ax2.set_xticks(x)
ax2.set_xticklabels(stages)
ax2.set_ylabel('Время, мс')
ax2.set_title(f'Ускорение через кэш: {sum(values):.1f} мс → {sum(values_cached):.1f} мс')
ax2.legend()

plt.tight_layout()
os.makedirs('reports', exist_ok=True)
plt.savefig('reports/exp2_ttfa_sensitivity.png', bbox_inches='tight')
print(f"Стандарт: {sum(values):.1f} мс. С кэшем: {sum(values_cached):.1f} мс.")
print("График сохранен в reports/exp2_ttfa_sensitivity.png")