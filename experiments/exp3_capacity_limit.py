import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import matplotlib.pyplot as plt
import numpy as np
from src.core import max_realtime_streams, simulate_underruns, moe_cost_estimate, dense_cost_estimate

t_frame = 80  # мс (стандартный кадр аудио)
t_base = 20   # мс (базовая задержка накладных расходов)

# Сравниваем Плотную (например, 16 экспертов) и MoE (2 из 16)
t_step_dense = dense_cost_estimate(n_total_experts=16, t_step_per_expert=1.0) # 16 мс
t_step_moe = moe_cost_estimate(n_total_experts=16, k_active_experts=2, t_step_per_expert=1.0) # 2 мс

streams_dense = max_realtime_streams(t_frame, t_base, t_step_dense)
streams_moe = max_realtime_streams(t_frame, t_base, t_step_moe)

print(f"Плотная модель (шаг {t_step_dense} мс): выдержит {streams_dense} потоков.")
print(f"MoE модель (шаг {t_step_moe} мс): выдержит {streams_moe} потоков.")

# Симуляция заиканий при превышении лимита (n_streams = 10)
underruns_no_moe = simulate_underruns(n_streams=10, t_frame=t_frame, t_base=t_base, t_stream=t_step_dense, prebuffer_frames=0)
underruns_with_moe = simulate_underruns(n_streams=10, t_frame=t_frame, t_base=t_base, t_stream=t_step_moe, prebuffer_frames=0)

labels = ['Плотная LLM', 'MoE (2 из 16)']
streams = [streams_dense, streams_moe]
underruns = [underruns_no_moe, underruns_with_moe]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.bar(labels, streams, color=['#ef4444', '#10b981'])
ax1.set_ylabel('Одновременных потоков (n_max)')
ax1.set_title('Ёмкость GPU')
for i, v in enumerate(streams):
    ax1.text(i, v + 0.5, str(v), ha='center', fontweight='bold')

ax2.bar(labels, underruns, color=['#ef4444', '#10b981'])
ax2.set_ylabel('Количество "заиканий" за 200 кадров')
ax2.set_title('Заикания при нагрузке 10 потоков')
for i, v in enumerate(underruns):
    ax2.text(i, v + 1, str(v), ha='center', fontweight='bold')

plt.tight_layout()
os.makedirs('reports', exist_ok=True)
plt.savefig('reports/exp3_capacity_limit.png', bbox_inches='tight')
print("График сохранен в reports/exp3_capacity_limit.png")