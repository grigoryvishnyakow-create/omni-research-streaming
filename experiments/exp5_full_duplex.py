import sys, os 
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import matplotlib.pyplot as plt
from src.core import simulate_dialogue_latency

# Параметры эксперимента
vad_hangovers = [0, 200, 300, 500, 800]  # мс
network = 30  # мс
think = 50  # мс

classical_times = []
duplex_times = []

for v in vad_hangovers:
    c, d = simulate_dialogue_latency(v, network, think)
    classical_times.append(c)
    duplex_times.append(d)

# Визуализация результатов
plt.figure(figsize=(7, 5))
plt.plot(vad_hangovers, classical_times, '-ro', label='Классический диалог-Каскад (VAD по тишине)')
plt.plot(vad_hangovers, duplex_times, 'go--', label='Full Duplex')

plt.xlabel('Длительность паузы (hangover), мс')
plt.ylabel('Задержка начала ответа, мс')
plt.title('Эксперимент 5: Цена ожидания тишины в диалоге')
plt.legend()
plt.grid(True, alpha=0.3)

os.makedirs('reports', exist_ok=True)
plt.savefig('reports/exp5_full_duplex.png', bbox_inches='tight')
print("График сохранен в reports/exp5_full_duplex.png")
print(f"При стандартном hangover 500 мс: каскад {classical_times[3]} мс, дуплекс {duplex_times[3]} мс. Ускорение: в {classical_times[3]/duplex_times[3]:.1f} раз.")