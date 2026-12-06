import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import matplotlib.pyplot as plt
from src.core import ttfa_ms

# Задержки каскада (по данным слайдов: ASR 500мс, LLM 1000мс, TTS 500мс)
t_asr = 500
t_llm = 1000
t_tts = 500
cascade_total = t_asr + t_llm + t_tts

# Задержки Omni (бюджет из ЛР)
omni_total = ttfa_ms(t_chunk=80, t_enc=20, t_prefill=60, n=1, t_step=1.25, t_dec=10, t_net=30)

models = ['Cascade\n(ASR→LLM→TTS)', 'Native Omni\n(Qwen/GPT-4o)']
times = [cascade_total, omni_total]
colors = ['#ef4444', '#10b981']

plt.figure(figsize=(6, 4))
bars = plt.bar(models, times, color=colors)
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 50, f'{yval:.0f} ms', ha='center', va='bottom', fontweight='bold')

plt.ylabel('Задержка первого звука (TTFA), мс')
plt.title('Эксперимент 1: Каскад против Нативной Omni-модели')
plt.grid(axis='y', alpha=0.3)

os.makedirs('reports', exist_ok=True)
plt.savefig('reports/exp1_cascade_vs_omni.png', bbox_inches='tight')
print(f"Каскад: {cascade_total} мс, Omni: {omni_total} мс. Ускорение: в {cascade_total/omni_total:.1f} раз.")
print("График сохранен в reports/exp1_cascade_vs_omni.png")