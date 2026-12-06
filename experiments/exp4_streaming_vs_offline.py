import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
import numpy as np
import matplotlib.pyplot as plt
from src.core import block_mask, masked_attention, streaming_blockwise

np.random.seed(42)
d = 64
n = 128
q, k, v = (np.random.randn(n, d) for _ in range(3))

# Офлайн (видит весь контекст сразу)
mask = block_mask(n, block=1, left_blocks=n) # Полный causal
offline_out = masked_attention(q, k, v, mask)

# Стриминг (блоками по 16, видит только текущий и 1 прошлый блок)
streamed_out = streaming_blockwise(q, k, v, block=16, left_blocks=1)

# Проверка совпадения (стриминг vs офлайн под той же маской)
mask_stream = block_mask(n, block=16, left_blocks=1)
offline_stream_equiv = masked_attention(q, k, v, mask_stream)
match = np.allclose(streamed_out, offline_stream_equiv, atol=1e-6)

print(f"Совпадение стриминга и офлайна (под той же маской): {match}")

# Визуализация масок
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
ax1.imshow(mask, cmap='Blues', aspect='auto')
ax1.set_title('Офлайн (полный Causal)')
ax1.set_xlabel('Ключи (прошлое)')
ax1.set_ylabel('Запросы (настоящее)')

ax2.imshow(mask_stream, cmap='Blues', aspect='auto')
ax2.set_title('Стриминг (блоки по 16)')
ax2.set_xlabel('Ключи (прошлое)')

plt.tight_layout()
os.makedirs('reports', exist_ok=True)
plt.savefig('reports/exp4_streaming_vs_offline.png', bbox_inches='tight')
print("График сохранен в reports/exp4_streaming_vs_offline.png")