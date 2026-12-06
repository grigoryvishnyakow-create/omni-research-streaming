# src/core.py
import math
import numpy as np

# --- Из Лабы 6: Бюджет задержки (TTFA) ---
def ttfa_ms(t_chunk, t_enc, t_prefill, n, t_step, t_dec, t_net):
    """Суммарная задержка до первого пакета звука."""
    return t_chunk + t_enc + t_prefill + n * t_step + t_dec + t_net

# --- Из Лабы 6: Ёмкость GPU ---
def rtf(t_compute, t_audio):
    """Real-Time Factor (должен быть < 1)."""
    return t_compute / t_audio

def max_realtime_streams(t_frame, t_base, t_stream):
    """Сколько потоков выдержит GPU."""
    return math.floor((t_frame - t_base) / t_stream)

def simulate_underruns(n_streams, t_frame, t_base, t_stream, prebuffer_frames, n_frames=200, jitter=0.0, seed=0):
    """Симуляция 'заиканий' (underruns) при перегрузке."""
    import random
    random.seed(seed)
    budget = 0.0
    underruns = 0
    for _ in range(n_frames):
        budget += t_frame + random.uniform(-jitter, jitter)
        compute = t_base + n_streams * t_stream
        if compute > budget:
            underruns += 1
        else:
            budget -= compute
    return underruns

# --- Из Лабы 2: Блочное внимание (Стриминг) ---
def block_mask(n, block, left_blocks=1):
    ids = np.arange(n)
    blk = ids // block
    m = (blk[:, None] >= blk[None, :]) & (blk[:, None] - blk[None, :] <= left_blocks)
    same = blk[:, None] == blk[None, :]
    m &= (~same) | (ids[:, None] >= ids[None, :])
    return m

def masked_attention(q, k, v, mask):
    d = q.shape[-1]
    scores = q @ k.T / np.sqrt(d)
    scores = np.where(mask, scores, -np.inf)
    scores -= scores.max(axis=-1, keepdims=True)
    w = np.exp(scores); w /= w.sum(axis=-1, keepdims=True)
    return w @ v

def streaming_blockwise(q, k, v, block, left_blocks=1):
    n = q.shape[0]
    out = np.zeros_like(q)
    for b0 in range(0, n, block):
        b1 = min(b0 + block, n)
        lo = max(0, b0 - left_blocks * block)
        qb, kb, vb = q[b0:b1], k[lo:b1], v[lo:b1]
        m = block_mask(b1 - lo, block, left_blocks)
        m = m[-(b1 - b0):, :]
        out[b0:b1] = masked_attention(qb, kb, vb, m)
    return out

# --- Из Лабы 3: MoE / Разреженность ---
def moe_cost_estimate(n_total_experts, k_active_experts, t_step_per_expert):
    """Оценка времени шага для MoE против плотной модели."""
    return k_active_experts * t_step_per_expert

def dense_cost_estimate(n_total_experts, t_step_per_expert):
    """Оценка времени шага для плотной модели."""
    return n_total_experts * t_step_per_expert

# --- Цена обработки тишины ---
def simulate_dialogue_latency(vad_hangover_ms, network_ms, think_ms):
    """ Симуляция времени реакции агента
        vad_hangover_ms: задержка VAD (мс)
        network_ms: задержка сети (мс)
        think_ms: время размышления агента (мс)
    """
    # В дуплексной модели, агент может начать говорить сразу после окончания речи пользователя, поэтому задержка минимальны. Возьмем ее значение за 20 мс.
    duplex_vad = 20

    classical_total = vad_hangover_ms + network_ms + think_ms
    duplex_total = duplex_vad + network_ms + think_ms

    return classical_total, duplex_total