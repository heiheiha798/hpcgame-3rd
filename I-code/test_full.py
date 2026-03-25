from code import gc
import numpy as np
import time

def l(q, qdot, usermath):
    t = 0.0
    for i in range(20):
        t = t + (i+1) * qdot[i] * qdot[i]
        if i > 0:
            t = t + qdot[i-1] * qdot[i] * usermath.cos(q[i-1] - q[i])
    v = 0.0
    for i in range(20):
        v = v - (i+1) * usermath.cos(q[i])
    return t - v

n = 20
cal = gc(l, n)

# 模拟题目的时间演化（简化版）
q = np.zeros(n, dtype=np.float64)
qdot = np.zeros(n, dtype=np.float64)
k1 = np.zeros(n, dtype=np.float64)

q[0] = 0.5
qdot[0] = 0.7

dt = 0.02

start = time.time()
for i in range(50000):  # 50000 * 3 = 150000 calls
    cal(q, qdot, k1)
    qdot_ = qdot + 0.5*dt*k1
    q_ = q + 0.5*dt*qdot_
    cal(q_, qdot_, k1)
    qdot_ = qdot + 0.5*dt*k1
    q_ = q + 0.5*dt*qdot_
    cal(q_, qdot_, k1)
    qdot_ = qdot + dt*k1
    q = q + 0.5*dt*(qdot_ + qdot)
    qdot = qdot_

elapsed = time.time() - start
print(f'Time evolution: {elapsed:.2f}s, Score: {100/elapsed:.1f}')
