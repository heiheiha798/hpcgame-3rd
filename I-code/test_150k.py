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
print('Building...')
start = time.time()
cal = gc(l, n)
print(f'Build time: {time.time() - start:.2f}s')

q = np.random.rand(n)
qdot = np.random.rand(n)
qddot = np.zeros(n)
cal(q, qdot, qddot)
print(f'qddot[0]: {qddot[0]}')

start = time.time()
for _ in range(150000):
    cal(q, qdot, qddot)
elapsed = time.time() - start
print(f'150k calls: {elapsed:.2f}s, Score: {100/elapsed:.1f}')
