import subprocess
try:
    import numpy as np
except ImportError:
    subprocess.run(['dnf', 'install', '-y', 'python3-pip', 'python3-numpy'], 
                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import numpy as np
import time
from code import gc

def L_test(q, qdot, usermath=np):
    T = 0.5 * usermath.sum(qdot ** 2) if hasattr(qdot, '__iter__') else 0.5 * sum([x**2 for x in qdot])
    V = 0.5 * usermath.sum(q ** 2) if hasattr(q, '__iter__') else 0.5 * sum([x**2 for x in q])
    for i in range(len(q) - 1):
        V += 0.1 * usermath.cos(q[i] - q[i+1])
    return T - V

n = 20
print(f'=== 测试 n={n}, 150000次调用 (numba) ===')
print('构建函数...')
start_gc = time.time()
cal = gc(L_test, n)
gc_time = time.time() - start_gc
print(f'构建耗时: {gc_time:.2f}s')

q = np.random.randn(n).astype(np.float64)
qdot = np.random.randn(n).astype(np.float64) * 0.1

print('开始计算...')
start = time.time()
for i in range(150000):
    qddot = cal(q, qdot, None)
    if i < 149999:
        q = q + qdot * 0.01
        qdot = qdot + qddot * 0.01

total = time.time() - start
print(f'150000次耗时: {total:.2f}s')
print(f'预估得分: {100/total:.1f}')
