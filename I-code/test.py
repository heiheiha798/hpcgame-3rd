import numpy as np
import matplotlib.pyplot
import time
from code import gc

def check(a, b):
    """使用 numpy 的测试函数"""
    def l(q, qdot, usermath=np):
        t = 0.0
        t = t + qdot[0] * qdot[0]
        t = t + qdot[1] * qdot[1] + qdot[0] * qdot[0] + qdot[0] * qdot[1] * 2.0 * usermath.cos(q[0] - q[1])
        v = -2 * usermath.cos(q[0]) - usermath.cos(q[1])
        return t - v

    n = 2
    cal = gc(l, n)

    q = np.zeros(n, dtype=np.float64)
    qdot = np.zeros(n, dtype=np.float64)

    q[0] = a
    qdot[0] = b

    dt = 0.02
    recn = 100

    r = np.zeros((recn, n), dtype=np.float64)

    for i in range(recn):
        for j in range(10):
            k1 = cal(q, qdot, None)

            qdot_ = qdot + 0.5 * dt * k1
            q_ = q + 0.5 * dt * qdot_
            k1 = cal(q_, qdot_, None)

            qdot_ = qdot + 0.5 * dt * k1
            q_ = q + 0.5 * dt * qdot_
            k1 = cal(q_, qdot_, None)

            qdot_ = qdot + dt * k1
            q = q + 0.5 * dt * (qdot_ + qdot)
            qdot = qdot_

        r[i] = q

    return r

# 预热
print("预热...")
_ = check(0, 0.7)

print("\n=== 运行测试 ===\n")
start = time.time()
yl = check(0, 0.7)
elapsed = time.time() - start
print(f"耗时: {elapsed:.4f} 秒")

matplotlib.pyplot.plot(yl)
matplotlib.pyplot.savefig("result.png")
print("\n图像已保存到 result.png")
