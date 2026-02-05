import os
import sys

def gc(L, n):
    """SymPy + Numba JIT 优化版本 - 自动安装依赖"""
    # 安装 pip（如果没有）
    try:
        import pip
    except ImportError:
        os.system('dnf install -y python3-pip > /dev/null 2>&1')
    
    # 安装必要的依赖
    try:
        import numpy as np
    except ImportError:
        os.system('dnf install -y python3-numpy > /dev/null 2>&1')
        import numpy as np
    
    try:
        import sympy as sp
    except ImportError:
        os.system(f'{sys.executable} -m pip install sympy -q > /dev/null 2>&1')
        import sympy as sp
    
    try:
        import scipy
    except ImportError:
        os.system(f'{sys.executable} -m pip install scipy -q > /dev/null 2>&1')
    
    try:
        from numba import njit
    except ImportError:
        os.system(f'{sys.executable} -m pip install numba -q > /dev/null 2>&1')
        from numba import njit
    
    from sympy import symbols, diff, cse
    import math
    
    # 创建符号变量
    q_syms = sp.symbols(f'q0:{n}', real=True)
    qdot_syms = sp.symbols(f'qdot0:{n}', real=True)
    
    # 创建符号数组代理
    class SymArray:
        def __init__(self, syms):
            self.syms = syms
        def __getitem__(self, i):
            return self.syms[i]
        def __len__(self):
            return len(self.syms)
    
    q_arr = SymArray(q_syms)
    qdot_arr = SymArray(qdot_syms)
    
    # 用 sympy 的数学模块
    class SympyMath:
        sin = sp.sin
        cos = sp.cos
        sum = lambda self, x: sum(x) if hasattr(x, '__iter__') else x
    
    # 计算拉格朗日量 L(q, qdot)
    L_expr = L(q_arr, qdot_arr, SympyMath())
    
    # 计算 F = dL/dq
    F_exprs = [diff(L_expr, q_syms[i]) for i in range(n)]
    
    # 计算 M = d²L/dqdot² (Hessian of L w.r.t. qdot)
    M_exprs = [[diff(diff(L_expr, qdot_syms[i]), qdot_syms[j]) for j in range(n)] for i in range(n)]
    
    # 计算 C = d/dq (dL/dqdot)
    dL_dqdot = [diff(L_expr, qdot_syms[i]) for i in range(n)]
    C_exprs = [[diff(dL_dqdot[i], q_syms[j]) for j in range(n)] for i in range(n)]
    
    # 合并所有表达式进行 CSE 优化
    flat_F = F_exprs
    flat_M = [M_exprs[i][j] for i in range(n) for j in range(n)]
    flat_C = [C_exprs[i][j] for i in range(n) for j in range(n)]
    all_exprs = flat_F + flat_M + flat_C
    
    # Common Subexpression Elimination
    replacements, reduced = cse(all_exprs, optimizations='basic')
    
    # 生成完整的 numba JIT 函数
    code_lines = []
    code_lines.append("@njit(fastmath=True)")
    code_lines.append("def _cal_jit(q, qdot):")
    
    for i in range(n):
        code_lines.append(f"    q{i} = q[{i}]")
    for i in range(n):
        code_lines.append(f"    qdot{i} = qdot[{i}]")
    
    for sym, expr in replacements:
        expr_str = str(expr).replace('sin', 'math.sin').replace('cos', 'math.cos')
        code_lines.append(f"    {sym} = {expr_str}")
    
    code_lines.append(f"    M = np.empty(({n}, {n}), dtype=np.float64)")
    code_lines.append(f"    b = np.empty({n}, dtype=np.float64)")
    
    M_reduced = reduced[n:n+n*n]
    for i in range(n):
        for j in range(n):
            expr_str = str(M_reduced[i*n+j]).replace('sin', 'math.sin').replace('cos', 'math.cos')
            code_lines.append(f"    M[{i}, {j}] = {expr_str}")
    
    F_reduced = reduced[:n]
    C_reduced = reduced[n+n*n:]
    for i in range(n):
        F_str = str(F_reduced[i]).replace('sin', 'math.sin').replace('cos', 'math.cos')
        terms = []
        for j in range(n):
            c_val = C_reduced[i*n+j]
            if c_val != 0:
                c_str = str(c_val).replace('sin', 'math.sin').replace('cos', 'math.cos')
                terms.append(f"({c_str}) * qdot{j}")
        if terms:
            code_lines.append(f"    b[{i}] = ({F_str}) - ({' + '.join(terms)})")
        else:
            code_lines.append(f"    b[{i}] = {F_str}")
    
    code_lines.append("    return np.linalg.solve(M, b)")
    
    code_str = "\n".join(code_lines)
    local_ns = {'np': np, 'math': math, 'njit': njit}
    exec(compile(code_str, '<gc>', 'exec'), local_ns)
    _cal_jit = local_ns['_cal_jit']
    
    # 预编译
    _q = np.zeros(n, dtype=np.float64)
    _qdot = np.zeros(n, dtype=np.float64)
    _cal_jit(_q, _qdot)
    
    def cal(q, qdot, qddot):
        return _cal_jit(q, qdot)
    
    return cal
