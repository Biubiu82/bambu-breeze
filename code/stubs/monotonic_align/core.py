# CPU stand-in for monotonic_align's Cython maximum_path_c, for local smoke tests only.
# values[b, t_text, t_mel]; each mel frame goes to one token, tokens in order, every token >= 1 frame.
import numpy as np
def maximum_path_c(paths, values, t_ts, t_ss):
    for b in range(paths.shape[0]):
        T, F = int(t_ts[b]), int(t_ss[b]); a = values[b, :T, :F].astype(np.float64)
        Q = np.full((T, F), -1e18); Q[0, 0] = a[0, 0]
        for j in range(1, F):
            Q[:, j] = np.maximum(Q[:, j - 1], np.concatenate([[-1e18], Q[:-1, j - 1]])) + a[:, j]
        i = T - 1
        for j in range(F - 1, -1, -1):
            paths[b, i, j] = 1
            if i > 0 and j > 0 and Q[i - 1, j - 1] >= Q[i, j - 1]: i -= 1
