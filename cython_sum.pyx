def sum_squares(double[:] values):
    cdef Py_ssize_t i
    cdef double total = 0
    for i in range(values.shape[0]):
        total += values[i] * values[i]
    return total
