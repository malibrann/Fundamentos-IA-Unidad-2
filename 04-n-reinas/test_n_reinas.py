from n_reinas import resolver, es_valida

# Número conocido de soluciones del problema de N reinas (OEIS A000170)
CONOCIDOS = {1: 1, 2: 0, 3: 0, 4: 2, 5: 10, 6: 4, 7: 40, 8: 92}

for n, total in CONOCIDOS.items():
    todas = resolver(n, todas=True)
    assert len(todas) == total, (n, len(todas))
    assert all(es_valida(s) for s in todas)
print("ok")
