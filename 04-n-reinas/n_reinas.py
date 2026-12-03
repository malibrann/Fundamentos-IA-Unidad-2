"""N reinas: colocar N reinas en un tablero de N x N sin que ninguna quede en jaque.

Búsqueda con backtracking: se coloca una reina por fila y se poda cualquier
columna o diagonal ya ocupada.

Uso:
    python n_reinas.py        # 8 reinas
    python n_reinas.py 7      # 7 reinas
"""
import sys


def resolver(n, todas=False):
    """Devuelve una lista de soluciones; cada solución es reinas[fila] = columna."""
    soluciones, reinas = [], []
    cols, diag1, diag2 = set(), set(), set()  # columnas, diagonales (f-c) y antidiagonales (f+c)

    def colocar(fila):
        if fila == n:
            soluciones.append(reinas.copy())
            return not todas  # True = detenerse en la primera solución
        for c in range(n):
            if c in cols or fila - c in diag1 or fila + c in diag2:
                continue  # esta casilla está en jaque
            reinas.append(c); cols.add(c); diag1.add(fila - c); diag2.add(fila + c)
            if colocar(fila + 1):
                return True
            reinas.pop(); cols.remove(c); diag1.remove(fila - c); diag2.remove(fila + c)
        return False

    colocar(0)
    return soluciones


def es_valida(reinas):
    n = len(reinas)
    return all(reinas[i] != reinas[j] and abs(reinas[i] - reinas[j]) != j - i
               for i in range(n) for j in range(i + 1, n))


def tablero(reinas):
    return "\n".join(" ".join("♛" if c == col else "·" for c in range(len(reinas))) for col in reinas)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # el símbolo ♛ falla en consolas cp1252
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    sol = resolver(n)
    if not sol:
        print(f"No hay solución para {n} reinas.")
    else:
        print(f"Solución para {n} reinas (columna por fila): {sol[0]}\n")
        print(tablero(sol[0]))
        print(f"\nTotal de soluciones para {n} reinas: {len(resolver(n, todas=True))}")
