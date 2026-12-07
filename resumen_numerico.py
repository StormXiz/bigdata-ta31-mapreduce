"""Patrón Numerical Summarization: media y desviación típica por servidor."""
import math
import random
import statistics

from mapreduce import agrupar, ejecutar

NEUTRO = (0, 0, 0)  # (conteo, suma, suma de cuadrados)


def mapper(registro):
    servidor, ms = registro
    yield servidor, (1, ms, ms * ms)


def sumar(estados):
    total = NEUTRO
    for e in estados:
        total = tuple(a + b for a, b in zip(total, e))
    return total


def combiner(_clave, estados):
    yield sumar(estados)


def reducer(_clave, estados):
    n, s, q = sumar(estados)
    # n*q - s*s se calcula con enteros exactos: no hay cancelación numérica
    return n, s / n, math.sqrt(n * q - s * s) / n


def generar(semilla=42):
    """Latencias sintéticas (ms) en 4 splits de tamaño muy distinto."""
    rng = random.Random(semilla)
    perfiles = [(60_000, 120), (25_000, 180), (12_000, 450), (3_000, 900)]
    return [[(rng.choice(["api", "auth", "db"]), max(1, round(rng.gauss(mu, mu * 0.15))))
             for _ in range(n)] for n, mu in perfiles]


def main():
    print("== Contraejemplo: promediar promedios ==")
    a, b = [10, 20, 30], [100]
    real = statistics.fmean(a + b)
    falso = statistics.fmean([statistics.fmean(a), statistics.fmean(b)])
    print(f"media real = {real}   media de medias = {falso}")
    assert real == 40 and falso == 60

    splits = generar()
    verdad = agrupar(par for s in splits for par in s)
    sin, m_sin = ejecutar(splits, mapper, reducer)
    con, m_con = ejecutar(splits, mapper, reducer, combiner)

    print("\n== Resultado frente a la verdad terreno ==")
    print(f"{'servidor':8} {'n':>6} {'media':>10} {'desv.':>10} {'media de medias':>16}")
    for k, (n, media, desv) in sorted(con.items()):
        medias = [statistics.fmean(v) for v in (agrupar(s)[k] for s in splits)]
        sesgada = statistics.fmean(medias)
        print(f"{k:8} {n:6} {media:10.3f} {desv:10.3f} {sesgada:16.3f}")
        assert n == len(verdad[k])
        assert math.isclose(media, statistics.fmean(verdad[k]), rel_tol=1e-12)
        assert math.isclose(desv, statistics.pstdev(verdad[k]), rel_tol=1e-12)
        assert not math.isclose(sesgada, media, rel_tol=0.01)
    assert sin == con  # el combiner no cambia el resultado

    # Hadoop puede ejecutar el combiner 0, 1 o varias veces
    estados = [e for r in splits[0][:999] for k, e in mapper(r)]
    parciales = [sumar(estados[i:i + 100]) for i in range(0, len(estados), 100)]
    dos_pasadas = sumar([sumar(parciales[:5]), sumar(parciales[5:])])
    assert dos_pasadas == sumar(estados) == sumar(reversed(estados))

    print("\n== Shuffle ==")
    print(f"sin combiner: {m_sin['registros']:>7} registros {m_sin['bytes']:>9} bytes")
    print(f"con combiner: {m_con['registros']:>7} registros {m_con['bytes']:>9} bytes")
    print("\nTodas las aserciones pasaron.")


if __name__ == "__main__":
    main()
