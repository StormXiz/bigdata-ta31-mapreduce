"""Motor MapReduce mínimo en memoria, con shuffle escrito a disco.

Reproduce las fases Map -> Combine -> Partition -> Shuffle -> Reduce para
poder medir cuántos registros y bytes cruzan la barrera del shuffle.
"""
import pickle
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path


def agrupar(pares):
    grupos = defaultdict(list)
    for clave, valor in pares:
        grupos[clave].append(valor)
    return grupos


def ejecutar(splits, mapper, reducer, combiner=None, n_reducers=2):
    """Devuelve (resultado, métricas del shuffle)."""
    registros = bytes_disco = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, split in enumerate(splits):
            salida = [par for registro in split for par in mapper(registro)]
            if combiner:
                salida = [(k, v) for k, vs in agrupar(salida).items()
                          for v in combiner(k, vs)]
            cubetas = defaultdict(list)
            for clave, valor in salida:
                # crc32 es estable entre ejecuciones; hash() de Python no lo es
                cubetas[zlib.crc32(clave.encode()) % n_reducers].append((clave, valor))
            for r, pares in cubetas.items():
                datos = pickle.dumps(pares)
                Path(tmp, f"map{i}-red{r}.bin").write_bytes(datos)
                registros += len(pares)
                bytes_disco += len(datos)

        resultado = {}
        for r in range(n_reducers):
            pares = []
            for archivo in sorted(Path(tmp).glob(f"*-red{r}.bin")):
                pares += pickle.loads(archivo.read_bytes())
            grupos = agrupar(pares)
            for clave in sorted(grupos):
                resultado[clave] = reducer(clave, grupos[clave])
    return resultado, {"registros": registros, "bytes": bytes_disco}
