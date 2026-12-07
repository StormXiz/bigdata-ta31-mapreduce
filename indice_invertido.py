"""Patrón Inverted Index: término -> lista de postings (documento, frecuencia)."""
import re
from collections import Counter

from mapreduce import ejecutar

DOCUMENTOS = {
    "d1": "Hadoop guarda los datos en HDFS y procesa los datos con MapReduce",
    "d2": "MapReduce divide el trabajo en tareas map y tareas reduce",
    "d3": "Spark mantiene los datos en memoria y reconstruye particiones con el linaje",
    "d4": "El combiner reduce el tráfico del shuffle antes de enviar datos por la red",
    "d5": "HDFS replica cada bloque en varios nodos del clúster",
    "d6": "Spark SQL consulta datos con un optimizador sobre Spark",
}


def tokenizar(texto):
    return re.findall(r"[a-záéíóúüñ0-9]+", texto.lower())


def mapper(registro):
    doc, texto = registro
    for termino in tokenizar(texto):
        yield termino, (doc, 1)


def unir(postings):
    frecuencias = Counter()
    for doc, tf in postings:
        frecuencias[doc] += tf
    return sorted(frecuencias.items())


def combiner(_termino, postings):
    yield from unir(postings)


def reducer(_termino, postings):
    return unir(postings)


def buscar(indice, consulta):
    """Documentos que contienen todos los términos, ordenados por frecuencia."""
    listas = [dict(indice.get(t, [])) for t in tokenizar(consulta)]
    if not listas:
        return []
    comunes = set.intersection(*(set(lista) for lista in listas))
    return sorted(comunes, key=lambda d: (-sum(lista[d] for lista in listas), d))


def main():
    items = list(DOCUMENTOS.items())
    splits = [items[0:2], items[2:4], items[4:6]]
    indice, m_con = ejecutar(splits, mapper, reducer, combiner)
    sin, m_sin = ejecutar(splits, mapper, reducer)

    # Verdad terreno: recorrido directo de los documentos, sin MapReduce
    vocabulario = {t for texto in DOCUMENTOS.values() for t in tokenizar(texto)}
    verdad = {t: [(d, tokenizar(x).count(t)) for d, x in items if t in tokenizar(x)]
              for t in vocabulario}
    assert indice == verdad == sin
    total = sum(len(tokenizar(x)) for x in DOCUMENTOS.values())
    assert sum(tf for p in indice.values() for _, tf in p) == total

    print(f"documentos: {len(DOCUMENTOS)}  tokens: {total}  términos: {len(indice)}")
    for termino in ["datos", "spark", "hdfs", "mapreduce"]:
        print(f"{termino:10} -> {indice[termino]}")
    for consulta in ["datos spark", "hdfs", "datos mapreduce", "blockchain"]:
        print(f"buscar({consulta!r}) = {buscar(indice, consulta)}")
    assert buscar(indice, "datos spark") == ["d6", "d3"]
    assert buscar(indice, "blockchain") == []

    print(f"shuffle sin combiner: {m_sin['registros']} registros, {m_sin['bytes']} bytes")
    print(f"shuffle con combiner: {m_con['registros']} registros, {m_con['bytes']} bytes")
    print("\nTodas las aserciones pasaron.")


if __name__ == "__main__":
    main()
