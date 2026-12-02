"""
Validacion de OpenRPS contra referencias externas (ver docs/VALIDACION.md).

Tres niveles de evidencia, uno por grupo de modulos:

  Nivel 1 -- soluciones analiticas y valores publicados (ITU-R, COST 231, libros de
             texto), reimplementados aqui a partir de la fuente, no del codigo:
             test_free_space, test_fresnel, test_two_ray, test_image_method,
             test_hata, test_channel_metrics.
  Nivel 2 -- herramientas de terceros.  Sus resultados estan guardados en
             ``reference_data/*.json`` (generados con ``tools/gen_*_reference.py``),
             de modo que los tests no necesitan ni internet ni esas herramientas:
             test_third_party.
  Nivel 3 -- consistencia interna entre modos de OpenRPS (NO es validacion externa):
             test_internal_consistency.

Todo se ejecuta con la suite normal (``python3 -m unittest discover -s tests``) y
solo depende de numpy.

Informe numerico: cada comprobacion registra su diferencia maxima con ``record``.
Si la variable de entorno ``OPENRPS_VALIDATION_REPORT`` apunta a un fichero, al
terminar la suite se escribe ahi un JSON con todas las diferencias medidas (es la
fuente de la tabla de docs/VALIDACION.md)::

    OPENRPS_VALIDATION_REPORT=/tmp/validacion.json python3 -m unittest discover -s tests
"""

import atexit
import json
import os

_RESULTS = {}


def record(check: str, value: float, unit: str, tolerance, reference: str) -> float:
    """
    Guarda la diferencia maxima medida en una comprobacion (y la devuelve).
    check: identificador unico; value: diferencia medida; tolerance: limite que
    aplica el test (None si el valor solo se registra, sin limite); reference:
    fuente contra la que se compara.
    """
    _RESULTS[check] = {"max_difference": float(value), "unit": unit,
                       "tolerance": None if tolerance is None else float(tolerance), "reference": reference}
    return float(value)


def _write_report():
    path = os.environ.get("OPENRPS_VALIDATION_REPORT")
    if path and _RESULTS:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(dict(sorted(_RESULTS.items())), handle, indent=2, ensure_ascii=False)
            handle.write("\n")


atexit.register(_write_report)
