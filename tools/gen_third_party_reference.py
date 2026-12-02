#!/usr/bin/env python3
"""
Genera los datos de referencia de herramientas de terceros que usan los tests de
``tests/validation/test_third_party.py`` (Nivel 2 de docs/VALIDACION.md):

  tests/validation/reference_data/tmm_fresnel.json
      Coeficientes de reflexion de Fresnel calculados con el paquete ``tmm``
      (S. J. Byrnes, metodo de la matriz de transferencia para optica de capas
      delgadas, https://pypi.org/project/tmm/), para una interfaz aire / semiespacio.
  tests/validation/reference_data/pyroomacoustics_images.json
      Posiciones de las fuentes imagen de primer orden calculadas con
      ``pyroomacoustics`` (R. Scheibler et al., simulador de acustica de salas con el
      metodo de las imagenes, https://pypi.org/project/pyroomacoustics/).

Este script NO forma parte del paquete ni de la suite de tests: los tests leen los
JSON ya generados y no necesitan estas herramientas.  NO importa OpenRPS: los datos
son independientes del codigo que validan.

Como regenerar (en un entorno virtual aparte; no anadir nada a pyproject.toml)::

    python3 -m venv /tmp/venv-validacion
    /tmp/venv-validacion/bin/pip install numpy scipy tmm pyroomacoustics
    /tmp/venv-validacion/bin/python tools/gen_third_party_reference.py

Generado originalmente con tmm 0.2.0, pyroomacoustics 0.10.1, numpy 2.5.4, scipy 1.18.1
y Python 3.14.
"""

import argparse
import importlib.metadata
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, os.pardir, "tests", "validation", "reference_data")

# (nombre, eps_r real, conductividad [S/m], frecuencia [Hz])
MEDIA = (
    ("hormigon ITU-R P.2040 a 1 GHz", 5.24, 0.0462, 1e9),
    ("suelo por defecto de OpenRPS a 2.4 GHz", 15.0, 0.005, 2.4e9),
    ("suelo por defecto de OpenRPS a 900 MHz", 15.0, 0.005, 900e6),
    ("dielectrico sin perdidas eps_r = 4", 4.0, 0.0, 1e9),
    ("agua de mar a 300 MHz", 81.0, 5.0, 300e6),
)
INCIDENCE_DEG = (0.0, 5.0, 15.0, 30.0, 45.0, 55.0, 60.0, 63.4349488, 70.0, 75.0, 80.0, 85.0, 88.0, 89.5)


def versions(*packages):
    return {name: importlib.metadata.version(name) for name in packages}


def gen_tmm():
    import tmm
    from scipy.constants import epsilon_0

    cases = []
    for name, eps_r, sigma, f_hz in MEDIA:
        # tmm usa el convenio de la optica, exp(-i omega t): n = n' + i n'', es decir eps = eps' + i eps''.
        # (OpenRPS y la UIT usan exp(+j omega t), eps = eps' - j eps'': los coeficientes son los conjugados.)
        eps_imag = sigma / (2.0 * math.pi * f_hz * epsilon_0)
        n_medium = complex(np.sqrt(complex(eps_r, eps_imag)))
        wavelength = 299792458.0 / f_hz
        rows = []
        for deg in INCIDENCE_DEG:
            theta = math.radians(deg)
            # Pila de dos medios semiinfinitos (aire / medio): la solucion completa de tmm para una interfaz
            r_s = complex(tmm.coh_tmm("s", [1.0, n_medium], [np.inf, np.inf], theta, wavelength)["r"])
            r_p = complex(tmm.coh_tmm("p", [1.0, n_medium], [np.inf, np.inf], theta, wavelength)["r"])
            rows.append({"incidence_deg_from_normal": deg,
                         "r_s": [r_s.real, r_s.imag], "r_p": [r_p.real, r_p.imag]})
        cases.append({"name": name, "eps_r": eps_r, "sigma_s_per_m": sigma, "frequency_hz": f_hz,
                      "n_medium": [n_medium.real, n_medium.imag], "coefficients": rows})
    return {
        "tool": "tmm",
        "tool_function": "tmm.coh_tmm(pol, [1, n], [inf, inf], theta, lambda)['r']",
        "versions": versions("tmm", "numpy", "scipy"),
        "convention": ("Amplitudes de reflexion r_s (TE) y r_p (TM) con dependencia temporal exp(-i omega t): "
                       "conjugar para comparar con el convenio exp(+j omega t) de OpenRPS.  "
                       "Angulo de incidencia medido desde la normal."),
        "cases": cases,
    }


def gen_pyroomacoustics():
    import pyroomacoustics as pra

    # Sala rectangular con una esquina en el origen: suelo z = 0, pared "east" en x = Lx y "north" en y = Ly.
    scenarios = (
        {"room_m": [60.0, 80.0, 40.0], "source": [10.0, 20.0, 25.0],
         "receivers": [[30.0, 50.0, 1.5], [45.0, 10.0, 3.0], [5.0, 70.0, 10.0]]},
        {"room_m": [35.0, 22.0, 50.0], "source": [12.5, 3.0, 8.0],
         "receivers": [[30.0, 20.0, 1.5], [1.0, 1.0, 1.0], [20.0, 11.0, 30.0]]},
    )
    out = []
    for sc in scenarios:
        room = pra.ShoeBox(sc["room_m"], fs=16000, max_order=1, materials=pra.Material(0.0))
        room.add_source(sc["source"])
        room.add_microphone_array(pra.MicrophoneArray(np.array(sc["receivers"]).T, room.fs))
        room.image_source_model()
        source = room.sources[0]
        images = source.images.T                                   # [n_imagenes, 3]
        orders = source.orders
        lx, ly, _ = sc["room_m"]
        sx, sy, sz = sc["source"]
        # Identificar cada imagen de primer orden por el plano respecto al que se refleja
        labelled = {}
        for image, order in zip(images, orders):
            if order != 1:
                continue
            if image[2] < 0.0:
                labelled["floor_z0"] = image
            elif image[0] > lx:
                labelled["wall_x_max"] = image
            elif image[1] > ly:
                labelled["wall_y_max"] = image
        entry = dict(sc)
        entry["images"] = {}
        for label, image in labelled.items():
            distances = [float(np.linalg.norm(np.array(rx) - image)) for rx in sc["receivers"]]
            entry["images"][label] = {"position": [float(v) for v in image], "distance_to_receivers_m": distances}
        entry["visibility_all_true"] = bool(np.all(room.visibility[0]))
        out.append(entry)
    return {
        "tool": "pyroomacoustics",
        "tool_function": "pra.ShoeBox(...).image_source_model(); room.sources[0].images",
        "versions": versions("pyroomacoustics", "numpy"),
        "convention": ("Fuentes imagen de primer orden de una sala rectangular [0, Lx] x [0, Ly] x [0, Lz].  "
                       "'position' es la salida de pyroomacoustics; 'distance_to_receivers_m' es la distancia "
                       "euclidea imagen-receptor calculada en este script a partir de esa posicion."),
        "scenarios": out,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--tool", choices=("tmm", "pyroomacoustics", "all"), default="all")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    jobs = {"tmm": ("tmm_fresnel.json", gen_tmm), "pyroomacoustics": ("pyroomacoustics_images.json", gen_pyroomacoustics)}
    for tool, (filename, generator) in jobs.items():
        if args.tool in (tool, "all"):
            path = os.path.join(args.out_dir, filename)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(generator(), handle, indent=1)
                handle.write("\n")
            print("escrito", os.path.normpath(path))


if __name__ == "__main__":
    main()
