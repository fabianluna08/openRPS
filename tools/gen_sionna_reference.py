#!/usr/bin/env python3
"""
Genera ``tests/validation/reference_data/sionna_rt.json``: resultados de Sionna RT
(NVIDIA, https://nvlabs.github.io/sionna/rt/, trazador de rayos sobre Mitsuba 3 /
Dr.Jit) para tres escenarios sencillos, que ``tests/validation/test_third_party.py``
compara con OpenRPS (Nivel 2 de docs/VALIDACION.md).

    ESTADO: ESTE SCRIPT NO SE HA PODIDO EJECUTAR en la maquina donde se escribio.
    Sionna RT 2.2.0 (mitsuba 3.9.1, drjit 1.5.0) se instala, pero sus binarios
    exigen instrucciones AVX y la CPU disponible (Intel Celeron J6412) no las
    tiene: ``import drjit`` termina con SIGILL ("Illegal instruction").  El script
    esta escrito contra el codigo fuente de sionna-rt 2.2.0, pero puede necesitar
    ajustes la primera vez que se ejecute.  Mientras el JSON no exista, los tests
    correspondientes se omiten (skip) y docs/VALIDACION.md lo dice asi.

No forma parte del paquete ni de la suite de tests, y NO importa OpenRPS: los
datos son independientes del codigo que validan.

Como ejecutarlo (CPU x86-64 con AVX2 o GPU NVIDIA; LLVM instalado para el backend de CPU)::

    python3 -m venv /tmp/venv-sionna
    /tmp/venv-sionna/bin/pip install sionna-rt
    /tmp/venv-sionna/bin/python tools/gen_sionna_reference.py
    python3 -m unittest discover -s tests -p "test_third_party.py" -v

Convenios que el script fija para que la comparacion sea limpia
----------------------------------------------------------------
* Antenas: un solo elemento isotropo de polarizacion vertical en Tx y Rx
  (``PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")``): 0 dBi.
* Potencia: se guardan los coeficientes de trayecto ``a_i`` de Sionna (adimensionales,
  |a_i|^2 = ganancia del trayecto entre antenas isotropas).  Equivalen a
  ``MultipathRay.magnitude`` de OpenRPS con Pt = 0 dBm y 0 dBi, salvo la fase de
  propagacion: Sionna NO la incluye en ``Paths.a`` (su coeficiente en banda base es
  a_i exp(-j 2 pi f tau_i)) y OpenRPS si.
* Materiales: Sionna modela cada superficie como una LAMINA de espesor finito
  (ITU-R P.2040); OpenRPS, como un semiespacio.  Se usa un espesor grande para que
  la reflexion en la cara posterior quede atenuada mas de 100 dB y ambas coincidan.
* Solo trayecto directo y reflexion especular de un rebote: ``max_depth=1``, sin
  refraccion, difraccion ni dispersion difusa.
* Suelo y muro son rectangulos grandes (2 triangulos cada uno) para que el punto de
  reflexion caiga siempre dentro.
"""

import argparse
import json
import math
import os
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, os.pardir, "tests", "validation", "reference_data", "sionna_rt.json")

# ---------------------------------------------------------------------------------------------
# Escenarios (coordenadas en metros; z = altura).  El test los reconstruye en OpenRPS con estos datos.
# ---------------------------------------------------------------------------------------------
SCENARIOS = (
    {
        "name": "free_space",
        "description": "Espacio libre: sin suelo ni muros, solo el trayecto directo",
        "frequency_hz": 2.4e9,
        "tx": [0.0, 0.0, 10.0],
        "rx": [[10.0, 0.0, 10.0], [30.0, 40.0, 1.5], [100.0, 0.0, 10.0], [-60.0, 80.0, 25.0], [3.0, 4.0, 22.0]],
        "ground": None,
        "wall": None,
    },
    {
        "name": "ground_plus_direct",
        "description": "Suelo plano z = 0 (eps_r = 15, sigma = 0.005 S/m): directo + reflejado en el suelo",
        "frequency_hz": 2.4e9,
        "tx": [0.0, 0.0, 25.0],
        "rx": [[20.0, 0.0, 1.5], [45.0, 0.0, 1.5], [60.0, 30.0, 1.5], [102.5, 0.0, 1.5], [150.0, 0.0, 3.0], [200.0, 0.0, 1.5]],
        "ground": {"eps_r": 15.0, "sigma_s_per_m": 0.005, "thickness_m": 100.0, "half_size_m": 1000.0},
        "wall": None,
    },
    {
        "name": "single_wall",
        "description": ("Muro vertical en el plano y = 20 (hormigon ITU-R P.2040 a 1 GHz), sin suelo: directo + "
                        "reflejado en el muro.  Los cuatro primeros receptores estan a la altura del transmisor "
                        "(reflexion TE pura, la que modela OpenRPS); los dos ultimos no (aproximacion documentada)."),
        "frequency_hz": 1e9,
        "tx": [0.0, 0.0, 10.0],
        "rx": [[5.0, 5.0, 10.0], [20.0, 5.0, 10.0], [40.0, 5.0, 10.0], [150.0, 0.0, 10.0], [40.0, 5.0, 1.5], [10.0, 15.0, 1.5]],
        "ground": None,
        "wall": {"p0": [0.0, 20.0, 0.0], "normal": [0.0, -1.0, 0.0], "eps_r": 5.24, "sigma_s_per_m": 0.0462,
                 "thickness_m": 10.0, "half_size_m": 1000.0},
    },
)


def write_ply(path, vertices):
    """Rectangulo como malla PLY ASCII de 4 vertices y 2 triangulos."""
    with open(path, "w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
                     "element face 2\nproperty list uchar int vertex_indices\nend_header\n")
        for v in vertices:
            handle.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        handle.write("3 0 1 2\n3 0 2 3\n")


def rectangle_vertices(center, axis_u, axis_v, half_size):
    """Vertices de un cuadrado de lado 2*half_size centrado en ``center`` y generado por dos ejes unitarios."""
    return [[center[i] + su * half_size * axis_u[i] + sv * half_size * axis_v[i] for i in range(3)]
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def build_scene_files(scenario, directory):
    """Escribe las mallas y el XML de Mitsuba del escenario; devuelve (ruta del XML, nombres de los objetos)."""
    shapes, names = [], []
    if scenario["ground"] is not None:
        half = scenario["ground"]["half_size_m"]
        write_ply(os.path.join(directory, "ground.ply"), rectangle_vertices([0, 0, 0], [1, 0, 0], [0, 1, 0], half))
        shapes.append("ground")
    if scenario["wall"] is not None:
        wall = scenario["wall"]
        n = wall["normal"]
        norm = math.sqrt(sum(c * c for c in n))
        n = [c / norm for c in n]
        if abs(n[2]) > 1e-9:
            raise ValueError("este script solo construye muros verticales")
        axis_u = [-n[1], n[0], 0.0]            # horizontal, contenido en el muro
        axis_v = [0.0, 0.0, 1.0]
        half = wall["half_size_m"]
        write_ply(os.path.join(directory, "wall.ply"), rectangle_vertices(wall["p0"], axis_u, axis_v, half))
        shapes.append("wall")
    xml = ['<scene version="2.1.0">',
           '  <bsdf type="itu-radio-material" id="placeholder">',
           '    <string name="type" value="concrete"/>',
           '    <float name="thickness" value="0.1"/>',
           '  </bsdf>']
    for shape in shapes:
        xml += [f'  <shape type="ply" id="mesh-{shape}">',
                f'    <string name="filename" value="{shape}.ply"/>',
                '    <boolean name="face_normals" value="true"/>',
                '    <ref id="placeholder" name="bsdf"/>',
                '  </shape>']
        names.append(shape)
    xml.append("</scene>")
    xml_path = os.path.join(directory, "scene.xml")
    with open(xml_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(xml) + "\n")
    return xml_path, names


def run_scenario(scenario, rt, mi, np):
    """Ejecuta Sionna RT para un escenario y devuelve los trayectos de cada receptor ordenados por retardo."""
    with tempfile.TemporaryDirectory() as directory:
        xml_path, names = build_scene_files(scenario, directory)
        scene = rt.load_scene(xml_path, merge_shapes=False) if names else rt.load_scene()
        scene.frequency = scenario["frequency_hz"]
        for name in names:
            spec = scenario[name]
            material = rt.RadioMaterial(name=f"mat-{name}", thickness=spec["thickness_m"],
                                        relative_permittivity=spec["eps_r"], conductivity=spec["sigma_s_per_m"],
                                        scattering_coefficient=0.0)
            scene.objects[name].radio_material = material
        scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
        scene.add(rt.Transmitter(name="tx", position=mi.Point3f(*scenario["tx"])))
        for index, position in enumerate(scenario["rx"]):
            scene.add(rt.Receiver(name=f"rx{index}", position=mi.Point3f(*position)))

        solver = rt.PathSolver()
        paths = solver(scene, max_depth=1, samples_per_src=10 ** 6, synthetic_array=False, los=True,
                       specular_reflection=True, diffuse_reflection=False, refraction=False,
                       diffraction=False, seed=1)
        a_real, a_imag = paths.a
        a = np.asarray(a_real.numpy()) + 1j * np.asarray(a_imag.numpy())     # [n_rx, 1, n_tx, 1, n_paths]
        tau = np.asarray(paths.tau.numpy())
        valid = np.asarray(paths.valid.numpy())
        interactions = np.asarray(paths.interactions.numpy())                 # [max_depth, n_rx, 1, n_tx, 1, n_paths]

    receivers = []
    for index, position in enumerate(scenario["rx"]):
        rays = []
        for p in range(a.shape[-1]):
            if not valid[index, 0, 0, 0, p]:
                continue
            kind = "specular" if interactions.shape[0] and interactions[0, index, 0, 0, 0, p] == 1 else "direct"
            rays.append({"type": kind, "tau_s": float(tau[index, 0, 0, 0, p]),
                         "a": [float(a[index, 0, 0, 0, p].real), float(a[index, 0, 0, 0, p].imag)]})
        rays.sort(key=lambda ray: ray["tau_s"])
        receivers.append({"position": position, "paths": rays})
    return receivers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    import importlib.metadata

    import mitsuba as mi
    import numpy as np
    import sionna.rt as rt

    result = {
        "tool": "sionna-rt",
        "versions": {name: importlib.metadata.version(name) for name in ("sionna-rt", "mitsuba", "drjit", "numpy")},
        "mitsuba_variant": mi.variant(),
        "convention": ("a = coeficiente de trayecto de Sionna (Paths.a), SIN la fase de propagacion "
                       "exp(-j 2 pi f tau); |a|^2 = ganancia entre antenas isotropas de polarizacion vertical.  "
                       "Trayectos ordenados por retardo.  Superficies modeladas como laminas gruesas con perdidas."),
        "a_includes_propagation_phase": False,
        "scenarios": [],
    }
    for scenario in SCENARIOS:
        entry = dict(scenario)
        entry["receivers"] = run_scenario(scenario, rt, mi, np)
        del entry["rx"]
        result["scenarios"].append(entry)
        print(f"{scenario['name']}: {sum(len(r['paths']) for r in entry['receivers'])} trayectos")

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
        handle.write("\n")
    print("escrito", os.path.normpath(args.out))


if __name__ == "__main__":
    main()
