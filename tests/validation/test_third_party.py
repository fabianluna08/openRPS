"""
Nivel 2 -- OpenRPS contra herramientas de terceros.

Los tests NO ejecutan esas herramientas: leen sus resultados de
``reference_data/*.json``, generados una vez con ``tools/gen_third_party_reference.py``
y ``tools/gen_sionna_reference.py`` (scripts que no importan OpenRPS).

Que hay y que no hay
--------------------
* ``tmm`` 0.2.0 (S. J. Byrnes; matriz de transferencia para optica de capas): los
  coeficientes de Fresnel de una interfaz aire/medio.  Valida
  ``fresnel_reflection_coefficient`` y la reflexion en muros con ``eps_r``.
* ``pyroomacoustics`` 0.10.1 (R. Scheibler et al.; acustica de salas por el metodo de
  las imagenes): posiciones de las fuentes imagen.  Valida SOLO la geometria del
  metodo de imagenes de OpenRPS (longitudes de camino, retardos y direcciones de
  llegada del rayo de suelo y de los rayos de muro); no dice nada de potencias de RF.
* Sionna RT (trazador de rayos de radio): NO se pudo ejecutar donde se preparo esta
  validacion (sus binarios exigen AVX; ver docs/VALIDACION.md).  Si alguien genera
  ``reference_data/sionna_rt.json`` con ``tools/gen_sionna_reference.py``, la clase
  ``SionnaRtComparison`` lo compara; mientras no exista, esos tests se omiten.
  Las tolerancias de esa clase son provisionales: nunca se han contrastado con datos reales.
"""

import cmath
import json
import math
import os
import unittest

import numpy as np

from open_rps import PlanarReflector, RayTracer, Transmitter, fresnel_reflection_coefficient

from . import record

C_SI = 299792458.0
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_data")
SIONNA_JSON = os.environ.get("OPENRPS_SIONNA_REFERENCE", os.path.join(DATA_DIR, "sionna_rt.json"))


def load(name):
    with open(os.path.join(DATA_DIR, name), encoding="utf-8") as handle:
        return json.load(handle)


def direction(phi_deg, theta_deg):
    phi, theta = math.radians(phi_deg), math.radians(theta_deg)
    return np.array([math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), math.sin(theta)])


class FresnelAgainstTmm(unittest.TestCase):
    """
    tmm trabaja con exp(-i omega t) (indice n' + i n''); OpenRPS con exp(+j omega t): se compara con el
    conjugado.  r_s <-> 'horizontal' (TE) y r_p <-> 'vertical' (TM), mismo convenio de signo en los dos.
    Tolerancia 1e-9: ambos evaluan las mismas ecuaciones en doble precision; la unica diferencia de
    entrada es eps0 (scipy/CODATA 2018 frente al valor de OpenRPS, 6e-10 relativo).
    """
    def setUp(self):
        self.data = load("tmm_fresnel.json")

    def test_reflection_coefficients(self):
        self.assertEqual(self.data["tool"], "tmm")
        worst, n_points = 0.0, 0
        for case in self.data["cases"]:
            for row in case["coefficients"]:
                psi = math.radians(90.0 - row["incidence_deg_from_normal"])
                for key, polarization in (("r_s", "horizontal"), ("r_p", "vertical")):
                    reference = complex(*row[key]).conjugate()
                    ours = fresnel_reflection_coefficient(psi, case["frequency_hz"], case["eps_r"],
                                                          case["sigma_s_per_m"], polarization)
                    worst = max(worst, abs(ours - reference))
                    n_points += 1
        self.assertGreaterEqual(n_points, 100)
        record("third_party_tmm_fresnel", worst, "|dGamma|", 1e-9, "tmm 0.2.0 (coh_tmm), %d puntos" % n_points)
        self.assertLess(worst, 1e-9)

    def test_wall_ray_of_the_tracer_against_tmm(self):
        """Rayo de muro (TE) del trazador con el hormigon de la UIT a 1 GHz, en los angulos de incidencia del JSON."""
        case = next(c for c in self.data["cases"] if c["eps_r"] == 5.24)
        f_hz = case["frequency_hz"]
        wavelength = C_SI / f_hz
        tracer = RayTracer()
        tracer.add_reflector(PlanarReflector(p0=[0.0, 20.0, 0.0], normal=[0.0, -1.0, 0.0],
                                             eps_r=case["eps_r"], sigma=case["sigma_s_per_m"]))
        tx = Transmitter(tx_id=0, x=0.0, y=0.0, z=10.0, tx_power_dbm=0.0, frequency_hz=f_hz, antenna_gain_dbi=0.0)
        worst = 0.0
        for row in case["coefficients"]:
            theta = math.radians(row["incidence_deg_from_normal"])
            if theta > math.radians(89.0):
                continue
            x = 35.0 * math.tan(theta)                          # imagen del Tx en y = 40, Rx en y = 5
            ray = tracer.trace_paths(tx, (x, 5.0, 10.0)).rays[2]
            d_image = math.hypot(x, 35.0)
            free_space = wavelength / (4.0 * math.pi * d_image) * cmath.exp(-2j * math.pi * d_image / wavelength)
            worst = max(worst, abs(ray.magnitude / free_space - complex(*row["r_s"]).conjugate()))
        record("third_party_tmm_wall_ray", worst, "|dGamma|", 1e-9, "tmm 0.2.0 (coh_tmm), polarizacion s")
        self.assertLess(worst, 1e-9)


class ImageGeometryAgainstPyroomacoustics(unittest.TestCase):
    """
    Sala rectangular de pyroomacoustics: suelo z = 0, pared x = Lx y pared y = Ly.  En OpenRPS: el suelo
    del trazador y dos ``PlanarReflector``.  Se comparan las longitudes de camino (retardo x c) con la
    distancia imagen-receptor y la direccion de llegada con la direccion receptor -> imagen.
    Solo geometria: tolerancia 1e-9 m (doble precision en las dos herramientas).
    """
    def setUp(self):
        self.data = load("pyroomacoustics_images.json")

    def test_path_lengths_and_arrival_directions(self):
        self.assertEqual(self.data["tool"], "pyroomacoustics")
        worst_len, worst_dir, n_rays = 0.0, 0.0, 0
        for scenario in self.data["scenarios"]:
            lx, ly, _ = scenario["room_m"]
            tracer = RayTracer()
            tracer.add_reflector(PlanarReflector(p0=[lx, 0.0, 0.0], normal=[-1.0, 0.0, 0.0]))       # rayo 2
            tracer.add_reflector(PlanarReflector(p0=[0.0, ly, 0.0], normal=[0.0, -1.0, 0.0]))       # rayo 3
            sx, sy, sz = scenario["source"]
            tx = Transmitter(tx_id=0, x=sx, y=sy, z=sz, frequency_hz=2.4e9)
            points = np.array(scenario["receivers"])
            field = tracer.trace_points(tx, points)
            for ray_index, label in ((1, "floor_z0"), (2, "wall_x_max"), (3, "wall_y_max")):
                image = scenario["images"][label]
                for r, rx in enumerate(scenario["receivers"]):
                    expected = image["distance_to_receivers_m"][r]
                    ray = tracer.trace_paths(tx, rx).rays[ray_index]
                    worst_len = max(worst_len, abs(ray.tau_ns * 1e-9 * C_SI - expected),
                                    abs(field.tau_ns[ray_index, r] * 1e-9 * C_SI - expected))
                    to_image = np.array(image["position"]) - np.array(rx)
                    to_image /= np.linalg.norm(to_image)
                    worst_dir = max(worst_dir, np.abs(direction(ray.rx_phi_deg, ray.rx_theta_deg) - to_image).max())
                    n_rays += 1
        self.assertGreaterEqual(n_rays, 18)
        record("third_party_pyroomacoustics_path_length", worst_len, "m", 1e-9,
               "pyroomacoustics 0.10.1 (image_source_model), %d rayos" % n_rays)
        record("third_party_pyroomacoustics_arrival_direction", worst_dir, "componente del vector unitario", 1e-9,
               "pyroomacoustics 0.10.1 (image_source_model)")
        self.assertLess(worst_len, 1e-9)
        self.assertLess(worst_dir, 1e-9)


@unittest.skipUnless(os.path.exists(SIONNA_JSON),
                     "sin datos de Sionna RT: no se pudo ejecutar (CPU sin AVX); ver docs/VALIDACION.md "
                     "y tools/gen_sionna_reference.py")
class SionnaRtComparison(unittest.TestCase):
    """
    Potencia y retardo por trayecto, y suma coherente, contra Sionna RT.  Sionna calcula en precision
    simple (errores relativos ~1e-6): tolerancias de 0.01 dB en |a| y 1e-5 relativo en el retardo
    para los casos en que los dos modelos son teoricamente identicos (directo, suelo, muro con Tx y
    Rx a la misma altura).  Con alturas distintas OpenRPS aproxima la reflexion del muro por TE pura:
    la diferencia solo se registra (limite laxo de 2 dB).
    TOLERANCIAS PROVISIONALES: esta clase no se ha ejecutado nunca con datos reales de Sionna.
    """
    @classmethod
    def setUpClass(cls):
        with open(SIONNA_JSON, encoding="utf-8") as handle:
            cls.data = json.load(handle)

    def _compare(self, scenario):
        f_hz = scenario["frequency_hz"]
        ground, wall = scenario["ground"], scenario["wall"]
        tracer = RayTracer(ground_eps_r=ground["eps_r"], ground_sigma=ground["sigma_s_per_m"]) if ground else RayTracer()
        if wall:
            tracer.add_reflector(PlanarReflector(p0=wall["p0"], normal=wall["normal"],
                                                 eps_r=wall["eps_r"], sigma=wall["sigma_s_per_m"]))
        tx_xyz = scenario["tx"]
        tx = Transmitter(tx_id=0, x=tx_xyz[0], y=tx_xyz[1], z=tx_xyz[2], tx_power_dbm=0.0,
                         frequency_hz=f_hz, antenna_gain_dbi=0.0)
        worst = {"amp_db": 0.0, "tau_rel": 0.0, "coherent_db": 0.0, "approx_db": 0.0}
        for receiver in scenario["receivers"]:
            rx = receiver["position"]
            rays = tracer.trace_paths(tx, rx).rays
            ours = [rays[0]]                                    # el directo existe siempre
            if ground:
                ours.append(rays[1])
            if wall:
                ours.append(rays[2])
            theirs = receiver["paths"]
            self.assertEqual(len(theirs), len(ours), f"numero de trayectos distinto en {scenario['name']} {rx}")
            ours.sort(key=lambda ray: ray.tau_ns)
            exact = not (wall and abs(rx[2] - tx_xyz[2]) > 1e-9)
            their_sum, our_sum, incoherent = 0j, 0j, 0.0
            for mine, path in zip(ours, theirs):
                a = complex(*path["a"])
                if not self.data.get("a_includes_propagation_phase", False):
                    a *= cmath.exp(-2j * math.pi * f_hz * path["tau_s"])
                diff_db = abs(20.0 * math.log10(abs(mine.magnitude) / abs(a)))
                worst["tau_rel"] = max(worst["tau_rel"], abs(mine.tau_ns * 1e-9 - path["tau_s"]) / path["tau_s"])
                if exact or path["type"] == "direct":
                    worst["amp_db"] = max(worst["amp_db"], diff_db)
                else:
                    worst["approx_db"] = max(worst["approx_db"], diff_db)
                their_sum += a
                our_sum += mine.magnitude
                incoherent += abs(a) ** 2
            if exact and len(theirs) > 1 and abs(their_sum) ** 2 > 0.1 * incoherent:      # fuera de los nulos
                worst["coherent_db"] = max(worst["coherent_db"], abs(20.0 * math.log10(abs(our_sum) / abs(their_sum))))
        return worst

    def test_scenarios(self):
        for scenario in self.data["scenarios"]:
            with self.subTest(scenario=scenario["name"]):
                worst = self._compare(scenario)
                source = "Sionna RT %s, escenario %s" % (self.data["versions"].get("sionna-rt", "?"), scenario["name"])
                record("third_party_sionna_%s_amplitude" % scenario["name"], worst["amp_db"], "dB", 0.01, source)
                record("third_party_sionna_%s_delay" % scenario["name"], worst["tau_rel"], "relativa", 1e-5, source)
                self.assertLess(worst["amp_db"], 0.01)
                self.assertLess(worst["tau_rel"], 1e-5)
                if scenario["ground"] or scenario["wall"]:
                    record("third_party_sionna_%s_coherent" % scenario["name"], worst["coherent_db"], "dB", 0.05, source)
                    self.assertLess(worst["coherent_db"], 0.05)
                if scenario["wall"]:
                    record("third_party_sionna_%s_te_approximation" % scenario["name"], worst["approx_db"], "dB", 2.0,
                           source + " (Rx a distinta altura: aproximacion TE de OpenRPS)")
                    self.assertLess(worst["approx_db"], 2.0)


if __name__ == "__main__":
    unittest.main()
