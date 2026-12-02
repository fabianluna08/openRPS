"""
Nivel 1 -- Geometria del metodo de imagenes y perdida de penetracion.

Referencias (soluciones cerradas, no un texto concreto)
--------------------------------------------------------
* Triangulos pitagoricos resueltos a mano: (5, 12, 13), (9, 12, 15) y (6, 8, 10).
* Principio de Fermat: el camino reflejado es el de longitud minima entre los que
  tocan el plano.  Se busca ese minimo por fuerza bruta (sin imagenes) y se compara.
* Ley de la reflexion: el rayo incidente, el reflejado y la normal son coplanarios y
  el angulo de incidencia es igual al de reflexion, r = i - 2 (i . n) n.
* Friis con un coeficiente de reflexion constante rho: |a| = rho lambda / (4 pi d_imagen).
* Perdida de penetracion L dB: la potencia del rayo se multiplica por 10^(-L/10) exactamente.

Nada de esto usa formulas del codigo: las distancias, angulos y puntos de impacto
esperados estan escritos a mano o salen de la minimizacion.
"""

import math
import unittest

import numpy as np

from open_rps import PlanarReflector, RayTracer, Transmitter

from . import record

C_SI = 299792458.0


def direction(phi_deg: float, theta_deg: float) -> np.ndarray:
    """Vector unitario de un azimut y una elevacion (convenio de OpenRPS: 0 = +x, 90 = +y; elevacion > 0 hacia arriba)."""
    phi, theta = math.radians(phi_deg), math.radians(theta_deg)
    return np.array([math.cos(theta) * math.cos(phi), math.cos(theta) * math.sin(phi), math.sin(theta)])


def plane_hit(origin, unit_dir, p0, normal) -> np.ndarray:
    """Punto donde la semirrecta origin + t unit_dir corta el plano (p0, normal)."""
    t = np.dot(np.asarray(p0) - origin, normal) / np.dot(unit_dir, normal)
    return origin + t * unit_dir


def fermat_minimum(tx, rx, p0, normal, span=500.0, iterations=45):
    """
    Minimo de |tx - P| + |P - rx| con P en el plano, por refinamiento sucesivo de una
    rejilla de 41 x 41 puntos (la funcion es convexa).  Devuelve (longitud, P).
    """
    normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    helper = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(normal, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    center = np.asarray(p0, dtype=float)
    steps = np.linspace(-1.0, 1.0, 41)
    for _ in range(iterations):
        u, v = np.meshgrid(steps * span, steps * span, indexing="ij")
        pts = center + u[..., None] * e1 + v[..., None] * e2
        length = np.linalg.norm(pts - tx, axis=-1) + np.linalg.norm(pts - rx, axis=-1)
        i, j = np.unravel_index(np.argmin(length), length.shape)
        center = pts[i, j]
        span *= 0.25
    return float(length[i, j]), center


class GroundReflectionClosedForm(unittest.TestCase):
    """Tx a 7 m, Rx a 2 m, 12 m de separacion horizontal: directo = 13 m (5-12-13), reflejado = 15 m (9-12-15)."""

    def setUp(self):
        self.tx = Transmitter(tx_id=0, x=0.0, y=0.0, z=7.0, tx_power_dbm=0.0, frequency_hz=1e9, antenna_gain_dbi=0.0)
        self.rx = (12.0, 0.0, 2.0)
        self.tracer = RayTracer()

    def test_lengths_delays_and_angles(self):
        direct, ground = self.tracer.trace_paths(self.tx, self.rx).rays
        worst_len = max(abs(direct.tau_ns * 1e-9 * C_SI - 13.0), abs(ground.tau_ns * 1e-9 * C_SI - 15.0))
        record("image_ground_lengths", worst_len, "m", 1e-9, "triangulos (5,12,13) y (9,12,15)")
        self.assertLess(worst_len, 1e-9)
        self.assertAlmostEqual(direct.tau_ns, 43.3633324, places=6)      # 13 m / c
        self.assertAlmostEqual(ground.tau_ns, 50.0346143, places=6)      # 15 m / c
        # Directo: baja 5 m en 12 m; suelo: sale hacia la imagen del Rx (baja 9 m en 12 m) y llega desde abajo
        expected = {
            "direct": (0.0, -math.degrees(math.atan2(5.0, 12.0)), 180.0, math.degrees(math.atan2(5.0, 12.0))),
            "ground": (0.0, -math.degrees(math.atan2(9.0, 12.0)), 180.0, -math.degrees(math.atan2(9.0, 12.0))),
        }
        worst_angle = 0.0
        for ray, key in ((direct, "direct"), (ground, "ground")):
            got = (ray.tx_phi_deg, ray.tx_theta_deg, ray.rx_phi_deg, ray.rx_theta_deg)
            worst_angle = max(worst_angle, max(abs(g - e) for g, e in zip(got, expected[key])))
        record("image_ground_angles", worst_angle, "grados", 1e-9, "atan(5/12) = 22.62, atan(9/12) = 36.87 grados")
        self.assertLess(worst_angle, 1e-9)
        self.assertAlmostEqual(ground.tx_theta_deg, -36.8698976, places=6)

    def test_bounce_point_and_equal_angles(self):
        ground = self.tracer.trace_paths(self.tx, self.rx).rays[1]
        tx_p, rx_p = np.array([0.0, 0.0, 7.0]), np.array(self.rx)
        up = np.array([0.0, 0.0, 1.0])
        hit_from_tx = plane_hit(tx_p, direction(ground.tx_phi_deg, ground.tx_theta_deg), np.zeros(3), up)
        hit_from_rx = plane_hit(rx_p, direction(ground.rx_phi_deg, ground.rx_theta_deg), np.zeros(3), up)
        expected = np.array([12.0 * 7.0 / 9.0, 0.0, 0.0])           # x = d ht / (ht + hr) = 9.333 m
        worst = max(np.abs(hit_from_tx - expected).max(), np.abs(hit_from_rx - expected).max())
        record("image_ground_bounce_point", worst, "m", 1e-9, "x = d ht / (ht + hr)")
        self.assertLess(worst, 1e-9)
        # Angulo rasante igual a los dos lados: atan(7 / 9.333) = atan(2 / 2.667) = 36.87 grados
        self.assertAlmostEqual(math.degrees(math.atan2(7.0, expected[0])), 36.8698976, places=6)
        self.assertAlmostEqual(math.degrees(math.atan2(2.0, 12.0 - expected[0])), 36.8698976, places=6)


class WallReflectionClosedForm(unittest.TestCase):
    """Muro x = 3, Tx en el origen y Rx en (0, 8), misma altura: imagen en (6, 0), camino 10 m (6-8-10), impacto en (3, 4)."""
    F_HZ = 1e9

    def setUp(self):
        self.tracer = RayTracer()
        self.tracer.add_reflector(PlanarReflector(p0=[3.0, 0.0, 0.0], normal=[-1.0, 0.0, 0.0], reflectivity=0.5))
        self.tx = Transmitter(tx_id=0, x=0.0, y=0.0, z=5.0, tx_power_dbm=0.0, frequency_hz=self.F_HZ, antenna_gain_dbi=0.0)
        self.wall_ray = self.tracer.trace_paths(self.tx, (0.0, 8.0, 5.0)).rays[2]

    def test_length_delay_angles_and_hit_point(self):
        ray = self.wall_ray
        self.assertAlmostEqual(ray.tau_ns * 1e-9 * C_SI, 10.0, places=9)
        self.assertAlmostEqual(ray.tau_ns, 33.3564095, places=6)                  # 10 m / c
        incidence = math.degrees(math.atan2(4.0, 3.0))                            # 53.13 grados desde la normal
        got = (ray.tx_phi_deg, ray.tx_theta_deg, ray.rx_phi_deg, ray.rx_theta_deg)
        worst_angle = max(abs(g - e) for g, e in zip(got, (incidence, 0.0, -incidence, 0.0)))
        hit = plane_hit(np.array([0.0, 0.0, 5.0]), direction(ray.tx_phi_deg, ray.tx_theta_deg),
                        np.array([3.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]))
        worst_hit = np.abs(hit - np.array([3.0, 4.0, 5.0])).max()
        record("image_wall_closed_form_angles", worst_angle, "grados", 1e-9, "triangulo (6,8,10): incidencia = reflexion = 53.13 grados")
        record("image_wall_closed_form_hit", worst_hit, "m", 1e-9, "impacto en (3, 4)")
        self.assertLess(worst_angle, 1e-9)
        self.assertLess(worst_hit, 1e-9)

    def test_amplitude_and_phase_by_hand(self):
        """|a| = rho lambda / (4 pi 10 m) con rho = 0.5 (6.02 dB bajo el espacio libre de 10 m); fase -k d + 180 grados."""
        wavelength = C_SI / self.F_HZ
        expected_power_db = 20.0 * math.log10(wavelength / (4.0 * math.pi * 10.0)) + 20.0 * math.log10(0.5)
        got_power_db = 10.0 * math.log10(self.wall_ray.power_linear)
        record("image_wall_amplitude", abs(got_power_db - expected_power_db), "dB", 1e-9, "Friis + rho = 0.5 a mano")
        self.assertAlmostEqual(got_power_db, expected_power_db, places=9)
        self.assertAlmostEqual(got_power_db, -52.4478 - 6.0206, delta=1e-3)      # FSPL(10 m, 1 GHz) = 52.45 dB
        expected_phase = (-2.0 * math.pi * 10.0 / wavelength + math.pi) % (2.0 * math.pi)
        got_phase = math.atan2(self.wall_ray.magnitude.imag, self.wall_ray.magnitude.real) % (2.0 * math.pi)
        self.assertAlmostEqual(math.remainder(got_phase - expected_phase, 2.0 * math.pi), 0.0, places=9)


class FermatPrinciple(unittest.TestCase):
    """Muros oblicuos y geometria 3D arbitraria: el camino de OpenRPS debe ser el minimo de Fermat."""
    CASES = (  # Tx, Rx, punto del muro, normal del muro
        ((0.0, 0.0, 25.0), (60.0, 35.0, 1.5), (0.0, 50.0, 0.0), (0.0, -1.0, 0.0)),
        ((0.0, 0.0, 25.0), (-40.0, 10.0, 1.5), (30.0, 0.0, 0.0), (-1.0, -1.0, 0.0)),
        ((10.0, -5.0, 8.0), (80.0, 20.0, 3.0), (0.0, 70.0, 0.0), (0.3, -1.0, 0.2)),
        ((-20.0, 15.0, 30.0), (25.0, -30.0, 12.0), (50.0, 50.0, 0.0), (-1.0, -0.4, 0.1)),
        ((5.0, 5.0, 2.0), (6.0, 40.0, 2.5), (-15.0, 0.0, 0.0), (1.0, 0.05, 0.0)),
    )

    def test_wall_path_is_the_shortest_and_obeys_the_reflection_law(self):
        worst_len, worst_hit, worst_law = 0.0, 0.0, 0.0
        for tx_xyz, rx_xyz, p0, normal in self.CASES:
            tracer = RayTracer()
            tracer.add_reflector(PlanarReflector(p0=list(p0), normal=list(normal), reflectivity=1.0))
            tx = Transmitter(tx_id=0, x=tx_xyz[0], y=tx_xyz[1], z=tx_xyz[2], frequency_hz=2.4e9)
            ray = tracer.trace_paths(tx, rx_xyz).rays[2]
            tx_p, rx_p = np.array(tx_xyz), np.array(rx_xyz)
            n = np.array(normal) / np.linalg.norm(normal)
            length, minimizer = fermat_minimum(tx_p, rx_p, p0, n)
            worst_len = max(worst_len, abs(ray.tau_ns * 1e-9 * C_SI - length))
            d_out = direction(ray.tx_phi_deg, ray.tx_theta_deg)             # sale del Tx hacia el muro
            d_back = direction(ray.rx_phi_deg, ray.rx_theta_deg)            # del Rx hacia el muro
            hit = plane_hit(tx_p, d_out, np.array(p0), n)
            worst_hit = max(worst_hit, np.abs(hit - minimizer).max(), np.abs(plane_hit(rx_p, d_back, np.array(p0), n) - hit).max())
            reflected = d_out - 2.0 * np.dot(d_out, n) * n                  # ley de la reflexion
            worst_law = max(worst_law, np.abs(reflected - (-d_back)).max())
        record("image_wall_fermat_length", worst_len, "m", 1e-9, "principio de Fermat (minimizacion por fuerza bruta)")
        record("image_wall_fermat_hit_point", worst_hit, "m", 1e-5, "principio de Fermat (minimizacion por fuerza bruta)")
        record("image_wall_reflection_law", worst_law, "componente del vector unitario", 1e-9, "r = i - 2 (i . n) n")
        self.assertLess(worst_len, 1e-9)
        self.assertLess(worst_hit, 1e-5)      # el minimo es plano: un error de 1e-5 m en P cambia la longitud ~1e-12 m
        self.assertLess(worst_law, 1e-9)

    def test_ground_path_is_the_shortest(self):
        worst = 0.0
        tracer = RayTracer()
        for tx_xyz, rx_xyz, _, _ in self.CASES:
            tx = Transmitter(tx_id=0, x=tx_xyz[0], y=tx_xyz[1], z=tx_xyz[2], frequency_hz=2.4e9)
            ground = tracer.trace_paths(tx, rx_xyz).rays[1]
            length, _ = fermat_minimum(np.array(tx_xyz), np.array(rx_xyz), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
            worst = max(worst, abs(ground.tau_ns * 1e-9 * C_SI - length))
        record("image_ground_fermat_length", worst, "m", 1e-9, "principio de Fermat (minimizacion por fuerza bruta)")
        self.assertLess(worst, 1e-9)

    def test_vectorized_tracer_gives_the_same_minimum(self):
        tx_xyz, rx_xyz, p0, normal = self.CASES[2]
        tracer = RayTracer()
        tracer.add_reflector(PlanarReflector(p0=list(p0), normal=list(normal), reflectivity=1.0))
        tx = Transmitter(tx_id=0, x=tx_xyz[0], y=tx_xyz[1], z=tx_xyz[2], frequency_hz=2.4e9)
        field = tracer.trace_points(tx, np.array([rx_xyz]))
        length, _ = fermat_minimum(np.array(tx_xyz), np.array(rx_xyz), p0, np.array(normal))
        self.assertAlmostEqual(field.tau_ns[2, 0] * 1e-9 * C_SI, length, places=9)


class PenetrationLossExact(unittest.TestCase):
    """Un muro con ``transmission_loss_db`` = L resta exactamente L dB a cada rayo que lo cruza; dos muros suman."""

    @staticmethod
    def powers_db(walls):
        tracer = RayTracer()
        for wall in walls:
            tracer.add_reflector(wall)
        tx = Transmitter(tx_id=0, x=0.0, y=0.0, z=10.0, tx_power_dbm=30.0, frequency_hz=2.4e9, antenna_gain_dbi=0.0)
        rays = tracer.trace_paths(tx, (40.0, 5.0, 1.5)).rays[:2]         # directo y suelo (los muros no reflejan aqui)
        return [10.0 * math.log10(r.power_linear) if r.power_linear > 0.0 else -math.inf for r in rays]

    @staticmethod
    def wall(x, loss):
        # reflectivity = 0: el muro solo atenua, no anade rayo reflejado apreciable
        return PlanarReflector(p0=[x, 0.0, 0.0], normal=[1.0, 0.0, 0.0], reflectivity=0.0, transmission_loss_db=loss)

    def test_single_wall(self):
        clear = self.powers_db([self.wall(20.0, None)])
        worst = 0.0
        for loss in (0.5, 3.0, 10.0, 20.0, 47.25):
            blocked = self.powers_db([self.wall(20.0, loss)])
            worst = max(worst, max(abs((c - b) - loss) for c, b in zip(clear, blocked)))
        record("penetration_single_wall", worst, "dB", 1e-9, "P_con_muro = P_sin_muro 10^(-L/10)")
        self.assertLess(worst, 1e-9)
        self.assertEqual(self.powers_db([self.wall(20.0, float("inf"))]), [-math.inf, -math.inf])
        self.assertEqual(self.powers_db([self.wall(20.0, 0.0)]), clear)

    def test_two_walls_add_in_db_and_a_wall_behind_the_receiver_does_nothing(self):
        clear = self.powers_db([])
        both = self.powers_db([self.wall(10.0, 3.0), self.wall(30.0, 7.5)])
        worst = max(abs((c - b) - 10.5) for c, b in zip(clear, both))
        record("penetration_two_walls", worst, "dB", 1e-9, "L_total = L_1 + L_2")
        self.assertLess(worst, 1e-9)
        self.assertEqual(self.powers_db([self.wall(60.0, 20.0)]), clear)          # muro detras del receptor


if __name__ == "__main__":
    unittest.main()
