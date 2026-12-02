"""
Nivel 3 -- Consistencia interna entre modos de OpenRPS.

    ESTO NO ES VALIDACION EXTERNA.  Aqui OpenRPS se compara consigo mismo: dos
    caminos de codigo distintos deben dar el mismo numero.  Detecta errores de
    implementacion (vectorizacion, orquestacion de la grilla), no errores de fisica:
    si los dos modos compartieran un mismo error conceptual, coincidirian igual.

Otras comprobaciones de este tipo ya existian en la suite y no se repiten aqui:
trazado vectorizado frente a punto a punto (tests/test_raytracer.py, test_v1_3.py),
suma coherente frente a Two-Ray en la grilla (tests/test_v1_2.py) y metricas
vectorizadas frente a las del CIR (tests/test_multipath.py).
"""

import math
import unittest

import numpy as np

from open_rps import (
    FreeSpacePathLoss,
    LogDistancePathLoss,
    PlanarReflector,
    PropagationSimulator,
    RayTracer,
    Transmitter,
    TwoRayGroundReflection,
)

from . import record

AREA = ((-150.0, 150.0), (-100.0, 100.0))


def build_simulator(with_wall: bool) -> PropagationSimulator:
    sim = PropagationSimulator()
    sim.add_transmitter(Transmitter(tx_id=0, x=0.0, y=0.0, z=25.0, tx_power_dbm=40.0,
                                    frequency_hz=1.8e9, antenna_gain_dbi=9.0))
    if with_wall:
        sim.add_reflector(PlanarReflector(p0=[0.0, 130.0, 0.0], normal=[0.2, -1.0, 0.0], eps_r=5.24, sigma=0.0462))
    return sim


class InternalConsistency(unittest.TestCase):
    def test_grid_free_space_equals_the_direct_ray_of_the_tracer(self):
        """Mapa empirico con FSPL frente a la potencia del rayo directo del trazador en los mismos puntos."""
        sim = build_simulator(with_wall=False)
        result = sim.run_empirical_simulation(FreeSpacePathLoss(), *AREA, resolution_m=10.0, rx_height_m=1.5)
        xx, yy = np.meshgrid(result.x_coords, result.y_coords)
        points = np.stack([xx, yy, np.full_like(xx, 1.5)], axis=-1)
        direct_dbm = 10.0 * np.log10(sim.ray_tracer.trace_points(sim.transmitters[0], points).power_linear[0])
        worst = float(np.nanmax(np.abs(result.rx_power_dbm[0] - direct_dbm)))
        record("internal_grid_fspl_vs_direct_ray", worst, "dB", 1e-9, "interno: FSPL de la grilla vs rayo directo")
        self.assertLess(worst, 1e-9)

    def test_coherent_grid_equals_two_ray_model(self):
        """Trazado coherente sin muros (directo + suelo) frente al modelo Two-Ray en la misma grilla."""
        sim = build_simulator(with_wall=False)
        traced = sim.run_raytracing_simulation(*AREA, resolution_m=10.0, rx_height_m=1.5, coherent=True)
        model = sim.run_empirical_simulation(TwoRayGroundReflection(), *AREA, resolution_m=10.0, rx_height_m=1.5)
        worst = float(np.nanmax(np.abs(traced.rx_power_dbm - model.rx_power_dbm)))
        record("internal_coherent_grid_vs_two_ray", worst, "dB", 1e-6, "interno: trazado coherente vs TwoRayGroundReflection")
        self.assertLess(worst, 1e-6)

    def test_vectorized_grid_equals_pointwise_grid(self):
        """Simulacion vectorizada frente a la de referencia punto a punto, con suelo y muro de Fresnel, en los dos modos de suma."""
        sim = build_simulator(with_wall=True)
        worst = 0.0
        for coherent in (False, True):
            fast = sim.run_raytracing_simulation(*AREA, resolution_m=25.0, rx_height_m=1.5, coherent=coherent)
            slow = sim.run_raytracing_simulation(*AREA, resolution_m=25.0, rx_height_m=1.5, coherent=coherent,
                                                 vectorized=False)
            worst = max(worst, float(np.nanmax(np.abs(fast.rx_power_dbm - slow.rx_power_dbm))),
                        float(np.nanmax(np.abs(fast.rms_delay_spread_ns - slow.rms_delay_spread_ns))))
        record("internal_vectorized_vs_pointwise", worst, "dB / ns", 1e-6, "interno: vectorizado vs punto a punto")
        self.assertLess(worst, 1e-6)

    def test_incoherent_power_is_the_sum_of_the_ray_powers(self):
        tracer = RayTracer()
        tracer.add_reflector(PlanarReflector(p0=[0.0, 40.0, 0.0], normal=[0.0, -1.0, 0.0], reflectivity=0.6))
        tx = Transmitter(tx_id=0, x=0.0, y=0.0, z=20.0, tx_power_dbm=30.0, frequency_hz=2.4e9, antenna_gain_dbi=3.0)
        cir = tracer.trace_paths(tx, (35.0, 12.0, 1.5))
        self.assertEqual(len(cir.rays), 3)
        self.assertAlmostEqual(cir.total_received_power_linear(), sum(abs(r.magnitude) ** 2 for r in cir.rays), places=18)
        self.assertAlmostEqual(cir.total_received_power_linear(coherent=True),
                               abs(sum(r.magnitude for r in cir.rays)) ** 2, places=18)

    def test_log_distance_with_exponent_two_is_free_space(self):
        d = np.geomspace(1.0, 20e3, 60)
        diff = LogDistancePathLoss(path_loss_exponent=2.0, d0_m=1.0).basic_path_loss(d, 3.5e9) \
            - FreeSpacePathLoss().basic_path_loss(d, 3.5e9)
        worst = float(np.abs(diff).max())
        record("internal_log_distance_n2_vs_fspl", worst, "dB", 1e-9, "interno: Log-Distance n = 2 vs FSPL")
        self.assertLess(worst, 1e-9)
        self.assertAlmostEqual(LogDistancePathLoss(3.5, 1.0).basic_path_loss(1000.0, 3.5e9)
                               - LogDistancePathLoss(3.5, 1.0).basic_path_loss(100.0, 3.5e9), 35.0, places=9)
        self.assertTrue(math.isfinite(worst))


if __name__ == "__main__":
    unittest.main()
