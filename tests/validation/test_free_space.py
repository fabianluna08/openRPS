"""
Nivel 1 -- Espacio libre (Friis) contra ITU-R P.525 y un ejemplo de libro de texto.

Fuentes
-------
[P525]  Rec. ITU-R P.525-4 (08/2019), "Calculation of free-space attenuation":
          ec. (3)  Lbf = 20 log(4 pi d / lambda)
          ec. (4)  Lbf = 32.4 + 20 log f + 20 log d            (f en MHz, d en km)
          ec. (7)  E   = Pt - 20 log d + 74.8                   (dBuV/m, dBW, km)
          ec. (9)  Lbf = Pt - E + 20 log f + 167.2              (f en GHz)
[RAP]   T. S. Rappaport, "Wireless Communications: Principles and Practice", 2.a ed.,
        Prentice Hall, 2002, cap. 4, ejemplo de espacio libre (Example 4.2): 50 W,
        900 MHz, antenas de ganancia unidad -> Pr(100 m) = 3.5e-3 mW = -24.5 dBm y
        Pr(10 km) = -64.5 dBm.  Ejemplo 4.10 del mismo capitulo: L_F = 125.5 dB a
        900 MHz y 50 km.  (Valores contrastados con apuntes universitarios que
        reproducen los ejemplos; la numeracion puede variar entre ediciones.)

Las formulas se reescriben aqui a partir de esas fuentes; nada se importa de
``open_rps.models`` salvo la clase que se valida.
"""

import math
import unittest

import numpy as np

from open_rps import FreeSpacePathLoss, RayTracer, Transmitter, thermal_noise_dbm

from . import record

C_SI = 299792458.0      # velocidad de la luz, valor exacto del SI

FREQS_MHZ = (30.0, 150.0, 450.0, 900.0, 1800.0, 2400.0, 5800.0, 28000.0, 60000.0)
DISTS_KM = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 35786.0)


class FreeSpaceAgainstItuP525(unittest.TestCase):
    def setUp(self):
        self.model = FreeSpacePathLoss()

    def test_equation_3_exact_form(self):
        """[P525] ec. (3).  Misma formula que el codigo: coincidencia por construccion (valida la transcripcion)."""
        worst = 0.0
        for f_mhz in FREQS_MHZ:
            for d_km in DISTS_KM:
                wavelength = C_SI / (f_mhz * 1e6)
                expected = 20.0 * math.log10(4.0 * math.pi * d_km * 1e3 / wavelength)
                worst = max(worst, abs(self.model.basic_path_loss(d_km * 1e3, f_mhz * 1e6) - expected))
        record("fspl_p525_eq3", worst, "dB", 1e-9, "ITU-R P.525-4 ec. (3)")
        self.assertLess(worst, 1e-9)

    def test_equation_4_practical_units(self):
        """
        [P525] ec. (4), con la constante que publica la UIT (32.4).  El valor exacto
        es 20 log(4 pi 1e9 / c) = 32.4478 dB, asi que la diferencia esperada es el
        redondeo de la UIT, 0.048 dB, igual en todos los puntos.
        """
        diffs = []
        for f_mhz in FREQS_MHZ:
            for d_km in DISTS_KM:
                published = 32.4 + 20.0 * math.log10(f_mhz) + 20.0 * math.log10(d_km)
                diffs.append(self.model.basic_path_loss(d_km * 1e3, f_mhz * 1e6) - published)
        worst = record("fspl_p525_eq4", max(abs(d) for d in diffs), "dB", 0.05, "ITU-R P.525-4 ec. (4)")
        self.assertLess(worst, 0.05)
        # El residuo es exactamente el redondeo de la constante, no un error dependiente de f o d
        self.assertAlmostEqual(min(diffs), 20.0 * math.log10(4.0 * math.pi * 1e9 / C_SI) - 32.4, places=9)
        self.assertAlmostEqual(max(diffs) - min(diffs), 0.0, places=9)

    def test_field_strength_conversion_chain(self):
        """
        [P525] ecs. (7) y (9): campo de un radiador isotropo y perdida deducida de
        ese campo.  Combinadas dan Lbf = 92.4 + 20 log f(GHz) + 20 log d(km); la
        diferencia con el valor exacto (92.4478) es otra vez el redondeo de la UIT.
        """
        worst = 0.0
        pt_dbw = 10.0                                       # cualquier potencia: se cancela
        for f_mhz in FREQS_MHZ:
            for d_km in DISTS_KM:
                e_dbuv_m = pt_dbw - 20.0 * math.log10(d_km) + 74.8                   # ec. (7)
                lbf = pt_dbw - e_dbuv_m + 20.0 * math.log10(f_mhz / 1e3) + 167.2     # ec. (9)
                worst = max(worst, abs(self.model.basic_path_loss(d_km * 1e3, f_mhz * 1e6) - lbf))
        record("fspl_p525_eq7_eq9", worst, "dB", 0.06, "ITU-R P.525-4 ecs. (7) y (9)")
        self.assertLess(worst, 0.06)

    def test_array_input_matches_published_formula(self):
        d_km = np.array(DISTS_KM)
        out = self.model.basic_path_loss(d_km * 1e3, 900e6)
        np.testing.assert_allclose(out, 32.4 + 20.0 * np.log10(900.0) + 20.0 * np.log10(d_km), atol=0.05)


class FreeSpaceAgainstTextbook(unittest.TestCase):
    """[RAP] Los valores del libro estan redondeados a 0.1 dB (y usa lambda = 0.333 m): tolerancia 0.05 dB."""

    def test_rappaport_friis_example(self):
        model = FreeSpacePathLoss()
        pt_dbm = 10.0 * math.log10(50.0 * 1e3)              # 50 W
        self.assertAlmostEqual(pt_dbm, 47.0, delta=0.05)    # "47 dBm" en el libro
        pr_100m = pt_dbm - model.path_loss(100.0, 900e6, tx_gain_dbi=0.0, rx_gain_dbi=0.0)
        pr_10km = pt_dbm - model.path_loss(10e3, 900e6)
        worst = max(abs(pr_100m - (-24.5)), abs(pr_10km - (-64.5)))
        record("fspl_rappaport_ex_4_2", worst, "dB", 0.05, "Rappaport 2.a ed., Example 4.2 (-24.5 / -64.5 dBm)")
        self.assertLess(worst, 0.05)
        self.assertAlmostEqual(10.0 ** (pr_100m / 10.0), 3.5e-3, delta=0.05e-3)      # "3.5e-3 mW"

    def test_rappaport_free_space_term_of_okumura_example(self):
        value = FreeSpacePathLoss().path_loss(50e3, 900e6)
        record("fspl_rappaport_ex_4_10", abs(value - 125.5), "dB", 0.05, "Rappaport 2.a ed., Example 4.10 (L_F = 125.5 dB)")
        self.assertAlmostEqual(value, 125.5, delta=0.05)

    def test_ray_tracer_direct_ray_reproduces_the_same_example(self):
        """El rayo directo del trazador (indice 0) debe dar los mismos -24.5 dBm del ejemplo de Friis."""
        tx = Transmitter(tx_id=0, x=0.0, y=0.0, z=10.0, tx_power_dbm=10.0 * math.log10(50e3),
                         frequency_hz=900e6, antenna_gain_dbi=0.0)
        tracer = RayTracer()
        cir = tracer.trace_paths(tx, (100.0, 0.0, 10.0))            # misma altura: 100 m de trayecto directo
        direct_dbm = 10.0 * math.log10(cir.rays[0].power_linear)
        record("raytracer_direct_rappaport_ex_4_2", abs(direct_dbm - (-24.5)), "dB", 0.05,
               "Rappaport 2.a ed., Example 4.2")
        self.assertAlmostEqual(direct_dbm, -24.5, delta=0.05)
        self.assertAlmostEqual(cir.rays[0].tau_ns, 100.0 / C_SI * 1e9, places=9)     # 333.56 ns
        field = tracer.trace_points(tx, np.array([[100.0, 0.0, 10.0], [0.0, 10e3, 10.0]]))
        np.testing.assert_allclose(10.0 * np.log10(field.power_linear[0]), [-24.5, -64.5], atol=0.05)


class ThermalNoiseAgainstBoltzmann(unittest.TestCase):
    """Ruido termico N = k T B con k = 1.380649e-23 J/K (valor exacto del SI): -173.98 dBm/Hz a 290 K."""

    def test_noise_floor(self):
        k_boltzmann = 1.380649e-23
        worst = 0.0
        for bandwidth, figure in ((1.0, 0.0), (200e3, 0.0), (20e6, 7.0), (100e6, 3.5)):
            expected = 10.0 * math.log10(k_boltzmann * 290.0 * bandwidth * 1e3) + figure
            worst = max(worst, abs(thermal_noise_dbm(bandwidth, figure) - expected))
        record("thermal_noise_ktb", worst, "dB", 1e-9, "N = k T B (constante de Boltzmann del SI, T = 290 K)")
        self.assertLess(worst, 1e-9)
        self.assertAlmostEqual(thermal_noise_dbm(1.0), -173.98, delta=0.01)
        self.assertAlmostEqual(thermal_noise_dbm(20e6, 7.0), -93.96, delta=0.01)       # 20 MHz, NF = 7 dB


if __name__ == "__main__":
    unittest.main()
