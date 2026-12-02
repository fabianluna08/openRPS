"""
Nivel 1 -- Metricas del canal: retardo medio, dispersion de retardo RMS y dispersion angular.

Fuentes
-------
[RAP]   T. S. Rappaport, "Wireless Communications: Principles and Practice", 2.a ed.,
        cap. 5, ejemplo del perfil potencia-retardo de cuatro componentes (Example 5.4):
        0 dB a 5 us, -10 dB a 1 us y a 2 us, -20 dB a 0 us.  Resultado del libro:
            retardo medio en exceso  = 4.38 us
            segundo momento          = 21.07 us^2
            dispersion de retardo RMS = 1.37 us
        (Resultados contrastados con transparencias universitarias que reproducen el
        ejemplo; el perfil se cita de memoria y reproduce exactamente esas tres cifras.)
[P1407] Rec. ITU-R P.1407-1 (04/2003), "Multipath propagation and parameterization of
        its characteristics" (documento original consultado):
          ec. (2b)  retardo medio  T_D = sum(tau_i P_i) / sum(P_i) - tau_M
                    (tau_M = retardo de la primera componente recibida)
          ec. (4)   S = sqrt( sum((tau_i - T_D - tau_M)^2 P_i) / sum(P_i) )
          ecs. (9)-(11)  dispersion angular RMS: desviacion tipica ponderada por potencia
                    de theta, medido en (-pi, pi] DESDE LA DIRECCION DE LA SENAL
                    PRINCIPAL, alrededor de la media lineal de theta.

Sobre la dispersion angular: OpenRPS mide las desviaciones alrededor de la media
CIRCULAR (direccion del vector resultante), no alrededor de la media lineal de
[P1407].  Las dos definiciones coinciden cuando el perfil es simetrico; si no lo es,
sigma_OpenRPS^2 = sigma_P1407^2 + (media_circular - media_lineal)^2 >= sigma_P1407^2.
Los tests comprueban la coincidencia en el caso simetrico y esa relacion exacta en el
asimetrico, y registran cuanto vale la diferencia en perfiles tipicos.
"""

import math
import unittest

import numpy as np

from open_rps import ChannelImpulseResponse, MultipathRay
from open_rps.multipath import circular_angular_spread, rms_delay_spread

from . import record


def make_cir(powers, delays_ns, angles_deg=None) -> ChannelImpulseResponse:
    cir = ChannelImpulseResponse()
    angles_deg = angles_deg if angles_deg is not None else [0.0] * len(powers)
    for power, tau, angle in zip(powers, delays_ns, angles_deg):
        cir.add_ray(MultipathRay(tx_id=0, magnitude=complex(math.sqrt(power), 0.0), tau_ns=tau,
                                 tx_phi_deg=angle, tx_theta_deg=0.0, rx_phi_deg=angle, rx_theta_deg=0.0))
    return cir


def p1407_delay_metrics(powers, delays):
    """[P1407] ecs. (2b) y (4), escritas tal cual: (retardo medio en exceso T_D, dispersion S)."""
    total = sum(powers)
    tau_first = min(tau for tau, p in zip(delays, powers) if p > 0.0)                # tau_M
    t_d = sum(tau * p for tau, p in zip(delays, powers)) / total - tau_first        # (2b)
    s = math.sqrt(sum((tau - t_d - tau_first) ** 2 * p for tau, p in zip(delays, powers)) / total)   # (4)
    return t_d, s


def p1407_angular_spread(powers, angles_deg):
    """
    [P1407] ecs. (9)-(11) en forma discreta.  theta se mide desde la direccion de la
    senal principal (la componente de mayor potencia), reducido a (-180, 180].
    Devuelve (media absoluta en grados, dispersion en grados).
    """
    principal = angles_deg[int(np.argmax(powers))]
    theta = [math.remainder(a - principal, 360.0) for a in angles_deg]
    total = sum(powers)
    mean = sum(t * p for t, p in zip(theta, powers)) / total                        # (11)
    spread = math.sqrt(sum((t - mean) ** 2 * p for t, p in zip(theta, powers)) / total)     # (9)
    return principal + mean, spread


class DelaySpreadTextbookExample(unittest.TestCase):
    """[RAP] Example 5.4.  El libro da dos decimales: tolerancia 0.005 us (0.01 us^2 en el segundo momento)."""
    POWERS = [10.0 ** (level_db / 10.0) for level_db in (-20.0, -10.0, -10.0, 0.0)]
    DELAYS_US = [0.0, 1.0, 2.0, 5.0]

    def test_mean_excess_delay_and_rms_delay_spread(self):
        cir = make_cir(self.POWERS, [tau * 1e3 for tau in self.DELAYS_US])           # OpenRPS trabaja en ns
        mean_us = cir.mean_excess_delay() / 1e3
        mean_excess_us = cir.mean_excess_delay(relative_to_first=True) / 1e3
        rms_us = cir.rms_delay_spread() / 1e3
        record("delay_mean_rappaport_ex_5_4", abs(mean_us - 4.38), "us", 0.005, "Rappaport 2.a ed., Example 5.4: 4.38 us")
        record("delay_rms_rappaport_ex_5_4", abs(rms_us - 1.37), "us", 0.005, "Rappaport 2.a ed., Example 5.4: 1.37 us")
        self.assertAlmostEqual(mean_us, 4.38, delta=0.005)
        self.assertAlmostEqual(mean_excess_us, 4.38, delta=0.005)                   # primera llegada en tau = 0
        self.assertAlmostEqual(rms_us, 1.37, delta=0.005)
        self.assertAlmostEqual(rms_us ** 2 + mean_us ** 2, 21.07, delta=0.01)       # segundo momento del libro

    def test_vectorized_metric_gives_the_same_values(self):
        power = np.array(self.POWERS)[:, None] * np.ones((1, 3))
        tau = np.array(self.DELAYS_US)[:, None] * 1e3 * np.ones((1, 3))
        np.testing.assert_allclose(rms_delay_spread(power, tau, axis=0) / 1e3, 1.37, atol=0.005)

    def test_absolute_delays_do_not_change_the_spread(self):
        """Los mismos cuatro rayos con 3 us de retardo de propagacion comun: misma dispersion y mismo retardo en exceso."""
        cir = make_cir(self.POWERS, [(tau + 3.0) * 1e3 for tau in self.DELAYS_US])
        self.assertAlmostEqual(cir.rms_delay_spread() / 1e3, 1.37, delta=0.005)
        self.assertAlmostEqual(cir.mean_excess_delay(relative_to_first=True) / 1e3, 4.38, delta=0.005)
        self.assertAlmostEqual(cir.mean_excess_delay() / 1e3, 7.38, delta=0.005)


class DelayMetricsAgainstItuP1407(unittest.TestCase):
    def test_discrete_definitions(self):
        rng = np.random.default_rng(1407)
        worst_mean, worst_rms = 0.0, 0.0
        for n_rays in (1, 2, 3, 8, 40):
            for _ in range(20):
                powers = (10.0 ** rng.uniform(-4.0, 0.0, n_rays)).tolist()
                delays = rng.uniform(50.0, 3000.0, n_rays).tolist()
                t_d, s = p1407_delay_metrics(powers, delays)
                cir = make_cir(powers, delays)
                worst_mean = max(worst_mean, abs(cir.mean_excess_delay(relative_to_first=True) - t_d))
                worst_rms = max(worst_rms, abs(cir.rms_delay_spread() - s),
                                abs(float(rms_delay_spread(np.array(powers), np.array(delays))) - s))
        record("delay_mean_p1407_eq_2b", worst_mean, "ns", 1e-9, "ITU-R P.1407-1 ec. (2b)")
        record("delay_rms_p1407_eq_4", worst_rms, "ns", 1e-9, "ITU-R P.1407-1 ec. (4)")
        self.assertLess(worst_mean, 1e-9)
        self.assertLess(worst_rms, 1e-9)

    def test_closed_form_profiles(self):
        """Perfiles con solucion a mano: dos rayos iguales (S = separacion / 2) y perfil exponencial discreto."""
        cir = make_cir([1.0, 1.0], [100.0, 180.0])
        self.assertAlmostEqual(cir.rms_delay_spread(), 40.0, places=9)
        self.assertAlmostEqual(cir.mean_excess_delay(relative_to_first=True), 40.0, places=9)
        # Dos rayos de potencias 1 y p separados D: S = D sqrt(p) / (1 + p)
        cir = make_cir([1.0, 0.25], [0.0, 300.0])
        self.assertAlmostEqual(cir.rms_delay_spread(), 300.0 * 0.5 / 1.25, places=9)
        # P_k = r^k en tau_k = k D (k = 0, 1, ...): media = D r/(1-r), S = D sqrt(r)/(1-r)
        r, step = 0.8, 25.0
        k = np.arange(400)
        cir = make_cir((r ** k).tolist(), (k * step).tolist())
        worst = max(abs(cir.mean_excess_delay() - step * r / (1.0 - r)),
                    abs(cir.rms_delay_spread() - step * math.sqrt(r) / (1.0 - r)))
        record("delay_exponential_profile", worst, "ns", 1e-6, "serie geometrica: S = D sqrt(r) / (1 - r)")
        self.assertLess(worst, 1e-6)


class AngularSpreadAgainstItuP1407(unittest.TestCase):
    def test_symmetric_profiles_match_exactly(self):
        """Perfil simetrico respecto a la senal principal: media circular = media lineal y las dos definiciones coinciden."""
        worst = 0.0
        for center in (0.0, 37.0, 175.0, -179.0, 90.0):         # incluye perfiles a caballo de +/-180 grados
            for offsets, side_power in (((5.0,), 0.5), ((10.0, 25.0), 0.3), ((2.0, 40.0, 80.0), 0.1)):
                angles = [center] + [center + o for o in offsets] + [center - o for o in offsets]
                angles = [math.remainder(a, 360.0) for a in angles]
                powers = [1.0] + [side_power] * (2 * len(offsets))
                mean_ref, spread_ref = p1407_angular_spread(powers, angles)
                mean, spread = make_cir(powers, [10.0] * len(powers), angles).angular_spread("phi", "ms")
                worst = max(worst, abs(spread - spread_ref), abs(math.remainder(mean - mean_ref, 360.0)))
                mean_v, spread_v = circular_angular_spread(np.array(powers), np.array(angles))
                worst = max(worst, abs(float(spread_v) - spread_ref))
        record("angular_spread_p1407_symmetric", worst, "grados", 1e-9, "ITU-R P.1407-1 ecs. (9)-(11), perfiles simetricos")
        self.assertLess(worst, 1e-9)

    def test_two_equal_rays_by_hand(self):
        """Dos rayos iguales en +/-D: media en el centro y dispersion D (tambien a traves de +/-180 grados)."""
        for center in (0.0, 120.0, 180.0):
            for half in (1.0, 20.0, 60.0):
                angles = [math.remainder(center + half, 360.0), math.remainder(center - half, 360.0)]
                mean, spread = make_cir([2.0, 2.0], [0.0, 0.0], angles).angular_spread("phi", "bs")
                self.assertAlmostEqual(spread, half, places=9)
                self.assertAlmostEqual(math.remainder(mean - center, 360.0), 0.0, places=9)

    def test_asymmetric_profiles_differ_by_the_shift_of_the_mean(self):
        """
        Perfil asimetrico: sigma_OpenRPS^2 = sigma_P1407^2 + (media circular - media lineal)^2.
        Se registra la diferencia maxima entre las dos definiciones para perfiles de 2 a 6 rayos
        dentro de un sector de +/-15 grados (tipico de una estacion base) y de +/-60 grados.
        """
        rng = np.random.default_rng(9)
        worst_identity, diff_narrow, diff_wide = 0.0, 0.0, 0.0
        for half_width, bucket in ((15.0, "narrow"), (60.0, "wide")):
            for _ in range(300):
                n_rays = int(rng.integers(2, 7))
                angles = rng.uniform(-half_width, half_width, n_rays).tolist()
                powers = (10.0 ** rng.uniform(-2.0, 0.0, n_rays)).tolist()
                mean_ref, spread_ref = p1407_angular_spread(powers, angles)
                mean, spread = make_cir(powers, [0.0] * n_rays, angles).angular_spread("phi", "ms")
                worst_identity = max(worst_identity, abs(spread ** 2 - (spread_ref ** 2 + (mean - mean_ref) ** 2)))
                self.assertGreaterEqual(spread, spread_ref - 1e-9)
                if bucket == "narrow":
                    diff_narrow = max(diff_narrow, spread - spread_ref)
                else:
                    diff_wide = max(diff_wide, spread - spread_ref)
        record("angular_spread_p1407_identity", worst_identity, "grados^2", 1e-8,
               "sigma_OpenRPS^2 = sigma_P1407^2 + (media circular - media lineal)^2")
        record("angular_spread_vs_p1407_sector_15deg", diff_narrow, "grados", 0.01,
               "ITU-R P.1407-1 ecs. (9)-(11): diferencia de definicion, perfiles en +/-15 grados")
        record("angular_spread_vs_p1407_sector_60deg", diff_wide, "grados", 0.5,
               "ITU-R P.1407-1 ecs. (9)-(11): diferencia de definicion, perfiles en +/-60 grados")
        self.assertLess(worst_identity, 1e-8)
        self.assertLess(diff_narrow, 0.01)
        self.assertLess(diff_wide, 0.5)

    def test_rotation_invariance(self):
        """[P1407] mide theta desde la senal principal: girar todo el perfil no cambia la dispersion."""
        angles = [-30.0, -5.0, 0.0, 12.0, 48.0]
        powers = [0.1, 0.6, 1.0, 0.4, 0.05]
        reference = make_cir(powers, [0.0] * 5, angles).angular_spread("phi", "ms")[1]
        for rotation in (17.0, 150.0, 179.5, -170.0, 360.0):
            rotated = [math.remainder(a + rotation, 360.0) for a in angles]
            self.assertAlmostEqual(make_cir(powers, [0.0] * 5, rotated).angular_spread("phi", "ms")[1], reference, places=9)


if __name__ == "__main__":
    unittest.main()
