"""
Nivel 1 -- Coeficientes de reflexion de Fresnel (TE/TM) contra la literatura.

Fuentes
-------
[P2040] Rec. ITU-R P.2040-3 (08/2023), "Effects of building materials and structures
        on radiowave propagation above about 100 MHz":
          ecs. (9b)-(12)  permitividad compleja  eta = eta' - j sigma/(eps0 omega),
                          en unidades practicas  sigma = 0.05563 eta'' f_GHz
          ec. (31a)       R_TE = (cos t1 - sqrt(eta) cos t2) / (cos t1 + sqrt(eta) cos t2)
          ec. (31b)       R_TM = (sqrt(eta) cos t1 - cos t2) / (sqrt(eta) cos t1 + cos t2)
          ec. (33)        cos t2 = sqrt(1 - sin^2(t1) / eta)          (medio 1 = aire)
          Tabla 3         hormigon: eta' = 5.24, sigma = 0.0462 f_GHz^0.7822 S/m
        t1 es el angulo de incidencia medido desde la NORMAL.
[RAP]   T. S. Rappaport, "Wireless Communications: Principles and Practice", 2.a ed.,
        cap. 4: ejemplo del angulo de Brewster (eps_r = 4 -> 26.56 grados medidos
        desde la superficie) y ejemplo de incidencia rasante (|Gamma| -> 1 para las dos
        polarizaciones, cualquiera que sea eps_r).
[OPT]   Optica clasica (p. ej. E. Hecht, "Optics", cap. 4; Born & Wolf, "Principles
        of Optics", sec. 1.5): reflectancia a incidencia normal R = ((n-1)/(n+1))^2
        (vidrio n = 1.5 -> 4 %) y ley de Brewster tan(theta_B) = n (56.31 grados
        desde la normal para n = 1.5).

Convenio de signo: OpenRPS ("vertical") y [P2040] (TM) usan el mismo, en el que
Gamma_TM -> -1 en incidencia rasante.  Rappaport define el campo reflejado paralelo
con el sentido opuesto (Gamma_par -> +1) y lo advierte en el propio ejemplo; por
eso con [RAP] solo se comparan modulos.  El signo fisico se comprueba aparte, con
campos vectoriales, en test_two_ray.py.
"""

import cmath
import math
import unittest

import numpy as np

from open_rps import PlanarReflector, RayTracer, Transmitter, fresnel_reflection_coefficient

from . import record

EPS0_CODATA = 8.8541878128e-12      # F/m (CODATA 2018)

# (eta', sigma [S/m], f [Hz]): hormigon a 1 GHz de [P2040] Tabla 3, suelo por defecto de OpenRPS,
# dielectrico sin perdidas, agua de mar a 300 MHz, suelo muy seco a 5 GHz, suelo humedo a 2 GHz
MEDIA = (
    (5.24, 0.0462, 1e9),
    (15.0, 0.005, 2.4e9),
    (15.0, 0.005, 900e6),
    (4.0, 0.0, 1e9),
    (81.0, 5.0, 300e6),
    (3.0, 0.00015 * 5.0 ** 2.52, 5e9),
    (30.0, 0.15 * 2.0 ** 1.30, 2e9),
)
INCIDENCE_DEG = np.linspace(0.0, 89.99, 361)        # desde la normal


def p2040_reflection(theta1_rad: float, eta: complex, polarization: str) -> complex:
    """[P2040] ecs. (31a), (31b) y (33) con el medio 1 = aire (eta1 = 1)."""
    cos1 = math.cos(theta1_rad)
    cos2 = cmath.sqrt(1.0 - math.sin(theta1_rad) ** 2 / eta)     # ec. (33)
    n2 = cmath.sqrt(eta)
    if polarization == "TE":
        return (cos1 - n2 * cos2) / (cos1 + n2 * cos2)           # ec. (31a)
    return (n2 * cos1 - cos2) / (n2 * cos1 + cos2)               # ec. (31b)


class FresnelAgainstItuP2040(unittest.TestCase):
    POLARIZATIONS = (("TE", "horizontal"), ("TM", "vertical"))

    def _worst(self, eta_of) -> float:
        worst = 0.0
        for eta_real, sigma, f_hz in MEDIA:
            eta = eta_of(eta_real, sigma, f_hz)
            for itu_pol, open_rps_pol in self.POLARIZATIONS:
                for deg in INCIDENCE_DEG:
                    theta1 = math.radians(deg)
                    ours = fresnel_reflection_coefficient(math.pi / 2.0 - theta1, f_hz, eta_real, sigma, open_rps_pol)
                    worst = max(worst, abs(ours - p2040_reflection(theta1, eta, itu_pol)))
        return worst

    def test_with_practical_units_constant(self):
        """
        Permitividad compleja con la constante publicada, ec. (12): eta'' = sigma / (0.05563 f_GHz).
        La UIT redondea 1/(2 pi eps0 1e9) = 17.975 a 1/0.05563 = 17.976: de ahi un residuo < 1e-4
        en el coeficiente complejo (modulo y fase a la vez).
        """
        worst = self._worst(lambda eta_real, sigma, f_hz: complex(eta_real, -sigma / (0.05563 * f_hz / 1e9)))
        record("fresnel_p2040_eq12", worst, "|dGamma|", 1e-4, "ITU-R P.2040-3 ecs. (12), (31a), (31b), (33)")
        self.assertLess(worst, 1e-4)

    def test_with_exact_constant(self):
        """Ec. (11), eta'' = sigma / (eps0 omega), con eps0 de CODATA: solo queda el redondeo numerico."""
        worst = self._worst(lambda eta_real, sigma, f_hz: complex(eta_real, -sigma / (2.0 * math.pi * f_hz * EPS0_CODATA)))
        record("fresnel_p2040_eq11", worst, "|dGamma|", 1e-8, "ITU-R P.2040-3 ecs. (11), (31a), (31b), (33)")
        self.assertLess(worst, 1e-8)

    def test_array_evaluation(self):
        psi = np.radians(90.0 - INCIDENCE_DEG)
        eta = complex(5.24, -0.0462 / (2.0 * math.pi * 1e9 * EPS0_CODATA))
        for itu_pol, open_rps_pol in self.POLARIZATIONS:
            ours = fresnel_reflection_coefficient(psi, 1e9, 5.24, 0.0462, open_rps_pol)
            expected = np.array([p2040_reflection(math.radians(deg), eta, itu_pol) for deg in INCIDENCE_DEG])
            np.testing.assert_allclose(ours, expected, atol=1e-8)

    def test_wall_reflection_of_the_ray_tracer_is_te(self):
        """
        Un muro vertical con ``eps_r`` y antenas a la misma altura: el campo vertical es
        perpendicular al plano de incidencia (TE puro), y la amplitud del rayo de muro
        debe ser R_TE de [P2040] por la amplitud de espacio libre del trayecto imagen.
        """
        f_hz, eta_real, sigma = 1e9, 5.24, 0.0462
        eta = complex(eta_real, -sigma / (2.0 * math.pi * f_hz * EPS0_CODATA))
        tracer = RayTracer()
        tracer.add_reflector(PlanarReflector(p0=[0.0, 20.0, 0.0], normal=[0.0, -1.0, 0.0], eps_r=eta_real, sigma=sigma))
        tx = Transmitter(tx_id=0, x=0.0, y=0.0, z=10.0, tx_power_dbm=0.0, frequency_hz=f_hz, antenna_gain_dbi=0.0)
        wavelength = 299792458.0 / f_hz
        worst = 0.0
        for x in (0.5, 5.0, 20.0, 40.0, 150.0, 2000.0):
            ray = tracer.trace_paths(tx, (x, 5.0, 10.0)).rays[2]
            d_image = math.hypot(x, 35.0)                           # imagen del Tx en y = 40
            theta1 = math.atan2(x, 35.0)                            # desde la normal al muro
            free_space = wavelength / (4.0 * math.pi * d_image) * cmath.exp(-2j * math.pi * d_image / wavelength)
            worst = max(worst, abs(ray.magnitude / free_space - p2040_reflection(theta1, eta, "TE")))
        record("raytracer_wall_te_p2040", worst, "|dGamma|", 1e-8, "ITU-R P.2040-3 ec. (31a)")
        self.assertLess(worst, 1e-8)


class FresnelClosedFormLimits(unittest.TestCase):
    def test_normal_incidence_reflectance(self):
        """[OPT] R = ((n - 1) / (n + 1))^2 para las dos polarizaciones; vidrio n = 1.5 -> 4 %."""
        worst = 0.0
        for n in (1.5, 1.333, 2.0, math.sqrt(15.0)):
            for pol in ("horizontal", "vertical"):
                gamma = fresnel_reflection_coefficient(math.pi / 2.0, 1e9, n * n, 0.0, pol)
                worst = max(worst, abs(abs(gamma) ** 2 - ((n - 1.0) / (n + 1.0)) ** 2))
        record("fresnel_normal_incidence", worst, "reflectancia", 1e-12, "Hecht / Born & Wolf: R = ((n-1)/(n+1))^2")
        self.assertLess(worst, 1e-12)
        glass = fresnel_reflection_coefficient(math.pi / 2.0, 1e9, 2.25, 0.0, "horizontal")
        self.assertAlmostEqual(abs(glass) ** 2, 0.04, places=12)
        # Signos de [P2040]: R_TE = (1 - n)/(1 + n) < 0 y R_TM = (n - 1)/(n + 1) > 0 ("apparent sign change")
        self.assertAlmostEqual(glass, -0.2, places=12)
        self.assertAlmostEqual(fresnel_reflection_coefficient(math.pi / 2.0, 1e9, 2.25, 0.0, "vertical"), 0.2, places=12)

    def test_brewster_angle(self):
        """
        [RAP] eps_r = 4: sin(theta_B) = sqrt(eps_r - 1) / sqrt(eps_r^2 - 1) -> 26.56 grados desde la superficie.
        [OPT] tan(theta_B) = n desde la normal: 56.31 grados para n = 1.5.
        Solo se anula la polarizacion vertical (TM); la horizontal (TE) no tiene angulo de Brewster.
        """
        psi_b = math.asin(math.sqrt(4.0 - 1.0) / math.sqrt(4.0 ** 2 - 1.0))
        self.assertAlmostEqual(math.degrees(psi_b), 26.56, delta=0.01)
        at_brewster = abs(fresnel_reflection_coefficient(psi_b, 1e9, 4.0, 0.0, "vertical"))
        theta_b_glass = math.atan(1.5)
        self.assertAlmostEqual(math.degrees(theta_b_glass), 56.31, delta=0.01)
        at_brewster_glass = abs(fresnel_reflection_coefficient(math.pi / 2.0 - theta_b_glass, 1e9, 2.25, 0.0, "vertical"))
        worst = record("fresnel_brewster", max(at_brewster, at_brewster_glass), "|Gamma|", 1e-12,
                       "Rappaport (eps_r = 4 -> 26.56 deg); ley de Brewster tan(theta_B) = n")
        self.assertLess(worst, 1e-12)
        self.assertGreater(abs(fresnel_reflection_coefficient(psi_b, 1e9, 4.0, 0.0, "horizontal")), 0.5)
        # El minimo de |Gamma_v| esta en el angulo de Brewster y el signo cambia al cruzarlo
        psi = np.radians(np.linspace(0.1, 89.9, 8981))
        gamma_v = fresnel_reflection_coefficient(psi, 1e9, 4.0, 0.0, "vertical")
        self.assertAlmostEqual(math.degrees(psi[np.argmin(np.abs(gamma_v))]), 26.565, delta=0.01)
        self.assertTrue(np.all(gamma_v.real[psi < psi_b - 1e-3] < 0.0))
        self.assertTrue(np.all(gamma_v.real[psi > psi_b + 1e-3] > 0.0))

    def test_grazing_incidence(self):
        """[RAP] En incidencia rasante |Gamma| -> 1 para las dos polarizaciones y cualquier eps_r (aqui Gamma -> -1)."""
        worst = 0.0
        for eta_real, sigma, f_hz in MEDIA:
            for pol in ("horizontal", "vertical"):
                gamma = fresnel_reflection_coefficient(1e-9, f_hz, eta_real, sigma, pol)
                worst = max(worst, abs(gamma - (-1.0)))
        record("fresnel_grazing", worst, "|Gamma + 1|", 1e-6, "Rappaport, ejemplo de incidencia rasante")
        self.assertLess(worst, 1e-6)

    def test_perfect_conductor_limit(self):
        """Conductor perfecto (sigma -> inf): Gamma_TE = -1 y Gamma_TM = +1 fuera de la incidencia rasante."""
        for psi_deg in (5.0, 30.0, 60.0, 90.0):
            psi = math.radians(psi_deg)
            self.assertAlmostEqual(fresnel_reflection_coefficient(psi, 1e9, 1.0, 1e14, "horizontal"), -1.0, places=5)
            self.assertAlmostEqual(fresnel_reflection_coefficient(psi, 1e9, 1.0, 1e14, "vertical"), 1.0, places=5)

    def test_45_degrees_identity(self):
        """
        Identidad algebraica de las ecuaciones de Fresnel a 45 grados: R_TM = R_TE^2 para
        cualquier medio, con o sin perdidas (se demuestra a mano sustituyendo
        cos(t1) = sin(t1) = 1/sqrt(2) en (31a) y (31b)).
        """
        worst = 0.0
        for eta_real, sigma, f_hz in MEDIA:
            r_te = fresnel_reflection_coefficient(math.pi / 4.0, f_hz, eta_real, sigma, "horizontal")
            r_tm = fresnel_reflection_coefficient(math.pi / 4.0, f_hz, eta_real, sigma, "vertical")
            worst = max(worst, abs(r_tm - r_te ** 2))
        record("fresnel_45deg_identity", worst, "|dGamma|", 1e-12, "identidad R_TM(45) = R_TE(45)^2")
        self.assertLess(worst, 1e-12)

    def test_passive_medium_never_amplifies(self):
        psi = np.radians(np.linspace(0.0, 90.0, 721))
        for eta_real, sigma, f_hz in MEDIA:
            for pol in ("horizontal", "vertical"):
                self.assertLessEqual(np.abs(fresnel_reflection_coefficient(psi, f_hz, eta_real, sigma, pol)).max(), 1.0 + 1e-12)


if __name__ == "__main__":
    unittest.main()
