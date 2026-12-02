"""
Nivel 1 -- Modelo de dos rayos (directo + reflejado en el suelo).

Fuentes
-------
[GOL]   A. Goldsmith, "Wireless Communications", Cambridge University Press, 2005,
        cap. 2, apartado "Two-Ray Model": potencia recibida

            Pr = Pt (lambda / 4 pi)^2 | 1/l + R exp(-j dphi) / (x + x') |^2 ,
            dphi = 2 pi (x + x' - l) / lambda ,

        coeficiente de reflexion del suelo R = (sin t - Z) / (sin t + Z), con
        Z = sqrt(eps_r - cos^2 t) / eps_r (polarizacion vertical) o
        Z = sqrt(eps_r - cos^2 t) (horizontal), t = angulo rasante; asintota
        Pr ~ Pt (ht hr)^2 / d^4 y distancia critica d_c = 4 ht hr / lambda.
        (Los numeros de ecuacion del libro no se han podido cotejar; se cita el apartado.)
[RAP]   T. S. Rappaport, "Wireless Communications: Principles and Practice", 2.a ed.,
        cap. 4, "Ground Reflection (Two-Ray) Model" y su ejemplo resuelto (Example
        4.6): movil a 5 km, 900 MHz, ht = 50 m, hr = 1.5 m, campo de 1e-3 V/m a
        1 km, antena receptora de 2.55 dB.  Resultado del libro, con las
        aproximaciones Gamma = -1 y sen(x) ~ x:
            E_R(5 km) = 113.1e-6 V/m ,  Pr = 5.4e-13 W = -122.68 dBW = -92.68 dBm.
        (Valores contrastados con apuntes universitarios que reproducen el ejemplo.)

Que se compara
--------------
1. ``TwoRayGroundReflection`` y el trazador de rayos con suma coherente contra una
   evaluacion independiente de la formula de [GOL] escrita aqui (misma fisica: valida
   la transcripcion y los convenios, no el modelo).
2. Las dos implementaciones contra una evaluacion VECTORIAL independiente (campos E y
   H, condiciones de contorno de Maxwell en la interfaz, antenas isotropas de
   polarizacion theta): comprueba el convenio de signo de Gamma, que es donde mas
   facil es equivocarse.
3. El ejemplo numerico de [RAP], la distancia de quiebre y la pendiente de 40 dB/decada.
4. La reflexion en un muro vertical con ``eps_r`` contra la misma evaluacion vectorial:
   exacta con propagacion horizontal (TE pura) y aproximada en cuanto el rayo se
   inclina; el test mide cuanto (es la limitacion "Muros idealizados" del README).
"""

import cmath
import math
import unittest

import numpy as np

from open_rps import FreeSpacePathLoss, PlanarReflector, RayTracer, Transmitter, TwoRayGroundReflection

from . import record

C_SI = 299792458.0
EPS0_CODATA = 8.8541878128e-12


def goldsmith_two_ray_loss_db(d, f_hz, ht, hr, eps_r, sigma, polarization):
    """Perdida entre antenas isotropas segun la formula de [GOL] (d = distancia horizontal, escalar)."""
    wavelength = C_SI / f_hz
    los = math.hypot(d, ht - hr)                        # l
    reflected = math.hypot(d, ht + hr)                  # x + x'
    sin_t, cos_t = (ht + hr) / reflected, d / reflected
    eps_c = complex(eps_r, -sigma / (2.0 * math.pi * f_hz * EPS0_CODATA))
    z = cmath.sqrt(eps_c - cos_t ** 2)
    if polarization == "vertical":
        z = z / eps_c
    r = (sin_t - z) / (sin_t + z)
    dphi = 2.0 * math.pi * (reflected - los) / wavelength
    gain = (wavelength / (4.0 * math.pi)) ** 2 * abs(1.0 / los + r * cmath.exp(-1j * dphi) / reflected) ** 2
    return -10.0 * math.log10(gain)


def theta_hat(direction):
    """Vector unitario theta (polarizacion "vertical") de una antena con eje z, para una direccion de propagacion."""
    k = np.asarray(direction, dtype=float)
    k = k / np.linalg.norm(k)
    horizontal = math.hypot(k[0], k[1])
    return np.array([k[0] * k[2] / horizontal, k[1] * k[2] / horizontal, -horizontal])


def reflect_field(e_inc, k_inc, normal, eps_c):
    """
    Campo E reflejado por un semiespacio dielectrico (normal unitaria hacia el lado de
    incidencia), sin convenios de signo: la componente de E perpendicular al plano de
    incidencia se refleja con r_E = (cos i - q)/(cos i + q) y la componente de H
    perpendicular al plano con r_H = (eps cos i - q)/(eps cos i + q), q = sqrt(eps - sin^2 i);
    ambas salen de exigir la continuidad de E y H tangenciales.  E = -k x H (eta0 = 1).
    """
    k_inc = k_inc / np.linalg.norm(k_inc)
    cos_i = -float(np.dot(k_inc, normal))
    k_ref = k_inc + 2.0 * cos_i * normal
    s = np.cross(k_inc, normal)
    s = s / np.linalg.norm(s)
    q = cmath.sqrt(eps_c - (1.0 - cos_i ** 2))
    r_e = (cos_i - q) / (cos_i + q)
    r_h = (eps_c * cos_i - q) / (eps_c * cos_i + q)
    h_inc = np.cross(k_inc, e_inc)
    e_ref = r_e * np.dot(e_inc, s) * s + r_h * np.dot(h_inc, s) * (-np.cross(k_ref, s))
    return e_ref, k_ref


def vector_link(tx, rx, f_hz, p0, normal, eps_c):
    """
    Amplitudes complejas (directo, reflejado) entre dos antenas isotropas de polarizacion
    theta, normalizadas a lambda/(4 pi): lo que valdria ``magnitude`` con Pt = 1 mW y 0 dBi.
    """
    tx, rx, p0, normal = (np.asarray(v, dtype=float) for v in (tx, rx, p0, normal))
    k0 = 2.0 * math.pi * f_hz / C_SI
    direct_vec = rx - tx
    r = float(np.linalg.norm(direct_vec))
    direct = np.dot(theta_hat(direct_vec), theta_hat(-direct_vec)) * cmath.exp(-1j * k0 * r) / r
    s_tx, s_rx = float(np.dot(tx - p0, normal)), float(np.dot(rx - p0, normal))
    image = tx - 2.0 * s_tx * normal
    hit = image + s_tx / (s_tx + s_rx) * (rx - image)
    path = float(np.linalg.norm(rx - image))
    k_inc = hit - tx
    e_ref, k_ref = reflect_field(theta_hat(k_inc), k_inc, normal, eps_c)
    reflected = np.dot(e_ref, theta_hat(-k_ref)) * cmath.exp(-1j * k0 * path) / path
    return direct, reflected


class TwoRayAgainstIndependentFormula(unittest.TestCase):
    CASES = (  # f [Hz], ht, hr, eps_r, sigma
        (900e6, 30.0, 1.5, 15.0, 0.005),
        (2.4e9, 25.0, 1.5, 15.0, 0.005),
        (450e6, 50.0, 2.0, 4.0, 0.001),
        (1.8e9, 10.0, 10.0, 25.0, 0.02),
        (5.8e9, 6.0, 1.2, 3.0, 0.0),
    )
    DISTANCES = np.concatenate([np.linspace(1.0, 200.0, 400), np.geomspace(200.0, 100e3, 300)])

    def test_model_matches_goldsmith_formula(self):
        """
        Misma fisica escrita de otra forma (diferencia de fase, impedancia Z): coincidencia por construccion.
        Tolerancia 1e-5 dB: en los nulos profundos la cancelacion de los dos rayos amplifica el redondeo
        de la fase (k d ~ 1e7 rad a 100 km); fuera de ellos la diferencia es ~1e-12 dB.
        """
        worst = 0.0
        for f_hz, ht, hr, eps_r, sigma in self.CASES:
            for polarization in ("vertical", "horizontal"):
                model = TwoRayGroundReflection(eps_r=eps_r, sigma=sigma, polarization=polarization)
                ours = model.basic_path_loss(self.DISTANCES, f_hz, ht_m=ht, hr_m=hr)
                for d, value in zip(self.DISTANCES, ours):
                    worst = max(worst, abs(value - goldsmith_two_ray_loss_db(d, f_hz, ht, hr, eps_r, sigma, polarization)))
        record("two_ray_model_vs_goldsmith", worst, "dB", 1e-5, "Goldsmith, cap. 2, Two-Ray Model")
        self.assertLess(worst, 1e-5)

    def test_coherent_ray_tracer_matches_goldsmith_formula(self):
        """Trazador (rayo directo + suelo, suma coherente, suelo de polarizacion vertical) contra [GOL]."""
        worst = 0.0
        for f_hz, ht, hr, eps_r, sigma in self.CASES:
            tracer = RayTracer(ground_eps_r=eps_r, ground_sigma=sigma)
            tx = Transmitter(tx_id=0, x=0.0, y=0.0, z=ht, tx_power_dbm=0.0, frequency_hz=f_hz, antenna_gain_dbi=0.0)
            points = np.stack([self.DISTANCES, np.zeros_like(self.DISTANCES), np.full_like(self.DISTANCES, hr)], axis=-1)
            loss = -10.0 * np.log10(tracer.trace_points(tx, points).total_power_linear(coherent=True))
            for d, value in zip(self.DISTANCES, loss):
                worst = max(worst, abs(value - goldsmith_two_ray_loss_db(d, f_hz, ht, hr, eps_r, sigma, "vertical")))
            # Punto a punto (implementacion de referencia del trazador), en unos pocos puntos
            for d in (3.0, 77.0, 1234.0, 40e3):
                cir = tracer.trace_paths(tx, (d * 0.6, d * 0.8, hr))
                worst = max(worst, abs(-cir.total_received_power_dbm(coherent=True)
                                       - goldsmith_two_ray_loss_db(d, f_hz, ht, hr, eps_r, sigma, "vertical")))
        record("two_ray_raytracer_vs_goldsmith", worst, "dB", 1e-5, "Goldsmith, cap. 2, Two-Ray Model")
        self.assertLess(worst, 1e-5)


class TwoRayAgainstVectorFields(unittest.TestCase):
    """
    El modelo escalar suma amplitudes con el Gamma "vertical" de OpenRPS.  Aqui se
    calculan los campos como vectores (sin elegir convenio de signo) para antenas
    isotropas de polarizacion theta: la suma debe ser identica en cualquier geometria.
    """
    def test_ground_reflection_sign_and_magnitude(self):
        f_hz, eps_r, sigma, ht = 2.4e9, 15.0, 0.005, 25.0
        eps_c = complex(eps_r, -sigma / (2.0 * math.pi * f_hz * EPS0_CODATA))
        wavelength = C_SI / f_hz
        tracer = RayTracer(ground_eps_r=eps_r, ground_sigma=sigma)
        tx = Transmitter(tx_id=0, x=0.0, y=0.0, z=ht, tx_power_dbm=0.0, frequency_hz=f_hz, antenna_gain_dbi=0.0)
        model = TwoRayGroundReflection(eps_r=eps_r, sigma=sigma, polarization="vertical")
        worst_amp, worst_db = 0.0, 0.0
        # Incluye angulos rasantes, el entorno del angulo de Brewster (~14.5 grados) e incidencia casi normal
        for rx in ((30.0, 0.0, 1.5), (100.0, 40.0, 1.5), (5.0, 3.0, 1.5), (0.5, 0.0, 10.0),
                   (400.0, -20.0, 3.0), (2000.0, 0.0, 1.5), (13.0, 7.0, 30.0), (102.5, 0.0, 1.5)):
            direct, reflected = vector_link((0.0, 0.0, ht), rx, f_hz, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), eps_c)
            rays = tracer.trace_paths(tx, rx).rays
            ours = [ray.magnitude / (wavelength / (4.0 * math.pi)) for ray in rays]
            worst_amp = max(worst_amp, abs(ours[0] - direct) / abs(direct), abs(ours[1] - reflected) / abs(reflected))
            vector_loss = -20.0 * math.log10(abs(direct + reflected) * wavelength / (4.0 * math.pi))
            worst_db = max(worst_db,
                           abs(-10.0 * math.log10(abs(sum(r.magnitude for r in rays)) ** 2) - vector_loss),
                           abs(model.basic_path_loss(math.hypot(rx[0], rx[1]), f_hz, ht_m=ht, hr_m=rx[2]) - vector_loss))
        record("two_ray_vs_vector_fields", worst_db, "dB", 1e-6,
               "evaluacion vectorial independiente (condiciones de contorno de Maxwell)")
        self.assertLess(worst_amp, 1e-9)
        self.assertLess(worst_db, 1e-6)


class WallReflectionAgainstVectorFields(unittest.TestCase):
    """
    OpenRPS aplica al rayo de muro el coeficiente TE (campo paralelo al muro).  Para antenas de
    polarizacion vertical eso es exacto si el rayo viaja en horizontal; si sube o baja, parte
    del campo queda en el plano de incidencia (TM) y el resultado es una aproximacion.
    Hormigon de ITU-R P.2040 a 1 GHz, muro en y = 20 m, 1500 geometrias aleatorias (semilla fija).  Es el test mas lento de la validacion (~0.7 s).
    """
    F_HZ, EPS_R, SIGMA = 1e9, 5.24, 0.0462

    def setUp(self):
        self.eps_c = complex(self.EPS_R, -self.SIGMA / (2.0 * math.pi * self.F_HZ * EPS0_CODATA))
        self.tracer = RayTracer()
        self.tracer.add_reflector(PlanarReflector(p0=[0.0, 20.0, 0.0], normal=[0.0, -1.0, 0.0],
                                                  eps_r=self.EPS_R, sigma=self.SIGMA))

    def error_db(self, tx_z, rx):
        tx = Transmitter(tx_id=0, x=0.0, y=0.0, z=tx_z, tx_power_dbm=0.0, frequency_hz=self.F_HZ, antenna_gain_dbi=0.0)
        ray = self.tracer.trace_paths(tx, rx).rays[2]
        _, reflected = vector_link((0.0, 0.0, tx_z), rx, self.F_HZ, (0.0, 20.0, 0.0), (0.0, -1.0, 0.0), self.eps_c)
        ours = ray.magnitude / ((C_SI / self.F_HZ) / (4.0 * math.pi))
        return abs(ray.tx_theta_deg), abs(20.0 * math.log10(abs(ours) / abs(reflected))), abs(ours - reflected) / abs(reflected)

    def test_exact_for_horizontal_propagation(self):
        worst = 0.0
        for height in (1.5, 10.0, 30.0):
            for rx_xy in ((40.0, 5.0), (3.0, 19.0), (-150.0, -60.0), (0.5, 0.0)):
                worst = max(worst, self.error_db(height, (rx_xy[0], rx_xy[1], height))[2])
        record("wall_te_vs_vector_fields_horizontal", worst, "relativa (complejo)", 1e-9,
               "evaluacion vectorial independiente, Tx y Rx a la misma altura")
        self.assertLess(worst, 1e-9)

    def test_approximation_error_grows_with_the_elevation_of_the_ray(self):
        rng = np.random.default_rng(0)
        samples = []
        for _ in range(1500):
            tx_z = rng.uniform(1.0, 40.0)
            rx = (rng.uniform(-200.0, 200.0), rng.uniform(-100.0, 19.0), rng.uniform(1.0, 40.0))
            samples.append(self.error_db(tx_z, rx)[:2])
        elevation, error = np.array(samples).T
        limits = {5.0: 0.1, 10.0: 0.3, 20.0: 1.0}          # elevacion maxima del rayo [grados] -> cota [dB]
        for max_elevation, bound in limits.items():
            worst = float(error[elevation <= max_elevation].max())
            record("wall_te_approximation_elevation_le_%d_deg" % max_elevation, worst, "dB", bound,
                   "evaluacion vectorial independiente: error de la aproximacion TE (limitacion documentada)")
            self.assertLess(worst, bound)
        # Con rayos muy inclinados el error llega a varios dB: no se acota, solo se deja constancia
        record("wall_te_approximation_any_elevation", float(error.max()), "dB", None,
               "evaluacion vectorial independiente: error de la aproximacion TE, sin limite de elevacion")
        self.assertGreater(error.max(), 1.0)


class TwoRayTextbookExample(unittest.TestCase):
    """[RAP] Example 4.6."""
    F_HZ, HT, HR, D = 900e6, 50.0, 1.5, 5000.0

    def setUp(self):
        # Campo de 1e-3 V/m a 1 km en espacio libre -> PIRE = E^2 4 pi d^2 / (120 pi)
        eirp_w = (1e-3) ** 2 * 4.0 * math.pi * 1000.0 ** 2 / (120.0 * math.pi)
        self.eirp_dbm = 10.0 * math.log10(eirp_w * 1e3)
        self.rx_gain_dbi = 2.55

    def received_dbm(self, model: TwoRayGroundReflection) -> float:
        return self.eirp_dbm - model.path_loss(self.D, self.F_HZ, rx_gain_dbi=self.rx_gain_dbi, ht_m=self.HT, hr_m=self.HR)

    def test_book_arithmetic(self):
        """Los propios numeros del libro: campo aproximado 113.1 uV/m y -92.68 dBm (control de la transcripcion del ejemplo)."""
        wavelength = 3e8 / self.F_HZ                                   # el libro usa c = 3e8 m/s
        e_field = 2.0 * 1e-3 * 1e3 / self.D * 2.0 * math.pi * self.HT * self.HR / (wavelength * self.D)
        self.assertAlmostEqual(e_field * 1e6, 113.1, delta=0.05)
        pr_w = e_field ** 2 / (120.0 * math.pi) * 10.0 ** 0.255 * wavelength ** 2 / (4.0 * math.pi)
        self.assertAlmostEqual(10.0 * math.log10(pr_w) + 30.0, -92.68, delta=0.02)

    def test_exact_model_against_book_value(self):
        """
        El libro aproxima (Gamma = -1 y sen x ~ x); OpenRPS suma los dos rayos exactamente.  Residuo esperado:
          * 20 log10(sen(x)/x) con x = 2 pi ht hr / (lambda d) = 0.283 rad -> -0.117 dB (aproximacion del seno);
          * Gamma real del suelo (eps_r = 15, sigma = 0.005 S/m) a 0.59 grados de angulo rasante:
            -0.02 dB con polarizacion horizontal (|Gamma| = 0.995) y -0.27 dB con vertical (|Gamma| = 0.92).
        Tolerancias: 0.2 dB (horizontal) y 0.5 dB (vertical).
        """
        book = -92.68
        horizontal = self.received_dbm(TwoRayGroundReflection(polarization="horizontal"))
        vertical = self.received_dbm(TwoRayGroundReflection(polarization="vertical"))
        record("two_ray_rappaport_ex_4_6_horizontal", abs(horizontal - book), "dB", 0.2, "Rappaport 2.a ed., Example 4.6 (-92.68 dBm)")
        record("two_ray_rappaport_ex_4_6_vertical", abs(vertical - book), "dB", 0.5, "Rappaport 2.a ed., Example 4.6 (-92.68 dBm)")
        self.assertAlmostEqual(horizontal, book, delta=0.2)
        self.assertAlmostEqual(vertical, book, delta=0.5)
        self.assertLess(horizontal, book)       # las aproximaciones del libro sobreestiman la potencia
        self.assertLess(vertical, horizontal)

    def test_residual_is_the_small_angle_approximation(self):
        """Con suelo conductor casi perfecto (Gamma = -1) la unica diferencia con el libro es sen(x) ~ x."""
        reflector = TwoRayGroundReflection(eps_r=1.0, sigma=1e12, polarization="horizontal")
        x = 2.0 * math.pi * self.HT * self.HR / ((C_SI / self.F_HZ) * self.D)
        expected = -92.68 + 20.0 * math.log10(math.sin(x) / x)
        residual = abs(self.received_dbm(reflector) - expected)
        record("two_ray_rappaport_ex_4_6_gamma_minus_1", residual, "dB", 0.01,
               "Rappaport 2.a ed., Example 4.6 corregido por sen(x)/x")
        self.assertLess(residual, 0.01)


class TwoRayBreakpointAndAsymptote(unittest.TestCase):
    """[GOL]/[RAP]: d_c = 4 ht hr / lambda y caida de 40 dB/decada (Pr ~ (ht hr)^2 / d^4) mas alla."""
    CASES = ((900e6, 30.0, 1.5), (2.4e9, 25.0, 1.5), (450e6, 50.0, 2.0), (1.8e9, 40.0, 3.0))

    @staticmethod
    def gain_over_free_space(model, d, f_hz, ht, hr):
        free_space = FreeSpacePathLoss().basic_path_loss(np.hypot(d, ht - hr), f_hz)
        return free_space - model.basic_path_loss(d, f_hz, ht_m=ht, hr_m=hr)

    def test_last_maximum_is_at_the_critical_distance(self):
        """
        El ultimo maximo de la ganancia respecto al espacio libre (+6 dB, los dos rayos en fase) esta
        donde la diferencia de caminos vale lambda/2, es decir en d_c = 4 ht hr / lambda cuando
        d >> ht.  La condicion exacta, d^2 = (d_c - lambda/4)^2 - (ht - hr)^2, desplaza el maximo
        menos del 0.5 % en estos casos; con suelo real y polarizacion horizontal Gamma no es
        exactamente -1 y el desplazamiento es menor del 1 %.
        """
        worst_pec, worst_ground = 0.0, 0.0
        for f_hz, ht, hr in self.CASES:
            wavelength = C_SI / f_hz
            d_c = 4.0 * ht * hr / wavelength
            d = np.linspace(0.5 * d_c, 2.0 * d_c, 60001)
            for label, model in (("pec", TwoRayGroundReflection(eps_r=1.0, sigma=1e12, polarization="horizontal")),
                                 ("ground", TwoRayGroundReflection(polarization="horizontal"))):
                gain = self.gain_over_free_space(model, d, f_hz, ht, hr)
                d_peak = d[np.argmax(gain)]
                if label == "pec":
                    half_wave = math.sqrt((d_c - wavelength / 4.0) ** 2 - (ht - hr) ** 2)
                    self.assertAlmostEqual(d_peak, half_wave, delta=1e-3 * d_c)
                    self.assertAlmostEqual(gain.max(), 20.0 * math.log10(2.0), delta=0.01)      # +6.02 dB
                    worst_pec = max(worst_pec, abs(d_peak - d_c) / d_c)
                else:
                    worst_ground = max(worst_ground, abs(d_peak - d_c) / d_c)
                # Mas alla del maximo la ganancia cae de forma monotona: no hay mas lobulos
                self.assertTrue(np.all(np.diff(gain[np.argmax(gain):]) < 0.0))
        record("two_ray_breakpoint_gamma_minus_1", worst_pec, "relativa", 0.005, "d_c = 4 ht hr / lambda (Goldsmith; Rappaport)")
        record("two_ray_breakpoint_real_ground", worst_ground, "relativa", 0.01, "d_c = 4 ht hr / lambda (Goldsmith; Rappaport)")
        self.assertLess(worst_pec, 0.005)
        self.assertLess(worst_ground, 0.01)

    def test_forty_db_per_decade_beyond_the_breakpoint(self):
        """
        Pendiente de la perdida mas alla de d_c: 40 dB/decada.  Con Gamma = -1 la formula exacta es
        PL = asintota - 20 log10(sen(x)/x), x = (pi/2) d_c / d: a 10 d_c el termino vale 0.036 dB y a
        100 d_c, 0.0004 dB, de modo que entre 10 d_c y 100 d_c la pendiente es 40 - 0.036 dB/decada
        aun con suelo perfecto.  Con suelo real se suma que Gamma -> -1 solo en el limite rasante:
          * polarizacion horizontal: tolerancia 0.1 dB/decada entre 10 d_c y 100 d_c;
          * polarizacion vertical (Gamma converge mas despacio, |Gamma| ~ 1 - 2 eps_r psi / sqrt(eps_r - 1)):
            0.5 dB/decada en ese tramo y 0.05 dB/decada entre 100 d_c y 1000 d_c.
        """
        worst_h, worst_v, worst_v_far, worst_abs = 0.0, 0.0, 0.0, 0.0
        for f_hz, ht, hr in self.CASES:
            d_c = 4.0 * ht * hr / (C_SI / f_hz)
            for polarization in ("horizontal", "vertical"):
                model = TwoRayGroundReflection(polarization=polarization)
                loss = model.basic_path_loss(np.array([10.0, 100.0, 1000.0]) * d_c, f_hz, ht_m=ht, hr_m=hr)
                if polarization == "horizontal":
                    worst_h = max(worst_h, abs(loss[1] - loss[0] - 40.0))
                    asymptote = 40.0 * math.log10(100.0 * d_c) - 20.0 * math.log10(ht * hr)
                    worst_abs = max(worst_abs, abs(loss[1] - asymptote))
                else:
                    worst_v = max(worst_v, abs(loss[1] - loss[0] - 40.0))
                    worst_v_far = max(worst_v_far, abs(loss[2] - loss[1] - 40.0))
        record("two_ray_slope_horizontal", worst_h, "dB/decada", 0.1, "asintota d^4 (Goldsmith; Rappaport), 10-100 d_c")
        record("two_ray_slope_vertical", worst_v, "dB/decada", 0.5, "asintota d^4 (Goldsmith; Rappaport), 10-100 d_c")
        record("two_ray_slope_vertical_far", worst_v_far, "dB/decada", 0.05, "asintota d^4 (Goldsmith; Rappaport), 100-1000 d_c")
        record("two_ray_asymptote_level", worst_abs, "dB", 0.01, "PL = 40 log d - 20 log(ht hr) a 100 d_c, pol. horizontal")
        self.assertLess(worst_h, 0.1)
        self.assertLess(worst_v, 0.5)
        self.assertLess(worst_v_far, 0.05)
        self.assertLess(worst_abs, 0.01)

    def test_before_the_breakpoint_the_envelope_follows_free_space(self):
        """
        Antes de d_c los rayos interfieren alrededor del espacio libre: como mucho +6.02 dB (campo doble).
        Con polarizacion horizontal |Gamma| ~ 1 y los nulos son profundos; con vertical |Gamma| es pequeno
        cerca del angulo de Brewster y los desvanecimientos son mas suaves.
        """
        for f_hz, ht, hr in self.CASES:
            d_c = 4.0 * ht * hr / (C_SI / f_hz)
            d = np.linspace(0.02 * d_c, d_c, 20001)
            for polarization, fade_db in (("horizontal", -10.0), ("vertical", -3.0)):
                gain = self.gain_over_free_space(TwoRayGroundReflection(polarization=polarization), d, f_hz, ht, hr)
                self.assertLessEqual(gain.max(), 20.0 * math.log10(2.0) + 1e-9)
                self.assertLess(gain.min(), fade_db)


if __name__ == "__main__":
    unittest.main()
