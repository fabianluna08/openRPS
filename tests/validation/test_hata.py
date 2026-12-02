"""
Nivel 1 -- Okumura-Hata y COST-231 Hata contra formulaciones y valores publicados.

Fuentes consultadas directamente (documento original)
-----------------------------------------------------
[P529]  Rec. ITU-R P.529-3 (10/1999), "Prediction methods for the terrestrial land
        mobile service in the VHF and UHF bands", Anexo 1, ec. (1): las ecuaciones de
        Okumura-Hata escritas como INTENSIDAD DE CAMPO para 1 kW de p.r.a.

            E = 69.82 - 6.16 log f + 13.82 log h1 + a(h2) - (44.9 - 6.55 log h1) (log R)^b
            a(h2) = (1.1 log f - 0.7) h2 - (1.56 log f - 0.8),   b = 1 para R <= 20 km

        (E en dBuV/m, f en MHz, h1 = 30-200 m, h2 = 1-10 m, R en km.)  Es una
        formulacion independiente de la de perdidas: otras constantes y otra magnitud.
[P525]  Rec. ITU-R P.525-4, ec. (9): Lbf = Pt - E + 20 log f(GHz) + 167.2, con Pt la
        potencia isotropa radiada en dBW.  1 kW de p.r.a. (dipolo) = 1.64 kW de p.i.r.e.
[COST]  COST Action 231, "Digital mobile radio towards future generation systems --
        Final report", EUR 18957, 1999, cap. 4, apdo. 4.4.1, pp. 134-135:
          (4.4.1) Lb = 69.55 + 26.16 log f - 13.82 log hBase - a(hMobile)
                       + (44.9 - 6.55 log hBase) log d
          (4.4.2) a(hMobile) = (1.1 log f - 0.7) hMobile - (1.56 log f - 0.8)
          (4.4.3) Lb = 46.3 + 33.9 log f - 13.82 log hBase - a(hMobile)
                       + (44.9 - 6.55 log hBase) log d + Cm
          (4.4.4) Cm = 0 dB (ciudad media y centros suburbanos), 3 dB (centros metropolitanos)
        "where a(hMobile) is defined in equation (4.4.2)": el informe usa SIEMPRE la
        correccion de ciudad pequena/media, tambien con Cm = 3 dB.

Ejemplos numericos publicados (contrastados en el material docente que se indica)
----------------------------------------------------------------------------------
[STA]   C. Beard y W. Stallings, "Wireless Communication Networks and Systems",
        Pearson, 2016, cap. 6 ("The Wireless Channel"), ejemplo del modelo
        Okumura-Hata: fc = 900 MHz, ht = 40 m, hr = 5 m, d = 10 km, ciudad media ->
        a(hr) = 12.75 - 3.8 = 8.95 dB y L = 150.14 dB.  (Transparencias del capitulo
        publicadas por la Univ. de Pittsburgh.)
[METU]  S. Koc, EE 524 (Middle East Technical University), solucion del examen final
        de 2012, problema 5: 900 MHz, hb = 15 m, hm = 1.5 m, R = 10 km ->
        A = 130.6, B = 37.2, a(hm) = -9.2e-4 (ciudad grande) o 0.016 (media),
        L50 = 167.8 dB.  (hb = 15 m esta fuera del rango de Hata: OpenRPS avisa.)
[WSU]   S. Hudson, EE 432 (Washington State University), Lecture 5, Example 1:
        880 MHz, hb = 40 m, hm = 2 m, ciudad grande, 1 W + 3 dB de ganancia ->
        P0 = -90 dBm a 1 km (redondeado al dB).

Fuente NO consultada directamente: M. Hata, "Empirical formula for propagation loss
in land mobile radio services", IEEE Trans. Veh. Technol., VT-29(3), 1980.  Sus
correcciones para ciudad grande, zona suburbana y zona abierta se comprueban solo
contra la forma en que las reproducen los libros de texto (Rappaport, 2.a ed.,
cap. 4, "Hata Model"; ecuaciones citadas de memoria), es decir, contra la misma
formula que el codigo: coincidencia por construccion.  La de ciudad grande queda
ademas cubierta por los ejemplos [METU] y [WSU].
"""

import math
import unittest
import warnings

import numpy as np

from open_rps import Cost231Hata, ModelRangeWarning, OkumuraHata

from . import record

FREQS_HATA = (150.0, 300.0, 450.0, 900.0, 1500.0)
FREQS_COST = (1500.0, 1800.0, 1900.0, 2000.0)
BASE_HEIGHTS = (30.0, 50.0, 100.0, 200.0)
MOBILE_HEIGHTS = (1.0, 1.5, 3.0, 5.0, 10.0)
DISTANCES_KM = (1.0, 2.0, 5.0, 10.0, 20.0)


def log(x):
    return math.log10(x)


def a_small_medium(f_mhz, h_mobile):
    """[COST] ec. (4.4.2) = [P529] a(h2)."""
    return (1.1 * log(f_mhz) - 0.7) * h_mobile - (1.56 * log(f_mhz) - 0.8)


def a_large_city(f_mhz, h_mobile):
    """Correccion de Hata para ciudad grande tal como la dan los libros de texto (umbral en 300 MHz); ver [METU]."""
    if f_mhz >= 300.0:
        return 3.2 * log(11.75 * h_mobile) ** 2 - 4.97
    return 8.29 * log(1.54 * h_mobile) ** 2 - 1.1


def p529_field_strength(f_mhz, h1, h2, r_km):
    """[P529] ec. (1) con b = 1: campo en dBuV/m para 1 kW de p.r.a."""
    return (69.82 - 6.16 * log(f_mhz) + 13.82 * log(h1) + a_small_medium(f_mhz, h2)
            - (44.9 - 6.55 * log(h1)) * log(r_km))


def loss_from_field_strength(e_dbuv_m, f_mhz):
    """[P525] ec. (9) con Pt = 1 kW de p.r.a. = 1.64 kW de p.i.r.e. (10 log 1640 = 32.15 dBW)."""
    pt_dbw = 10.0 * log(1000.0 * 1.64)
    return pt_dbw - e_dbuv_m + 20.0 * log(f_mhz / 1e3) + 167.2


def cost231_eq_4_4_1(f_mhz, h_base, h_mobile, d_km):
    return (69.55 + 26.16 * log(f_mhz) - 13.82 * log(h_base) - a_small_medium(f_mhz, h_mobile)
            + (44.9 - 6.55 * log(h_base)) * log(d_km))


def cost231_eq_4_4_3(f_mhz, h_base, h_mobile, d_km, c_m):
    return (46.3 + 33.9 * log(f_mhz) - 13.82 * log(h_base) - a_small_medium(f_mhz, h_mobile)
            + (44.9 - 6.55 * log(h_base)) * log(d_km) + c_m)


class HataAgainstItuFieldStrength(unittest.TestCase):
    def test_urban_loss_matches_p529_field_strength(self):
        """
        [P529] + [P525]: la perdida de OpenRPS frente al campo de la UIT convertido a perdida.
        Diferencia esperada: constante, 69.55 - (32.15 + 167.2 - 60 - 69.82) = 0.02 dB, por el
        redondeo de las constantes de la UIT (69.82, 167.2 y los 2.15 dB del dipolo).  El resto de
        terminos (frecuencia, alturas, distancia) debe coincidir exactamente.
        """
        model = OkumuraHata("urban_medium", strict=True)        # strict: todo dentro del rango de validez
        diffs = []
        for f in FREQS_HATA:
            for h1 in BASE_HEIGHTS:
                for h2 in MOBILE_HEIGHTS:
                    for r in DISTANCES_KM:
                        ours = model.basic_path_loss(r * 1e3, f * 1e6, ht_m=h1, hr_m=h2)
                        diffs.append(ours - loss_from_field_strength(p529_field_strength(f, h1, h2, r), f))
        worst = record("hata_urban_vs_p529", max(abs(d) for d in diffs), "dB", 0.03,
                       "ITU-R P.529-3 Anexo 1 ec. (1) + ITU-R P.525-4 ec. (9)")
        self.assertLess(worst, 0.03)
        self.assertLess(max(diffs) - min(diffs), 1e-9)          # solo un desplazamiento constante


class HataAgainstCost231Report(unittest.TestCase):
    def test_okumura_hata_equation_4_4_1(self):
        """[COST] (4.4.1)-(4.4.2).  Es la misma formula que implementa el codigo: coincidencia por construccion."""
        model = OkumuraHata("urban_medium", strict=True)
        worst = 0.0
        for f in FREQS_HATA:
            for hb in BASE_HEIGHTS:
                for hm in MOBILE_HEIGHTS:
                    for d in DISTANCES_KM:
                        ours = model.basic_path_loss(d * 1e3, f * 1e6, ht_m=hb, hr_m=hm)
                        worst = max(worst, abs(ours - cost231_eq_4_4_1(f, hb, hm, d)))
        record("hata_urban_vs_cost231_eq_4_4_1", worst, "dB", 1e-9, "COST 231 Final Report ecs. (4.4.1)-(4.4.2)")
        self.assertLess(worst, 1e-9)

    def test_cost_hata_equation_4_4_3_with_cm_0(self):
        """[COST] (4.4.3) con Cm = 0 dB: entornos 'urban_medium' y 'suburban' de Cost231Hata (por construccion)."""
        worst = 0.0
        for environment in ("urban_medium", "suburban"):
            model = Cost231Hata(environment, strict=True)
            for f in FREQS_COST:
                for hb in BASE_HEIGHTS:
                    for hm in MOBILE_HEIGHTS:
                        for d in DISTANCES_KM:
                            ours = model.basic_path_loss(d * 1e3, f * 1e6, ht_m=hb, hr_m=hm)
                            worst = max(worst, abs(ours - cost231_eq_4_4_3(f, hb, hm, d, 0.0)))
        record("cost231_cm0_vs_report_eq_4_4_3", worst, "dB", 1e-9, "COST 231 Final Report ecs. (4.4.3)-(4.4.4), Cm = 0")
        self.assertLess(worst, 1e-9)

    def test_cost_hata_metropolitan_with_standard_mobile_height(self):
        """[COST] (4.4.3) con Cm = 3 dB y hMobile = 1.5 m: 'urban_large' coincide con el informe dentro de 0.05 dB."""
        model = Cost231Hata("urban_large", strict=True)
        worst = 0.0
        for f in FREQS_COST:
            for hb in BASE_HEIGHTS:
                for d in DISTANCES_KM:
                    ours = model.basic_path_loss(d * 1e3, f * 1e6, ht_m=hb, hr_m=1.5)
                    worst = max(worst, abs(ours - cost231_eq_4_4_3(f, hb, 1.5, d, 3.0)))
        record("cost231_metropolitan_hm_1_5_vs_report", worst, "dB", 0.05, "COST 231 Final Report ecs. (4.4.3)-(4.4.4), Cm = 3 dB")
        self.assertLess(worst, 0.05)

    def test_cost_hata_metropolitan_documented_deviation(self):
        """
        DIVERGENCIA DOCUMENTADA (no es una coincidencia): con 'urban_large' OpenRPS aplica a
        COST-231 la correccion a(h) de ciudad grande de Hata, variante que aparece en libros de
        texto (Rappaport, 2.a ed., apdo. "PCS Extension to Hata Model", remite a las tres
        correcciones de Hata; cita de memoria, no cotejada con el libro).  El informe COST 231,
        que es la fuente primaria y si se ha consultado, usa siempre (4.4.2).  La diferencia es
        exactamente a_media(hm) - a_grande(hm): despreciable a 1.5 m, 1.7 dB a 3 m y 15.8 dB a 10 m
        (OpenRPS predice MAS perdida que el informe).
        """
        model = Cost231Hata("urban_large", strict=True)
        deviation = {}
        for hm in MOBILE_HEIGHTS:
            ours = model.basic_path_loss(5e3, 1800e6, ht_m=50.0, hr_m=hm)
            report = cost231_eq_4_4_3(1800.0, 50.0, hm, 5.0, 3.0)
            deviation[hm] = ours - report
            self.assertAlmostEqual(deviation[hm], a_small_medium(1800.0, hm) - a_large_city(1800.0, hm), places=9)
        record("cost231_metropolitan_hm_10_deviation_from_report", abs(deviation[10.0]), "dB", 16.0,
               "COST 231 Final Report ec. (4.4.3): divergencia documentada, no tolerancia")
        self.assertLess(abs(deviation[1.5]), 0.05)
        self.assertAlmostEqual(deviation[3.0], 1.67, delta=0.01)
        self.assertAlmostEqual(deviation[10.0], 15.79, delta=0.01)


class HataPublishedExamples(unittest.TestCase):
    def test_beard_stallings_example(self):
        """[STA] 900 MHz, 40 m, 5 m, 10 km, ciudad media: a(hr) = 8.95 dB, L = 150.14 dB (el libro redondea los pasos)."""
        self.assertAlmostEqual(a_small_medium(900.0, 5.0), 8.95, delta=0.02)
        with warnings.catch_warnings():
            warnings.simplefilter("error")          # dentro del rango de validez: no puede haber aviso
            loss = OkumuraHata("urban_medium").basic_path_loss(10e3, 900e6, ht_m=40.0, hr_m=5.0)
        record("hata_beard_stallings_example", abs(loss - 150.14), "dB", 0.05,
               "Beard & Stallings (2016), cap. 6, ejemplo Okumura-Hata: 150.14 dB")
        self.assertAlmostEqual(loss, 150.14, delta=0.05)

    def test_metu_exam_solution(self):
        """[METU] 900 MHz, hb = 15 m (fuera de rango: debe avisar), hm = 1.5 m, 10 km: L50 = 167.8 dB."""
        self.assertAlmostEqual(69.55 + 26.16 * log(900.0) - 13.82 * log(15.0), 130.6, delta=0.05)     # A
        self.assertAlmostEqual(44.9 - 6.55 * log(15.0), 37.2, delta=0.05)                             # B
        self.assertAlmostEqual(a_large_city(900.0, 1.5), -9.2e-4, delta=0.1e-4)
        self.assertAlmostEqual(a_small_medium(900.0, 1.5), 0.016, delta=0.0005)
        with self.assertWarns(ModelRangeWarning):
            large = OkumuraHata("urban_large").basic_path_loss(10e3, 900e6, ht_m=15.0, hr_m=1.5)
        with self.assertWarns(ModelRangeWarning):
            medium = OkumuraHata("urban_medium").basic_path_loss(10e3, 900e6, ht_m=15.0, hr_m=1.5)
        worst = max(abs(large - 167.8), abs(medium - 167.8))
        record("hata_metu_exam_solution", worst, "dB", 0.05, "METU EE 524, final 2012, problema 5: 167.8 dB")
        self.assertLess(worst, 0.05)
        # Potencia mediana recibida del mismo problema: 100 W (50 dBm) + 10 dBi + 0 dBi - L50 = -107.8 dBm
        with self.assertWarns(ModelRangeWarning):
            link_loss = OkumuraHata("urban_large").path_loss(10e3, 900e6, tx_gain_dbi=10.0, rx_gain_dbi=0.0,
                                                             ht_m=15.0, hr_m=1.5)
        self.assertAlmostEqual(50.0 - link_loss, -107.8, delta=0.05)

    def test_wsu_lecture_example(self):
        """[WSU] 880 MHz, 40 m, 2 m, ciudad grande, 1 W y 3 dB de ganancia: -90 dBm a 1 km (redondeado al dB)."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loss = OkumuraHata("urban_large").path_loss(1000.0, 880e6, tx_gain_dbi=3.0, ht_m=40.0, hr_m=2.0)
        received = 30.0 - loss
        record("hata_wsu_lecture_example", abs(received - (-90.0)), "dB", 0.5, "WSU EE 432, Lecture 5, Example 1: -90 dBm")
        self.assertAlmostEqual(received, -90.0, delta=0.5)


class HataEnvironmentCorrections(unittest.TestCase):
    """
    Correcciones de Hata reproducidas de los libros de texto (misma formula que el codigo: por
    construccion; la publicacion original de Hata no se ha consultado directamente).
    """
    def test_large_city_suburban_and_open_area(self):
        worst = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for f in FREQS_HATA:
                for hb in (30.0, 100.0):
                    for hm in MOBILE_HEIGHTS:
                        for d in (1.0, 7.0, 20.0):
                            urban = cost231_eq_4_4_1(f, hb, hm, d)
                            expected = {
                                "urban_large": urban + a_small_medium(f, hm) - a_large_city(f, hm),
                                "suburban": urban - 2.0 * log(f / 28.0) ** 2 - 5.4,
                                "open": urban - 4.78 * log(f) ** 2 + 18.33 * log(f) - 40.94,
                            }
                            for environment, value in expected.items():
                                ours = OkumuraHata(environment).basic_path_loss(d * 1e3, f * 1e6, ht_m=hb, hr_m=hm)
                                worst = max(worst, abs(ours - value))
        record("hata_environment_corrections", worst, "dB", 1e-9, "Hata (1980) segun libros de texto (por construccion)")
        self.assertLess(worst, 1e-9)

    def test_published_curve_shape(self):
        """Propiedades que se leen en las curvas de Okumura/[P529]: mas perdida con f y d, menos con las alturas."""
        model = OkumuraHata("urban_medium", strict=True)
        base = model.basic_path_loss(5e3, 900e6, ht_m=50.0, hr_m=1.5)
        self.assertGreater(model.basic_path_loss(5e3, 1500e6, ht_m=50.0, hr_m=1.5), base)
        self.assertGreater(model.basic_path_loss(10e3, 900e6, ht_m=50.0, hr_m=1.5), base)
        self.assertLess(model.basic_path_loss(5e3, 900e6, ht_m=100.0, hr_m=1.5), base)
        self.assertLess(model.basic_path_loss(5e3, 900e6, ht_m=50.0, hr_m=3.0), base)
        # Pendiente con la distancia: (44.9 - 6.55 log hb) dB/decada -> 33.77 con hb = 50 m
        d = np.array([1e3, 10e3])
        slope = np.diff(model.basic_path_loss(d, 900e6, ht_m=50.0, hr_m=1.5))[0]
        self.assertAlmostEqual(slope, 44.9 - 6.55 * log(50.0), places=9)


if __name__ == "__main__":
    unittest.main()
