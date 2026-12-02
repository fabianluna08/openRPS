"""Tests de regresión para seguridad del servidor, fixes físicos, Wi-Fi, CLI, SVG y calibración."""
from contextlib import redirect_stderr, redirect_stdout
import http.client
import io
import json
import math
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

from open_rps import cli
from open_rps import gui
from open_rps.channel_plan import plan_channels
from open_rps.diffraction import utd_coefficient
from open_rps.gui.server import SVG_METRICS, make_server
from open_rps.measurements import Measurement, calibrate
from open_rps.project import (
    Area,
    Building,
    Project,
    ProjectError,
    Settings,
    TransmitterSpec,
    Wall,
    example_office,
    example_urban,
    example_wifi,
    slab_loss_db,
)
from open_rps.raytracer import DiffractionEdge, PlanarReflector, RayTracer, Transmitter
from open_rps.simulation import SimulationResult, _make_axis
from open_rps.visualizer import MapVisualizer

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JS_DIR = os.path.join(REPO_ROOT, "src", "open_rps", "gui", "static", "js")


class ServerSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server("127.0.0.1", 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.host, cls.port = cls.server.server_address[:2]
        cls.base = cls.server.url.rstrip("/")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _raw_request(self, method: str, path: str, body=None, headers=None, parse_json: bool = True):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=30)
        try:
            payload = None
            req_headers = dict(headers or {})
            if body is not None:
                payload = body if isinstance(body, (bytes, str)) else json.dumps(body)
                if isinstance(payload, str):
                    payload = payload.encode("utf-8")
                req_headers.setdefault("Content-Type", "application/json")
            conn.request(method, path, body=payload, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            data = json.loads(raw) if (parse_json and raw) else raw
            return resp.status, dict(resp.getheaders()), data
        finally:
            conn.close()

    def test_measurements_parse_never_reads_filesystem_and_supports_cr(self):
        proj = {"name": "t", "transmitters": [{"tx_id": 0}]}
        csv_path = os.path.join(REPO_ROOT, "examples", "mediciones_oficina.csv")
        for candidate in (csv_path, "examples/mediciones_oficina.csv", "/etc/hosts"):
            status, _, data = self._raw_request("POST", "/api/measurements/parse", {"project": proj, "csv": candidate})
            self.assertEqual(status, 400, (candidate, data))
            self.assertIn("CSV", data["error"])

        cr_csv = "x,y,rssi\r10,20,-65\r30,40,-72\r"
        status, _, data = self._raw_request("POST", "/api/measurements/parse", {"project": proj, "csv": cr_csv})
        self.assertEqual(status, 200, data)
        self.assertEqual(len(data["measurements"]), 2)

    def test_null_byte_host_origin_sec_fetch_and_malformed_json_errors(self):
        status, _, _ = self._raw_request("GET", "/%00")
        self.assertEqual(status, 404)

        status, headers, _ = self._raw_request("GET", "/api/info")
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")

        status, _, _ = self._raw_request("GET", "/api/info", headers={"Host": f"evil.example:{self.port}"})
        self.assertEqual(status, 403)

        valid_body = {"project": {"name": "t", "transmitters": [{"tx_id": 0}]}}
        for hdrs in (
            {"Host": f"evil.example:{self.port}"},
            {"Origin": "null"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            status, _, _ = self._raw_request("POST", "/api/validate", valid_body, headers=hdrs)
            self.assertEqual(status, 403, hdrs)

        for path, body in (
            ("/api/validate", {"project": {"name": "t", "transmitters": None}}),
            ("/api/validate", f'{{"project": {{"name": "t", "area": {{"x_max": {10**400}}}}}}}'),
            ("/api/calibrate", {"project": valid_body["project"], "options": [1, 2]}),
            ("/api/wifi/plan", {"project": valid_body["project"], "options": "bad"}),
        ):
            status, _, data = self._raw_request("POST", path, body)
            self.assertEqual(status, 400, (path, data))
            self.assertIn("error", data)


class PhysicsAndSimulationFixesTests(unittest.TestCase):
    def test_grid_axis_matches_area_cells_and_blocks_oom_bypass(self):
        area = Area(0.0, 1e-10, 0.0, 1e-10, resolution_m=1e-13)
        area.validate()
        xs = _make_axis((area.x_min, area.x_max), area.resolution_m, "x_range")
        ys = _make_axis((area.y_min, area.y_max), area.resolution_m, "y_range")
        self.assertEqual(len(xs) * len(ys), area.cells())
        self.assertEqual(area.cells(), 1001 * 1001)

        with self.assertRaises(ProjectError):
            Area(0.0, 1e-10, 0.0, 1e-10, resolution_m=1e-14).validate()

    def test_active_higher_order_cache_keys_on_frequency(self):
        edges = [
            DiffractionEdge((0.0, -5.0, 10.0), (0.0, 5.0, 10.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), 2.0, "hard"),
            DiffractionEdge((100.0, -5.0, 10.0), (100.0, 5.0, 10.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), 2.0, "hard"),
        ]
        walls = [
            PlanarReflector([0.0, 0.0, 5.0], [1.0, 0.0, 0.0], bounds=(0.0, 0.0, -5.0, 5.0, 0.0, 10.0),
                            transmission_loss_db=float("inf")),
            PlanarReflector([100.0, 0.0, 5.0], [1.0, 0.0, 0.0], bounds=(100.0, 100.0, -5.0, 5.0, 0.0, 10.0),
                            transmission_loss_db=float("inf")),
        ]
        tracer = RayTracer(max_diffractions=2)
        for w in walls:
            tracer.add_reflector(w)
        for e in edges:
            tracer.add_edge(e)

        tx_hi = Transmitter(0, -100.0, 0.0, 1.0, frequency_hz=60e9)
        tx_lo = Transmitter(1, -100.0, 0.0, 1.0, frequency_hz=500e6)
        rx = (200.0, 0.0, 1.0)
        tracer.trace_paths(tx_hi, rx)
        dd_after_hi = [r for r in tracer.trace_paths(tx_lo, rx).rays if r.kind == "double-diffraction"]

        fresh = RayTracer(max_diffractions=2)
        for w in walls:
            fresh.add_reflector(w)
        for e in edges:
            fresh.add_edge(e)
        dd_fresh = [r for r in fresh.trace_paths(tx_lo, rx).rays if r.kind == "double-diffraction"]
        self.assertEqual(len(dd_after_hi), len(dd_fresh))
        self.assertGreater(len(dd_after_hi), 0)

    def test_slab_loss_db_thick_conductive_asymptotic_and_js_parity(self):
        loss = slab_loss_db(5.24, 5.0, 2.4e9, 5.0)
        self.assertTrue(math.isfinite(loss))
        self.assertGreater(loss, 1000.0)
        if shutil.which("node"):
            url = "file://" + os.path.join(JS_DIR, "physics.js")
            script = f"import('{url}').then(m => console.log(JSON.stringify(m.slabLossDb(5.24, 5.0, 2.4e9, 5.0))))"
            out = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=30)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertAlmostEqual(json.loads(out.stdout), loss, delta=1e-6)

    def test_hata_empirical_simulation_with_rx_height_zero(self):
        p = Project(
            area=Area(0.0, 2000.0, 0.0, 2000.0, resolution_m=1000.0, rx_height_m=0.0),
            settings=Settings(mode="hata", hata_environment="urban_medium", sinr=False),
            transmitters=[TransmitterSpec(0, "BS", 0.0, 0.0, 30.0, 43.0, 900e6, 0.0)],
        ).validate()
        res = p.run()
        self.assertTrue(np.isfinite(res.rx_power_dbm[0, 1, 1]))
        pr = p.probe((float(res.x_coords[1]), float(res.y_coords[1]))).to_dict()["transmitters"][0]["rx_power_dbm"]
        self.assertAlmostEqual(float(res.rx_power_dbm[0, 1, 1]), pr, places=9)

    def test_double_diffraction_unilateral_grazing_reciprocity_and_continuity(self):
        # Esquina e1 en (0, 0) con cara n a lo largo de +x hasta (20, 0), y pantalla e2 hacia +y (rasancia unilateral)
        def make_tracer(dy2):
            tr = RayTracer(max_diffractions=2)
            tr.add_reflector(PlanarReflector([0.0, -10.0, 10.0], [1.0, 0.0, 0.0],
                                             bounds=(0.0, 0.0, -20.0, 0.0, 0.0, 20.0),
                                             transmission_loss_db=float("inf")))
            tr.add_reflector(PlanarReflector([10.0, 0.0, 10.0], [0.0, 1.0, 0.0],
                                             bounds=(0.0, 20.0, 0.0, 0.0, 0.0, 20.0),
                                             transmission_loss_db=float("inf")))
            tr.add_edge(DiffractionEdge((0.0, 0.0, 0.0), (0.0, 0.0, 20.0),
                                        (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), 1.5, "hard"))
            tr.add_reflector(PlanarReflector([20.0, 6.0, 10.0], [1.0, 0.0, 0.0],
                                             bounds=(20.0, 20.0, dy2, 12.0 + dy2, 0.0, 20.0),
                                             transmission_loss_db=float("inf")))
            tr.add_edge(DiffractionEdge((20.0, dy2, 0.0), (20.0, dy2, 20.0),
                                        (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), 2.0, "hard"))
            return tr

        tr = make_tracer(0.0)
        p_a = (-10.0, -10.0, 5.0)
        p_b = (30.0, 6.0, 5.0)
        dd_ab = [r for r in tr.trace_paths(Transmitter(0, *p_a, frequency_hz=2.4e9), p_b).rays
                 if r.kind == "double-diffraction" and r.power_linear > 0]
        dd_ba = [r for r in tr.trace_paths(Transmitter(1, *p_b, frequency_hz=2.4e9), p_a).rays
                 if r.kind == "double-diffraction" and r.power_linear > 0]
        self.assertEqual((len(dd_ab), len(dd_ba)), (1, 1))
        db_ab = 10.0 * math.log10(dd_ab[0].power_linear)
        db_ba = 10.0 * math.log10(dd_ba[0].power_linear)
        self.assertAlmostEqual(db_ab, db_ba, delta=1e-6)

        tr_eps = make_tracer(0.0001)
        dd_ba_eps = [r for r in tr_eps.trace_paths(Transmitter(1, *p_b, frequency_hz=2.4e9), p_a).rays
                     if r.kind == "double-diffraction" and r.power_linear > 0]
        self.assertEqual(len(dd_ba_eps), 1)
        self.assertLess(abs(db_ba - 10.0 * math.log10(dd_ba_eps[0].power_linear)), 0.1)

    def test_utd_soft_face_isb_rsb_coincidence_no_spurious_spike(self):
        k = 2.0 * math.pi * 2.4e9 / 299792458.0
        n = 1.5
        phi_p = 0.5 * math.pi
        phi_on = n * math.pi
        d_on = utd_coefficient(phi_on, phi_p, n, k, 20.0, 1.0, r0=-1.0, rn=-1.0)
        d_inside = utd_coefficient(phi_on - 1e-6, phi_p, n, k, 20.0, 1.0, r0=-1.0, rn=-1.0)
        # Justo junto a la cara conductora soft, el campo difractado debe cancelar el rayo incidente (+E0 -> ~0)
        self.assertAlmostEqual(abs(d_on - d_inside), 0.0, delta=0.05)

    def test_wifi_plan_never_returns_forbidden_dfs_channel_when_allowed_exist(self):
        p = Project(
            area=Area(0.0, 40.0, 0.0, 20.0, resolution_m=4.0, rx_height_m=1.5),
            settings=Settings(mode="logdistance", log_distance_exponent=2.5, sinr=True),
            transmitters=[
                TransmitterSpec(0, "AP0", 5.0, 10.0, 2.5, 20.0, wifi_band="5", wifi_channel=36, wifi_width_mhz=80),
                TransmitterSpec(1, "AP1", 20.0, 10.0, 2.5, 20.0, wifi_band="5", wifi_channel=149, wifi_width_mhz=80),
                TransmitterSpec(2, "AP2", 35.0, 10.0, 2.5, 20.0, wifi_band="5", wifi_channel=52, wifi_width_mhz=80),
            ],
        ).validate()
        plan = plan_channels(p, include_dfs=False)
        after = {a["tx_id"]: a["after"] for a in plan.assignments}
        self.assertIn(after[2], (36, 149))
        self.assertNotEqual(after[2], 52)

    def test_wifi_contention_propagates_nan_within_min_distance(self):
        p = Project(
            area=Area(0.0, 20.0, 0.0, 10.0, resolution_m=5.0, rx_height_m=1.5),
            settings=Settings(mode="logdistance", min_distance_m=2.0, sinr=True),
            transmitters=[
                TransmitterSpec(0, "AP0", 0.0, 5.0, 1.5, 20.0, wifi_band="2.4", wifi_channel=1, wifi_width_mhz=20),
                TransmitterSpec(1, "AP1", 10.0, 5.0, 1.5, 5.0, wifi_band="2.4", wifi_channel=1, wifi_width_mhz=20),
            ],
        ).validate()
        res = p.run()
        # En (10, 5) AP1 está dentro de min_distance_m -> NaN en rx_power_dbm[1], mientras AP0 sigue sirviendo
        j, i = 1, 2
        self.assertTrue(np.isnan(res.rx_power_dbm[1, j, i]))
        self.assertTrue(np.isnan(res.wifi_contention[j, i]))
        probe_wifi = p.probe((10.0, 5.0)).to_dict()["wifi"]
        self.assertIsNone(probe_wifi["contention"])

    def test_multiwall_opaque_wall_leaves_path_loss_nan(self):
        p = Project(
            area=Area(0.0, 20.0, 0.0, 10.0, resolution_m=5.0, rx_height_m=1.5),
            settings=Settings(mode="multiwall", sinr=False),
            transmitters=[TransmitterSpec(0, "AP", 2.0, 5.0, 1.5, 20.0)],
            walls=[Wall("w1", "Metal", [10.0, -5.0], [10.0, 15.0], 0.0, 3.0, "metal")],
        ).validate()
        res = p.run()
        behind = res.x_coords > 10.0
        self.assertTrue(np.all(np.isneginf(res.rx_power_dbm[0][:, behind])))
        self.assertTrue(np.all(np.isnan(res.path_loss_db[0][:, behind])))

    def test_calibrate_with_thickness_wall_does_not_inflate_param_count(self):
        p = example_office()
        p.walls = [Wall("w1", "Muro", [10.0, -10.0], [10.0, 30.0], 0.0, 3.0, "concreto", 0.15)]
        p.settings.diffraction = False
        # 5 puntos medidos (> 3*1 + 1 para tx_power activo), aunque `concreto` inactivo cuente en params
        z = p.area.rx_height_m
        p.measurements = [
            Measurement(2.0 + 2.0 * k, 10.0, float(p.probe((2.0 + 2.0 * k, 10.0)).to_dict()["transmitters"][0]["rx_power_dbm"]) - 2.0, z)
            for k in range(5)
        ]
        res = calibrate(p)
        tx_param = [prm for prm in res.parameters if prm.kind == "tx_power"][0]
        self.assertAlmostEqual(tx_param.after, -2.0, delta=0.05)

    @unittest.skipUnless(shutil.which("node"), "node no está instalado")
    def test_frontend_js_syntax(self):
        for fname in sorted(os.listdir(JS_DIR)):
            if fname.endswith(".js"):
                out = subprocess.run(["node", "--check", os.path.join(JS_DIR, fname)], capture_output=True, text=True)
                self.assertEqual(out.returncode, 0, f"{fname}: {out.stderr}")

    def test_export_svg_all_10_metrics_and_empty_grid(self):
        wifi_proj = example_wifi()
        wifi_proj.area.resolution_m = 5.0
        res_wifi = wifi_proj.run()
        with tempfile.TemporaryDirectory() as tmp:
            for metric in SVG_METRICS:
                path = os.path.join(tmp, f"{metric}.svg")
                MapVisualizer.export_svg(res_wifi, path, metric=metric)
                tree = ET.parse(path)
                self.assertTrue(tree.getroot().tag.endswith("svg"), metric)

            # Delay spread constante 0.0 no debe etiquetar valores negativos en la leyenda
            zero_ds = SimulationResult(
                x_coords=np.array([0.0, 5.0]),
                y_coords=np.array([0.0, 5.0]),
                rx_power_dbm=np.array([[[-40.0, -41.0], [-42.0, -43.0]]]),
                path_loss_db=np.array([[[80.0, 81.0], [82.0, 83.0]]]),
                best_server_id=np.zeros((2, 2), dtype=int),
                max_rx_power_dbm=np.array([[-40.0, -41.0], [-42.0, -43.0]]),
                rms_delay_spread_ns=np.zeros((2, 2)),
                angular_spread_bs_phi=np.zeros((2, 2)),
                tx_ids=[0],
            )
            ds_svg = os.path.join(tmp, "zero_ds.svg")
            MapVisualizer.export_svg(zero_ds, ds_svg, metric="delay_spread")
            with open(ds_svg, encoding="utf-8") as f:
                self.assertNotIn(">-0.5<", f.read())

            # Resultado sin Wi-Fi rechaza wifi_rate
            urban = example_urban()
            urban.area.resolution_m = 50.0
            res_no_wifi = urban.run()
            with self.assertRaises(ValueError):
                MapVisualizer.export_svg(res_no_wifi, os.path.join(tmp, "bad.svg"), metric="wifi_rate")

            empty = SimulationResult(
                x_coords=np.array([]), y_coords=np.array([]),
                rx_power_dbm=np.zeros((1, 0, 0)), path_loss_db=np.zeros((1, 0, 0)),
                best_server_id=np.zeros((0, 0), dtype=int), max_rx_power_dbm=np.zeros((0, 0)),
                rms_delay_spread_ns=np.zeros((0, 0)), angular_spread_bs_phi=np.zeros((0, 0)),
            )
            with self.assertRaises(ValueError):
                MapVisualizer.export_svg(empty, os.path.join(tmp, "empty.svg"), metric="rx_power")

    def test_cli_logdistance_multiwall_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out1, err1 = io.StringIO(), io.StringIO()
            d_ld = os.path.join(tmp, "ld")
            with redirect_stdout(out1), redirect_stderr(err1):
                code1 = cli.main(["--mode", "logdistance", "--exponent", "2.8", "--size", "200", "--res", "50",
                                  "--outdir", d_ld])
            self.assertEqual(code1, 0, err1.getvalue())
            for name in ("simulation_results.csv", "simulation_summary.json",
                         "coverage_rx_power.svg", "coverage_best_server.svg"):
                self.assertTrue(os.path.exists(os.path.join(d_ld, name)), name)

            out2, err2 = io.StringIO(), io.StringIO()
            d_mw = os.path.join(tmp, "mw")
            with redirect_stdout(out2), redirect_stderr(err2):
                code2 = cli.main(["--mode", "multiwall", "--building", "--wall-loss", "12", "--size", "200",
                                  "--res", "50", "--outdir", d_mw])
            self.assertEqual(code2, 0, err2.getvalue())

            out3, err3 = io.StringIO(), io.StringIO()
            d_mw_def = os.path.join(tmp, "mw_def")
            with redirect_stdout(out3), redirect_stderr(err3):
                code3 = cli.main(["--mode", "multiwall", "--exponent", "2.8", "--size", "200", "--res", "50",
                                  "--outdir", d_mw_def])
            self.assertEqual(code3, 0, err3.getvalue())
            self.assertIn("default for --mode multiwall", out3.getvalue())
            with open(os.path.join(d_ld, "simulation_summary.json"), encoding="utf-8") as f1, \
                    open(os.path.join(d_mw_def, "simulation_summary.json"), encoding="utf-8") as f2:
                mean_ld = json.load(f1)["metrics"]["mean_rx_power_dbm"]
                mean_mw = json.load(f2)["metrics"]["mean_rx_power_dbm"]
                self.assertLess(mean_mw, mean_ld)

        for bad_args in (["--size", "nan"], ["--seed", "-1"], ["--exponent", "0"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                cli.main(bad_args)
            self.assertEqual(ctx.exception.code, 2, bad_args)


class GuiExportsAndLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server("127.0.0.1", 0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.host, cls.port = cls.server.server_address[:2]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _raw_request(self, method: str, path: str, body=None, parse_json: bool = True):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=30)
        try:
            payload = None if body is None else json.dumps(body).encode("utf-8")
            headers = {"Content-Type": "application/json"} if payload is not None else {}
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, dict(resp.getheaders()), json.loads(raw) if (parse_json and raw) else raw
        finally:
            conn.close()

    def test_server_export_svg_new_metrics(self):
        wifi_proj = example_wifi()
        wifi_proj.area.resolution_m = 5.0
        status, _, payload = self._raw_request("POST", "/api/simulate", {"project": wifi_proj.to_dict()})
        self.assertEqual(status, 200, payload)
        rid_wifi = payload["result_id"]
        for metric in ("path_loss", "angular_spread", "wifi_rate", "wifi_mcs", "wifi_contention"):
            st, _, raw = self._raw_request("GET", f"/api/export/{rid_wifi}/svg-{metric}", parse_json=False)
            self.assertEqual(st, 200, metric)
            self.assertIn(b"<svg", raw[:300], metric)

        urban = example_urban()
        urban.area.resolution_m = 50.0
        st2, _, payload2 = self._raw_request("POST", "/api/simulate", {"project": urban.to_dict()})
        self.assertEqual(st2, 200, payload2)
        st_bad, _, err = self._raw_request("GET", f"/api/export/{payload2['result_id']}/svg-wifi_rate")
        self.assertEqual(st_bad, 400)
        self.assertIn("Wi-Fi", err["error"])

    def test_gui_missing_project_error_and_ipv6_server(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code = gui.main(["/no/existe/archivo.orps.json", "--no-browser"])
        self.assertEqual(code, 1)
        self.assertIn("No se pudo leer el proyecto", err.getvalue())
        self.assertNotIn("puerto", err.getvalue())

        if not socket.has_ipv6:
            self.skipTest("IPv6 no disponible en Python")
        try:
            srv = make_server("::1", 0)
        except OSError as exc:
            self.skipTest(f"IPv6 loopback no disponible en este entorno: {exc}")
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            self.assertTrue(srv.url.startswith("http://[::1]:"), srv.url)
            with urllib.request.urlopen(srv.url + "api/info", timeout=10) as resp:
                self.assertEqual(resp.status, 200)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
