"""
OpenRPS - Project files (scenarios)

A project is a plain JSON document that describes a complete scenario, in the
spirit of an RPS project: the prediction area, the transmitters, 2.5D buildings
(polygon footprint extruded to a height), free-standing walls, a library of
materials and the simulation settings.  It is the file format of the graphical
interface (``open-rps-gui``), and it can also be used from scripts::

    from open_rps.project import Project
    project = Project.load("examples/proyecto_urbano.orps.json")
    result = project.run()
    cir = project.probe((120.0, 80.0))

``Project.build_simulator()`` turns the scenario into a ``PropagationSimulator``:
every edge of a building footprint becomes a finite vertical wall, the roof a
horizontal wall bounded by the footprint polygon, and every material sets the
reflection (constant or Fresnel) and the penetration loss of its walls.

Materials (``Material``) follow ITU-R P.2040 for the electrical properties
(eps_r constant, sigma = c * f_GHz^d S/m) and can use a penetration loss that is
fixed, linear in frequency (L = a + b * f_GHz, the form of 3GPP TR 38.901,
Table 7.4.3-1) or opaque.  Since one wall is shared by all the transmitters, the
frequency-dependent values are evaluated at a single *reference frequency*: the
one of the settings, or the frequency of the first enabled transmitter.
"""

import cmath
import copy
import json
import math
import time
import warnings
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .measurements import Measurement, MeasurementError
from .simulation import thermal_noise_dbm
from .wifi import (STANDARDS as WIFI_STANDARDS, ChannelSpec, WifiError, bands_overlap, best_mcs,
                   channel_center_hz, effective_standard, max_streams, overlap_factor)
from .models import Cost231Hata, FreeSpacePathLoss, LogDistancePathLoss, OkumuraHata, TwoRayGroundReflection
from .multipath import ChannelImpulseResponse
from .raytracer import DiffractionEdge, PlanarReflector, Transmitter, _in_polygon
from .simulation import DEFAULT_MIN_DISTANCE_M, PropagationSimulator, SimulationResult

PROJECT_FORMAT = "openrps-project"
PROJECT_VERSION = 4              # 2: floor plan and measurements (1.7.0); 3: Wi-Fi channels (1.8.0);
                                 # 4: wall thickness (1.9.0)
MAX_WALL_THICKNESS_M = 5.0
VACUUM_PERMITTIVITY = 8.8541878128e-12
SPEED_OF_LIGHT = 299792458.0
WIFI_TX_KEYS = ("wifi_band", "wifi_channel", "wifi_width_mhz", "wifi_streams")
WIFI_SETTINGS_DEFAULTS = {"wifi_standard": "ax", "wifi_guard_interval_us": 0.8, "wifi_client_streams": 2,
                          "wifi_cca_dbm": -82.0}
FLOOR_PLAN_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")
MAX_FLOOR_PLAN_CHARS = 30_000_000   # the image as a data URL (about 22 MB of image)
MAX_MEASUREMENTS = 100_000
SIMULATION_MODES = ("raytracing", "fspl", "tworay", "logdistance", "hata", "multiwall")
REFLECTION_MODELS = ("fresnel", "constant")
PENETRATION_MODELS = ("none", "fixed", "frequency", "opaque")
HATA_ENVIRONMENTS = ("urban_large", "urban_medium", "suburban", "open")
# Largest grid accepted by Project.validate (same bound as the CLI)
MAX_GRID_CELLS = 4_000_000
MAX_TRANSMITTERS = 500
MAX_BUILDINGS = 2_000
MAX_WALLS = 5_000
MAX_POLYGON_VERTICES = 500


class ProjectError(ValueError):
    """Invalid project: the message says which element and which field is wrong."""


def _number(value, what: str, minimum: Optional[float] = None, strict: bool = False,
            allow_inf: bool = False) -> float:
    if isinstance(value, bool):
        raise ProjectError(f"{what}: se esperaba un número, se recibió {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ProjectError(f"{what}: se esperaba un número, se recibió {value!r}") from None
    if math.isnan(number) or (math.isinf(number) and not allow_inf):
        raise ProjectError(f"{what}: debe ser un número finito, se recibió {value!r}")
    if minimum is not None and (number <= minimum if strict else number < minimum):
        relation = ">" if strict else ">="
        raise ProjectError(f"{what}: debe ser {relation} {minimum:g}, se recibió {number:g}")
    return number


def _choice(value, options: Sequence[str], what: str) -> str:
    if value not in options:
        raise ProjectError(f"{what}: debe ser uno de {', '.join(options)}; se recibió {value!r}")
    return value


def _from_dict(cls, data: Dict[str, Any], what: str):
    """Dataclass ``cls`` from a dict, rejecting unknown keys (typos would be silently ignored)."""
    if not isinstance(data, dict):
        raise ProjectError(f"{what}: se esperaba un objeto JSON, se recibió {type(data).__name__}")
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ProjectError(f"{what}: campos desconocidos {', '.join(unknown)}")
    try:
        return cls(**data)
    except TypeError as error:
        raise ProjectError(f"{what}: {error}") from None


# --------------------------------------------------------------------------- materials

@dataclass
class Material:
    """
    Electrical properties of the walls made of this material.

    reflection: "fresnel" (default) uses the angle-dependent Fresnel coefficient of a
        smooth dielectric with ``eps_r`` and sigma = ``sigma_c`` * f_GHz ^ ``sigma_d``
        (ITU-R P.2040, Table 3); "constant" uses ``reflectivity`` (|Gamma|, 0..1,
        fixed 180 deg phase).
    penetration: what happens to a ray that crosses a wall of this material:
        "none" (it passes unattenuated), "fixed" (``loss_db`` dB per crossing),
        "frequency" (``loss_a_db`` + ``loss_b_db_per_ghz`` * f_GHz dB, the linear
        form of 3GPP TR 38.901 Table 7.4.3-1) or "opaque" (it is blocked).
    """
    id: str
    name: str = ""
    color: str = "#9a9a9a"
    reflection: str = "fresnel"
    reflectivity: float = 0.5
    eps_r: float = 5.24
    sigma_c: float = 0.0462
    sigma_d: float = 0.7822
    penetration: str = "fixed"
    loss_db: float = 10.0
    loss_a_db: float = 0.0
    loss_b_db_per_ghz: float = 0.0
    note: str = ""

    def validate(self, what: str = "material"):
        what = f"{what} {self.id!r}"
        if not isinstance(self.id, str) or not self.id:
            raise ProjectError("material: el id debe ser un texto no vacío")
        _choice(self.reflection, REFLECTION_MODELS, f"{what}.reflection")
        _choice(self.penetration, PENETRATION_MODELS, f"{what}.penetration")
        reflectivity = _number(self.reflectivity, f"{what}.reflectivity", 0.0)
        if reflectivity > 1.0:
            raise ProjectError(f"{what}.reflectivity: debe estar entre 0 y 1, se recibió {reflectivity:g}")
        _number(self.eps_r, f"{what}.eps_r", 1.0)
        _number(self.sigma_c, f"{what}.sigma_c", 0.0)
        _number(self.sigma_d, f"{what}.sigma_d")
        _number(self.loss_db, f"{what}.loss_db", 0.0)
        _number(self.loss_a_db, f"{what}.loss_a_db")
        _number(self.loss_b_db_per_ghz, f"{what}.loss_b_db_per_ghz")

    def conductivity(self, frequency_hz: float) -> float:
        """sigma in S/m at ``frequency_hz`` (ITU-R P.2040: c * f_GHz^d)."""
        try:
            sigma = float(self.sigma_c) * (frequency_hz / 1e9) ** float(self.sigma_d)
        except OverflowError:
            raise ProjectError(f"material {self.id!r}: conductividad fuera de rango a {frequency_hz:g} Hz") from None
        if not math.isfinite(sigma):
            raise ProjectError(f"material {self.id!r}: conductividad no finita a {frequency_hz:g} Hz")
        return sigma

    def penetration_loss_db(self, frequency_hz: float) -> Optional[float]:
        """Loss per crossing in dB at ``frequency_hz``: None (no obstruction), a value >= 0, or inf."""
        if self.penetration == "none":
            return None
        if self.penetration == "opaque":
            return float("inf")
        if self.penetration == "fixed":
            return float(self.loss_db)
        return max(0.0, float(self.loss_a_db) + float(self.loss_b_db_per_ghz) * frequency_hz / 1e9)

    def surface_kwargs(self, frequency_hz: float) -> Dict[str, Any]:
        """Reflection parameters (reflectivity, or eps_r and sigma) for walls and edges of this material."""
        if self.reflection == "constant":
            return {"reflectivity": float(self.reflectivity)}
        return {"eps_r": float(self.eps_r), "sigma": self.conductivity(frequency_hz)}

    def shadow_loss_db(self, frequency_hz: float, crossings: int) -> float:
        """Loss of a ray that crosses ``crossings`` walls of this material (DiffractionEdge.shadow_loss_db)."""
        loss = self.penetration_loss_db(frequency_hz)
        if loss is None:
            return 0.0
        return float("inf") if math.isinf(loss) else crossings * loss

    def reflector_kwargs(self, frequency_hz: float) -> Dict[str, Any]:
        """Keyword arguments of ``PlanarReflector`` for a wall of this material."""
        kwargs: Dict[str, Any] = {"transmission_loss_db": self.penetration_loss_db(frequency_hz)}
        if self.reflection == "constant":
            kwargs["reflectivity"] = float(self.reflectivity)
        else:
            kwargs["eps_r"] = float(self.eps_r)
            kwargs["sigma"] = self.conductivity(frequency_hz)
        return kwargs


def slab_loss_db(eps_r: float, sigma: float, frequency_hz: float, thickness_m: float) -> float:
    """
    Loss in dB (>= 0) of a plane wave that crosses a homogeneous slab of thickness
    ``thickness_m`` at normal incidence (new in 1.9.0): the single-layer model of
    ITU-R P.2040, with the multiple reflections inside the slab.  The complex relative
    permittivity is eps_r - j sigma / (2 pi f eps_0) and the loss is -20 log10 |T|, with

        T = (1 - R^2) exp(-j q) / (1 - R^2 exp(-2 j q)),   R = (1 - n) / (1 + n),
        q = 2 pi f d n / c,   n = sqrt(complex permittivity) (Re n > 0, Im n <= 0).

    A thin slab is almost transparent (0 dB as d -> 0); a lossless slab half a
    wavelength thick (inside the material) is transparent too; a thick lossy one
    loses about 8.686 alpha d dB plus the two interfaces.
    """
    if thickness_m <= 0.0:
        return 0.0
    eta = complex(eps_r, -sigma / (2.0 * math.pi * frequency_hz * VACUUM_PERMITTIVITY))
    n = cmath.sqrt(eta)                                  # principal branch: Re > 0, Im <= 0
    r2 = ((1.0 - n) / (1.0 + n)) ** 2
    q = 2.0 * math.pi * frequency_hz * thickness_m * n / SPEED_OF_LIGHT
    if q.imag < -300.0:
        one_minus_r2 = abs(1.0 - r2)
        if one_minus_r2 <= 0.0:
            return float("inf")
        return max(0.0, -20.0 * (math.log10(one_minus_r2) + q.imag * math.log10(math.e)))
    attenuation = cmath.exp(-1j * q)                     # |.| = exp(Im q) <= 1
    t = (1.0 - r2) * attenuation / (1.0 - r2 * attenuation * attenuation)
    mag_t = abs(t)
    if mag_t <= 0.0:
        return float("inf")
    return max(0.0, -20.0 * math.log10(mag_t))


def default_materials() -> List[Material]:
    """
    Materials library.  eps_r and sigma: ITU-R P.2040-3, Table 3 (valid roughly
    1-100 GHz; brick 1-10 GHz).  Penetration: 3GPP TR 38.901 Table 7.4.3-1 where it
    gives a formula (concrete, glass, IRR glass, wood); typical fixed values otherwise.
    """
    return [
        Material("concreto", "Concreto", "#8d8a83", "fresnel", 0.5, 5.24, 0.0462, 0.7822,
                 "frequency", 15.0, 5.0, 4.0, "P.2040; penetración 3GPP: 5 + 4·f dB"),
        Material("ladrillo", "Ladrillo", "#b0603c", "fresnel", 0.5, 3.91, 0.0238, 0.16,
                 "fixed", 10.0, 0.0, 0.0, "P.2040 (1–10 GHz); penetración típica 10 dB"),
        Material("vidrio", "Vidrio", "#7fb7d9", "fresnel", 0.5, 6.31, 0.0036, 1.3394,
                 "frequency", 2.5, 2.0, 0.2, "P.2040; penetración 3GPP: 2 + 0.2·f dB"),
        Material("vidrio_irr", "Vidrio IRR (bajo emisivo)", "#4f8fb3", "fresnel", 0.5, 6.31, 0.0036, 1.3394,
                 "frequency", 23.7, 23.0, 0.3, "Penetración 3GPP: 23 + 0.3·f dB"),
        Material("madera", "Madera", "#a47844", "fresnel", 0.5, 1.99, 0.0047, 1.0718,
                 "frequency", 5.1, 4.85, 0.12, "P.2040; penetración 3GPP: 4.85 + 0.12·f dB"),
        Material("tablaroca", "Tablaroca", "#d8d3c6", "fresnel", 0.5, 2.73, 0.0085, 0.9395,
                 "fixed", 3.0, 0.0, 0.0, "P.2040; penetración típica 3 dB"),
        Material("metal", "Metal", "#5c6670", "constant", 1.0, 1.0, 1e7, 0.0,
                 "opaque", 0.0, 0.0, 0.0, "Reflector perfecto y opaco"),
        Material("ideal", "Muro ideal (solo refleja)", "#b9b4a8", "constant", 0.5, 5.0, 0.0, 0.0,
                 "none", 0.0, 0.0, 0.0, "Comportamiento de OpenRPS 1.2: refleja y no tapa"),
    ]


# --------------------------------------------------------------------------- geometry

def _clean_polygon(points, what: str) -> List[List[float]]:
    """Vertices as [[x, y], ...]: finite, consecutive duplicates and closing vertex removed, >= 3."""
    if not isinstance(points, (list, tuple)):
        raise ProjectError(f"{what}: se esperaba una lista de vértices [x, y]")
    if len(points) > MAX_POLYGON_VERTICES:
        raise ProjectError(f"{what}: demasiados vértices ({len(points)}, máximo {MAX_POLYGON_VERTICES})")
    polygon: List[List[float]] = []
    for k, vertex in enumerate(points):
        if not isinstance(vertex, (list, tuple)) or len(vertex) != 2:
            raise ProjectError(f"{what}: el vértice {k} debe ser [x, y]")
        point = [_number(vertex[0], f"{what}[{k}].x"), _number(vertex[1], f"{what}[{k}].y")]
        if not polygon or point != polygon[-1]:
            polygon.append(point)
    if len(polygon) > 1 and polygon[0] == polygon[-1]:
        polygon.pop()
    if len(polygon) < 3:
        raise ProjectError(f"{what}: un polígono necesita al menos 3 vértices distintos")
    if abs(polygon_area(polygon)) == 0.0:
        raise ProjectError(f"{what}: el polígono tiene área nula")
    if _self_intersects(polygon):
        raise ProjectError(f"{what}: el polígono se cruza consigo mismo")
    return polygon


def polygon_area(polygon: Sequence[Sequence[float]]) -> float:
    """Signed area (shoelace formula): > 0 counter-clockwise."""
    n = len(polygon)
    return 0.5 * sum(polygon[i][0] * polygon[(i + 1) % n][1] - polygon[(i + 1) % n][0] * polygon[i][1]
                     for i in range(n))


def _segments_intersect(p1, p2, q1, q2) -> bool:
    def orient(a, b, c):
        value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return 0 if value == 0 else (1 if value > 0 else -1)

    def on_segment(a, b, c):
        return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])

    o1, o2, o3, o4 = orient(p1, p2, q1), orient(p1, p2, q2), orient(q1, q2, p1), orient(q1, q2, p2)
    if o1 != o2 and o3 != o4:
        return True
    return ((o1 == 0 and on_segment(p1, p2, q1)) or (o2 == 0 and on_segment(p1, p2, q2))
            or (o3 == 0 and on_segment(q1, q2, p1)) or (o4 == 0 and on_segment(q1, q2, p2)))


def _self_intersects(polygon) -> bool:
    n = len(polygon)
    edges = [(polygon[i], polygon[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue                                   # adjacent edges share a vertex
            if _segments_intersect(*edges[i], *edges[j]):
                return True
    return False


def vertical_wall(start: Sequence[float], end: Sequence[float], z_min: float, z_max: float,
                  name: str, **material_kwargs) -> PlanarReflector:
    """
    Finite vertical wall over the segment start -> end (x, y), from z_min to z_max.
    The axis-aligned box of the segment limits the patch exactly, also for oblique
    walls: the vertical plane of the segment meets that box only along the segment.
    """
    (x0, y0), (x1, y1) = start, end
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length == 0.0:
        raise ProjectError(f"{name}: el muro tiene longitud nula")
    return PlanarReflector(p0=[x0, y0, 0.0], normal=[dy / length, -dx / length, 0.0], name=name,
                           bounds=(min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1), z_min, z_max),
                           **material_kwargs)


@dataclass
class Building:
    """2.5D building: polygon footprint (x, y in meters) extruded from the ground to ``height_m``."""
    id: str
    name: str = ""
    footprint: List[List[float]] = field(default_factory=list)
    height_m: float = 10.0
    material: str = "concreto"
    roof: bool = True

    def validate(self, materials: Dict[str, Material], what: str = "edificio"):
        what = f"{what} {self.name or self.id!r}"
        self.footprint = _clean_polygon(self.footprint, f"{what}.footprint")
        self.height_m = _number(self.height_m, f"{what}.height_m", 0.0, strict=True)
        if self.material not in materials:
            raise ProjectError(f"{what}: material desconocido {self.material!r}")
        self.roof = bool(self.roof)

    def reflectors(self, material: Material, frequency_hz: float) -> List[PlanarReflector]:
        """One finite vertical wall per edge of the footprint, plus the roof if ``roof``."""
        kwargs = material.reflector_kwargs(frequency_hz)
        label = self.name or self.id
        walls = []
        n = len(self.footprint)
        for k in range(n):
            start, end = self.footprint[k], self.footprint[(k + 1) % n]
            walls.append(vertical_wall(start, end, 0.0, self.height_m, f"{label} · fachada {k + 1}", **kwargs))
        if self.roof:
            x0, y0 = self.footprint[0]
            walls.append(PlanarReflector(p0=[x0, y0, self.height_m], normal=[0.0, 0.0, 1.0],
                                         name=f"{label} · techo", footprint=self.footprint, **kwargs))
        return walls

    def edges(self, material: Material, frequency_hz: float) -> List[DiffractionEdge]:
        """
        Diffracting edges of the building (new in 1.5.0): one vertical edge per convex
        corner of the footprint (reflex corners, the inside corner of an L, do not
        diffract into the exterior) and, with a roof, one horizontal edge per side of
        the roof (a right-angled wedge, n = 1.5).  A ray just behind an edge crosses
        two walls of the building, so the shadow loss is twice the penetration loss.
        """
        label = self.name or self.id
        poly = [list(map(float, q)) for q in self.footprint]
        order = list(range(len(poly)))
        if polygon_area(poly) < 0:                     # the geometry below assumes counter-clockwise
            poly, order = poly[::-1], order[::-1]
        common = dict(material.surface_kwargs(frequency_hz), shadow_loss_db=material.shadow_loss_db(frequency_hz, 2))
        out: List[DiffractionEdge] = []
        n = len(poly)
        for i in range(n):
            prev, here, nxt = np.array(poly[i - 1]), np.array(poly[i]), np.array(poly[(i + 1) % n])
            t0 = (nxt - here) / np.linalg.norm(nxt - here)
            tn = (prev - here) / np.linalg.norm(prev - here)
            n0 = np.array([t0[1], -t0[0]])               # outward normal of the side here -> next
            exterior = math.atan2(float(tn @ n0), float(tn @ t0)) % (2.0 * math.pi)
            wedge_n = exterior / math.pi
            if wedge_n <= 1.0 + 1e-9:
                continue
            out.append(DiffractionEdge(start=[here[0], here[1], 0.0], end=[here[0], here[1], self.height_m],
                                       face_direction=[t0[0], t0[1], 0.0], face_normal=[n0[0], n0[1], 0.0],
                                       wedge_n=min(wedge_n, 2.0), polarization="soft",
                                       name=f"{label} · esquina {order[i] + 1}", **common))
        if self.roof:
            for i in range(n):
                a, b = np.array(poly[i]), np.array(poly[(i + 1) % n])
                t = (b - a) / np.linalg.norm(b - a)
                inward = np.array([-t[1], t[0]])
                side = min(order[i], order[(i + 1) % n]) + 1 if abs(order[i] - order[(i + 1) % n]) == 1 else n
                out.append(DiffractionEdge(start=[a[0], a[1], self.height_m], end=[b[0], b[1], self.height_m],
                                           face_direction=[inward[0], inward[1], 0.0], face_normal=[0.0, 0.0, 1.0],
                                           wedge_n=1.5, polarization="hard",
                                           name=f"{label} · borde del techo {side}", **common))
        return out

    def contains_xy(self, x, y) -> np.ndarray:
        """True where the points (x, y) are inside the footprint (edges included)."""
        return _in_polygon(x, y, np.asarray(self.footprint, dtype=float))


@dataclass
class Wall:
    """Free-standing vertical wall over the segment ``start`` -> ``end``, from ``z_min_m`` to ``z_max_m``."""
    id: str
    name: str = ""
    start: List[float] = field(default_factory=lambda: [0.0, 0.0])
    end: List[float] = field(default_factory=lambda: [10.0, 0.0])
    z_min_m: float = 0.0
    z_max_m: float = 3.0
    material: str = "ladrillo"
    thickness_m: Optional[float] = None     # 1.9.0: with it, the loss follows the thickness (slab_loss_db)

    def validate(self, materials: Dict[str, Material], what: str = "muro"):
        what = f"{what} {self.name or self.id!r}"
        for attr in ("start", "end"):
            point = getattr(self, attr)
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ProjectError(f"{what}.{attr}: debe ser [x, y]")
            setattr(self, attr, [_number(point[0], f"{what}.{attr}.x"), _number(point[1], f"{what}.{attr}.y")])
        if self.start == self.end:
            raise ProjectError(f"{what}: el muro tiene longitud nula")
        self.z_min_m = _number(self.z_min_m, f"{what}.z_min_m")
        self.z_max_m = _number(self.z_max_m, f"{what}.z_max_m")
        if self.z_max_m <= self.z_min_m:
            raise ProjectError(f"{what}: z_max_m debe ser mayor que z_min_m")
        if self.material not in materials:
            raise ProjectError(f"{what}: material desconocido {self.material!r}")
        if self.thickness_m is not None:
            thickness = _number(self.thickness_m, f"{what}.thickness_m")
            if not 0.0 < thickness <= MAX_WALL_THICKNESS_M:
                raise ProjectError(f"{what}.thickness_m: el espesor debe estar entre 0 y {MAX_WALL_THICKNESS_M:g} m, "
                                   f"se recibió {thickness:g}")
            self.thickness_m = thickness

    def penetration_loss_db(self, material: Material, frequency_hz: float) -> Optional[float]:
        """
        Loss per crossing of this wall: the one of its material, or, with ``thickness_m``
        and a material with a finite loss ("fixed" or "frequency"), the loss of a slab
        of that thickness with the eps_r and sigma of the material (``slab_loss_db``).
        Materials that do not obstruct or are opaque stay so.
        """
        if self.thickness_m is None or material.penetration not in ("fixed", "frequency"):
            return material.penetration_loss_db(frequency_hz)
        return slab_loss_db(float(material.eps_r), material.conductivity(frequency_hz), frequency_hz,
                            float(self.thickness_m))

    def reflector(self, material: Material, frequency_hz: float) -> PlanarReflector:
        kwargs = material.reflector_kwargs(frequency_hz)
        kwargs["transmission_loss_db"] = self.penetration_loss_db(material, frequency_hz)
        return vertical_wall(self.start, self.end, self.z_min_m, self.z_max_m, self.name or self.id, **kwargs)

    def edges(self, material: Material, frequency_hz: float, start_free: bool = True,
              end_free: bool = True) -> List[DiffractionEdge]:
        """
        Diffracting edges of the wall, a thin screen (half planes, n = 2; new in 1.5.0):
        the top edge, the bottom edge if the wall does not stand on the ground, and
        the two vertical ends, except the ends that touch another wall or building
        (``start_free`` / ``end_free`` False): there the edge is not free.
        """
        label = self.name or self.id
        (x0, y0), (x1, y1) = self.start, self.end
        length = math.hypot(x1 - x0, y1 - y0)
        along = [(x1 - x0) / length, (y1 - y0) / length, 0.0]
        normal = [along[1], -along[0], 0.0]
        loss = self.penetration_loss_db(material, frequency_hz)
        shadow = 0.0 if loss is None else float(loss)
        common = dict(material.surface_kwargs(frequency_hz), shadow_loss_db=shadow)
        out = [DiffractionEdge(start=[x0, y0, self.z_max_m], end=[x1, y1, self.z_max_m], face_direction=[0.0, 0.0, -1.0],
                               face_normal=normal, wedge_n=2.0, polarization="hard", name=f"{label} · borde superior",
                               **common)]
        if self.z_min_m > 1e-9:
            out.append(DiffractionEdge(start=[x0, y0, self.z_min_m], end=[x1, y1, self.z_min_m],
                                       face_direction=[0.0, 0.0, 1.0], face_normal=normal, wedge_n=2.0,
                                       polarization="hard", name=f"{label} · borde inferior", **common))
        for free, point, direction, which in ((start_free, (x0, y0), along, "inicio"),
                                              (end_free, (x1, y1), [-along[0], -along[1], 0.0], "final")):
            if free:
                out.append(DiffractionEdge(start=[point[0], point[1], self.z_min_m], end=[point[0], point[1], self.z_max_m],
                                           face_direction=direction, face_normal=normal, wedge_n=2.0, polarization="soft",
                                           name=f"{label} · extremo ({which})", **common))
        return out


# --------------------------------------------------------------------------- transmitters, area, settings

@dataclass
class TransmitterSpec:
    """A ``Transmitter`` plus the fields of the interface (name, enabled)."""
    tx_id: int
    name: str = ""
    x: float = 0.0
    y: float = 0.0
    z: float = 25.0
    tx_power_dbm: float = 43.0
    frequency_hz: float = 2.4e9
    antenna_gain_dbi: float = 14.0
    pattern: str = "isotropic"
    azimuth_deg: float = 0.0
    beamwidth_az_deg: float = 65.0
    beamwidth_el_deg: float = 65.0
    downtilt_deg: float = 0.0
    enabled: bool = True
    # 1.8.0: Wi-Fi channel.  With wifi_channel the frequency is the centre of the channel
    wifi_band: Optional[str] = None       # "2.4", "5" or "6" (GHz)
    wifi_channel: Optional[int] = None    # primary 20 MHz channel
    wifi_width_mhz: int = 20              # 20, 40, 80 or 160 (2.4 GHz: 20)
    wifi_streams: int = 2                 # spatial streams of the AP

    def validate(self, what: str = "transmisor"):
        what = f"{what} {self.name or self.tx_id!r}"
        if isinstance(self.tx_id, bool) or not isinstance(self.tx_id, int) or self.tx_id < 0:
            raise ProjectError(f"{what}.tx_id: debe ser un entero >= 0")
        for name in ("x", "y", "tx_power_dbm", "antenna_gain_dbi", "azimuth_deg", "downtilt_deg"):
            setattr(self, name, _number(getattr(self, name), f"{what}.{name}"))
        self.z = _number(self.z, f"{what}.z", 0.0)
        self.frequency_hz = _number(self.frequency_hz, f"{what}.frequency_hz", 0.0, strict=True)
        for name in ("beamwidth_az_deg", "beamwidth_el_deg"):
            setattr(self, name, _number(getattr(self, name), f"{what}.{name}", 0.0, strict=True))
        _choice(self.pattern, ("isotropic", "sector"), f"{what}.pattern")
        self.enabled = bool(self.enabled)
        if isinstance(self.wifi_streams, bool) or not isinstance(self.wifi_streams, int) \
                or not 1 <= self.wifi_streams <= 8:
            raise ProjectError(f"{what}.wifi_streams: debe ser un entero de 1 a 8")
        if self.wifi_channel is None:
            self.wifi_band = None
            return
        band = {2.4: "2.4", 5: "5", 6: "6"}.get(self.wifi_band, self.wifi_band) \
            if isinstance(self.wifi_band, (int, float)) and not isinstance(self.wifi_band, bool) else self.wifi_band
        if isinstance(self.wifi_channel, bool) or not isinstance(self.wifi_channel, int):
            raise ProjectError(f"{what}.wifi_channel: debe ser un entero o null")
        try:
            self.frequency_hz = channel_center_hz(str(band), self.wifi_channel, self.wifi_width_mhz)
        except WifiError as error:
            raise ProjectError(f"{what}: {error}") from None
        self.wifi_band = str(band)
        self.wifi_width_mhz = int(self.wifi_width_mhz)

    def to_transmitter(self) -> Transmitter:
        return Transmitter(tx_id=self.tx_id, x=self.x, y=self.y, z=self.z, tx_power_dbm=self.tx_power_dbm,
                           frequency_hz=self.frequency_hz, antenna_gain_dbi=self.antenna_gain_dbi,
                           azimuth_deg=self.azimuth_deg, beamwidth_az_deg=self.beamwidth_az_deg,
                           beamwidth_el_deg=self.beamwidth_el_deg, downtilt_deg=self.downtilt_deg,
                           pattern=self.pattern)


@dataclass
class Area:
    """Prediction area: rectangle, grid step and receiver height (all in meters)."""
    x_min: float = 0.0
    x_max: float = 500.0
    y_min: float = 0.0
    y_max: float = 500.0
    resolution_m: float = 5.0
    rx_height_m: float = 1.5

    def validate(self):
        for name in ("x_min", "x_max", "y_min", "y_max"):
            setattr(self, name, _number(getattr(self, name), f"area.{name}"))
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ProjectError("area: x_max y y_max deben ser mayores que x_min y y_min")
        self.resolution_m = _number(self.resolution_m, "area.resolution_m", 0.0, strict=True)
        self.rx_height_m = _number(self.rx_height_m, "area.rx_height_m", 0.0)
        cells = self.cells()
        if cells > MAX_GRID_CELLS:
            raise ProjectError(f"area: la grilla tiene {cells} píxeles (máximo {MAX_GRID_CELLS}); "
                               "aumenta la resolución (resolution_m) o reduce el área")

    def cells(self) -> int:
        nx = int(math.floor((self.x_max - self.x_min) / self.resolution_m + 1e-9)) + 1
        ny = int(math.floor((self.y_max - self.y_min) / self.resolution_m + 1e-9)) + 1
        return nx * ny


@dataclass
class Settings:
    """Simulation settings (same meaning as the arguments of ``run_raytracing_simulation``)."""
    mode: str = "raytracing"
    coherent: bool = False
    min_distance_m: float = DEFAULT_MIN_DISTANCE_M
    shadow_sigma_db: float = 0.0
    seed: Optional[int] = None
    hata_environment: str = "urban_medium"
    log_distance_exponent: float = 3.0
    log_distance_d0_m: float = 1.0
    sinr: bool = True
    noise_figure_db: float = 7.0
    bandwidth_hz: float = 20e6
    # 1.8.0: Wi-Fi (only used by transmitters with a Wi-Fi channel)
    wifi_standard: str = "ax"             # "n", "ac" or "ax": generation of the APs and clients
    wifi_guard_interval_us: float = 0.8
    wifi_client_streams: int = 2          # spatial streams of the client device
    wifi_cca_dbm: float = -82.0           # level above which another AP on the channel takes air time
    ground_eps_r: float = 15.0
    ground_sigma: float = 0.005
    reference_frequency_hz: Optional[float] = None
    diffraction: bool = True          # UTD diffraction at the edges of buildings and walls (new in 1.5.0)
    max_reflections: int = 1          # 2: also double reflections wall-wall and wall-ground (new in 1.5.0)
    max_diffractions: int = 1         # 2: also rays diffracted by two edges in a row (new in 1.6.0)
    mixed_interactions: bool = False  # reflection then diffraction and diffraction then reflection (new in 1.6.0)

    def validate(self):
        _choice(self.mode, SIMULATION_MODES, "settings.mode")
        self.diffraction = bool(self.diffraction)
        if isinstance(self.max_reflections, bool) or self.max_reflections not in (1, 2):
            raise ProjectError(f"settings.max_reflections: debe ser 1 o 2, se recibió {self.max_reflections!r}")
        if isinstance(self.max_diffractions, bool) or self.max_diffractions not in (1, 2):
            raise ProjectError(f"settings.max_diffractions: debe ser 1 o 2, se recibió {self.max_diffractions!r}")
        self.mixed_interactions = bool(self.mixed_interactions)
        _choice(self.hata_environment, HATA_ENVIRONMENTS, "settings.hata_environment")
        self.coherent = bool(self.coherent)
        self.sinr = bool(self.sinr)
        self.min_distance_m = _number(self.min_distance_m, "settings.min_distance_m", 0.0)
        self.shadow_sigma_db = _number(self.shadow_sigma_db, "settings.shadow_sigma_db", 0.0)
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0):
            raise ProjectError("settings.seed: debe ser null o un entero >= 0")
        self.log_distance_exponent = _number(self.log_distance_exponent, "settings.log_distance_exponent", 0.0, True)
        self.log_distance_d0_m = _number(self.log_distance_d0_m, "settings.log_distance_d0_m", 0.0, True)
        self.noise_figure_db = _number(self.noise_figure_db, "settings.noise_figure_db")
        self.bandwidth_hz = _number(self.bandwidth_hz, "settings.bandwidth_hz", 0.0, True)
        _choice(self.wifi_standard, tuple(WIFI_STANDARDS), "settings.wifi_standard")
        self.wifi_guard_interval_us = _number(self.wifi_guard_interval_us, "settings.wifi_guard_interval_us", 0.0, True)
        allowed = WIFI_STANDARDS[self.wifi_standard][4]
        if not any(abs(self.wifi_guard_interval_us - g) < 1e-9 for g in allowed):
            raise ProjectError(f"settings.wifi_guard_interval_us: con {WIFI_STANDARDS[self.wifi_standard][0]} "
                               f"debe ser {' o '.join(f'{g:g}' for g in allowed)} µs")
        if isinstance(self.wifi_client_streams, bool) or not isinstance(self.wifi_client_streams, int) \
                or not 1 <= self.wifi_client_streams <= 8:
            raise ProjectError("settings.wifi_client_streams: debe ser un entero de 1 a 8")
        self.wifi_cca_dbm = _number(self.wifi_cca_dbm, "settings.wifi_cca_dbm")
        self.ground_eps_r = _number(self.ground_eps_r, "settings.ground_eps_r", 1.0)
        self.ground_sigma = _number(self.ground_sigma, "settings.ground_sigma", 0.0)
        if self.reference_frequency_hz is not None:
            self.reference_frequency_hz = _number(self.reference_frequency_hz,
                                                  "settings.reference_frequency_hz", 0.0, True)


@dataclass
class FloorPlan:
    """
    Image under the map (a scanned floor plan, an aerial photo), new in 1.7.0.  It is
    only drawn: the simulation does not use it.  ``image`` is a data URL
    ("data:image/png;base64,...") so that the project file carries it.  The image
    is placed with its lower-left corner at (x_m, y_m) and is ``width_m`` meters
    wide; its height follows from its size in pixels.
    """
    image: str
    pixel_width: int
    pixel_height: int
    x_m: float = 0.0
    y_m: float = 0.0
    width_m: float = 10.0
    opacity: float = 0.7
    visible: bool = True
    name: str = ""

    def validate(self):
        if not isinstance(self.image, str) or not self.image.startswith("data:"):
            raise ProjectError("plano: la imagen debe ser un data URL (data:image/png;base64,...)")
        head = self.image[5:self.image.find(",")] if "," in self.image else ""
        mime = head.split(";")[0]
        if mime not in FLOOR_PLAN_TYPES or not head.endswith(";base64"):
            raise ProjectError(f"plano: formato de imagen {mime or '?'!r} no soportado (PNG, JPEG, WebP o GIF)")
        if len(self.image) > MAX_FLOOR_PLAN_CHARS:
            raise ProjectError(f"plano: la imagen ocupa {len(self.image) / 1e6:.1f} MB como texto "
                               f"(máximo {MAX_FLOOR_PLAN_CHARS / 1e6:.0f} MB); redúcela o comprímela")
        for name in ("pixel_width", "pixel_height"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0 or value > 100_000:
                raise ProjectError(f"plano.{name}: debe ser un entero entre 1 y 100000, se recibió {value!r}")
        self.x_m = _number(self.x_m, "plano.x_m")
        self.y_m = _number(self.y_m, "plano.y_m")
        self.width_m = _number(self.width_m, "plano.width_m", 0.0, strict=True)
        self.opacity = _number(self.opacity, "plano.opacity", 0.0)
        if self.opacity > 1.0:
            raise ProjectError(f"plano.opacity: debe estar entre 0 y 1, se recibió {self.opacity:g}")
        self.visible = bool(self.visible)
        self.name = str(self.name or "")

    @property
    def height_m(self) -> float:
        return self.width_m * self.pixel_height / self.pixel_width

    @property
    def meters_per_pixel(self) -> float:
        return self.width_m / self.pixel_width


# --------------------------------------------------------------------------- project

@dataclass
class ProbeResult:
    """Rays and channel metrics at one receiver point (see ``Project.probe``)."""
    point: Tuple[float, float, float]
    mode: str
    per_transmitter: List[Dict[str, Any]]
    reflector_names: List[str]
    wifi: Optional[Dict[str, Any]] = None      # 1.8.0: serving AP, SINR, MCS, rate and interferers

    def to_dict(self) -> Dict[str, Any]:
        data = {"point": list(self.point), "mode": self.mode, "transmitters": self.per_transmitter}
        if self.wifi is not None:
            data["wifi"] = self.wifi
        return _json_safe(data)


def _json_safe(value):
    """Replace NaN / +-inf by None (or "inf" / "-inf" for infinite losses) so that the output is strict JSON."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    if isinstance(value, np.integer):
        return int(value)
    return value


@dataclass
class Project:
    """A complete scenario.  ``Project.from_dict`` / ``to_dict`` map it to and from JSON."""
    name: str = "Proyecto OpenRPS"
    description: str = ""
    area: Area = field(default_factory=Area)
    settings: Settings = field(default_factory=Settings)
    materials: List[Material] = field(default_factory=default_materials)
    transmitters: List[TransmitterSpec] = field(default_factory=list)
    buildings: List[Building] = field(default_factory=list)
    walls: List[Wall] = field(default_factory=list)
    floor_plan: Optional[FloorPlan] = None                            # new in 1.7.0
    measurements: List[Measurement] = field(default_factory=list)     # new in 1.7.0

    # ----- (de)serialization
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Project":
        if not isinstance(data, dict):
            raise ProjectError("proyecto: se esperaba un objeto JSON")
        fmt = data.get("format", PROJECT_FORMAT)
        if fmt != PROJECT_FORMAT:
            raise ProjectError(f"proyecto: formato {fmt!r} desconocido (se esperaba {PROJECT_FORMAT!r})")
        version = data.get("version", PROJECT_VERSION)
        if isinstance(version, bool) or not isinstance(version, int) or version < 1 or version > PROJECT_VERSION:
            raise ProjectError(f"proyecto: versión {version!r} no soportada (esta versión lee 1..{PROJECT_VERSION})")
        known = {"format", "version", "name", "description", "area", "settings", "materials",
                 "transmitters", "buildings", "walls", "floor_plan", "measurements"}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ProjectError(f"proyecto: campos desconocidos {', '.join(unknown)}")

        def _list(key: str, default=None):
            val = data.get(key, default)
            if not isinstance(val, list):
                raise ProjectError(f"proyecto.{key}: se esperaba una lista JSON")
            return val

        materials = data.get("materials")
        if materials is not None and not isinstance(materials, list):
            raise ProjectError("proyecto.materials: se esperaba una lista JSON")
        measurements_raw = data.get("measurements")
        if measurements_raw is not None and not isinstance(measurements_raw, list):
            raise ProjectError("proyecto.measurements: se esperaba una lista JSON")
        raw_name = data.get("name")
        raw_desc = data.get("description")
        project = cls(
            name="Proyecto OpenRPS" if raw_name is None else str(raw_name),
            description="" if raw_desc is None else str(raw_desc),
            area=_from_dict(Area, data.get("area", {}), "area"),
            settings=_from_dict(Settings, data.get("settings", {}), "settings"),
            materials=default_materials() if materials is None
            else [_from_dict(Material, m, "material") for m in materials],
            transmitters=[_from_dict(TransmitterSpec, t, "transmisor") for t in _list("transmitters", [])],
            buildings=[_from_dict(Building, b, "edificio") for b in _list("buildings", [])],
            walls=[_from_dict(Wall, w, "muro") for w in _list("walls", [])],
            floor_plan=None if data.get("floor_plan") is None else _from_dict(FloorPlan, data["floor_plan"], "plano"),
            measurements=[_from_dict(Measurement, m, f"medición {i + 1}")
                          for i, m in enumerate(measurements_raw or [])],
        )
        project.validate()
        return project

    def to_dict(self) -> Dict[str, Any]:
        data = {"format": PROJECT_FORMAT, "version": PROJECT_VERSION, "name": self.name,
                "description": self.description, "area": asdict(self.area), "settings": asdict(self.settings),
                "materials": [asdict(m) for m in self.materials],
                "transmitters": [asdict(t) for t in self.transmitters],
                "buildings": [asdict(b) for b in self.buildings],
                "walls": [asdict(w) for w in self.walls]}
        # Written only when present, so that a project without them stays readable by older versions:
        # without Wi-Fi by 1.7.0, and without floor plan nor measurements by 1.4.0 - 1.6.0
        wifi = any(t.wifi_channel is not None for t in self.transmitters)
        for t in data["transmitters"]:
            if t["wifi_channel"] is None:
                for key in WIFI_TX_KEYS:
                    t.pop(key)
        if not wifi and all(data["settings"][k] == v for k, v in WIFI_SETTINGS_DEFAULTS.items()):
            for key in WIFI_SETTINGS_DEFAULTS:
                data["settings"].pop(key)
        data["version"] = 1
        if self.floor_plan is not None or self.measurements:
            data["version"] = 2
            if self.floor_plan is not None:
                data["floor_plan"] = asdict(self.floor_plan)
            if self.measurements:
                data["measurements"] = [asdict(m) for m in self.measurements]
        if wifi or "wifi_standard" in data["settings"]:
            data["version"] = 3
        thickness = False
        for w in data["walls"]:
            if w["thickness_m"] is None:
                w.pop("thickness_m")
            else:
                thickness = True
        if thickness:
            data["version"] = 4
        return copy.deepcopy(data)

    @classmethod
    def load(cls, path: str) -> "Project":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")

    # ----- validation
    def validate(self) -> "Project":
        """Check every element (raises ``ProjectError``) and normalize the values in place."""
        self.area.validate()
        self.settings.validate()
        if len(self.transmitters) > MAX_TRANSMITTERS:
            raise ProjectError(f"transmisores: hay {len(self.transmitters)} (máximo {MAX_TRANSMITTERS})")
        if len(self.buildings) > MAX_BUILDINGS:
            raise ProjectError(f"edificios: hay {len(self.buildings)} (máximo {MAX_BUILDINGS})")
        if len(self.walls) > MAX_WALLS:
            raise ProjectError(f"muros: hay {len(self.walls)} (máximo {MAX_WALLS})")
        ids = [m.id for m in self.materials]
        if len(set(ids)) != len(ids):
            raise ProjectError("materiales: hay ids repetidos")
        for material in self.materials:
            material.validate()
        materials = self.material_map()
        tx_ids = [t.tx_id for t in self.transmitters]
        if len(set(tx_ids)) != len(tx_ids):
            raise ProjectError("transmisores: hay tx_id repetidos (cada transmisor necesita uno distinto)")
        for tx in self.transmitters:
            tx.validate()
        if self.settings.mode == "hata":
            for tx in self.enabled_transmitters():
                if tx.z <= 0.0:
                    raise ProjectError(f"transmisor {tx.name or tx.tx_id!r}: en modo Hata la altura z debe ser > 0 m")
        for building in self.buildings:
            building.validate(materials)
        for wall in self.walls:
            wall.validate(materials)
        for tx in self.transmitters:
            if tx.wifi_channel is None:
                continue
            name = f"transmisor {tx.name or tx.tx_id!r}"
            if tx.wifi_band == "6" and self.settings.wifi_standard != "ax":
                raise ProjectError(f"{name}: la banda de 6 GHz requiere Wi-Fi 6E (estándar ax)")
            standard = effective_standard(self.settings.wifi_standard, tx.wifi_band)
            if tx.wifi_width_mhz not in WIFI_STANDARDS[standard][2]:
                raise ProjectError(f"{name}: {WIFI_STANDARDS[standard][0]} no admite canales de "
                                   f"{tx.wifi_width_mhz} MHz")
        if self.floor_plan is not None:
            self.floor_plan.validate()
        if len(self.measurements) > MAX_MEASUREMENTS:
            raise ProjectError(f"mediciones: hay {len(self.measurements)} (máximo {MAX_MEASUREMENTS})")
        for i, m in enumerate(self.measurements):
            try:
                m.validate(f"medición {i + 1}")
            except MeasurementError as error:
                raise ProjectError(str(error)) from None
        return self

    def material_map(self) -> Dict[str, Material]:
        return {m.id: m for m in self.materials}

    def enabled_transmitters(self) -> List[TransmitterSpec]:
        return [t for t in self.transmitters if t.enabled]

    def reference_frequency_hz(self) -> float:
        """Frequency at which the frequency-dependent material properties are evaluated."""
        if self.settings.reference_frequency_hz is not None:
            return float(self.settings.reference_frequency_hz)
        enabled = self.enabled_transmitters()
        return float(enabled[0].frequency_hz) if enabled else 2.4e9

    # ----- simulation
    def build_simulator(self) -> PropagationSimulator:
        """``PropagationSimulator`` with the enabled transmitters and every wall of the scenario."""
        self.validate()
        sim = PropagationSimulator()
        sim.ray_tracer.ground_eps_r = self.settings.ground_eps_r
        sim.ray_tracer.ground_sigma = self.settings.ground_sigma
        for tx in self.enabled_transmitters():
            sim.add_transmitter(tx.to_transmitter())
        materials = self.material_map()
        frequency = self.reference_frequency_hz()
        for building in self.buildings:
            for wall in building.reflectors(materials[building.material], frequency):
                sim.add_reflector(wall)
        for wall in self.walls:
            sim.add_reflector(wall.reflector(materials[wall.material], frequency))
        tracer = sim.ray_tracer
        tracer.max_reflections = self.settings.max_reflections
        # Two diffractions and reflection + diffraction need edges: without diffraction they do nothing
        tracer.max_diffractions = self.settings.max_diffractions if self.settings.diffraction else 1
        tracer.mixed_interactions = self.settings.mixed_interactions and self.settings.diffraction
        if self.settings.diffraction:
            for building in self.buildings:
                for edge in building.edges(materials[building.material], frequency):
                    tracer.add_edge(edge)
            for wall in self.walls:
                start_free, end_free = (not self._end_touches(wall, point) for point in (wall.start, wall.end))
                for edge in wall.edges(materials[wall.material], frequency, start_free, end_free):
                    tracer.add_edge(edge)
        return sim

    def _end_touches(self, wall: "Wall", point, tol: float = 1e-6) -> bool:
        """True if an end of ``wall`` lies on another wall (overlapping heights) or on a building footprint edge."""
        def near_segment(a, b):
            (ax, ay), (bx, by), (px, py) = a, b, point
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy
            t = 0.0 if length2 == 0 else min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / length2))
            return math.hypot(px - (ax + t * dx), py - (ay + t * dy)) <= tol
        for other in self.walls:
            if other is not wall and other.z_min_m < wall.z_max_m and wall.z_min_m < other.z_max_m \
                    and near_segment(other.start, other.end):
                return True
        for building in self.buildings:
            fp = building.footprint
            if wall.z_min_m < building.height_m and any(near_segment(fp[i], fp[(i + 1) % len(fp)]) for i in range(len(fp))):
                return True
        return False

    def empirical_model(self):
        """Propagation model of the empirical modes (None in ray-tracing mode)."""
        s = self.settings
        if s.mode == "fspl":
            return FreeSpacePathLoss()
        if s.mode == "tworay":
            return TwoRayGroundReflection(eps_r=s.ground_eps_r, sigma=s.ground_sigma)
        if s.mode in ("logdistance", "multiwall"):
            # multiwall (1.9.0): log-distance plus the walls crossed by the direct path (wall_losses)
            return LogDistancePathLoss(path_loss_exponent=s.log_distance_exponent, d0_m=s.log_distance_d0_m)
        if s.mode == "hata":
            # Okumura-Hata up to 1500 MHz and COST-231 Hata above, as in the CLI
            if self.reference_frequency_hz() <= 1500e6:
                return OkumuraHata(s.hata_environment)
            # COST-231 has no "open" (rural) environment: the closest one is suburban
            env = s.hata_environment if s.hata_environment in Cost231Hata.ENVIRONMENTS else "suburban"
            return Cost231Hata(env)
        return None

    @property
    def wall_losses(self) -> bool:
        """Whether the empirical model adds the losses of the walls crossed by the direct path (multiwall mode)."""
        return self.settings.mode == "multiwall"

    def run(self, sim: Optional[PropagationSimulator] = None) -> SimulationResult:
        """Run the simulation of the project over its area (warnings of the models are emitted normally)."""
        sim = sim or self.build_simulator()
        a, s = self.area, self.settings
        area = ((a.x_min, a.x_max), (a.y_min, a.y_max))
        common = dict(resolution_m=a.resolution_m, rx_height_m=a.rx_height_m,
                      min_distance_m=s.min_distance_m, shadow_fading_sigma_db=s.shadow_sigma_db, seed=s.seed)
        model = self.empirical_model()
        if model is None:
            result = sim.run_raytracing_simulation(*area, coherent=s.coherent, **common)
        else:
            result = sim.run_empirical_simulation(model, *area, wall_losses=self.wall_losses, **common)
        if s.sinr and sim.transmitters:
            wifi = self.wifi_setup(sim)
            if wifi is not None:
                result.tx_channels = wifi["channels"]
            result.compute_sinr(noise_figure_db=s.noise_figure_db, bandwidth_hz=s.bandwidth_hz)
            if wifi is not None:
                result.compute_wifi(wifi["standards"], wifi["streams"], s.wifi_guard_interval_us, s.wifi_cca_dbm)
        return result

    def wifi_setup(self, sim: Optional[PropagationSimulator] = None) -> Optional[Dict[str, Any]]:
        """
        Channel, standard and spatial streams of each transmitter of the simulator
        (order of ``sim.transmitters``), or None when none has a Wi-Fi channel.  A
        transmitter without Wi-Fi channel occupies ``settings.bandwidth_hz`` around its
        frequency with a flat spectrum.
        """
        transmitters = sim.transmitters if sim is not None else [t for t in self.transmitters if t.enabled]
        by_id = {t.tx_id: t for t in self.transmitters}
        s = self.settings
        channels, standards, streams = [], [], []
        for tx in transmitters:
            spec = by_id[tx.tx_id]
            if spec.wifi_channel is None:
                channels.append(ChannelSpec(spec.frequency_hz, s.bandwidth_hz, wifi=False))
                standards.append(None)
                streams.append(0)
            else:
                standard = effective_standard(s.wifi_standard, spec.wifi_band)
                channels.append(ChannelSpec(channel_center_hz(spec.wifi_band, spec.wifi_channel, spec.wifi_width_mhz),
                                            spec.wifi_width_mhz * 1e6))
                standards.append(standard)
                streams.append(min(spec.wifi_streams, s.wifi_client_streams, max_streams(standard)))
        if not any(standards):
            return None
        return {"channels": channels, "standards": standards, "streams": streams}

    def run_with_report(self) -> Tuple[SimulationResult, Dict[str, Any]]:
        """``run()`` plus a report: elapsed time, warnings of the models, counts of the scene."""
        start = time.perf_counter()
        sim = self.build_simulator()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = self.run(sim)
        report = {
            "elapsed_s": time.perf_counter() - start,
            "warnings": list(dict.fromkeys(str(w.message) for w in caught)),
            "transmitters": len(sim.transmitters),
            "reflectors": len(sim.ray_tracer.reflectors),
            "obstructing_reflectors": sum(1 for r in sim.ray_tracer.reflectors if r.obstructs),
            "edges": len(sim.ray_tracer.edges),
            "max_reflections": sim.ray_tracer.max_reflections,
            "max_diffractions": sim.ray_tracer.max_diffractions,
            "mixed_interactions": sim.ray_tracer.mixed_interactions,
            "active_rays_per_tx": [2 + len(sim.ray_tracer.reflectors) + len(sim.ray_tracer.edges)
                                   + len(sim.ray_tracer._active_higher_order(t)) for t in sim.transmitters],
            "candidate_rays": len(sim.ray_tracer.candidate_rays()),
            "reference_frequency_hz": self.reference_frequency_hz(),
            "mode": self.settings.mode,
        }
        return result, report

    def probe(self, point: Sequence[float], sim: Optional[PropagationSimulator] = None) -> ProbeResult:
        """
        Rays and channel metrics at one receiver point (x, y) or (x, y, z); z defaults
        to the receiver height of the area.  No shadow fading is applied: the values
        are the deterministic part of the prediction.

        Ray tracing: every ray of every enabled transmitter, with its geometry
        (``path``), power, delay, angles and obstruction loss, and the power-delay
        metrics of the point.  Empirical modes: the power predicted by the model.
        """
        if len(point) not in (2, 3):
            raise ProjectError("probe: el punto debe ser [x, y] o [x, y, z]")
        x, y = _number(point[0], "probe.x"), _number(point[1], "probe.y")
        z = _number(point[2], "probe.z", 0.0) if len(point) == 3 else float(self.area.rx_height_m)
        sim = sim or self.build_simulator()
        names = [r.name for r in sim.ray_tracer.reflectors]
        edge_names = [e.name for e in sim.ray_tracer.edges]
        model = self.empirical_model()
        entries = []
        for tx in sim.transmitters:
            distance = math.dist((tx.x, tx.y, tx.z), (x, y, z))
            entry: Dict[str, Any] = {"tx_id": tx.tx_id, "distance_m": distance,
                                     "too_close": bool(self.settings.min_distance_m > 0
                                                       and distance < self.settings.min_distance_m)}
            if model is None:
                cir = sim.ray_tracer.trace_paths(tx, (x, y, z))
                entry.update(_cir_metrics(cir, tx, self.settings.coherent))
                entry["rays"] = [_ray_dict(ray, names, edge_names) for ray in cir.rays]
            else:
                entry.update(_empirical_point(model, tx, x, y, z, sim if self.wall_losses else None))
                entry["rays"] = []
            entries.append(entry)
        wifi = self.wifi_setup(sim)
        return ProbeResult(point=(x, y, z), mode=self.settings.mode, per_transmitter=entries, reflector_names=names,
                           wifi=None if wifi is None or not self.settings.sinr else _probe_wifi(self, sim, entries, wifi))


def _probe_wifi(project, sim, entries, wifi) -> Dict[str, Any]:
    """
    Wi-Fi at the probe point: the best server, the contribution of every other
    transmitter (its power times the fraction that enters the serving channel), the
    noise of that channel, and the SINR, MCS and rate that result (the same
    computation as the maps, without shadow fading).
    """
    s = project.settings
    power = np.array([float("nan") if e["too_close"] else e["rx_power_dbm"] for e in entries], dtype=float)
    channels, standards, streams = wifi["channels"], wifi["standards"], wifi["streams"]
    finite = np.where(np.isnan(power), -np.inf, power)
    if not len(power) or not np.isfinite(finite).any():
        return {"serving_tx_id": None}
    k = int(np.argmax(finite))
    serving = channels[k]
    noise_dbm = thermal_noise_dbm(serving.width_hz, s.noise_figure_db)
    interferers, total_mw, unknown = [], 10.0 ** (noise_dbm / 10.0), False
    for j, tx in enumerate(sim.transmitters):
        if j == k:
            continue
        factor = overlap_factor(channels[j], serving)
        if factor <= 0:
            continue
        if math.isnan(power[j]):
            unknown = True
            continue
        contribution = power[j] + 10.0 * math.log10(factor)
        total_mw += 10.0 ** (contribution / 10.0)
        interferers.append({"tx_id": tx.tx_id, "rx_power_dbm": power[j], "overlap_db": 10.0 * math.log10(factor),
                            "interference_dbm": contribution, "same_channel": bands_overlap(channels[j], serving)})
    interferers.sort(key=lambda d: -d["interference_dbm"])
    i_plus_n = 10.0 * math.log10(total_mw)
    sinr = float("nan") if unknown else power[k] - i_plus_n
    shared_powers = [power[j] for j in range(len(entries)) if j != k and bands_overlap(channels[j], serving)]
    contention: Any = float("nan") if any(math.isnan(p) for p in shared_powers) \
        else sum(1 for p in shared_powers if p >= s.wifi_cca_dbm)
    out = {"serving_tx_id": sim.transmitters[k].tx_id, "rx_power_dbm": power[k], "noise_dbm": noise_dbm,
           "interference_plus_noise_dbm": i_plus_n, "sinr_db": sinr, "interferers": interferers,
           "contention": contention}
    if standards[k] is not None:
        mcs, rate = best_mcs(sinr, standards[k], int(round(serving.width_hz / 1e6)), streams[k], s.wifi_guard_interval_us)
        out.update({"standard": standards[k], "width_mhz": int(round(serving.width_hz / 1e6)), "streams": streams[k],
                    "mcs": float(mcs), "rate_mbps": float(rate)})
    return out


def _cir_metrics(cir: ChannelImpulseResponse, tx: Transmitter, coherent: bool) -> Dict[str, Any]:
    p_incoh = cir.total_received_power_dbm()
    p_coh = cir.total_received_power_dbm(coherent=True)
    power = p_coh if coherent else p_incoh
    mean_bs, spread_bs = cir.angular_spread(plane="phi", station="bs")
    mean_ms, spread_ms = cir.angular_spread(plane="phi", station="ms")
    return {
        "rx_power_dbm": power,
        "rx_power_incoherent_dbm": p_incoh,
        "rx_power_coherent_dbm": p_coh,
        "path_loss_db": tx.tx_power_dbm - power if power > float("-inf") else float("nan"),
        "mean_delay_ns": cir.mean_excess_delay(),
        "mean_excess_delay_ns": cir.mean_excess_delay(relative_to_first=True),
        "rms_delay_spread_ns": cir.rms_delay_spread(),
        "aod_mean_deg": mean_bs, "aod_spread_deg": spread_bs,
        "aoa_mean_deg": mean_ms, "aoa_spread_deg": spread_ms,
    }


def _ray_dict(ray, names: List[str], edge_names: Sequence[str] = ()) -> Dict[str, Any]:
    def plane(kind, index):
        if kind == "ground":
            return "suelo"
        if kind == "edge":
            return edge_names[index] if 0 <= index < len(edge_names) else f"arista {index}"
        return names[index] if 0 <= index < len(names) else f"muro {index}"

    if ray.kind == "direct":
        label = "Directo (LoS)"
    elif ray.kind == "ground":
        label = "Reflexión en el suelo"
    elif ray.kind == "diffraction":
        label = f"Difracción: {plane(*ray.interactions[0])}"
    elif ray.kind == "double":
        label = "Doble reflexión: " + " → ".join(plane(*i) for i in ray.interactions)
    elif ray.kind == "double-diffraction":
        label = "Doble difracción: " + " → ".join(plane(*i) for i in ray.interactions)
    elif ray.kind == "reflection-diffraction":
        label = "Reflexión + difracción: " + " → ".join(plane(*i) for i in ray.interactions)
    elif ray.kind == "diffraction-reflection":
        label = "Difracción + reflexión: " + " → ".join(plane(*i) for i in ray.interactions)
    elif 0 <= ray.reflector_index < len(names):
        label = f"Reflexión: {names[ray.reflector_index]}"
    else:
        label = "Reflexión"
    power = ray.power_linear
    return {
        "kind": ray.kind, "label": label, "reflector_index": ray.reflector_index,
        "interactions": [list(i) for i in ray.interactions],
        "path": [list(p) for p in ray.path] if ray.path else None,
        "power_dbm": 10.0 * math.log10(power) if power > 0 else float("-inf"),
        "phase_deg": math.degrees(math.atan2(ray.magnitude.imag, ray.magnitude.real)),
        "tau_ns": ray.tau_ns,
        "aod_phi_deg": ray.tx_phi_deg, "aod_theta_deg": ray.tx_theta_deg,
        "aoa_phi_deg": ray.rx_phi_deg, "aoa_theta_deg": ray.rx_theta_deg,
        "obstruction_loss_db": ray.obstruction_loss_db,
        "blocked": power == 0.0,
    }


def _empirical_point(model, tx: Transmitter, x: float, y: float, z: float, sim=None) -> Dict[str, Any]:
    """
    Same formula as ``run_empirical_simulation`` for one point (without shadow fading).
    With ``sim`` (multiwall mode) the losses of the walls crossed by the direct path
    are added and listed (``walls``: name and loss of each).
    """
    ground = math.hypot(x - tx.x, y - tx.y)
    distance = ground if getattr(model, "uses_ground_distance", False) else math.sqrt(ground ** 2 + (z - tx.z) ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pl = float(model.path_loss(distance_m=distance, frequency_hz=tx.frequency_hz, ht_m=tx.z, hr_m=max(z, 1e-3),
                                   tx_gain_dbi=tx.antenna_gain_dbi))
    if not tx.is_isotropic:
        phi = tx.azimuth_deg if ground < 1e-9 else math.degrees(math.atan2(y - tx.y, x - tx.x))
        theta = math.degrees(math.atan2(z - tx.z, max(1e-6, ground)))
        pl -= tx.pattern_gain_db(phi, theta)
    out: Dict[str, Any] = {}
    if sim is not None:
        a, b = np.array([tx.x, tx.y, tx.z], dtype=float), np.array([x, y, z], dtype=float)
        crossed = [(r.name, float(r.transmission_loss_db)) for r in sim.ray_tracer.reflectors
                   if r.obstructs and bool(r.crosses(a, b))]
        wall_loss = float(sum(loss for _, loss in crossed))
        pl += wall_loss
        out = {"wall_loss_db": wall_loss, "walls": [{"name": n, "loss_db": l} for n, l in crossed]}
    out.update({"rx_power_dbm": tx.tx_power_dbm - pl, "path_loss_db": pl})
    return out


# --------------------------------------------------------------------------- examples

def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def example_urban() -> Project:
    """Urban microcell: a few blocks of buildings and two sector base stations at 2.4 GHz."""
    return Project(
        name="Microcelda urbana",
        description="Manzanas de edificios con fachadas de concreto y vidrio y dos estaciones base "
                    "sectoriales a 2.4 GHz por encima de los techos más bajos.",
        area=Area(0.0, 600.0, 0.0, 400.0, 4.0, 1.5),
        settings=Settings(mode="raytracing"),
        transmitters=[
            TransmitterSpec(0, "BS Norte", 150.0, 300.0, 30.0, 40.0, 2.4e9, 15.0, "sector", -45.0, 65.0, 10.0, 6.0),
            TransmitterSpec(1, "BS Sur", 470.0, 95.0, 25.0, 40.0, 2.4e9, 15.0, "sector", 135.0, 65.0, 10.0, 6.0),
        ],
        buildings=[
            Building("b1", "Torre A", _rect(60, 60, 150, 140), 35.0, "concreto"),
            Building("b2", "Bloque B", _rect(200, 50, 300, 150), 18.0, "ladrillo"),
            Building("b3", "Edificio L", [[340, 40], [430, 40], [430, 80], [380, 80], [380, 160], [340, 160]],
                     22.0, "concreto"),
            Building("b4", "Oficinas", _rect(60, 200, 130, 270), 28.0, "vidrio"),
            Building("b5", "Plaza comercial", [[220, 210], [320, 200], [340, 280], [240, 300]], 12.0, "concreto"),
            Building("b6", "Torre C", _rect(400, 230, 520, 330), 40.0, "vidrio"),
            Building("b7", "Bodega", _rect(520, 40, 580, 170), 9.0, "metal"),
        ],
        walls=[Wall("w1", "Barda del parque", [170.0, 340.0], [360.0, 380.0], 0.0, 3.0, "ladrillo")],
    )


def example_office() -> Project:
    """Indoor: one floor of offices with plasterboard partitions and a Wi-Fi access point at 5.2 GHz."""
    walls = []

    def add(name, start, end, material="tablaroca"):
        walls.append(Wall(f"w{len(walls) + 1}", name, list(start), list(end), 0.0, 3.0, material))

    # Outer walls (concrete) and partitions (plasterboard), 40 m x 20 m floor
    add("Fachada sur", (0, 0), (40, 0), "concreto")
    add("Fachada este", (40, 0), (40, 20), "concreto")
    add("Fachada norte", (40, 20), (0, 20), "vidrio")
    add("Fachada oeste", (0, 20), (0, 0), "concreto")
    add("Pasillo sur", (0, 8), (17, 8))
    add("Pasillo sur 2", (19, 8), (40, 8))
    add("Pasillo norte", (0, 12), (25, 12))
    add("Pasillo norte 2", (27, 12), (40, 12))
    for k, x in enumerate((10, 20, 30)):
        add(f"División sur {k + 1}", (x, 0), (x, 8))
    for k, x in enumerate((13, 26)):
        add(f"División norte {k + 1}", (x, 12), (x, 20))
    add("Cubo de elevador", (33, 12), (33, 20), "metal")
    return Project(
        name="Oficina (interior)",
        description="Una planta de oficinas de 40 m × 20 m con divisiones de tablaroca y un punto de acceso Wi-Fi "
                    "a 5.2 GHz en el pasillo. Los muros llegan al techo (3 m).",
        area=Area(-2.0, 42.0, -2.0, 22.0, 0.25, 1.0),
        settings=Settings(mode="raytracing", min_distance_m=0.5, bandwidth_hz=20e6),
        transmitters=[TransmitterSpec(0, "AP pasillo", 12.0, 10.0, 2.8, 20.0, 5.2e9, 3.0)],
        walls=walls,
    )


def example_wifi() -> Project:
    """
    The office of ``example_office`` with four 2.4 GHz access points on channels 1, 3, 6
    and 9: a common mistake (channels that overlap) to try the Wi-Fi maps and the
    channel suggestion (new in 1.8.0).
    """
    project = example_office()
    project.name = "Oficina Wi-Fi (2.4 GHz)"
    project.description = ("Cuatro AP en 2.4 GHz en los canales 1, 3, 6 y 9, que se enciman. "
                           "Mira los mapas de Wi-Fi y prueba Simulación → Sugerir canales Wi-Fi.")
    project.transmitters = [
        TransmitterSpec(k, name, x, y, 2.8, 17.0, 2.412e9, 3.0, wifi_band="2.4", wifi_channel=channel, wifi_streams=2)
        for k, (name, x, y, channel) in enumerate([("AP sala de juntas", 6.5, 16.0, 1), ("AP oficina 2", 15.0, 4.0, 3),
                                                   ("AP oficina 6", 29.5, 16.0, 6), ("AP oficina 4", 35.0, 4.0, 9)])]
    return project.validate()


# Antenna presets of the interface (1.9.0): pattern, gain and -3 dB beamwidths.  The
# directional ones use the parabolic pattern of 3GPP with beamwidths that give that
# gain with ~70 % efficiency (G ~ 0.7 * 41253 / (az * el)); they are generic models,
# not the measured pattern of a product.
ANTENNA_PRESETS = {
    "iso_0": {"label": "Isotrópica 0 dBi", "pattern": "isotropic", "antenna_gain_dbi": 0.0},
    "omni_2_2": {"label": "Omnidireccional 2.2 dBi", "pattern": "isotropic", "antenna_gain_dbi": 2.2},
    "omni_5": {"label": "Omnidireccional 5 dBi", "pattern": "isotropic", "antenna_gain_dbi": 5.0},
    "yagi_13": {"label": "Yagi 13 dBi (40° × 36°)", "pattern": "sector", "antenna_gain_dbi": 13.0,
                "beamwidth_az_deg": 40.0, "beamwidth_el_deg": 36.0},
    "sector_6": {"label": "Sector 6 dBi (120° × 60°)", "pattern": "sector", "antenna_gain_dbi": 6.0,
                 "beamwidth_az_deg": 120.0, "beamwidth_el_deg": 60.0},
    "panel_8": {"label": "Panel 8 dBi (65° × 65°)", "pattern": "sector", "antenna_gain_dbi": 8.0,
                "beamwidth_az_deg": 65.0, "beamwidth_el_deg": 65.0},
    "patch_8": {"label": "Parche 8 dBi (70° × 65°)", "pattern": "sector", "antenna_gain_dbi": 8.0,
                "beamwidth_az_deg": 70.0, "beamwidth_el_deg": 65.0},
    "horn_20": {"label": "Bocina (horn) 20 dBi (17° × 17°)", "pattern": "sector", "antenna_gain_dbi": 20.0,
                "beamwidth_az_deg": 17.0, "beamwidth_el_deg": 17.0},
    "sector_16": {"label": "Sector 16 dBi (65° × 11°)", "pattern": "sector", "antenna_gain_dbi": 16.0,
                  "beamwidth_az_deg": 65.0, "beamwidth_el_deg": 11.0},
}


def mw_to_dbm(milliwatts: float) -> float:
    """Power in dBm of ``milliwatts`` mW."""
    return 10.0 * math.log10(milliwatts)


# Plan of the restaurant of the Acrylic Wi-Fi practice ("Restaurant Polanco"), in pixels of
# the 587 x 496 image (x to the right, y down).  The practice calibrates it with the top
# edge of the medium salon, from (313, 255) to (512, 255), as 100 m.
RESTAURANT_SCALE_M_PER_PX = 100.0 / 199.0
RESTAURANT_POINT1_PX = (313.0, 255.0)
RESTAURANT_POINT1_M = (130.0, 115.0)
RESTAURANT_IMAGE_PX = (587, 496)


def restaurant_px_to_m(u: float, v: float) -> List[float]:
    """World coordinates (m) of a point of the restaurant plan given in pixels."""
    s = RESTAURANT_SCALE_M_PER_PX
    return [round(RESTAURANT_POINT1_M[0] + (u - RESTAURANT_POINT1_PX[0]) * s, 4),
            round(RESTAURANT_POINT1_M[1] - (v - RESTAURANT_POINT1_PX[1]) * s, 4)]


def restaurant_floor_plan(image_data_url: str, opacity: float = 0.7) -> FloorPlan:
    """The plan image of the practice placed so that it matches ``example_restaurant``."""
    s = RESTAURANT_SCALE_M_PER_PX
    width_px, height_px = RESTAURANT_IMAGE_PX
    # pixel (u, v) covers [u, u + 1]: its centre (u + 0.5) is the coordinate of restaurant_px_to_m(u, v)
    x_m = RESTAURANT_POINT1_M[0] - (RESTAURANT_POINT1_PX[0] + 0.5) * s
    y_m = RESTAURANT_POINT1_M[1] - (height_px - RESTAURANT_POINT1_PX[1] - 0.5) * s
    return FloorPlan(image_data_url, width_px, height_px, round(x_m, 4), round(y_m, 4), round(width_px * s, 4),
                     opacity, True, "Restaurant Polanco.jpg")


def example_restaurant() -> Project:
    """
    The Wi-Fi planning practice of Acrylic Wi-Fi Heatmaps ("Planeación con Acrylic"):
    a restaurant with three salons and a glass terrace, concrete walls 15 cm thick, glass
    0.3 cm, and three 2.4 GHz access points on channels 1, 6 and 11 (new in 1.9.0).
    The plan image is not included: load it with Archivo -> Plano de fondo (see the README).
    """
    concrete, glass = "concreto", "vidrio"
    segments = []                                  # (name, start px, end px, material, thickness m)

    def wall_with_windows(name, y, x0, x1, windows, window_material):
        xs = [x0]
        for a, b in windows:
            xs += [a, b]
        xs.append(x1)
        k = 0
        for i in range(len(xs) - 1):
            if xs[i + 1] <= xs[i]:
                continue
            if i % 2 == 0:
                segments.append((f"{name} · muro", (xs[i], y), (xs[i + 1], y), concrete, 0.15))
            else:
                k += 1
                segments.append((f"{name} · ventana {k}", (xs[i], y), (xs[i + 1], y), window_material,
                                 0.003 if window_material == glass else 0.15))

    # Large salon (top): the practice changes its two windows to glass
    wall_with_windows("Salón grande norte", 151, 119, 313, [(150, 189), (250, 288)], glass)
    segments += [("Salón grande oeste", (119, 151), (119, 289), concrete, 0.15),
                 ("Salón grande este", (313, 151), (313, 255), concrete, 0.15),
                 ("Salón grande / salón pequeño", (119, 289), (313, 289), concrete, 0.15),
                 # Small salon (bottom left)
                 ("Salón pequeño norte", (60, 289), (119, 289), concrete, 0.15),
                 ("Salón pequeño oeste", (60, 289), (60, 390), concrete, 0.15),
                 ("Salón pequeño sur", (60, 390), (313, 390), concrete, 0.15),
                 ("Salón pequeño / salón mediano", (313, 289), (313, 390), concrete, 0.15),
                 # Medium salon (right)
                 ("Salón grande / salón mediano", (313, 255), (313, 289), concrete, 0.15),
                 ("Salón mediano este", (512, 255), (512, 390), concrete, 0.15)]
    # The practice leaves the windows of the medium salon as concrete (they are separate walls, to change them)
    windows = [(334, 372), (403, 441), (462, 500)]
    wall_with_windows("Salón mediano norte", 255, 313, 512, windows, concrete)
    wall_with_windows("Salón mediano sur", 390, 313, 512, windows, concrete)
    # Glass terrace under the small salon (middle line of the triple line of the plan)
    terrace = [(100, 390), (100, 427), (150, 477), (222, 477), (273, 426), (273, 390)]
    for k in range(len(terrace) - 1):
        segments.append((f"Terraza · vidrio {k + 1}", terrace[k], terrace[k + 1], glass, 0.003))

    walls = [Wall(f"w{k + 1}", name, restaurant_px_to_m(*a), restaurant_px_to_m(*b), 0.0, 3.0, material, thickness)
             for k, (name, a, b, material, thickness) in enumerate(segments)]

    def ap(tx_id, name, u, v, milliwatts, preset, azimuth, channel):
        x, y = restaurant_px_to_m(u, v)
        fields_ = {k: v for k, v in ANTENNA_PRESETS[preset].items() if k != "label"}
        return TransmitterSpec(tx_id, name, round(x, 2), round(y, 2), 2.5, mw_to_dbm(milliwatts), 2.412e9,
                               azimuth_deg=azimuth, wifi_band="2.4", wifi_channel=channel, wifi_width_mhz=20,
                               wifi_streams=2, **fields_)

    s = RESTAURANT_SCALE_M_PER_PX
    project = Project(
        name="Restaurante Polanco (práctica Acrylic Wi-Fi)",
        description=("Práctica de planeación Wi-Fi: tres salones y una terraza de vidrio, muros de concreto de "
                     "15 cm y vidrio de 0.3 cm, y tres AP en 2.4 GHz (canales 1, 6 y 11). Escala de la práctica: "
                     "100 m entre las esquinas superiores del salón mediano. Modelo de interiores multimuro "
                     "(log-distancia n = 2.5 + muros). Carga el plano con Archivo → Plano de fondo (sección "
                     "«Práctica» del README) y aplica Ver → Estilo del mapa → Estilo Acrylic."),
        area=Area(0.0, 233.0, -2.0, 170.0, 1.0, 1.0),
        # Multi-wall indoor model (log-distance + walls), the kind of model of the Wi-Fi planning tools.
        # n = 2.5 lets the 9 mW AP cover the large salon, as in the result of the practice; ray
        # tracing (free space plus reflections) covers much more at this scale (see the README).
        settings=Settings(mode="multiwall", log_distance_exponent=2.5, sinr=True,
                          wifi_standard="n", wifi_client_streams=2),
        transmitters=[
            # 1: omni 2.2 dBi, 9 mW, channel 1, in the large salon (where the practice drags it)
            ap(0, "AP 1 · Resta_Polanco", 206, 220, 9.0, "omni_2_2", 0.0, 1),
            # 2: Yagi 13 dBi pointing right, 30 mW, channel 6, against the left wall of the small salon
            ap(1, "AP 2 · Resta_Polanco", 60 + 1.0 / s, 339.5, 30.0, "yagi_13", 0.0, 6),
            # 3: sector 6 dBi pointing left, 40 mW, channel 11, against the right wall of the medium salon
            ap(2, "AP 3 · Resta_Polanco", 512 - 1.0 / s, 322.5, 40.0, "sector_6", 180.0, 11),
        ],
        walls=walls,
    )
    return project.validate()


def example_antennas() -> Project:
    """
    The RPS practice "Tipos de antenas": four transmitters at -16 dBm and 2.4 GHz with an
    isotropic source, a patch, a 20 dB horn and a 16 dB sector, all pointing to +y, over
    a field of receivers 0.5 m high with a 1 m grid and a low diagonal wall (new in 1.9.0).
    The antennas are the generic presets of ANTENNA_PRESETS, not the .cfg files of RPS.
    """
    def tx(tx_id, name, x, y, preset):
        fields_ = {k: v for k, v in ANTENNA_PRESETS[preset].items() if k != "label"}
        return TransmitterSpec(tx_id, name, x, y, 2.0, -16.0, 2.4e9, azimuth_deg=90.0, **fields_)

    project = Project(
        name="Tipos de antenas (práctica RPS)",
        description=("Cuatro transmisores a −16 dBm y 2.4 GHz (isotrópica, parche, bocina de 20 dBi y sector de "
                     "16 dBi) apuntando hacia +y, receptores a 0.5 m cada 1 m y un muro de 0.2 m de alto de "
                     "(−50, −50) a (50, 50). Pasa el mouse por el borde de la cobertura del parche (−76 dBm)."),
        area=Area(-57.0, 66.0, -51.0, 53.0, 1.0, 0.5),
        settings=Settings(mode="raytracing", sinr=False),
        transmitters=[tx(0, "Isotrópico", -34.0, 27.0, "iso_0"), tx(1, "Parche", -36.0, -28.0, "patch_8"),
                      tx(2, "Horn", -1.0, -28.0, "horn_20"), tx(3, "Sectorial", 32.0, -28.0, "sector_16")],
        walls=[Wall("w1", "Muro 3D (0.2 m)", [-50.0, -50.0], [50.0, 50.0], 0.0, 0.2, "concreto")],
    )
    return project.validate()


EXAMPLES = {"urbano": example_urban, "oficina": example_office, "wifi": example_wifi, "restaurante": example_restaurant,
            "antenas": example_antennas}
