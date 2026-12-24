"""Traction ratings use RDSO references in the master specification, section 6.8.5.
Braking references and assumptions are documented there. Generic tare and yard defaults are simulation assumptions.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict

G = 9.81  # m/s^2


# Loaded BOXN wagons, level tangent track, excluding locomotive.
# RDSO PUB0002 Rev 0, section 3(iii-iv) and EL/SPEC/0127 Rev 1, 2.2.1.
# A + B V + C V^2 in kgf per metric tonne, V in km/h (up to 120).
BOXN_DAVIS = (0.6438797, 0.01047218, 0.00007323)
BOXN_START_KGF_PER_T = 4.0  # includes acceleration reserve

@dataclass(frozen=True)
class DavisCurve:
    source: str
    coefficients: tuple[float, float, float]


LOADED_BOXN = DavisCurve("loaded BOXN", BOXN_DAVIS)
# RDSO draft 60-BD-97 Rev 1, Annexure B item 12. BOXNS is a proxy only.
EMPTY_BOXNS = DavisCurve("empty BOXNS (draft)", (1.333973, 0.021983, 0.000242))


@dataclass(frozen=True)
class WagonSpec:
    tare_t: float
    payload_t: float
    loaded: DavisCurve
    empty: DavisCurve


# Indian Railways CAMTECH restoration handbook, p. 47. Only the masses
# are class-specific. Replace proxy curves when class trials are available.
WAGONS = {
    "BOXNHL": WagonSpec(20.60, 71.00, LOADED_BOXN, EMPTY_BOXNS),
    "BCNHL": WagonSpec(20.80, 70.80, LOADED_BOXN, EMPTY_BOXNS),
}


# Reference freight rake, shared across traction types. See section 6.8.5.
RAKE_LENGTH_M = 700.0  # assumed
PIPE_SPEED_MPS = (260.0 + 280.0) / 2  # South Central Railway air brake training
CYLINDER_FILL_S = (18.0 + 30.0) / 2  # RDSO wagon manual form 720-C
# Equivalent dead time for evenly distributed wagons and linear pressure rise.
RAKE_RESPONSE_S = (RAKE_LENGTH_M / PIPE_SPEED_MPS + CYLINDER_FILL_S) / 2
# Fit distance including response exactly once to TRI-NETRA level-track guidance.
REFERENCE_SPEED_MPS = 75.0 / 3.6
REFERENCE_EBD_M = 1000.0
RAKE_DECEL_MPS2 = REFERENCE_SPEED_MPS**2 / (
    2 * (REFERENCE_EBD_M - REFERENCE_SPEED_MPS * RAKE_RESPONSE_S)
)


@dataclass(frozen=True)
class LocoParams:
    name: str
    power_w: float                 # power cap in P/v (diesel uses traction input)
    tractive_effort_n: float       # starting tractive effort
    # Same full-service and emergency cylinder targets in form 720-C.
    # Equal developed rates are a proxy pending formation-specific trials.
    service_decel_mps2: float = RAKE_DECEL_MPS2
    emergency_decel_mps2: float = RAKE_DECEL_MPS2
    brake_delay_s: float = RAKE_RESPONSE_S
    # None selects the rake Davis curve. Preserve dimensionless overrides for custom
    # scenarios and the zero-resistance IDEAL calibration.
    rolling_resistance: float | None = None
    davis: DavisCurve = LOADED_BOXN

    @property
    def traction_summary(self) -> str:
        basis = " traction input upper bound" if self.name == "WDG_4D" else ""
        return f"{self.power_w / 1000:g} kW{basis} / {self.tractive_effort_n / 1000:g} kN"


LOCOS: Dict[str, LocoParams] = {
    # RDSO/2008/EL/SPEC/0071 draft Rev. 6, p. 17, WAG9 column, dry rail minima.
    "WAG_9": LocoParams("WAG_9", 4_500_000, 460_000),
    # RDSO Annual Report 2020-21, WAG12B, 22.5 t axle load.
    "WAG_12B": LocoParams("WAG_12B", 9_000_000, 706_000),
    # RDSO MP-MISC-312, main particulars. 4150 mechanical hp feeds the transmission.
    # This upper bound omits electrical and mechanical losses downstream.
    "WDG_4D": LocoParams("WDG_4D", 4150 * 745.699872, 540_000),
}

# Idealised loco: instant accel/brake. A physics-free sim must reproduce Module 3 exactly;
# used for calibration only.
IDEAL = LocoParams("IDEAL", 1e15, 1e15, 1e6, 1e6, 0.0, rolling_resistance=0.0)

DEFAULT_LOCO = "WAG_9"
TARE_FRACTION_OF_CAPACITY = 0.30   # empty-wagon mass as a fraction of payload capacity [ASSUMED]


@dataclass(frozen=True)
class YardParams:
    """Yard handling at a train's ORIGIN station.   ALL VALUES ARE ASSUMPTIONS (not IR data).

    A 'loading slot' = one loading bay served by one gantry crane / loader. It is the unit of
    yard capacity: at most `slots` trains are loaded at once, each at `loading_rate_tph`.
    Dwell follows spec 5.1:  d - a  >=  Ul + Lo + dw   (unloading + loading + crew dwell, in sequence)
    unless `crew_concurrent=True` (crew change overlaps with loading: dwell = max(Ul+Lo, dw)).
    """
    slots: int = 2                       # parallel loading bays per yard             [ASSUMED]
    loading_rate_tph: float = 800.0      # tonnes/hour per slot                       [ASSUMED - user-provided e.g.]
    unloading_rate_tph: float = 800.0    # tonnes/hour per slot                       [ASSUMED]
    min_crew_dwell_hrs: float = 0.5      # minimum crew dwell dw (30 min)             [ASSUMED - user-provided e.g.]
    crew_concurrent: bool = False        # False = spec-literal (sequential)

    @classmethod
    def instant(cls) -> "YardParams":
        """Zero-time, unlimited yard: sim must then reproduce Module 3 exactly (calibration)."""
        return cls(slots=10**6, loading_rate_tph=float("inf"), unloading_rate_tph=float("inf"),
                   min_crew_dwell_hrs=0.0)

    def load_hrs(self, tons: float) -> float:
        return 0.0 if tons <= 0 else tons / self.loading_rate_tph

    def unload_hrs(self, tons: float) -> float:
        return 0.0 if tons <= 0 else tons / self.unloading_rate_tph

    def min_dwell_hrs(self, load_tons: float, unload_tons: float = 0.0) -> float:
        lo, ul, dw = self.load_hrs(load_tons), self.unload_hrs(unload_tons), self.min_crew_dwell_hrs
        return max(lo + ul, dw) if self.crew_concurrent else lo + ul + dw
