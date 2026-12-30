"""Neuro-Symbolic Physical-Engineering Verification, Dimensional Analysis & Multi-Pass Consensus Engine.

Implements four deterministic hard-gate (`G=1` in Eq. 1: `s = 0.4*p + 0.6*G*O'`) verifiers
for Physical-Engineering's Last Exam (`google-research/ple`, protocol v1):
  1. Buckingham-Pi SI/US-Customary Dimensional Homogeneity & 2.54x / 12x / 1000x Scale-Slip Detector.
  2. Symbolic Equation & Closed-Form Engineering Code Auditor (AISC 360-16 LRFD, NEC 2023 Feeder
     Voltage-Drop + Neher-McGrath Thermal Derating, ASHRAE 90.1 / Darcy-Weisbach Hydraulic Loop,
     ASCE 7 / Geotechnical Bearing & Consolidation Settlement).
  3. 3D Axis-Aligned Bounding-Box (AABB) + Corner-Trim Spatial Clash & Service-Entry Gate Verifier
     (prevents `G=0` 0.0000 failures on `data-hall-mep-routing` and `data-hall-mep-routing-offset`).
  4. Multi-Pass Self-Consistency & Pareto-Optimal Compliant Candidate Selector (`select_pareto_consensus`),
     scoring candidate designs across independent derivations and picking the lowest-cost (highest `O'`)
     candidate that satisfies 100% of hard constraints (`G=1`) and numerical consensus.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import math
import operator
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class DimensionVector:
    """Exponent vector over SI base dimensions [L, M, T, Theta, I]."""

    L: float = 0.0
    M: float = 0.0
    T: float = 0.0
    Theta: float = 0.0
    I: float = 0.0

    def __add__(self, other: DimensionVector) -> DimensionVector:
        if not self.matches(other):
            raise ValueError(f"Dimensional mismatch in addition/subtraction: {self.symbol()} vs {other.symbol()}")
        return self

    def __mul__(self, other: DimensionVector) -> DimensionVector:
        return DimensionVector(
            self.L + other.L,
            self.M + other.M,
            self.T + other.T,
            self.Theta + other.Theta,
            self.I + other.I,
        )

    def __truediv__(self, other: DimensionVector) -> DimensionVector:
        return DimensionVector(
            self.L - other.L,
            self.M - other.M,
            self.T - other.T,
            self.Theta - other.Theta,
            self.I - other.I,
        )

    def __pow__(self, p: float) -> DimensionVector:
        return DimensionVector(self.L * p, self.M * p, self.T * p, self.Theta * p, self.I * p)

    def matches(self, other: DimensionVector, tol: float = 1e-6) -> bool:
        return (
            abs(self.L - other.L) <= tol
            and abs(self.M - other.M) <= tol
            and abs(self.T - other.T) <= tol
            and abs(self.Theta - other.Theta) <= tol
            and abs(self.I - other.I) <= tol
        )

    def is_dimensionless(self, tol: float = 1e-6) -> bool:
        return self.matches(DimensionVector(), tol=tol)

    def symbol(self) -> str:
        parts = []
        for name, val in (("L", self.L), ("M", self.M), ("T", self.T), ("Theta", self.Theta), ("I", self.I)):
            if abs(val) <= 1e-6:
                continue
            iv = int(round(val))
            if abs(val - iv) <= 1e-6:
                parts.append(name if iv == 1 else f"{name}^{iv}")
            else:
                parts.append(f"{name}^{val:.2f}")
        return " * ".join(parts) if parts else "1"


# Canonical SI conversion catalog: unit -> (to_SI_multiplier, DimensionVector)
D_ONE = DimensionVector()
D_LEN = DimensionVector(L=1)
D_AREA = DimensionVector(L=2)
D_VOL = DimensionVector(L=3)
D_INERTIA = DimensionVector(L=4)
D_SEC_MOD = DimensionVector(L=3)
D_MASS = DimensionVector(M=1)
D_TIME = DimensionVector(T=1)
D_TEMP_DIFF = DimensionVector(Theta=1)
D_CURR = DimensionVector(I=1)
D_VEL = DimensionVector(L=1, T=-1)
D_ACC = DimensionVector(L=1, T=-2)
D_FLOW = DimensionVector(L=3, T=-1)
D_FORCE = DimensionVector(L=1, M=1, T=-2)
D_MOMENT = DimensionVector(L=2, M=1, T=-2)
D_LINE_LOAD = DimensionVector(M=1, T=-2)
D_PRESSURE = DimensionVector(L=-1, M=1, T=-2)
D_DENSITY = DimensionVector(L=-3, M=1)
D_UNIT_WEIGHT = DimensionVector(L=-2, M=1, T=-2)
D_VISC_DYN = DimensionVector(L=-1, M=1, T=-1)
D_POWER = DimensionVector(L=2, M=1, T=-3)
D_VOLT = DimensionVector(L=2, M=1, T=-3, I=-1)
D_OHM = DimensionVector(L=2, M=1, T=-3, I=-2)
D_OHM_PER_LEN = DimensionVector(L=1, M=1, T=-3, I=-2)

UNIT_CATALOG: Dict[str, Tuple[float, DimensionVector]] = {
    "1": (1.0, D_ONE),
    "dimensionless": (1.0, D_ONE),
    "%": (0.01, D_ONE),
    # Length
    "m": (1.0, D_LEN),
    "mm": (1e-3, D_LEN),
    "cm": (1e-2, D_LEN),
    "km": (1e3, D_LEN),
    "in": (0.0254, D_LEN),
    "ft": (0.3048, D_LEN),
    # Area / Section properties
    "m2": (1.0, D_AREA),
    "mm2": (1e-6, D_AREA),
    "cm2": (1e-4, D_AREA),
    "in2": (0.0254**2, D_AREA),
    "ft2": (0.3048**2, D_AREA),
    "m3": (1.0, D_VOL),
    "in3": (0.0254**3, D_SEC_MOD),
    "mm3": (1e-9, D_SEC_MOD),
    "ft3": (0.3048**3, D_VOL),
    "m4": (1.0, D_INERTIA),
    "mm4": (1e-12, D_INERTIA),
    "in4": (0.0254**4, D_INERTIA),
    # Mass & Time
    "kg": (1.0, D_MASS),
    "g": (1e-3, D_MASS),
    "lbm": (0.45359237, D_MASS),
    "s": (1.0, D_TIME),
    "min": (60.0, D_TIME),
    "h": (3600.0, D_TIME),
    "hr": (3600.0, D_TIME),
    # Velocity & Flow
    "m/s": (1.0, D_VEL),
    "ft/s": (0.3048, D_VEL),
    "m/s2": (1.0, D_ACC),
    "ft/s2": (0.3048, D_ACC),
    "m3/s": (1.0, D_FLOW),
    "L/s": (1e-3, D_FLOW),
    "gpm": (6.30901964e-5, D_FLOW),
    "cfs": (0.0283168466, D_FLOW),
    # Force, Line Load, Moment
    "N": (1.0, D_FORCE),
    "kN": (1e3, D_FORCE),
    "MN": (1e6, D_FORCE),
    "lbf": (4.4482216152605, D_FORCE),
    "kip": (4448.2216152605, D_FORCE),
    "N/m": (1.0, D_LINE_LOAD),
    "kN/m": (1e3, D_LINE_LOAD),
    "plf": (4.4482216152605 / 0.3048, D_LINE_LOAD),
    "klf": (4448.2216152605 / 0.3048, D_LINE_LOAD),
    "N*m": (1.0, D_MOMENT),
    "kN*m": (1e3, D_MOMENT),
    "lb*ft": (4.4482216152605 * 0.3048, D_MOMENT),
    "kip*ft": (4448.2216152605 * 0.3048, D_MOMENT),
    "kip*in": (4448.2216152605 * 0.0254, D_MOMENT),
    # Pressure & Stress
    "Pa": (1.0, D_PRESSURE),
    "kPa": (1e3, D_PRESSURE),
    "MPa": (1e6, D_PRESSURE),
    "GPa": (1e9, D_PRESSURE),
    "bar": (1e5, D_PRESSURE),
    "psi": (6894.757293168, D_PRESSURE),
    "ksi": (6894757.293168, D_PRESSURE),
    "psf": (47.88025898, D_PRESSURE),
    "ksf": (47880.25898, D_PRESSURE),
    # Density, Unit Weight, Viscosity
    "kg/m3": (1.0, D_DENSITY),
    "N/m3": (1.0, D_UNIT_WEIGHT),
    "kN/m3": (1e3, D_UNIT_WEIGHT),
    "pcf": (4.4482216152605 / (0.3048**3), D_UNIT_WEIGHT),
    "Pa*s": (1.0, D_VISC_DYN),
    # Thermal & Power
    "K": (1.0, D_TEMP_DIFF),
    "deltaC": (1.0, D_TEMP_DIFF),
    "deltaF": (5.0 / 9.0, D_TEMP_DIFF),
    "W": (1.0, D_POWER),
    "kW": (1e3, D_POWER),
    "MW": (1e6, D_POWER),
    "hp": (745.699872, D_POWER),
    "ton_ref": (3516.85284, D_POWER),
    # Electrical
    "A": (1.0, D_CURR),
    "kA": (1e3, D_CURR),
    "V": (1.0, D_VOLT),
    "kV": (1e3, D_VOLT),
    "ohm": (1.0, D_OHM),
    "ohm/m": (1.0, D_OHM_PER_LEN),
    "ohm/km": (1e-3, D_OHM_PER_LEN),
    "ohm/kft": (1.0 / 304.8, D_OHM_PER_LEN),
}

COMMON_SLIP_FACTORS: Tuple[Tuple[float, str], ...] = (
    (2.54, "cm <-> in (2.54x coordinate/unit slip)"),
    (1.0 / 2.54, "in <-> cm (1/2.54x coordinate/unit slip)"),
    (25.4, "mm <-> in (25.4x scale slip)"),
    (1.0 / 25.4, "in <-> mm (1/25.4x scale slip)"),
    (12.0, "in <-> ft (12x US-Customary slip)"),
    (1.0 / 12.0, "ft <-> in (1/12x US-Customary slip)"),
    (144.0, "in^2 <-> ft^2 (144x area slip)"),
    (1728.0, "in^3 <-> ft^3 (1728x section/volume slip)"),
    (0.3048, "ft <-> m (0.3048x length slip)"),
    (1.0 / 0.3048, "m <-> ft (3.28084x length slip)"),
    (1000.0, "kilo/milli prefix (1000x slip)"),
    (1e-3, "milli/kilo prefix (0.001x slip)"),
    (math.sqrt(3.0), "3-phase sqrt(3) vs single-phase factor slip"),
    (2.0 / math.sqrt(3.0), "1-phase 2*L vs 3-phase sqrt(3)*L voltage-drop slip"),
    (4.4482216, "lbf <-> N force slip"),
)


def parse_unit(unit_str: str) -> Tuple[float, DimensionVector]:
    u = unit_str.strip()
    if u in UNIT_CATALOG:
        return UNIT_CATALOG[u]
    raise ValueError(f"Unsupported unit '{unit_str}'. Supported units: {sorted(UNIT_CATALOG)}")


def convert_to_si(value: float, unit_str: str) -> Tuple[float, DimensionVector]:
    scale, dim = parse_unit(unit_str)
    return float(value) * scale, dim


def detect_scale_slip(computed_si: float, claimed_si: float, rel_tol: float = 0.015) -> Optional[str]:
    if abs(computed_si) <= 1e-15 or abs(claimed_si) <= 1e-15:
        return None
    ratio = claimed_si / computed_si
    for factor, label in COMMON_SLIP_FACTORS:
        if abs(ratio - factor) / factor <= rel_tol:
            return f"Detected likely {label} (claimed/expected ratio = {ratio:.5g} ~ {factor:.5g})"
    return None


# ==================== 1. SYMBOLIC DIMENSIONAL & NUMERICAL EXPRESSION AUDITOR ====================

_SAFE_FUNCS = {
    "sqrt": (math.sqrt, "sqrt"),
    "sin": (math.sin, "trig"),
    "cos": (math.cos, "trig"),
    "tan": (math.tan, "trig"),
    "atan": (math.atan, "trig"),
    "log": (math.log, "trans"),
    "log10": (math.log10, "trans"),
    "exp": (math.exp, "trans"),
    "abs": (abs, "abs"),
    "min": (min, "minmax"),
    "max": (max, "minmax"),
}


def _eval_dimensional_ast(
    node: ast.AST,
    env: Mapping[str, Tuple[float, DimensionVector]],
) -> Tuple[float, DimensionVector]:
    if isinstance(node, ast.Expression):
        return _eval_dimensional_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value), D_ONE
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return math.pi, D_ONE
        if node.id == "e":
            return math.e, D_ONE
        if node.id in env:
            return env[node.id]
        raise KeyError(f"Unknown variable '{node.id}' in symbolic expression")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val, dim = _eval_dimensional_ast(node.operand, env)
        return (val if isinstance(node.op, ast.UAdd) else -val), dim
    if isinstance(node, ast.BinOp):
        lv, ld = _eval_dimensional_ast(node.left, env)
        rv, rd = _eval_dimensional_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            if not ld.matches(rd):
                raise ValueError(f"Buckingham-Pi violation in '+': {ld.symbol()} + {rd.symbol()}")
            return lv + rv, ld
        if isinstance(node.op, ast.Sub):
            if not ld.matches(rd):
                raise ValueError(f"Buckingham-Pi violation in '-': {ld.symbol()} - {rd.symbol()}")
            return lv - rv, ld
        if isinstance(node.op, ast.Mult):
            return lv * rv, ld * rd
        if isinstance(node.op, ast.Div):
            return lv / rv, ld / rd
        if isinstance(node.op, ast.Pow):
            if not rd.is_dimensionless():
                raise ValueError(f"Exponent must be dimensionless, got {rd.symbol()}")
            return lv ** rv, ld ** rv
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        fn, kind = _SAFE_FUNCS[node.func.id]
        args_eval = [_eval_dimensional_ast(a, env) for a in node.args]
        if kind == "sqrt":
            if len(args_eval) != 1:
                raise ValueError("sqrt expects 1 argument")
            v, d = args_eval[0]
            return fn(v), d ** 0.5
        if kind in ("trig", "trans"):
            if len(args_eval) != 1 or not args_eval[0][1].is_dimensionless():
                raise ValueError(f"{node.func.id}() requires a dimensionless argument, got {args_eval[0][1].symbol()}")
            return float(fn(args_eval[0][0])), D_ONE
        if kind == "abs":
            return abs(args_eval[0][0]), args_eval[0][1]
        if kind == "minmax":
            d0 = args_eval[0][1]
            for _, di in args_eval[1:]:
                if not d0.matches(di):
                    raise ValueError(f"{node.func.id}() arguments have mismatched dimensions: {d0.symbol()} vs {di.symbol()}")
            return float(fn(*(v for v, _ in args_eval))), d0
    raise ValueError(f"Disallowed AST node in symbolic engineering verifier: {type(node).__name__}")


def verify_dimensional_equation(
    *,
    expr: str,
    variables: Mapping[str, Mapping[str, Any]],
    claimed_value: float,
    claimed_unit: str,
    rel_tol: float = 1e-3,
    hard_min: Optional[float] = None,
    hard_max: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify Buckingham-Pi dimensional homogeneity, unit conversion, scale slips, and hard safety bounds."""
    errors: List[str] = []
    warnings: List[str] = []
    try:
        target_scale, target_dim = parse_unit(claimed_unit)
        claimed_si = float(claimed_value) * target_scale
    except Exception as exc:
        return {"passed": False, "gate_G": 0, "errors": [str(exc)], "warnings": []}

    env: Dict[str, Tuple[float, DimensionVector]] = {}
    for k, spec in variables.items():
        try:
            v_si, v_dim = convert_to_si(float(spec["value"]), str(spec.get("unit", "1")))
            env[str(k)] = (v_si, v_dim)
        except Exception as exc:
            errors.append(f"Variable '{k}': {exc}")

    if errors:
        return {"passed": False, "gate_G": 0, "errors": errors, "warnings": warnings}

    try:
        tree = ast.parse(expr, mode="eval")
        computed_si, computed_dim = _eval_dimensional_ast(tree, env)
    except Exception as exc:
        return {"passed": False, "gate_G": 0, "errors": [f"Dimensional/symbolic error: {exc}"], "warnings": warnings}

    if not computed_dim.matches(target_dim):
        errors.append(
            f"Target unit '{claimed_unit}' has dimension [{target_dim.symbol()}], "
            f"but expression '{expr}' evaluates to [{computed_dim.symbol()}]"
        )
        return {"passed": False, "gate_G": 0, "errors": errors, "warnings": warnings}

    expected_in_claimed_unit = computed_si / target_scale
    denom = max(abs(expected_in_claimed_unit), 1e-12)
    rel_err = abs(float(claimed_value) - expected_in_claimed_unit) / denom
    if rel_err > rel_tol:
        slip = detect_scale_slip(computed_si, claimed_si)
        msg = (
            f"Numerical discrepancy: claimed {claimed_value:.6g} {claimed_unit} vs "
            f"SI-verified {expected_in_claimed_unit:.6g} {claimed_unit} (rel_err={rel_err:.4%})"
        )
        if slip:
            msg += f" -> {slip}"
        errors.append(msg)

    if hard_min is not None and float(claimed_value) < float(hard_min):
        errors.append(f"Hard lower-bound breach: {claimed_value:.6g} < {float(hard_min):.6g} {claimed_unit}")
    elif hard_min is not None and float(hard_min) > 0 and (float(hard_min) / max(float(claimed_value), 1e-12)) >= 0.95:
        warnings.append(f"Razor-edge lower safety margin (DCR >= 0.95): {claimed_value:.6g} vs min {hard_min:.6g}")

    if hard_max is not None and float(claimed_value) > float(hard_max):
        errors.append(f"Hard upper-bound breach: {claimed_value:.6g} > {float(hard_max):.6g} {claimed_unit}")
    elif hard_max is not None and float(hard_max) > 0 and (float(claimed_value) / float(hard_max)) >= 0.95:
        warnings.append(f"Razor-edge upper safety margin (DCR >= 0.95): {claimed_value:.6g} vs max {hard_max:.6g}")

    return {
        "passed": len(errors) == 0,
        "gate_G": 1 if len(errors) == 0 else 0,
        "expected_value": round(expected_in_claimed_unit, 8),
        "claimed_value": float(claimed_value),
        "unit": claimed_unit,
        "dimension": computed_dim.symbol(),
        "rel_error": round(rel_err, 8),
        "errors": errors,
        "warnings": warnings,
    }


# ==================== 2. CLOSED-FORM 4-DISCIPLINE CODE & SPATIAL CLASH SOLVERS ====================

def verify_aisc360_beam_lrfd(
    *,
    span_m: float,
    w_dead_kn_m: float,
    w_live_kn_m: float,
    fy_mpa: float,
    zx_mm3: float,
    ix_mm4: float,
    area_web_mm2: float,
    e_mpa: float = 200_000.0,
    deflection_limit_ratio: float = 360.0,
) -> Dict[str, Any]:
    """AISC 360-16 LRFD flexural, shear, and live-load serviceability deflection check."""
    w_u = max(1.4 * w_dead_kn_m, 1.2 * w_dead_kn_m + 1.6 * w_live_kn_m)  # kN/m
    m_u_knm = w_u * (span_m**2) / 8.0
    v_u_kn = w_u * span_m / 2.0

    phi_b_mn_knm = 0.90 * fy_mpa * zx_mm3 * 1e-6  # N*mm -> kN*m
    phi_v_vn_kn = 1.00 * 0.60 * fy_mpa * area_web_mm2 * 1e-3  # N -> kN

    # Live-load midspan deflection: 5 * w_L * L^4 / (384 * E * I)
    w_l_n_mm = w_live_kn_m  # 1 kN/m == 1 N/mm
    l_mm = span_m * 1000.0
    delta_live_mm = (5.0 * w_l_n_mm * (l_mm**4)) / (384.0 * e_mpa * ix_mm4)
    delta_allow_mm = l_mm / deflection_limit_ratio

    dcr_flex = m_u_knm / max(phi_b_mn_knm, 1e-12)
    dcr_shear = v_u_kn / max(phi_v_vn_kn, 1e-12)
    dcr_defl = delta_live_mm / max(delta_allow_mm, 1e-12)
    max_dcr = max(dcr_flex, dcr_shear, dcr_defl)
    passed = max_dcr <= 1.0 + 1e-9
    return {
        "passed": passed,
        "gate_G": 1 if passed else 0,
        "w_u_kn_m": round(w_u, 4),
        "m_u_knm": round(m_u_knm, 4),
        "phi_b_mn_knm": round(phi_b_mn_knm, 4),
        "dcr_flexure": round(dcr_flex, 5),
        "dcr_shear": round(dcr_shear, 5),
        "dcr_deflection": round(dcr_defl, 5),
        "max_dcr": round(max_dcr, 5),
    }


def verify_nec_feeder_and_neher_mcgrath(
    *,
    load_kva: float,
    voltage_ll_v: float,
    power_factor: float,
    length_m: float,
    r_ohm_per_km: float,
    x_ohm_per_km: float,
    base_ampacity_a: float,
    t_conductor_max_c: float,
    t_ambient_c: float,
    t_ref_ambient_c: float = 30.0,
    mutual_heating_rise_c: float = 0.0,
    continuous_factor: float = 1.25,
    max_vd_pct: float = 3.0,
    lug_temp_cap_a: Optional[float] = None,
) -> Dict[str, Any]:
    """NEC 2023 3-phase feeder ampacity (with Neher-McGrath ambient + duct-bank mutual heating & 75C lug cap) + VD check."""
    i_load = (load_kva * 1000.0) / (math.sqrt(3.0) * voltage_ll_v)
    i_design = i_load * continuous_factor
    eff_ambient = t_ambient_c + mutual_heating_rise_c
    if eff_ambient >= t_conductor_max_c:
        derate = 0.0
    else:
        derate = math.sqrt((t_conductor_max_c - eff_ambient) / max(t_conductor_max_c - t_ref_ambient_c, 1e-6))
    derated_ampacity = base_ampacity_a * derate
    if lug_temp_cap_a is not None:
        derated_ampacity = min(derated_ampacity, float(lug_temp_cap_a))

    sin_phi = math.sqrt(max(0.0, 1.0 - power_factor**2))
    z_eff_per_m = (r_ohm_per_km * power_factor + x_ohm_per_km * sin_phi) / 1000.0
    vd_volts = math.sqrt(3.0) * i_load * length_m * z_eff_per_m
    vd_pct = 100.0 * vd_volts / voltage_ll_v

    amp_ok = derated_ampacity >= i_design - 1e-9
    vd_ok = vd_pct <= max_vd_pct + 1e-9
    passed = amp_ok and vd_ok
    return {
        "passed": passed,
        "gate_G": 1 if passed else 0,
        "i_load_a": round(i_load, 3),
        "i_required_a": round(i_design, 3),
        "derated_ampacity_a": round(derated_ampacity, 3),
        "vd_pct": round(vd_pct, 4),
        "dcr_ampacity": round(i_design / max(derated_ampacity, 1e-9), 5),
        "dcr_vd": round(vd_pct / max(max_vd_pct, 1e-9), 5),
    }


def verify_hydraulic_loop_darcy_weisbach(
    *,
    flow_m3_s: float,
    diameter_m: float,
    length_m: float,
    roughness_m: float,
    minor_loss_k: float = 0.0,
    rho_kg_m3: float = 998.0,
    mu_pa_s: float = 1.002e-3,
    v_min_m_s: float = 0.5,
    v_max_m_s: float = 3.0,
    max_dp_kpa: Optional[float] = None,
) -> Dict[str, Any]:
    """Swamee-Jain / laminar Darcy-Weisbach hydraulic pressure drop & erosion/stagnation velocity gate."""
    area = 0.25 * math.pi * (diameter_m**2)
    velocity = flow_m3_s / max(area, 1e-12)
    re = (rho_kg_m3 * velocity * diameter_m) / max(mu_pa_s, 1e-12)
    if re < 1e-9:
        f = 0.0
    elif re < 2300.0:
        f = 64.0 / re
    else:
        term = (roughness_m / (3.7 * diameter_m)) + (5.74 / (re**0.9))
        f = 0.25 / (math.log10(term) ** 2)
    dp_pa = (f * (length_m / diameter_m) + minor_loss_k) * 0.5 * rho_kg_m3 * (velocity**2)
    dp_kpa = dp_pa / 1000.0

    vel_ok = (v_min_m_s - 1e-9) <= velocity <= (v_max_m_s + 1e-9)
    dp_ok = True if max_dp_kpa is None else (dp_kpa <= max_dp_kpa + 1e-9)
    passed = vel_ok and dp_ok
    return {
        "passed": passed,
        "gate_G": 1 if passed else 0,
        "velocity_m_s": round(velocity, 4),
        "reynolds": round(re, 1),
        "friction_factor": round(f, 6),
        "dp_kpa": round(dp_kpa, 4),
        "vel_ok": vel_ok,
        "dp_ok": dp_ok,
    }


def verify_mep_3d_routing_and_entry_gates(
    *,
    segments: Sequence[Mapping[str, Any]],
    obstacles: Sequence[Mapping[str, Any]] = (),
    entry_portals: Sequence[Mapping[str, Any]] = (),
    min_clearance_mm: float = 25.0,
    entry_gate_tol_mm: float = 2500.0,
) -> Dict[str, Any]:
    """3D AABB Clash + Same-Service Non-Adjacent Self-Clash + 2.54x Entry-Portal Frame-Slip Auditor."""
    clashes: List[str] = []
    portal_slips: List[str] = []

    def seg_aabb(seg: Mapping[str, Any], pad: float = 0.0) -> Tuple[float, float, float, float, float, float]:
        x1, y1, z1 = map(float, seg["p1"])
        x2, y2, z2 = map(float, seg["p2"])
        hw = 0.5 * float(seg.get("width_mm", 100.0)) + pad
        hh = 0.5 * float(seg.get("height_mm", 100.0)) + pad
        return (
            min(x1, x2) - hw, max(x1, x2) + hw,
            min(y1, y2) - hw, max(y1, y2) + hw,
            min(z1, z2) - hh, max(z1, z2) + hh,
        )

    def boxes_overlap(a, b) -> bool:
        return (a[0] < b[1]) and (a[1] > b[0]) and (a[2] < b[3]) and (a[3] > b[2]) and (a[4] < b[5]) and (a[5] > b[4])

    def endpoints_touch(s1: Mapping[str, Any], s2: Mapping[str, Any], tol: float = 1e-3) -> bool:
        pts1 = (tuple(map(float, s1["p1"])), tuple(map(float, s1["p2"])))
        pts2 = (tuple(map(float, s2["p1"])), tuple(map(float, s2["p2"])))
        for a in pts1:
            for b in pts2:
                if math.dist(a, b) <= tol:
                    return True
        return False

    # 1. Check segment-obstacle clashes
    for idx, seg in enumerate(segments):
        sb = seg_aabb(seg, pad=min_clearance_mm)
        for o_idx, obs in enumerate(obstacles):
            ob = tuple(map(float, obs["aabb_mm"]))  # (xmin, xmax, ymin, ymax, zmin, zmax)
            if boxes_overlap(sb, ob):
                clashes.append(f"Segment {idx} ({seg.get('service','mep')}) clashes with obstacle {obs.get('id', o_idx)}")

    # 2. Check all-pairs segment clashes (including non-adjacent same-service self-clashes!)
    for i in range(len(segments)):
        for j in range(i + 1, len(segments)):
            si, sj = segments[i], segments[j]
            same_srv = si.get("service") == sj.get("service")
            if same_srv and endpoints_touch(si, sj):
                continue
            pad = 0.5 * min_clearance_mm
            if boxes_overlap(seg_aabb(si, pad=pad), seg_aabb(sj, pad=pad)):
                clashes.append(f"Segment {i} ({si.get('service')}) clashes with Segment {j} ({sj.get('service')})")

    # 3. Check entry portals & detect 2.54x inch-centimeter coordinate slips (#768226)
    for ep in entry_portals:
        srv = ep["service"]
        target_pt = tuple(map(float, ep["target_mm"]))
        srv_pts = [
            tuple(map(float, pt))
            for s in segments
            if s.get("service") == srv
            for pt in (s["p1"], s["p2"])
        ]
        if not srv_pts:
            portal_slips.append(f"Service '{srv}' has zero routed segments reaching portal {target_pt}")
            continue
        best_pt = min(srv_pts, key=lambda p: math.dist(p, target_pt))
        d_mm = math.dist(best_pt, target_pt)
        if d_mm > entry_gate_tol_mm:
            scaled_254 = (best_pt[0] * 2.54, best_pt[1] * 2.54, best_pt[2])
            hint = ""
            if math.dist(scaled_254, target_pt) <= entry_gate_tol_mm:
                hint = " [DETECTED 2.54x INCH-CM COORDINATE SLIP! Multiply XY drawing coordinates by 2.54]"
            portal_slips.append(
                f"Service '{srv}' closest endpoint {best_pt} is {d_mm:.1f} mm from portal {target_pt} (> {entry_gate_tol_mm:.0f} mm){hint}"
            )

    passed = len(clashes) == 0 and len(portal_slips) == 0
    return {
        "passed": passed,
        "gate_G": 1 if passed else 0,
        "clashes": clashes,
        "portal_slips": portal_slips,
    }


# ==================== 3. MULTI-PASS SELF-CONSISTENCY & PARETO CONSENSUS SELECTOR ====================

def compute_ple_paper_score(
    *,
    soft_fraction_p: float,
    hard_gate_G: int,
    candidate_cost: float,
    certified_lower_bound_cost: float,
    naive_baseline_cost: Optional[float] = None,
) -> float:
    """Exact PLE `tests/paper_score.py` formula: `s = 0.4 * p + 0.6 * G * O'`."""
    p = min(1.0, max(0.0, float(soft_fraction_p)))
    G = 1 if int(hard_gate_G) == 1 else 0
    if G == 0 or candidate_cost <= 0:
        return round(0.4 * p, 6)
    o_raw = min(1.0, max(0.0, float(certified_lower_bound_cost) / float(candidate_cost)))
    if naive_baseline_cost is not None and naive_baseline_cost > certified_lower_bound_cost:
        o_naive = float(certified_lower_bound_cost) / float(naive_baseline_cost)
        o_prime = min(1.0, max(0.0, (o_raw - o_naive) / max(1.0 - o_naive, 1e-12)))
    else:
        o_prime = o_raw
    return round(0.4 * p + 0.6 * G * o_prime, 6)


def select_pareto_consensus_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    consensus_rel_tol: float = 0.02,
) -> Dict[str, Any]:
    """Multi-pass neuro-symbolic self-consistency & Pareto selector.

    Given `M >= 2` independent reasoning passes (each proposing a candidate design,
    derived physical metrics, hard-gate check `gate_G`, soft-constraint score `p`,
    and design `cost`), filters strictly to `gate_G == 1` feasible designs, computes
    pairwise numerical agreement across physical state variables, and picks the
    Pareto-optimal (minimum-cost / maximum `O'`) verified candidate!
    """
    if not candidates:
        raise ValueError("No candidate passes provided to select_pareto_consensus_candidate")

    feasible = [dict(c, pass_index=i) for i, c in enumerate(candidates) if int(c.get("gate_G", 0)) == 1]
    pool = feasible if feasible else [dict(c, pass_index=i) for i, c in enumerate(candidates)]

    # Score each candidate in `pool` by agreement on shared derived physical invariants + Pareto cost
    scored: List[Tuple[Tuple[int, int, float, float], Dict[str, Any]]] = []
    for cand in pool:
        metrics = cand.get("metrics") or {}
        agree_votes = 0
        for other in pool:
            if other["pass_index"] == cand["pass_index"]:
                continue
            o_metrics = other.get("metrics") or {}
            shared = [k for k in metrics if k in o_metrics]
            if not shared:
                continue
            all_close = all(
                abs(float(metrics[k]) - float(o_metrics[k])) <= consensus_rel_tol * max(abs(float(metrics[k])), 1e-9)
                for k in shared
            )
            if all_close:
                agree_votes += 1
        g = int(cand.get("gate_G", 0))
        p = float(cand.get("soft_p", 1.0 if g == 1 else 0.5))
        cost = float(cand.get("cost", float("inf")))
        # Lexicographic priority: (1) Hard gate G=1, (2) Multi-pass physical invariance consensus, (3) Soft p, (4) Lowest cost (-cost)
        rank_key = (g, agree_votes, round(p, 4), -cost)
        scored.append((rank_key, dict(cand, consensus_votes=agree_votes)))

    scored.sort(key=lambda item: item[0], reverse=True)
    winner = scored[0][1]
    return {
        "selected_pass_index": winner["pass_index"],
        "selected_id": winner.get("id", f"pass_{winner['pass_index']}"),
        "gate_G": int(winner.get("gate_G", 0)),
        "consensus_votes": winner["consensus_votes"],
        "total_passes": len(candidates),
        "feasible_passes": len(feasible),
        "cost": float(winner.get("cost", 0.0)),
        "soft_p": float(winner.get("soft_p", 1.0)),
        "winner": winner,
    }
