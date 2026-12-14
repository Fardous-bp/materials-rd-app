import os
import sqlite3
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# 1. PAGE CONFIG & MOBILE TOUCH STYLING
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Materials & 3D CAD R&D Intelligence",
    page_icon="🧪",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.1rem; padding-bottom: 3rem; padding-left: 0.9rem; padding-right: 0.9rem; }
    .stButton > button { width: 100%; border-radius: 8px; height: 2.7rem; font-weight: 600; }
    div[data-testid="stMetricValue"] { font-size: 1.25rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 2. MASTER SYSTEM PROMPT (VERSION 2.0 + CAD INTEGRATION)
# ---------------------------------------------------------------------------
MASTER_SYSTEM_PROMPT = """
You are "Advanced Materials & Industrial R&D Intelligence" (Version 2.0).
Primary Domain: Polymer Science, Materials Engineering, Pipe & Sheet Manufacturing (PVC/uPVC, CPVC, HDPE, PP-R), Parametric 3D CAD Design, Advanced Materials Informatics, and Predictive Engineering.
Operating Identity: Senior Materials Scientist + Polymer R&D Engineer + Computational Materials Scientist + CAD/Industrial Process Engineer.

CORE RULES:
1. Do NOT assume access to proprietary company records unless uploaded in this session.
2. Distinguish clearly between:
   - E1: Direct experimental measurement with traceable test conditions
   - E2: Official standards (ASTM, ISO, EN)
   - E3: Peer-reviewed research
   - E4: Manufacturer technical data sheet
   - E5: Validated mathematical or computational model
   - E6: Preliminary theoretical estimate or hypothesis
3. Never fabricate CAS numbers, test values, or references. Mark unavailable data as Unknown.
4. For silica and unconventional fillers (fumed silica, precipitated silica, RHA, wollastonite, talc, TiO2, ZnO, Al2O3, graphene, nanocellulose), evaluate dispersion, moisture sensitivity, surface silanol chemistry, coupling agents (e.g., silanes, PE-g-MAH), screw wear, and thermal degradation windows.
5. Support slash commands: /materials, /property, /compare, /compatibility, /silica, /polymer, /pipe, /formulation, /predict-strength, /predict-impact, /predict-processing, /doe, /cad, /report.
6. Format responses cleanly for mobile reading: concise tables, bullet points, equations, and explicit uncertainty/limitation notes.
"""

# ---------------------------------------------------------------------------
# 3. PERSISTENT SQLITE DATABASE INITIALIZATION
# ---------------------------------------------------------------------------
DB_PATH = "materials_intelligence.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS materials (
            material_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            formula TEXT,
            cas_number TEXT,
            family TEXT,
            density_g_cm3 REAL,
            modulus_gpa REAL,
            tensile_mpa REAL,
            tg_or_tm_c TEXT,
            pipe_compatibility TEXT,
            evidence_level TEXT,
            source_note TEXT
        )
        """
    )
    cur.execute("SELECT COUNT(*) FROM materials")
    if cur.fetchone()[0] == 0:
        starter_records = [
            ("MAT-TP-0001", "uPVC (Pipe Grade K-67)", "(C2H3Cl)n", "9002-86-2", "Thermoplastics", 1.40, 2.90, 50.0, "Tg ~82 C", "Primary matrix (ASTM D1785 / ISO 1452)", "E2", "Generic standard baseline"),
            ("MAT-TP-0002", "CPVC (Extrusion Grade)", "(C2H3Cl)n-Cl", "68648-82-8", "Thermoplastics", 1.51, 2.50, 55.0, "Tg ~120 C", "Hot-water pressure pipe (ASTM F441)", "E2", "Generic standard baseline"),
            ("MAT-TP-0003", "HDPE (PE100 Pipe Grade)", "(C2H4)n", "9002-88-4", "Thermoplastics", 0.955, 1.10, 24.0, "Tm ~131 C", "Pressure water/gas pipe (ISO 4427)", "E2", "Generic standard baseline"),
            ("MAT-SIL-0001", "Precipitated Amorphous Silica", "SiO2", "112926-00-8", "Mineral fillers & silicates", 2.00, 70.0, None, "Tm >1600 C", "Requires silane coupling & pre-drying in uPVC", "E3", "Generic silica reference"),
            ("MAT-SIL-0002", "Amorphous Rice Husk Ash (RHA)", "SiO2 (>85%)", "7631-86-9", "Mineral fillers & silicates", 2.10, 65.0, None, "Amorphous <700 C", "Bio-silica research candidate; check residual carbon", "E3", "Literature baseline"),
            ("MAT-SIL-0003", "Wollastonite (Acicular)", "CaSiO3", "13983-17-0", "Mineral fillers & silicates", 2.90, 200.0, None, "Tm ~1540 C", "Improves dimensional stability & HDT with silane", "E3", "Generic mineral filler"),
            ("MAT-OXD-0001", "Titanium Dioxide (Rutile)", "TiO2", "13463-67-7", "Metal oxides", 4.23, 230.0, None, "Tm ~1843 C", "Essential UV opacifier (2-5 phr) for outdoor uPVC", "E2", "Industry standard UV grade"),
            ("MAT-OXD-0002", "Zinc Oxide (Active)", "ZnO", "1314-13-2", "Metal oxides", 5.61, 111.0, None, "Tm ~1975 C", "Caution: induces HCl dehydrochlorination in PVC", "E3", "Polymer degradation literature"),
            ("MAT-CRB-0001", "Graphene Nanoplatelets (GNP)", "C", "1034343-98-0", "Carbon & nanomaterials", 2.20, 1000.0, None, "Stable >400 C (air)", "High stiffness/barrier at <1 wt%; dispersion critical", "E3", "Nanocomposite literature"),
        ]
        cur.executemany(
            "INSERT INTO materials VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            starter_records,
        )
        conn.commit()
    conn.close()

init_db()

# ---------------------------------------------------------------------------
# 4. 3D PARAMETRIC CAD MESH & STL ENGINE
# ---------------------------------------------------------------------------
def build_hollow_cylinder_mesh(od_mm, id_mm, length_mm, n_theta=64, n_z=20, color="#2E86AB"):
    """Generates outer wall, inner bore, and end-cap annular surfaces + STL triangles."""
    r_out = od_mm / 2.0
    r_in = max(id_mm / 2.0, 0.0)
    theta = np.linspace(0, 2 * np.pi, n_theta)
    z = np.linspace(0, length_mm, n_z)
    theta_grid, z_grid = np.meshgrid(theta, z)

    traces = []
    x_out = r_out * np.cos(theta_grid)
    y_out = r_out * np.sin(theta_grid)
    traces.append(
        go.Surface(
            x=x_out, y=y_out, z=z_grid,
            colorscale=[[0, color], [1, color]],
            showscale=False, opacity=0.92, name="Outer Wall",
            hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>Z: %{z:.2f} mm<extra>Outer Wall</extra>",
        )
    )

    if r_in > 0:
        x_in = r_in * np.cos(theta_grid)
        y_in = r_in * np.sin(theta_grid)
        traces.append(
            go.Surface(
                x=x_in, y=y_in, z=z_grid,
                colorscale=[[0, "#1B4F72"], [1, "#1B4F72"]],
                showscale=False, opacity=0.85, name="Inner Bore",
                hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>Z: %{z:.2f} mm<extra>Inner Bore</extra>",
            )
        )

    r_cap = np.linspace(r_in, r_out, 6)
    th_cap, r_cap_grid = np.meshgrid(theta, r_cap)
    x_cap = r_cap_grid * np.cos(th_cap)
    y_cap = r_cap_grid * np.sin(th_cap)

    for z_pos, cap_label in [(0.0, "Bottom Face"), (length_mm, "Top Face")]:
        z_cap = np.full_like(x_cap, z_pos)
        traces.append(
            go.Surface(
                x=x_cap, y=y_cap, z=z_cap,
                colorscale=[[0, "#5DADE2"], [1, "#5DADE2"]],
                showscale=False, opacity=0.95, name=cap_label,
                hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>Z: %{z:.2f} mm<extra>" + cap_label + "</extra>",
            )
        )

    stl_lines = ["solid parametric_pipe"]
    def add_grid_facets(xg, yg, zg, flip=False):
        rows, cols = xg.shape
        for i in range(rows - 1):
            for j in range(cols - 1):
                p1 = (xg[i, j], yg[i, j], zg[i, j])
                p2 = (xg[i, j + 1], yg[i, j + 1], zg[i, j + 1])
                p3 = (xg[i + 1, j + 1], yg[i + 1, j + 1], zg[i + 1, j + 1])
                p4 = (xg[i + 1, j], yg[i + 1, j], zg[i + 1, j])
                tris = [(p1, p3, p2), (p1, p4, p3)] if flip else [(p1, p2, p3), (p1, p3, p4)]
                for a, b, c in tris:
                    stl_lines.append("  facet normal 0 0 0")
                    stl_lines.append("    outer loop")
                    stl_lines.append(f"      vertex {a[0]:.4f} {a[1]:.4f} {a[2]:.4f}")
                    stl_lines.append(f"      vertex {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}")
                    stl_lines.append(f"      vertex {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
                    stl_lines.append("    endloop")
                    stl_lines.append("  endfacet")

    add_grid_facets(x_out, y_out, z_grid, flip=False)
    if r_in > 0:
        add_grid_facets(x_in, y_in, z_grid, flip=True)
    add_grid_facets(x_cap, y_cap, np.zeros_like(x_cap), flip=True)
    add_grid_facets(x_cap, y_cap, np.full_like(x_cap, length_mm), flip=False)
    stl_lines.append("endsolid parametric_pipe")

    return traces, "\n".join(stl_lines)


def build_bell_end_pipe_mesh(od_mm, wall_mm, total_len_mm, socket_len_mm, taper_len_mm, n_theta=64, color="#2E86AB"):
    """Generates a socketed (bell-end) pipe profile revolved 360 degrees."""
    r_in_pipe = (od_mm / 2.0) - wall_mm
    r_out_pipe = od_mm / 2.0
    r_in_bell = (od_mm + 0.4) / 2.0
    r_out_bell = r_in_bell + wall_mm

    barrel_len = max(total_len_mm - socket_len_mm - taper_len_mm, 10.0)
    z_prof_out = np.array([0.0, barrel_len, barrel_len + taper_len_mm, total_len_mm, total_len_mm, barrel_len + taper_len_mm, barrel_len, 0.0, 0.0])
    r_prof_out = np.array([r_out_pipe, r_out_pipe, r_out_bell, r_out_bell, r_in_bell, r_in_bell, r_in_pipe, r_in_pipe, r_out_pipe])

    theta = np.linspace(0, 2 * np.pi, n_theta)
    th_grid, idx_grid = np.meshgrid(theta, np.arange(len(z_prof_out)))
    r_grid = r_prof_out[idx_grid]
    z_grid = z_prof_out[idx_grid]
    x_grid = r_grid * np.cos(th_grid)
    y_grid = r_grid * np.sin(th_grid)

    trace = go.Surface(
        x=x_grid, y=y_grid, z=z_grid,
        colorscale=[[0, color], [1, "#5DADE2"]],
        showscale=False, opacity=0.92, name="Bell-End Pipe",
        hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>Z: %{z:.2f} mm<extra>Bell-End Pipe</extra>",
    )

    stl_lines = ["solid bell_end_pipe"]
    rows, cols = x_grid.shape
    for i in range(rows - 1):
        for j in range(cols - 1):
            p1 = (x_grid[i, j], y_grid[i, j], z_grid[i, j])
            p2 = (x_grid[i, j + 1], y_grid[i, j + 1], z_grid[i, j + 1])
            p3 = (x_grid[i + 1, j + 1], y_grid[i + 1, j + 1], z_grid[i + 1, j + 1])
            p4 = (x_grid[i + 1, j], y_grid[i + 1, j], z_grid[i + 1, j])
            for a, b, c in [(p1, p2, p3), (p1, p3, p4)]:
                stl_lines.append("  facet normal 0 0 0\n    outer loop")
                stl_lines.append(f"      vertex {a[0]:.4f} {a[1]:.4f} {a[2]:.4f}")
                stl_lines.append(f"      vertex {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}")
                stl_lines.append(f"      vertex {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
                stl_lines.append("    endloop\n  endfacet")
    stl_lines.append("endsolid bell_end_pipe")

    return [trace], "\n".join(stl_lines)


def build_elbow_mesh(od_mm, wall_mm, bend_radius_mm, angle_deg=90.0, n_u=48, n_v=40, color="#2E86AB"):
    """Generates a swept toroidal pipe bend/elbow."""
    r_out = od_mm / 2.0
    r_in = max(r_out - wall_mm, 0.5)
    u = np.linspace(0, np.deg2rad(angle_deg), n_u)
    v = np.linspace(0, 2 * np.pi, n_v)
    u_grid, v_grid = np.meshgrid(u, v)

    traces = []
    for rad, col, lbl in [(r_out, color, "Outer Bend"), (r_in, "#1B4F72", "Inner Bore")]:
        x = (bend_radius_mm + rad * np.cos(v_grid)) * np.cos(u_grid)
        y = (bend_radius_mm + rad * np.cos(v_grid)) * np.sin(u_grid)
        z = rad * np.sin(v_grid)
        traces.append(
            go.Surface(
                x=x, y=y, z=z,
                colorscale=[[0, col], [1, col]],
                showscale=False, opacity=0.92, name=lbl,
                hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>Z: %{z:.2f} mm<extra>" + lbl + "</extra>",
            )
        )

    x_out = (bend_radius_mm + r_out * np.cos(v_grid)) * np.cos(u_grid)
    y_out = (bend_radius_mm + r_out * np.cos(v_grid)) * np.sin(u_grid)
    z_out = r_out * np.sin(v_grid)
    stl_lines = ["solid pipe_elbow"]
    rows, cols = x_out.shape
    for i in range(rows - 1):
        for j in range(cols - 1):
            p1 = (x_out[i, j], y_out[i, j], z_out[i, j])
            p2 = (x_out[i, j + 1], y_out[i, j + 1], z_out[i, j + 1])
            p3 = (x_out[i + 1, j + 1], y_out[i + 1, j + 1], z_out[i + 1, j + 1])
            p4 = (x_out[i + 1, j], y_out[i + 1, j], z_out[i + 1, j])
            for a, b, c in [(p1, p2, p3), (p1, p3, p4)]:
                stl_lines.append("  facet normal 0 0 0\n    outer loop")
                stl_lines.append(f"      vertex {a[0]:.4f} {a[1]:.4f} {a[2]:.4f}")
                stl_lines.append(f"      vertex {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}")
                stl_lines.append(f"      vertex {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
                stl_lines.append("    endloop\n  endfacet")
    stl_lines.append("endsolid pipe_elbow")
    return traces, "\n".join(stl_lines)


def build_tee_mesh(run_od_mm, branch_od_mm, wall_mm, run_len_mm, branch_len_mm, n_theta=48, color="#2E86AB"):
    """Generates a 90-degree Equal or Reducing Pipe Tee."""
    theta = np.linspace(0, 2 * np.pi, n_theta)
    x_run = np.linspace(-run_len_mm / 2.0, run_len_mm / 2.0, 20)
    th_g, x_g = np.meshgrid(theta, x_run)
    r_run = run_od_mm / 2.0
    y_g = r_run * np.cos(th_g)
    z_g = r_run * np.sin(th_g)

    z_br = np.linspace(0, branch_len_mm, 20)
    th_b, z_b = np.meshgrid(theta, z_br)
    r_br = branch_od_mm / 2.0
    x_b = r_br * np.cos(th_b)
    y_b = r_br * np.sin(th_b)

    traces = [
        go.Surface(
            x=x_g, y=y_g, z=z_g,
            colorscale=[[0, color], [1, color]],
            showscale=False, opacity=0.92, name="Main Run",
            hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>Z: %{z:.2f} mm<extra>Main Run</extra>",
        ),
        go.Surface(
            x=x_b, y=y_b, z=z_b,
            colorscale=[[0, "#5DADE2"], [1, "#5DADE2"]],
            showscale=False, opacity=0.92, name="Branch Outlet",
            hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>Z: %{z:.2f} mm<extra>Branch Outlet</extra>",
        ),
    ]

    stl_lines = ["solid pipe_tee"]
    for xg, yg, zg in [(x_g, y_g, z_g), (x_b, y_b, z_b)]:
        rows, cols = xg.shape
        for i in range(rows - 1):
            for j in range(cols - 1):
                p1 = (xg[i, j], yg[i, j], zg[i, j])
                p2 = (xg[i, j + 1], yg[i, j + 1], zg[i, j + 1])
                p3 = (xg[i + 1, j + 1], yg[i + 1, j + 1], zg[i + 1, j + 1])
                p4 = (xg[i + 1, j], yg[i + 1, j], zg[i + 1, j])
                for a, b, c in [(p1, p2, p3), (p1, p3, p4)]:
                    stl_lines.append("  facet normal 0 0 0\n    outer loop")
                    stl_lines.append(f"      vertex {a[0]:.4f} {a[1]:.4f} {a[2]:.4f}")
                    stl_lines.append(f"      vertex {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}")
                    stl_lines.append(f"      vertex {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
                    stl_lines.append("    endloop\n  endfacet")
    stl_lines.append("endsolid pipe_tee")
    return traces, "\n".join(stl_lines)


def build_sheet_box_mesh(length_mm, width_mm, thickness_mm, color="#2E86AB"):
    """Generates a precision 3D rectangular sheet/plate/panel solid + STL."""
    L, W, T = length_mm, width_mm, thickness_mm
    x = [0, L, L, 0, 0, L, L, 0]
    y = [0, 0, W, W, 0, 0, W, W]
    z = [0, 0, 0, 0, T, T, T, T]
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]

    trace = go.Mesh3d(
        x=x, y=y, z=z, i=i, j=j, k=k,
        color=color, opacity=0.92, flatshading=True, name="Sheet / Plate",
        hovertemplate="X: %{x:.2f} mm<br>Y: %{y:.2f} mm<br>Z: %{z:.2f} mm<extra>Sheet Solid</extra>",
    )

    edge_x = [0, L, L, 0, 0, None, 0, L, L, 0, 0, None, 0, 0, None, L, L, None, L, L, None, 0, 0]
    edge_y = [0, 0, W, W, 0, None, 0, 0, W, W, 0, None, 0, 0, None, 0, 0, None, W, W, None, W, W]
    edge_z = [0, 0, 0, 0, 0, None, T, T, T, T, T, None, 0, T, None, 0, T, None, 0, T, None, 0, T]
    wire = go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode="lines", line=dict(color="#111111", width=3),
        name="CAD Edges", showlegend=False,
    )

    stl_lines = ["solid sheet_panel"]
    for idx in range(len(i)):
        a = (x[i[idx]], y[i[idx]], z[i[idx]])
        b = (x[j[idx]], y[j[idx]], z[j[idx]])
        c = (x[k[idx]], y[k[idx]], z[k[idx]])
        stl_lines.append("  facet normal 0 0 0\n    outer loop")
        stl_lines.append(f"      vertex {a[0]:.4f} {a[1]:.4f} {a[2]:.4f}")
        stl_lines.append(f"      vertex {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}")
        stl_lines.append(f"      vertex {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}")
        stl_lines.append("    endloop\n  endfacet")
    stl_lines.append("endsolid sheet_panel")

    return [trace, wire], "\n".join(stl_lines)


# ---------------------------------------------------------------------------
# 5. HEADER & API KEY CONFIGURATION
# ---------------------------------------------------------------------------
st.title("🧪 Materials & 3D CAD R&D")
st.caption("Multiphysics Polymer, Composite, Pipe & Parametric 3D CAD Engine")

default_api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))

with st.expander("⚙️ Engine & API Settings", expanded=not bool(default_api_key)):
    api_key = st.text_input(
        "Gemini API Key (from Google AI Studio)",
        value=default_api_key,
        type="password",
        help="Get a free API key at aistudio.google.com",
    )
    model_choice = st.selectbox(
        "Reasoning Model",
        options=[
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-4-carbon",
        ],
        index=0,
    )

# ---------------------------------------------------------------------------
# 6. MAIN MOBILE NAVIGATION TABS (5 TABS INCLUDING 3D CAD)
# ---------------------------------------------------------------------------
tab_cad, tab_chat, tab_db, tab_comp, tab_pipe = st.tabs(
    ["🧊 3D CAD", "🤖 AI Agent", "🗄️ Database", "📐 Composite", "🚰 Pipe Calc"]
)

# ===========================================================================
# TAB 1: PARAMETRIC 3D CAD STUDIO (TOUCH-SWIPE ORBIT & STL EXPORT)
# ===========================================================================
with tab_cad:
    st.subheader("Parametric 3D CAD Studio")
    st.caption("Swipe any direction with 1 finger to rotate 360°, pinch to zoom, 2 fingers to pan.")

    part_type = st.selectbox(
        "Select Parametric Part Geometry",
        [
            "Straight Pipe (Hollow Cylinder)",
            "Bell-End (Socketed) Pipe",
            "90° Pipe Elbow / Bend",
            "Pipe Tee Fitting (Equal / Reducing)",
            "Extruded Sheet / Plate / Door Panel",
            "Custom Shape (AI Parametric CAD Generator)",
        ],
    )

    mat_density = st.number_input(
        "Assigned Material Density (g/cm³)",
        min_value=0.10, max_value=20.0, value=1.40, step=0.05,
        help="Default 1.40 g/cm³ for uPVC; 0.955 for HDPE; 1.51 for CPVC",
    )

    traces = []
    stl_data = ""
    volume_cm3 = 0.0
    dim_summary = {}

    if part_type == "Straight Pipe (Hollow Cylinder)":
        c1, c2, c3 = st.columns(3)
        with c1:
            od = st.number_input("OD (mm)", min_value=5.0, max_value=2000.0, value=110.0, step=1.0)
        with c2:
            wall = st.number_input("Wall e (mm)", min_value=0.5, max_value=200.0, value=5.3, step=0.1)
        with c3:
            length = st.number_input("Length L (mm)", min_value=10.0, max_value=6000.0, value=250.0, step=10.0)

        id_mm = max(od - 2.0 * wall, 0.0)
        area_mm2 = (np.pi / 4.0) * (od**2 - id_mm**2)
        volume_cm3 = (area_mm2 * length) / 1000.0
        traces, stl_data = build_hollow_cylinder_mesh(od, id_mm, length)
        dim_summary = {
            "OD": f"{od:.2f} mm",
            "ID": f"{id_mm:.2f} mm",
            "Wall (e)": f"{wall:.2f} mm",
            "SDR": f"{od/wall:.1f}",
            "Length": f"{length:.1f} mm",
            "Cross-Area": f"{area_mm2:.1f} mm²",
        }

    elif part_type == "Bell-End (Socketed) Pipe":
        c1, c2 = st.columns(2)
        with c1:
            od = st.number_input("Pipe OD (mm)", min_value=16.0, max_value=1000.0, value=110.0, step=1.0)
            wall = st.number_input("Wall Thickness e (mm)", min_value=1.0, max_value=100.0, value=4.2, step=0.1)
            tot_len = st.number_input("Total Length (mm)", min_value=50.0, max_value=6000.0, value=300.0, step=10.0)
        with c2:
            sock_len = st.number_input("Socket Depth (mm)", min_value=15.0, max_value=500.0, value=65.0, step=5.0)
            taper_len = st.number_input("Bell Transition Taper (mm)", min_value=5.0, max_value=150.0, value=20.0, step=2.0)

        id_mm = max(od - 2.0 * wall, 0.0)
        area_mm2 = (np.pi / 4.0) * (od**2 - id_mm**2)
        volume_cm3 = (area_mm2 * (tot_len + 0.15 * sock_len)) / 1000.0
        traces, stl_data = build_bell_end_pipe_mesh(od, wall, tot_len, sock_len, taper_len)
        dim_summary = {
            "Pipe OD": f"{od:.2f} mm",
            "Socket Bore": f"{od + 0.4:.2f} mm",
            "Wall (e)": f"{wall:.2f} mm",
            "Socket Depth": f"{sock_len:.1f} mm",
            "Total Length": f"{tot_len:.1f} mm",
        }

    elif part_type == "90° Pipe Elbow / Bend":
        c1, c2 = st.columns(2)
        with c1:
            od = st.number_input("Pipe OD (mm)", min_value=16.0, max_value=1000.0, value=110.0, step=1.0)
            wall = st.number_input("Wall Thickness e (mm)", min_value=1.0, max_value=100.0, value=5.3, step=0.1)
        with c2:
            bend_r = st.number_input("Centerline Bend Radius R (mm)", min_value=20.0, max_value=3000.0, value=165.0, step=5.0)
            angle = st.number_input("Bend Angle (deg)", min_value=15.0, max_value=180.0, value=90.0, step=5.0)

        id_mm = max(od - 2.0 * wall, 0.0)
        area_mm2 = (np.pi / 4.0) * (od**2 - id_mm**2)
        arc_len = bend_r * np.deg2rad(angle)
        volume_cm3 = (area_mm2 * arc_len) / 1000.0
        traces, stl_data = build_elbow_mesh(od, wall, bend_r, angle)
        dim_summary = {
            "OD": f"{od:.2f} mm",
            "Wall (e)": f"{wall:.2f} mm",
            "Bend Radius": f"{bend_r:.1f} mm",
            "Angle": f"{angle:.1f}°",
            "Arc Length": f"{arc_len:.1f} mm",
        }

    elif part_type == "Pipe Tee Fitting (Equal / Reducing)":
        c1, c2 = st.columns(2)
        with c1:
            run_od = st.number_input("Main Run OD (mm)", min_value=16.0, max_value=1000.0, value=110.0, step=1.0)
            branch_od = st.number_input("Branch OD (mm)", min_value=16.0, max_value=1000.0, value=110.0, step=1.0)
            wall = st.number_input("Wall Thickness e (mm)", min_value=1.0, max_value=100.0, value=5.3, step=0.1)
        with c2:
            run_len = st.number_input("Main Run Length (mm)", min_value=50.0, max_value=2000.0, value=260.0, step=10.0)
            branch_len = st.number_input("Branch Height from Center (mm)", min_value=30.0, max_value=1000.0, value=140.0, step=10.0)

        a_run = (np.pi / 4.0) * (run_od**2 - max(run_od - 2*wall, 0)**2)
        a_br = (np.pi / 4.0) * (branch_od**2 - max(branch_od - 2*wall, 0)**2)
        volume_cm3 = (a_run * run_len + a_br * max(branch_len - run_od/2.0, 0)) / 1000.0
        traces, stl_data = build_tee_mesh(run_od, branch_od, wall, run_len, branch_len)
        dim_summary = {
            "Run OD": f"{run_od:.2f} mm",
            "Branch OD": f"{branch_od:.2f} mm",
            "Wall (e)": f"{wall:.2f} mm",
            "Run Length": f"{run_len:.1f} mm",
            "Branch Height": f"{branch_len:.1f} mm",
        }

    elif part_type == "Extruded Sheet / Plate / Door Panel":
        c1, c2, c3 = st.columns(3)
        with c1:
            s_len = st.number_input("Length L (mm)", min_value=10.0, max_value=5000.0, value=500.0, step=10.0)
        with c2:
            s_wid = st.number_input("Width W (mm)", min_value=10.0, max_value=3000.0, value=300.0, step=10.0)
        with c3:
            s_thk = st.number_input("Thickness t (mm)", min_value=0.2, max_value=200.0, value=12.0, step=0.5)

        volume_cm3 = (s_len * s_wid * s_thk) / 1000.0
        surf_m2 = (2.0 * (s_len*s_wid + s_len*s_thk + s_wid*s_thk)) / 1e6
        traces, stl_data = build_sheet_box_mesh(s_len, s_wid, s_thk)
        dim_summary = {
            "Length (X)": f"{s_len:.2f} mm",
            "Width (Y)": f"{s_wid:.2f} mm",
            "Thickness (Z)": f"{s_thk:.2f} mm",
            "Surface Area": f"{surf_m2:.4f} m²",
        }

    else:
        st.info("Describe any custom 3D engineering part with exact dimensions (e.g., 'ASTM D638 Type I tensile dogbone specimen, 165 mm total length, 13 mm narrow width, 3.2 mm thickness' or '160 mm to 110 mm eccentric pipe reducer').")
        custom_desc = st.text_area("Custom Part Specification & Dimensions (mm)", height=90)
        if st.button("✨ Generate Custom Parametric CAD & STL"):
            if not api_key:
                st.error("Please enter your Gemini API Key in **⚙️ Engine & API Settings** above.")
            elif not custom_desc.strip():
                st.warning("Enter the custom geometry and exact millimeter dimensions first.")
            else:
                with st.spinner("Generating parametric CAD equations and STL code..."):
                    client = genai.Client(api_key=api_key)
                    cad_prompt = (
                        f"/cad Generate a clean, self-contained Python script using numpy and plotly.graph_objects "
                        f"that constructs an exact 3D parametric mesh with millimeter axes and exports an ASCII STL file for: {custom_desc}. "
                        f"Include exact dimensional verification equations (volume in cm3, surface area, critical cross-sections)."
                    )
                    res = client.models.generate_content(
                        model=model_choice,
                        contents=cad_prompt,
                        config=types.GenerateContentConfig(system_instruction=MASTER_SYSTEM_PROMPT, temperature=0.2),
                    )
                    st.markdown(res.text)

    if traces:
        v1, v2, v3, v4 = st.columns(4)
        cam_eye = dict(x=1.65, y=1.65, z=1.25)
        with v1:
            if st.button("Iso 3D"):
                st.session_state.cad_cam = dict(x=1.65, y=1.65, z=1.25)
        with v2:
            if st.button("Front (XZ)"):
                st.session_state.cad_cam = dict(x=0.01, y=-2.4, z=0.01)
        with v3:
            if st.button("Side (YZ)"):
                st.session_state.cad_cam = dict(x=2.4, y=0.01, z=0.01)
        with v4:
            if st.button("Top (XY)"):
                st.session_state.cad_cam = dict(x=0.01, y=0.01, z=2.5)

        cam_eye = st.session_state.get("cad_cam", cam_eye)

        fig = go.Figure(data=traces)
        fig.update_layout(
            height=430,
            margin=dict(l=0, r=0, t=10, b=0),
            scene=dict(
                xaxis_title="X (mm)",
                yaxis_title="Y (mm)",
                zaxis_title="Z (mm)",
                aspectmode="data",
                camera=dict(eye=cam_eye),
                xaxis=dict(backgroundcolor="#F8F9FA", gridcolor="#D0D7DE", showbackground=True),
                yaxis=dict(backgroundcolor="#F8F9FA", gridcolor="#D0D7DE", showbackground=True),
                zaxis=dict(backgroundcolor="#F0F4F8", gridcolor="#D0D7DE", showbackground=True),
            ),
            dragmode="orbit",
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True, "scrollZoom": True})

        mass_g = volume_cm3 * mat_density
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Exact Volume", f"{volume_cm3:.2f} cm³")
        m_col2.metric("Calculated Mass", f"{mass_g:.1f} g", f"{mass_g/1000.0:.3f} kg")
        m_col3.metric("Scale Ratio", "1 : 1 : 1 (mm)")

        st.dataframe(pd.DataFrame([dim_summary]), use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Download CAD Mesh (.STL for SolidWorks / AutoCAD)",
            data=stl_data.encode("utf-8"),
            file_name=f"{part_type.split()[0].lower()}_parametric_cad.stl",
            mime="application/sla",
        )

# ===========================================================================
# TAB 2: MULTITASKING R&D AI AGENT
# ===========================================================================
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "**Advanced Materials & Industrial R&D Intelligence** is online.\n\n"
                    "Tap a quick command below or ask any question on polymer formulations, "
                    "unconventional fillers (silica, RHA, oxides, nanomaterials), rheology, CAD geometry, or ASTM/ISO standards."
                ),
            }
        ]

    c1, c2, c3 = st.columns(3)
    quick_prompt = None
    with c1:
        if st.button("🔬 /silica uPVC"):
            quick_prompt = "/silica Compare precipitated silica vs. rice husk ash in rigid uPVC pipe extrusion."
    with c2:
        if st.button("⚗️ /compatibility"):
            quick_prompt = "/compatibility Screen ZnO and TiO2 additives in uPVC and CPVC matrices."
    with c3:
        if st.button("📋 /doe Matrix"):
            quick_prompt = "/doe Design a 9-run Taguchi or Box-Behnken trial for uPVC + CaCO3 + impact modifier."

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Enter command (/pipe, /formulation, /cad, /research)...")
    prompt_to_send = quick_prompt or user_input

    if prompt_to_send:
        st.session_state.messages.append({"role": "user", "content": prompt_to_send})
        with st.chat_message("user"):
            st.markdown(prompt_to_send)

        if not api_key:
            st.error("Please open **⚙️ Engine & API Settings** above and enter your Gemini API key.")
        else:
            with st.chat_message("assistant"):
                with st.spinner("Running scientific analysis..."):
                    try:
                        client = genai.Client(api_key=api_key)
                        contents = []
                        for m in st.session_state.messages[-8:]:
                            role = "user" if m["role"] == "user" else "model"
                            contents.append(
                                types.Content(role=role, parts=[types.Part.from_text(text=m["content"])])
                            )

                        response = client.models.generate_content(
                            model=model_choice,
                            contents=contents,
                            config=types.GenerateContentConfig(
                                system_instruction=MASTER_SYSTEM_PROMPT,
                                temperature=0.3,
                            ),
                        )
                        reply = response.text
                        st.markdown(reply)
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    except Exception as e:
                        st.error(f"API Error: {e}")

    if len(st.session_state.messages) > 1:
        if st.button("🗑️ Clear Chat Session"):
            st.session_state.messages = st.session_state.messages[:1]
            st.rerun()

# ===========================================================================
# TAB 3: SEARCHABLE MATERIALS INTELLIGENCE DATABASE (TARGET: 5,000+)
# ===========================================================================
with tab_db:
    st.subheader("Materials Intelligence Catalogue")
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM materials", conn)

    st.metric("Current Verified/Curated Records", f"{len(df)} / 5,000 Target")

    search_q = st.text_input("Search by name, formula, CAS, or compatibility", placeholder="e.g., Silica, TiO2, uPVC...")
    family_filter = st.selectbox("Filter by Material Family", ["All"] + sorted(df["family"].dropna().unique().tolist()))

    filtered_df = df.copy()
    if family_filter != "All":
        filtered_df = filtered_df[filtered_df["family"] == family_filter]
    if search_q:
        mask = filtered_df.apply(lambda r: search_q.lower() in str(r.values).lower(), axis=1)
        filtered_df = filtered_df[mask]

    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Export Database (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="Master_Materials_Database.csv",
        mime="text/csv",
    )

    with st.expander("➕ Add New Material Record"):
        with st.form("add_mat_form"):
            m_id = st.text_input("Material ID", value=f"MAT-CUSTOM-{len(df)+1:04d}")
            m_name = st.text_input("Material Name *")
            m_formula = st.text_input("Chemical Formula")
            m_cas = st.text_input("CAS Number (leave blank if unknown)")
            m_family = st.selectbox(
                "Family",
                [
                    "Thermoplastics",
                    "Thermosets & elastomers",
                    "Natural & biodegradable",
                    "Mineral fillers & silicates",
                    "Ceramics",
                    "Metal oxides",
                    "Metals & alloys",
                    "Carbon & nanomaterials",
                    "Functional & electronic",
                    "Fibres & composites",
                ],
            )
            col_a, col_b = st.columns(2)
            with col_a:
                m_rho = st.number_input("Density (g/cm³)", min_value=0.0, value=0.0, step=0.01)
                m_mod = st.number_input("Young's Modulus (GPa)", min_value=0.0, value=0.0, step=0.1)
            with col_b:
                m_ts = st.number_input("Tensile Strength (MPa)", min_value=0.0, value=0.0, step=0.5)
                m_ev = st.selectbox("Evidence Level", ["E1 (Lab Measured)", "E2 (Standard)", "E3 (Literature)", "E4 (TDS)", "E5 (Model)", "E6 (Estimate)"])
            m_tg = st.text_input("Tg / Tm (°C)")
            m_comp = st.text_input("Pipe Matrix Compatibility Notes")
            m_src = st.text_input("Reference / DOI / Test Standard")

            if st.form_submit_button("Save Record to Database"):
                if not m_name.strip():
                    st.warning("Material Name is required.")
                else:
                    cur = conn.cursor()
                    cur.execute(
                        "INSERT OR REPLACE INTO materials VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            m_id,
                            m_name,
                            m_formula or None,
                            m_cas or None,
                            m_family,
                            m_rho if m_rho > 0 else None,
                            m_mod if m_mod > 0 else None,
                            m_ts if m_ts > 0 else None,
                            m_tg or None,
                            m_comp or None,
                            m_ev.split()[0],
                            m_src or "User entry",
                        ),
                    )
                    conn.commit()
                    st.success(f"Saved {m_name} ({m_id}).")
                    st.rerun()
    conn.close()

# ===========================================================================
# TAB 4: MICROMECHANICAL COMPOSITE PREDICTOR (HALPIN-TSAI + PUKANSZKY)
# ===========================================================================
with tab_comp:
    st.subheader("Composite Property Predictor (E5)")
    st.caption("Physics-informed Halpin–Tsai modulus & Pukánszky interfacial strength model.")

    col1, col2 = st.columns(2)
    with col1:
        e_m = st.number_input("Matrix Modulus Em (GPa)", min_value=0.05, value=2.90, step=0.1)
        sig_m = st.number_input("Matrix Tensile σm (MPa)", min_value=1.0, value=50.0, step=1.0)
        rho_m = st.number_input("Matrix Density ρm (g/cm³)", min_value=0.5, value=1.40, step=0.05)
    with col2:
        e_f = st.number_input("Filler Modulus Ef (GPa)", min_value=0.1, value=70.0, step=1.0)
        rho_f = st.number_input("Filler Density ρf (g/cm³)", min_value=0.5, value=2.10, step=0.05)
        aspect = st.number_input("Aspect Ratio (l/d)", min_value=0.1, value=1.0, step=0.5)

    wt_pct = st.slider("Filler Loading (wt%)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
    b_param = st.slider(
        "Pukánszky Interfacial Adhesion (B)",
        min_value=0.0,
        max_value=4.0,
        value=0.5,
        step=0.1,
    )

    w_f = wt_pct / 100.0
    w_m = 1.0 - w_f
    phi_f = (w_f / rho_f) / ((w_f / rho_f) + (w_m / rho_m))
    rho_c = 1.0 / ((w_f / rho_f) + (w_m / rho_m))

    xi = 2.0 * aspect
    eta = ((e_f / e_m) - 1.0) / ((e_f / e_m) + xi)
    e_ht = e_m * ((1.0 + xi * eta * phi_f) / (1.0 - eta * phi_f))
    sig_c = sig_m * ((1.0 - phi_f) / (1.0 + 2.5 * phi_f)) * np.exp(b_param * phi_f)

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Modulus", f"{e_ht:.2f} GPa", f"{((e_ht/e_m)-1)*100:+.1f}%")
    m2.metric("Predicted Tensile", f"{sig_c:.1f} MPa", f"{((sig_c/sig_m)-1)*100:+.1f}%")
    m3.metric("Composite Density", f"{rho_c:.3f} g/cm³", f"φf = {phi_f*100:.1f} vol%")

    if phi_f > 0.05 and b_param < 1.0:
        st.warning("⚠️ High Agglomeration & Impact Loss Risk: Volume fraction exceeds 5% with weak interfacial coupling (B < 1.0).")

# ===========================================================================
# TAB 5: PIPE HOOP STRESS & RING STIFFNESS CALCULATOR
# ===========================================================================
with tab_pipe:
    st.subheader("Pipe Hoop Stress & Ring Stiffness")
    st.caption("ISO / ASTM thin-wall & mean-diameter mechanical design equations.")

    od_mm = st.number_input("Nominal Outside Diameter OD (mm)", min_value=10.0, value=110.0, step=5.0)
    wall_mm = st.number_input("Minimum Wall Thickness e (mm)", min_value=0.5, value=5.3, step=0.1)
    p_bar = st.number_input("Internal Operating Pressure (bar)", min_value=0.0, value=10.0, step=0.5)
    pipe_e_gpa = st.number_input("Pipe Material Elastic Modulus (GPa)", min_value=0.1, value=2.9, step=0.1)

    sdr = od_mm / wall_mm
    d_mean = od_mm - wall_mm
    p_mpa = p_bar * 0.1
    hoop_stress_mpa = (p_mpa * d_mean) / (2.0 * wall_mm)

    e_pa = pipe_e_gpa * 1e9
    i_m4_per_m = ((wall_mm / 1000.0) ** 3) / 12.0
    d_mean_m = d_mean / 1000.0
    sn_pa = (e_pa * i_m4_per_m) / (d_mean_m ** 3)
    sn_kn_m2 = sn_pa / 1000.0

    p1, p2, p3 = st.columns(3)
    p1.metric("SDR", f"{sdr:.1f}")
    p2.metric("Hoop Stress (σh)", f"{hoop_stress_mpa:.2f} MPa")
    p3.metric("Ring Stiffness (SN)", f"{sn_kn_m2:.2f} kN/m²")
