# Snake maze — Version 5A: compliant overdamped dynamics and wall contact

This project simulates a snake navigating generated mazes. Its browser interface
uses a local Python server to generate mazes and run simulations; the web files
alone cannot run the simulator on a static host such as GitHub Pages.

## Run the GUI

Install Python 3 and download or clone this repository. From the project
directory, create and activate a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, use `py -m venv .venv` and `.venv\Scripts\activate` instead.
Then install the dependencies and start the server:

```sh
python -m pip install -r requirements.txt
python maze_gui.py --port 3001
```

Open http://127.0.0.1:3001 (or use `--port 3000` if available). Select **Compact**, **Standard** (default), or **Large**, and enter a maze seed; change the number of joints (2–12), corridor width (0.50–2.20 m), muscle stiffness and damping. Click **Run simulation**. The GUI replays the computed body motion, shows normal contact force resultants as yellow arrows, and provides signal scopes for actual joint angles, desired joint angles and individual link contact loads. Select these from the dropdowns under More signals. Loads and stiffness/damping are in the model's normalized resistance units; no calibration to newtons is claimed. Arrow length is logarithmically compressed for readability, not a linear force scale.

**Compliant wall contact (V5A)** is enabled by default; **Stop at first contact** is optional and disabled by default. With contact disabled the ideal joint-angle model is used; the stop option defaults to on when switching to this mode. If disabled, continued penetration is diagnostic only and physically invalid. The GUI uses the same polygonal free-region geometry as the solver, including all interior wall boundaries.

### Entrance staging area

A straight body of length `(n+1)*0.25` m is centered at the start landmark, facing east. Body radius is 0.075 m. If half the length plus radius plus 0.04 m exceeds the junction radius, add a backward staging corridor of centerline length `half_length + 0.10 m`, at the chosen width. The staging geometry is used in both modes and displayed in the GUI. No graph edge, landmark or memory bank is added. This deliberately changes the physical entrance geometry as needed; it does not change the remaining corridors or navigation graph. It fixes initial tail overlap without shortening the snake or moving its center away from the initial address.

### Mechanical model

The existing spiking HCOs, navigation network, run latch and steering law are retained. The motor command is now a desired shape `q_ref = bias + drive * HCO.shape()`. The actual joint angles are states. With body-coordinate generalized velocity `v = (xi, q_dot)` and full anisotropic resistive-force matrix `R(q)`, the overdamped dynamics satisfy

```
(R(q) + diag(0, c_m I)) v = [0; k_m(q_ref-q)] + J_contact.T lambda
```

The full matrix includes translation and rotation of every link, including the shape Jacobians. The code uses a semi-implicit spring step, adding `h*k_m*I` to the joint block. At each mechanical substep a strictly convex velocity QP minimizes `0.5*v.T*R_step*v - f.T*v` with nearby wall constraints `gap + h*J_contact*v >= 0.001 m`. The 1 mm clearance target is a numerical guard, so forces can activate slightly before geometric contact. The linearized constraints are assembled from closest feature pairs of nearby body and wall segments; a small active-set procedure with SciPy SLSQP fallback solves the QP. Nonnegative KKT multipliers give model normal reaction loads. An exact endpoint geometry check (polygon erosion and centerline-wall distance) rejects invalid trial steps and halves the mechanical step until accepted or the solver reports failure. This does not certify the full swept path between steps. Wall contact is frictionless; anisotropic ground resistance remains.

The contact load for each link is the sum of its normal multipliers, and the arrow is their resultant at a weighted representative contact point. Redundant multipliers need not be unique. For a mechanical step subdivided into smaller steps, the displayed contact snapshot is the last nonzero reaction within that step. The peak metric uses the largest total load among substeps. A wall reaction is counted separately from a penetration check failure; reaction counts and peaks depend on the integration step and guard margin.

### Demonstration results

Fixed ten-landmark contact-aware test fixture (not a GUI layout), stiffness 35, damping 0.08, nominal mechanical / neural / navigation steps 0.02 / 0.001 / 0.002 s. The fine case halves all three. Time excludes the two-second post-goal observation for successful runs.

| Joints | Width (m) | Result | Traversals | Goal/stop time (s) | Wall reaction samples | Minimum sampled clearance (m) |
|---|---|---|---|---|---|---|
| 4 | 1.56 | Goal | 15 | 166.502 | 0 | 0.261215 |
| 4 | 1.10 | Goal | 15 | 165.522 | 7 | 0.001214 |
| 4 | 1.10 (fine) | Goal | 15 | 165.790 | 31 | 0.001064 |
| 8 | 1.56 | Self-contact stop | 9 | 84.422 | 215 | 0.000496 |
| 12 | 0.50 | Self-contact stop | 1 | 12.802 | 405 | 0.000041 |

All of these runs had zero sampled wall penetration checks failed. Both narrow runs reach the goal along the same route, but the reaction counts and peak forces differ; these are not force convergence or safety certificates. The 8- and 12-joint runs were stopped at the first sampled nonadjacent-link overlap. No self-contact reaction is computed yet. The narrow twelve-joint case generates very large model loads; there are no force/torque saturation limits, so this is not evidence that a real snake can execute it.

The navigation layer still treats successful arrivals as events. Tactile feedback, local reflexes, blocked-movement events, retries, self-contact constraints and calibrated physical torque limits are deliberately left for later refinements. A traversal that cannot complete times out (85 s); the GUI reports failure, not a successful arrival. No learning or external mechanical simulator is used.

### Verify

```sh
python test_v5a.py
python test_v5a.py --full --output reproduced_results.json
```

Basic tests verify initial fit for 132 combinations (11 joint counts, four widths, three generated layouts), rejection of the removed layout, full resistance/Jacobian consistency and simple QP force balance. Full tests run the five fixed-fixture contact-aware reference cases and check sampled body geometry and GUI payloads. `v5a_results.json` contains the reference numerical summaries. The ten-landmark fixture is retained only for reproducing those experiments, not as a selectable or API layout. The simulator is available through the GUI and `ContactSimulation` in `snake_maze_v5a.py`.


