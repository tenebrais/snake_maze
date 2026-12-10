# Snake maze — Level III synaptic navigation and compliant wall contact

## Run the GUI

```sh
python -m pip install -r requirements.txt
python maze_gui.py --port 3001
```

Open http://127.0.0.1:3001 (or use `--port 3000` if available). Select **Compact**, **Standard** (default), or **Large**, and enter a maze seed; change the number of joints (2–12), corridor width (0.50–2.20 m), muscle stiffness and damping. Click **Run simulation**. The GUI replays the computed body motion, shows normal contact force resultants as yellow arrows, and provides signal scopes for actual joint angles, desired joint angles and individual link contact loads. Select these from the dropdowns under More signals. Loads and stiffness/damping are in the model's normalized resistance units; no calibration to newtons is claimed. Arrow length is logarithmically compressed for readability, not a linear force scale.

**Compliant wall contact** is enabled by default; **Stop at first contact** is optional and disabled by default. With contact disabled the ideal joint-angle model is used; the stop option defaults to on when switching to this mode. If disabled, continued penetration is diagnostic only and physically invalid. The GUI uses the same polygonal free-region geometry as the solver, including all interior wall boundaries.

### Entrance staging area

A straight body of length `(n+1)*0.25` m is centered at the start landmark, facing east. Body radius is 0.075 m. If half the length plus radius plus 0.04 m exceeds the junction radius, add a backward staging corridor of centerline length `half_length + 0.10 m`, at the chosen width. The staging geometry is used in both modes and displayed in the GUI. No graph edge, landmark or memory bank is added. This deliberately changes the physical entrance geometry as needed; it does not change the remaining corridors or navigation graph. It fixes initial tail overlap without shortening the snake or moving its center away from the initial address.

### Mechanical model

The existing spiking HCOs, run latch and steering law are retained. Navigation now uses local synaptic plasticity and spiking action selection. The motor command is now a desired shape `q_ref = bias + drive * HCO.shape()`. The actual joint angles are states. With body-coordinate generalized velocity `v = (xi, q_dot)` and full anisotropic resistive-force matrix `R(q)`, the overdamped dynamics satisfy

```
(R(q) + diag(0, c_m I)) v = [0; k_m(q_ref-q)] + J_contact.T lambda
```

The full matrix includes translation and rotation of every link, including the shape Jacobians. The code uses a semi-implicit spring step, adding `h*k_m*I` to the joint block. At each mechanical substep a strictly convex velocity QP minimizes `0.5*v.T*R_step*v - f.T*v` with nearby wall constraints `gap + h*J_contact*v >= 0.001 m`. The 1 mm clearance target is a numerical guard, so forces can activate slightly before geometric contact. The linearized constraints are assembled from closest feature pairs of nearby body and wall segments; a small active-set procedure with SciPy SLSQP fallback solves the QP. Nonnegative KKT multipliers give model normal reaction loads. An exact endpoint geometry check (polygon erosion and centerline-wall distance) rejects invalid trial steps and halves the mechanical step until accepted or the solver reports failure. This does not certify the full swept path between steps. Wall contact is frictionless; anisotropic ground resistance remains.

The contact load for each link is the sum of its normal multipliers, and the arrow is their resultant at a weighted representative contact point. Redundant multipliers need not be unique. For a mechanical step subdivided into smaller steps, the displayed contact snapshot is the last nonzero reaction within that step. The peak metric uses the largest total load among substeps. A wall reaction is counted separately from a penetration check failure; reaction counts and peaks depend on the integration step and guard margin.

### Level III navigation

Each landmark-port pair has a bistable eligibility state `e` and persistent state `x`. The conductance is `g=6*mu(x)` and contributes to the inhibitory current of the corresponding action neuron. Departure eligibility is formed locally from coincident filtered landmark and action spikes. On arrival, the destination landmark and incoming port form the second tag. One broadcast confirmation pulse consolidates the eligible endpoint synapses; a subsequent broadcast clears tags without erasing conductances. Loop return and parent backtracking do not form new departure tags because their outgoing corridors are already marked. The five competing action neurons are conductance-based LIF neurons; normal selection receives no explicit explored-bit mask. The winner is decoded from the unique spiking channel. A failed movement stops the simulation without confirmation; autonomous cancellation/retry is not yet implemented.

The visited and parent-direction states remain addressed bistable memory elements. Novelty and mode comparators, parent routing, ideal landmark signals and the 2.32 s transaction windows remain hybrid interfaces. This is not a fully neuronal implementation of all navigation functionality. Fixed wiring, prescribed plasticity, no training or learned policy. There are five timed windows: capture/incoming tag 0.32 s, confirm 0.48 s, clear 0.48 s, compete 0.72 s, store 0.32 s. The confirm and clear pulses occupy the first 0.32 s of their windows. The initial confirmation has no eligible synapse. The single-outstanding-action contract is essential.

The GUI's More signals menu includes every landmark-port tag and inhibitory conductance, global confirmation and clearance, pending-tag count, and five action voltages. Between recorded transactions the memory scope displays settling/hold samples; these are not additional integrated measurements. The navigation activations display normalized post-spike traces. Both mechanical modes use the same synaptic controller.

### Integrated demonstration results

Fixed ten-landmark test fixture, not a selectable layout. Four joints; nominal mechanical/CPG/action steps 20/1/0.5 ms. The fine case halves all three. Goal times exclude a two-second post-goal interval.

| Width (m) | Mechanical step (ms) | Goal time (s) | Traversals | Reaction steps | Minimum gap (mm) |
|---|---|---|---|---|---|
| 1.56 | 20 | 181.28 | 15 | 0 | 107.325 |
| 1.10 | 20 | 181.28 | 15 | 27 | 1.131 |
| 1.10 | 10 | 182.24 | 15 | 55 | 1.050 |

All three reach the goal with no failed wall checks, no sampled self-overlap and no pending eligibility. Eleven independent graph-level tests (nine generated mazes, the fixed loop fixture, and exhaustion with goal disabled) verify the expected decisions and endpoint memories. These are numerical demonstrations, not safety or robustness theorems. Other geometries may still fail because of contact, self-contact or timeout. No force calibration or physical actuator limits are established. Contact reflexes and recovery remain future work.

### Reproduce

```sh
python test_synaptic_snake.py
python test_synaptic_snake.py --full --output reproduced_results.json
python make_synaptic_figures.py --out figures
```

`synaptic_results.json` contains the integrated results. `synaptic_navigation.py` implements the memory and competition; `snake_maze_synaptic.py` integrates it with the unchanged plant. Older mechanical and navigation modules are retained as internal dependencies and reference tests, not selectable maze layouts. `test_v5a.py` checks the inherited contact mechanics separately. The guide source includes actual integrated figures. The source archive endpoint bundles the integrated source and tests.
