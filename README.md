# CIM Playground

**Open it: https://inquitive.github.io/cim-playground/** (made for a desktop browser)

Finding the bottleneck of a compute-in-memory accelerator normally takes a search over many ways to map the workload. Our evaluator derives lower bounds on latency and energy without that search. This page runs it in the browser: assemble an architecture, and see at once which part limits it.

## What you can do

- **Architecture:** choose a macro, its size, the tile buffer and the links, and read latency, energy and area on the floor plan.
- **Explore:** run a design-space search and apply the best design.
- **Access bound:** see how much data the workload must move at each buffer capacity.

You can also define your own macro. Its internal energy and its area are then not available, because they need CiMLoop prices.

## How it works

The site is static. The evaluator, written in Python, runs in the visitor's browser through [Pyodide](https://pyodide.org/). The component prices of the four published macros were computed in advance with [CiMLoop](https://github.com/mit-emze/cimloop). This repository holds the built site, not its source.

## Credits and license

The evaluator is joint work at the System Energy Efficiency Lab (SEELAB), UC San Diego. The website is by [Chi-Han (Eric) Chiu](https://inquitive.github.io/).

No license is granted for the evaluator and the website. Bundled third-party parts keep their own licenses:

| Part | License |
|---|---|
| CiMLoop models, in `data/` | MIT, `licenses/cimloop.txt` |
| Pyodide 0.26.4, in `pyodide/` | [see its repository](https://github.com/pyodide/pyodide/blob/0.26.4/LICENSE) |
| React 19.3.1, in `assets/` | MIT, `licenses/react.txt` |
| IBM Plex Sans, in `assets/` | OFL 1.1, `licenses/ibm-plex-sans.txt` |
