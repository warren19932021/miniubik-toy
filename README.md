# From Photons to MAP — Toy CMOS Forward Model

This repository contains a toy demonstration of a CMOS detector forward model and MAP reconstruction, written in Python. It reproduces the figures and results described in the accompanying technical note ubik_cmos_map_note.pdf.

---

## Installation

First, create and activate a Python environment (Python ≥ 3.9 recommended):

```bash
python -m venv .venv
```

Then install the package:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

---

## How to run

To reproduce the toy demo and generate all figures:

```bash
python -m miniubik.demos.toy_cmos_map
```

This will create a figs/ folder with:

- obs_electrons.png — Poisson shot noise in electron space  
- adc_int.png — ADC quantization  
- toy_cmos_map_adu.png — End-to-end CMOS pipeline  
- recon.png — MAP reconstruction  

---

## Requirements

- Python 3.9 or newer  
- numpy  
- scipy  
- matplotlib  
- jax or pytorch (either is fine, depending on what you have installed)

You can install dependencies manually with:

```bash
python -m pip install numpy scipy matplotlib jax
```

---

## Files

- miniubik/demos/toy_cmos_map.py — main demo script  
