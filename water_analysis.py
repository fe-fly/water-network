#!/usr/bin/env python
"""
Water Network Analysis Pipeline
================================
Analyzes water behaviour around protein binding sites and ligands from MD
trajectories.  Produces occupancy maps, residence-time estimates, and
identifies bridging waters that simultaneously hydrogen-bond protein and
ligand.

Usage examples
--------------
  python water_analysis.py traj.xtc top.tpr --pocket-residues "50-80" --output water_report/
  python water_analysis.py traj.xtc top.tpr --ligand-resname LIG --cutoff 5.0 --output water_report/
"""

import argparse
import csv
import json
import os
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

import MDAnalysis as mda
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_residue_range(spec: str):
    """Parse a residue specification like '50-80' or '10,20-30,45' into a list
    of residue ids (ints)."""
    resids = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            resids.extend(range(int(lo), int(hi) + 1))
        else:
            resids.append(int(part))
    return sorted(set(resids))


def build_pocket_selection(pocket_residues=None, ligand_resname=None):
    """Return an MDAnalysis selection string for the 'pocket' region."""
    parts = []
    if pocket_residues:
        resid_list = " ".join(str(r) for r in pocket_residues)
        parts.append(f"(protein and resid {resid_list})")
    if ligand_resname:
        parts.append(f"resname {ligand_resname}")
    if not parts:
        raise ValueError("Must specify --pocket-residues and/or --ligand-resname")
    return " or ".join(parts)


# ---------------------------------------------------------------------------
# 1. Binding-site waters
# ---------------------------------------------------------------------------

def find_binding_site_waters(universe, pocket_sel, cutoff=5.0):
    """For each frame return indices of water oxygen atoms within *cutoff* of
    the pocket selection."""
    pocket = universe.select_atoms(pocket_sel)
    water_O = universe.select_atoms("resname SOL HOH WAT TIP3 TIP4 SPC and name OW OH2 O")
    if len(water_O) == 0:
        warnings.warn("No water oxygens found – check residue/atom naming.")
    per_frame = []
    for _ts in universe.trajectory:
        dists = mda.lib.distances.distance_array(
            water_O.positions, pocket.positions, box=universe.dimensions
        )
        mask = dists.min(axis=1) <= cutoff
        per_frame.append(water_O.indices[mask])
    return water_O, per_frame


# ---------------------------------------------------------------------------
# 2. Occupancy (grid-based, 1 A bins)
# ---------------------------------------------------------------------------

def compute_occupancy(universe, water_indices_per_frame, bin_size=1.0):
    """Compute fractional occupancy on a 3-D grid (1 A bins).

    Returns
    -------
    grid_counts : 3-D int array  – raw counts per voxel
    origin      : (3,) float     – grid origin in Angstrom
    n_frames    : int
    bin_size    : float
    """
    # Collect all binding-site water positions
    all_positions = []
    water_all = universe.select_atoms("resname SOL HOH WAT TIP3 TIP4 SPC and name OW OH2 O")
    for i, _ts in enumerate(universe.trajectory):
        idx = water_indices_per_frame[i]
        if len(idx) == 0:
            continue
        # Map global indices to local indices in water_all
        local_mask = np.isin(water_all.indices, idx)
        all_positions.append(water_all.positions[local_mask].copy())

    if not all_positions:
        warnings.warn("No binding-site water positions collected.")
        return np.zeros((1, 1, 1), dtype=int), np.zeros(3), len(water_indices_per_frame), bin_size

    coords = np.concatenate(all_positions, axis=0)  # (N, 3)
    mins = coords.min(axis=0) - bin_size
    maxs = coords.max(axis=0) + bin_size
    origin = mins.copy()

    shape = np.ceil((maxs - mins) / bin_size).astype(int) + 1
    grid_counts = np.zeros(shape, dtype=int)

    bin_indices = np.floor((coords - mins) / bin_size).astype(int)
    # Clip for safety
    for d in range(3):
        bin_indices[:, d] = np.clip(bin_indices[:, d], 0, shape[d] - 1)

    for bi in bin_indices:
        grid_counts[bi[0], bi[1], bi[2]] += 1

    return grid_counts, origin, len(water_indices_per_frame), bin_size


def write_occupancy_pdb(grid_counts, origin, n_frames, bin_size, out_path):
    """Write pseudo-atoms at grid centres with B-factor = fractional occupancy."""
    occ = grid_counts / max(n_frames, 1)
    threshold = 0.0  # write all occupied voxels
    atoms = []
    idx = 0
    it = np.nditer(occ, flags=["multi_index"])
    while not it.finished:
        val = float(it[0])
        if val > threshold:
            ix, iy, iz = it.multi_index
            x = origin[0] + ix * bin_size
            y = origin[1] + iy * bin_size
            z = origin[2] + iz * bin_size
            idx += 1
            bfactor = min(val * 100.0, 999.99)  # PDB B-factor field
            atoms.append((idx, x, y, z, bfactor))
        it.iternext()

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        for i, x, y, z, bf in atoms:
            fh.write(
                f"ATOM  {i:5d}  O   HOH W{i:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bf:6.2f}           O\n"
            )
        fh.write("END\n")
    return len(atoms)


# ---------------------------------------------------------------------------
# 3. Residence time
# ---------------------------------------------------------------------------

def compute_residence_times(water_indices_per_frame, dt=1.0):
    """Estimate mean residence time per water index.

    *dt* is the frame spacing in ps (or whatever unit the trajectory uses).

    Returns dict  { water_index: mean_residence_time }
    """
    # Track contiguous stretches for each water index
    stretches = defaultdict(list)
    current = {}  # idx -> start_frame
    for frame_i, indices in enumerate(water_indices_per_frame):
        idx_set = set(indices.tolist()) if hasattr(indices, "tolist") else set(indices)
        # End stretches for waters that left
        for wi in list(current):
            if wi not in idx_set:
                start = current.pop(wi)
                stretches[wi].append((frame_i - start) * dt)
        # Start stretches for new arrivals
        for wi in idx_set:
            if wi not in current:
                current[wi] = frame_i
    # Close open stretches
    n = len(water_indices_per_frame)
    for wi, start in current.items():
        stretches[wi].append((n - start) * dt)

    mean_res = {}
    for wi, times in stretches.items():
        mean_res[wi] = float(np.mean(times))
    return mean_res


# ---------------------------------------------------------------------------
# 4. Bridging waters
# ---------------------------------------------------------------------------

def find_bridging_waters(universe, pocket_residues=None, ligand_resname=None,
                         cutoff_dist=3.5, cutoff_angle=150.0):
    """Identify waters that form H-bonds to both protein and ligand in the
    same frame.

    Returns a list of dicts suitable for CSV output.
    """
    if not ligand_resname:
        warnings.warn("No ligand specified – skipping bridging-water analysis.")
        return []

    protein_sel = "protein"
    if pocket_residues:
        resid_list = " ".join(str(r) for r in pocket_residues)
        protein_sel = f"protein and resid {resid_list}"
    ligand_sel = f"resname {ligand_resname}"
    water_sel = "resname SOL HOH WAT TIP3 TIP4 SPC"

    # --- H-bonds: water <-> protein ---
    hb_wp = HydrogenBondAnalysis(
        universe,
        donors_sel=f"({water_sel}) and name OW OH2 O",
        hydrogens_sel=f"({water_sel}) and name HW1 HW2 H1 H2",
        acceptors_sel=f"({protein_sel}) and (name O OD1 OD2 OE1 OE2 OG OG1 OH N NE NH1 NH2 ND1 NE2)",
        d_a_cutoff=cutoff_dist,
        d_h_a_angle_cutoff=cutoff_angle,
    )
    hb_pw = HydrogenBondAnalysis(
        universe,
        donors_sel=f"({protein_sel}) and (name N NE NH1 NH2 ND1 NE2 OG OG1 OH)",
        hydrogens_sel=f"({protein_sel}) and (name H HN HE HH11 HH12 HH21 HH22 HD1 HE2 HG HG1 HH)",
        acceptors_sel=f"({water_sel}) and name OW OH2 O",
        d_a_cutoff=cutoff_dist,
        d_h_a_angle_cutoff=cutoff_angle,
    )
    # --- H-bonds: water <-> ligand ---
    hb_wl = HydrogenBondAnalysis(
        universe,
        donors_sel=f"({water_sel}) and name OW OH2 O",
        hydrogens_sel=f"({water_sel}) and name HW1 HW2 H1 H2",
        acceptors_sel=f"{ligand_sel}",
        d_a_cutoff=cutoff_dist,
        d_h_a_angle_cutoff=cutoff_angle,
    )
    hb_lw = HydrogenBondAnalysis(
        universe,
        donors_sel=f"{ligand_sel}",
        hydrogens_sel=f"{ligand_sel}",
        acceptors_sel=f"({water_sel}) and name OW OH2 O",
        d_a_cutoff=cutoff_dist,
        d_h_a_angle_cutoff=cutoff_angle,
    )

    try:
        hb_wp.run()
        hb_pw.run()
        hb_wl.run()
        hb_lw.run()
    except Exception as exc:
        warnings.warn(f"H-bond analysis failed ({exc}) – returning empty bridging list.")
        return []

    # Collect per-frame sets of water residue indices bonded to protein / ligand
    def _water_resindices(hb_result, universe, water_col):
        """Extract water resindex from HBA results.  water_col is the column
        index (0=donor, 2=acceptor) that corresponds to the water atom."""
        per_frame = defaultdict(set)
        if hb_result.results.hbonds is None or len(hb_result.results.hbonds) == 0:
            return per_frame
        for row in hb_result.results.hbonds:
            frame = int(row[0])
            atom_idx = int(row[water_col + 1])  # +1 because col-0 is frame
            resindex = universe.atoms[atom_idx].resindex
            per_frame[frame].add(resindex)
        return per_frame

    prot_waters = defaultdict(set)
    for d in [_water_resindices(hb_wp, universe, 0),
              _water_resindices(hb_pw, universe, 2)]:
        for f, s in d.items():
            prot_waters[f] |= s

    lig_waters = defaultdict(set)
    for d in [_water_resindices(hb_wl, universe, 0),
              _water_resindices(hb_lw, universe, 2)]:
        for f, s in d.items():
            lig_waters[f] |= s

    bridging = []
    all_frames = sorted(set(prot_waters) & set(lig_waters))
    for frame in all_frames:
        common = prot_waters[frame] & lig_waters[frame]
        for ri in common:
            res = universe.residues[ri]
            bridging.append({
                "frame": frame,
                "resindex": int(ri),
                "resid": int(res.resid),
                "resname": res.resname,
            })
    return bridging


def write_bridging_csv(bridging, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["frame", "resindex", "resid", "resname"])
        writer.writeheader()
        for row in bridging:
            writer.writerow(row)


# ---------------------------------------------------------------------------
# 5. Summary
# ---------------------------------------------------------------------------

def write_summary(summary, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(trajectory, topology, pocket_residues=None,
                 ligand_resname=None, cutoff=5.0, output_dir="water_report"):
    """Execute the full water-network analysis pipeline."""
    print(f"Loading topology={topology}, trajectory={trajectory}")
    u = mda.Universe(topology, trajectory)
    print(f"  {u.atoms.n_atoms} atoms, {u.trajectory.n_frames} frames")

    pocket_sel = build_pocket_selection(pocket_residues, ligand_resname)
    print(f"Pocket selection: {pocket_sel}")

    # 1. Binding-site waters
    print("Finding binding-site waters ...")
    water_O, per_frame = find_binding_site_waters(u, pocket_sel, cutoff)
    n_unique = len(set(np.concatenate(per_frame))) if per_frame and any(len(p) > 0 for p in per_frame) else 0
    print(f"  Found {n_unique} unique water oxygens near pocket over {len(per_frame)} frames")

    # 2. Occupancy grid
    print("Computing occupancy grid ...")
    grid, origin, n_frames, bsz = compute_occupancy(u, per_frame, bin_size=1.0)
    occ_path = os.path.join(output_dir, "occupancy_map.pdb")
    n_sites = write_occupancy_pdb(grid, origin, n_frames, bsz, occ_path)
    print(f"  Wrote {n_sites} voxel pseudo-atoms -> {occ_path}")

    # 3. Residence time
    print("Computing residence times ...")
    dt = u.trajectory.dt if hasattr(u.trajectory, "dt") and u.trajectory.dt > 0 else 1.0
    res_times = compute_residence_times(per_frame, dt=dt)
    mean_rt = float(np.mean(list(res_times.values()))) if res_times else 0.0
    print(f"  Mean residence time: {mean_rt:.2f} (frame-time units)")

    # 4. Bridging waters
    print("Searching for bridging waters ...")
    bridging = find_bridging_waters(u, pocket_residues, ligand_resname)
    bridge_path = os.path.join(output_dir, "bridging_waters.csv")
    write_bridging_csv(bridging, bridge_path)
    print(f"  {len(bridging)} bridging-water events -> {bridge_path}")

    # 5. Summary
    summary = {
        "trajectory": trajectory,
        "topology": topology,
        "n_frames": n_frames,
        "cutoff_A": cutoff,
        "pocket_selection": pocket_sel,
        "n_unique_binding_site_waters": n_unique,
        "occupancy_grid_shape": list(grid.shape),
        "occupancy_pdb": occ_path,
        "n_occupied_voxels": n_sites,
        "mean_residence_time": round(mean_rt, 3),
        "n_bridging_events": len(bridging),
        "bridging_csv": bridge_path,
    }
    summary_path = os.path.join(output_dir, "summary.json")
    write_summary(summary, summary_path)
    print(f"Summary -> {summary_path}")
    print("Done.")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Water network analysis pipeline for MD trajectories."
    )
    parser.add_argument("trajectory", help="Trajectory file (e.g. traj.xtc)")
    parser.add_argument("topology", help="Topology file (e.g. top.tpr, structure.gro)")
    parser.add_argument("--pocket-residues", default=None,
                        help='Residue range, e.g. "50-80" or "10,20-30"')
    parser.add_argument("--ligand-resname", default=None,
                        help="Residue name of the ligand (e.g. LIG)")
    parser.add_argument("--cutoff", type=float, default=5.0,
                        help="Distance cutoff in Angstrom (default: 5.0)")
    parser.add_argument("--output", default="water_report",
                        help="Output directory (default: water_report)")
    args = parser.parse_args()

    pocket_res = parse_residue_range(args.pocket_residues) if args.pocket_residues else None

    run_pipeline(
        trajectory=args.trajectory,
        topology=args.topology,
        pocket_residues=pocket_res,
        ligand_resname=args.ligand_resname,
        cutoff=args.cutoff,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
