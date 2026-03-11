#!/usr/bin/env python
"""
Tests for water_analysis.py using a synthetic trajectory with explicit water.
"""

import json
import os
import shutil
import tempfile

import numpy as np
import MDAnalysis as mda

import sys
import water_analysis as wa


def _build_synthetic_universe(n_frames=10, n_waters=20, box_size=30.0):
    """Create a minimal Universe with protein-like atoms, a ligand, and waters.

    Layout (all in a 30 A box):
      - 'Protein' backbone: 5 residues (ALA) at roughly x=[5..9], y=z=15
      - 'Ligand' (LIG): 1 residue at x=12, y=z=15
      - Waters (HOH): 20 molecules, some placed near pocket, rest random

    Each water has 3 atoms: O (name O), H1, H2.
    """
    n_protein_res = 5
    n_protein_atoms = n_protein_res * 4  # N, CA, C, O per residue
    n_ligand_atoms = 3
    n_water_atoms = n_waters * 3

    n_atoms = n_protein_atoms + n_ligand_atoms + n_water_atoms

    # --- coordinates template ---
    coords = np.zeros((n_atoms, 3), dtype=np.float32)

    # protein backbone
    for i in range(n_protein_res):
        base = i * 4
        x = 5.0 + i * 1.0
        coords[base]     = [x, 15.0, 15.0]  # N
        coords[base + 1] = [x + 0.3, 15.0, 15.0]  # CA
        coords[base + 2] = [x + 0.6, 15.0, 15.0]  # C
        coords[base + 3] = [x + 0.6, 15.0, 16.2]  # O

    # ligand
    lig_base = n_protein_atoms
    coords[lig_base]     = [12.0, 15.0, 15.0]
    coords[lig_base + 1] = [12.5, 15.0, 15.0]
    coords[lig_base + 2] = [12.0, 15.5, 15.0]

    # waters – first 5 near the pocket (x~10, y~15, z~15), rest scattered
    wat_base = n_protein_atoms + n_ligand_atoms
    rng = np.random.RandomState(42)
    for w in range(n_waters):
        oi = wat_base + w * 3
        if w < 5:
            ox = 10.0 + rng.uniform(-1, 1)
            oy = 15.0 + rng.uniform(-1, 1)
            oz = 15.0 + rng.uniform(-1, 1)
        else:
            ox = rng.uniform(0, box_size)
            oy = rng.uniform(0, box_size)
            oz = rng.uniform(0, box_size)
        coords[oi]     = [ox, oy, oz]        # O
        coords[oi + 1] = [ox + 0.96, oy, oz]  # H1
        coords[oi + 2] = [ox, oy + 0.96, oz]  # H2

    # --- topology arrays ---
    n_residues = n_protein_res + 1 + n_waters
    n_segments = 3  # PROT, LIG, SOL
    resids = []
    resnames = []
    atom_names = []
    atom_resindices = []
    residue_segindices = []

    ri = 0
    # protein
    for i in range(n_protein_res):
        resids.append(i + 50)  # resids 50-54
        resnames.append("ALA")
        residue_segindices.append(0)  # PROT segment
        for aname in ["N", "CA", "C", "O"]:
            atom_names.append(aname)
            atom_resindices.append(ri)
        ri += 1

    # ligand
    resids.append(100)
    resnames.append("LIG")
    residue_segindices.append(1)  # LIG segment
    for aname in ["C1", "C2", "N1"]:
        atom_names.append(aname)
        atom_resindices.append(ri)
    ri += 1

    # waters
    for w in range(n_waters):
        resids.append(200 + w)
        resnames.append("HOH")
        residue_segindices.append(2)  # SOL segment
        for aname in ["O", "H1", "H2"]:
            atom_names.append(aname)
            atom_resindices.append(ri)
        ri += 1

    # Build Universe
    u = mda.Universe.empty(n_atoms, n_residues=n_residues, n_segments=n_segments,
                           atom_resindex=atom_resindices,
                           residue_segindex=residue_segindices,
                           trajectory=True)
    u.add_TopologyAttr("name", atom_names)
    u.add_TopologyAttr("resname", resnames)
    u.add_TopologyAttr("resid", resids)
    u.add_TopologyAttr("segid", ["PROT", "LIG", "SOL"])
    # Need record_types for PDB writing compatibility
    u.add_TopologyAttr("record_type",
                       np.array(["ATOM"] * n_atoms))

    u.atoms.positions = coords
    u.dimensions = [box_size, box_size, box_size, 90, 90, 90]

    # Create a multi-frame in-memory trajectory by varying water positions
    from MDAnalysis.coordinates.memory import MemoryReader
    all_coords = np.zeros((n_frames, n_atoms, 3), dtype=np.float32)
    for f in range(n_frames):
        c = coords.copy()
        # Jitter water positions slightly each frame
        c[wat_base:] += rng.normal(0, 0.3, size=c[wat_base:].shape).astype(np.float32)
        all_coords[f] = c

    dimensions = np.tile([box_size, box_size, box_size, 90, 90, 90],
                         (n_frames, 1)).astype(np.float32)
    u.load_new(all_coords, format=MemoryReader, dimensions=dimensions)

    return u


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_parse_residue_range():
    assert wa.parse_residue_range("50-54") == [50, 51, 52, 53, 54]
    assert wa.parse_residue_range("1,3,5") == [1, 3, 5]
    assert wa.parse_residue_range("10-12,20") == [10, 11, 12, 20]


def test_binding_site_waters():
    u = _build_synthetic_universe(n_frames=5)
    pocket_sel = wa.build_pocket_selection(
        pocket_residues=[50, 51, 52, 53, 54], ligand_resname="LIG"
    )
    water_O, per_frame = wa.find_binding_site_waters(u, pocket_sel, cutoff=5.0)
    assert len(per_frame) == 5
    # At least some waters should be found near pocket
    total = sum(len(pf) for pf in per_frame)
    assert total > 0, "Expected some binding-site waters"


def test_occupancy_and_pdb_output():
    u = _build_synthetic_universe(n_frames=10)
    pocket_sel = wa.build_pocket_selection(
        pocket_residues=[50, 51, 52, 53, 54], ligand_resname="LIG"
    )
    _, per_frame = wa.find_binding_site_waters(u, pocket_sel, cutoff=5.0)
    grid, origin, n_frames, bsz = wa.compute_occupancy(u, per_frame, bin_size=1.0)

    assert grid.sum() > 0, "Grid should have non-zero counts"
    assert n_frames == 10

    tmpdir = tempfile.mkdtemp()
    try:
        pdb_path = os.path.join(tmpdir, "occupancy_map.pdb")
        n_sites = wa.write_occupancy_pdb(grid, origin, n_frames, bsz, pdb_path)
        assert os.path.exists(pdb_path), "occupancy_map.pdb not created"
        assert n_sites > 0
        with open(pdb_path) as fh:
            lines = fh.readlines()
        atom_lines = [l for l in lines if l.startswith("ATOM")]
        assert len(atom_lines) == n_sites
    finally:
        shutil.rmtree(tmpdir)


def test_residence_times():
    # Simulate simple per-frame water indices
    per_frame = [
        np.array([0, 1, 2]),
        np.array([0, 1, 2]),
        np.array([0, 1]),      # water 2 leaves
        np.array([0, 1, 3]),   # water 3 arrives
        np.array([0, 3]),
    ]
    rt = wa.compute_residence_times(per_frame, dt=1.0)
    # Water 0: present all 5 frames -> residence 5
    assert rt[0] == 5.0
    # Water 2: present frames 0-1 (leaves at frame 2) -> residence 2
    assert rt[2] == 2.0
    # Water 3: present frames 3-4 -> residence 2
    assert rt[3] == 2.0


def test_full_pipeline_output():
    """Integration test: run the full pipeline on synthetic data and check
    that all output files are created."""
    u = _build_synthetic_universe(n_frames=5, n_waters=15)

    # Write a temporary topology + trajectory
    tmpdir = tempfile.mkdtemp()
    try:
        gro_path = os.path.join(tmpdir, "system.gro")
        xtc_path = os.path.join(tmpdir, "traj.xtc")
        out_dir  = os.path.join(tmpdir, "water_report")

        # Write GRO topology (single frame)
        u.atoms.write(gro_path)
        # Write XTC trajectory
        with mda.Writer(xtc_path, n_atoms=u.atoms.n_atoms) as W:
            for ts in u.trajectory:
                W.write(u.atoms)

        summary = wa.run_pipeline(
            trajectory=xtc_path,
            topology=gro_path,
            pocket_residues=[50, 51, 52, 53, 54],
            ligand_resname="LIG",
            cutoff=5.0,
            output_dir=out_dir,
        )

        # Check files exist
        assert os.path.isfile(os.path.join(out_dir, "occupancy_map.pdb"))
        assert os.path.isfile(os.path.join(out_dir, "bridging_waters.csv"))
        assert os.path.isfile(os.path.join(out_dir, "summary.json"))

        # Check summary content
        with open(os.path.join(out_dir, "summary.json")) as fh:
            s = json.load(fh)
        assert s["n_frames"] == 5
        assert s["n_occupied_voxels"] > 0

    finally:
        shutil.rmtree(tmpdir)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    passed = 0
    failed = 0
    tests = [
        test_parse_residue_range,
        test_binding_site_waters,
        test_occupancy_and_pdb_output,
        test_residence_times,
        test_full_pipeline_output,
    ]
    for t in tests:
        name = t.__name__
        try:
            t()
            print(f"  PASS  {name}")
            passed += 1
        except Exception as exc:
            print(f"  FAIL  {name}: {exc}")
            import traceback; traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed out of {len(tests)} tests")
    if failed:
        sys.exit(1)
