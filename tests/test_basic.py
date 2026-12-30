"""Basic tests for openconf."""

import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms


def test_prepare_molecule():
    """Test molecule preparation."""
    from openconf import prepare_molecule

    mol = Chem.MolFromSmiles("CCO")
    mol = prepare_molecule(mol)

    # Should have hydrogens
    assert mol.GetNumAtoms() > 3


def test_build_rotor_model():
    """Test rotor model building."""
    from openconf import build_rotor_model, prepare_molecule

    # Ethane - 1 rotatable bond
    mol = Chem.MolFromSmiles("CC")
    mol = prepare_molecule(mol)
    rotor_model = build_rotor_model(mol)

    # Ethane has 0 rotatable bonds by typical definition (terminal)
    # But let's just check it runs
    assert rotor_model.mol is not None

    # Butane - should have rotatable bonds
    mol = Chem.MolFromSmiles("CCCC")
    mol = prepare_molecule(mol)
    rotor_model = build_rotor_model(mol)
    assert rotor_model.n_rotatable >= 1


def test_torsion_library():
    """Test torsion library."""
    from openconf import TorsionLibrary
    from openconf.torsionlib import get_default_torsion_library
    from openconf.tuning import get_default_move_probs

    lib = TorsionLibrary()
    assert len(lib) > 0

    # Check that patterns compile
    for pattern, _rule, _pos1, _pos2, _pos3, _pos4 in lib._compiled:
        assert pattern is not None

    assert get_default_torsion_library() is get_default_torsion_library()
    assert get_default_move_probs() is not get_default_move_probs()


def test_minimizer():
    """Test RDKit minimizer."""
    from rdkit.Chem import AllChem

    from openconf import RDKitMMFFMinimizer, prepare_molecule

    mol = Chem.MolFromSmiles("CCO")
    mol = prepare_molecule(mol)
    AllChem.EmbedMolecule(mol)

    minimizer = RDKitMMFFMinimizer()
    minimizer.prepare(mol)
    energy = minimizer.minimize(mol, 0)

    assert isinstance(energy, float)
    assert energy < 1e6  # Should be a reasonable value


def test_generate_conformers_simple():
    """Test basic conformer generation."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(
        max_out=10,
        n_seeds=5,
        n_steps=20,
        pool_max=50,
    )

    ensemble = generate_conformers("CCO", config=config)

    assert ensemble.n_conformers > 0
    assert ensemble.n_conformers <= 10
    assert len(ensemble.energies) == ensemble.n_conformers


def test_generate_conformers_accepts_custom_torsion_library():
    """Generation accepts a caller-supplied torsion library."""
    from openconf import ConformerConfig, TorsionLibrary, generate_conformers

    config = ConformerConfig(
        max_out=5,
        n_seeds=3,
        n_steps=10,
        pool_max=20,
        random_seed=0,
    )

    ensemble = generate_conformers("CCCC", config=config, torsion_library=TorsionLibrary())

    assert ensemble.n_conformers > 0


@pytest.mark.parametrize(
    ("smiles", "n_steps", "expected_steps"),
    [("C", 40, 0), ("CCCC", 40, 32), ("CCCC", 3, 3), ("CCCC", 0, 0), ("CCCCCC", 37, 37), ("C1CCCCC1", 40, 40)],
)
def test_hybrid_move_budget(smiles: str, n_steps: int, expected_steps: int) -> None:
    """Limit acyclic low-flexibility searches and honor smaller caller budgets."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(max_out=5, n_seeds=3, n_steps=n_steps, random_seed=42, collect_stats=True)
    ensemble = generate_conformers(smiles, config=config)

    assert ensemble.n_conformers > 0
    assert ensemble.generation_stats["n_steps_executed"] == expected_steps


@pytest.mark.parametrize(
    ("smiles", "dihedral", "random_seed"),
    [("O=C([O-])C(=O)O", (1, 3, 5, 6), 42), ("OC(=O)C([O-])=O", (3, 1, 0, 6), 10256)],
)
def test_hybrid_search_samples_both_hydrogen_oxalate_rotamers(
    smiles: str, dihedral: tuple[int, int, int, int], random_seed: int
) -> None:
    """Find both OH orientations with ordinary torsion moves for either atom ordering."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(random_seed=random_seed, use_heavy_atoms_only=False, collect_stats=True, num_threads=1)
    ensemble = generate_conformers(smiles, config=config)

    angles = sorted(
        abs(rdMolTransforms.GetDihedralDeg(ensemble.mol.GetConformer(conf_id), *dihedral))
        for conf_id in ensemble.conf_ids
    )
    assert angles == pytest.approx([0, 180], abs=1)
    assert ensemble.generation_stats["n_steps_executed"] == 32


def test_runtime_tuning_policy_helpers():
    """Move scheduling and clash policy helpers preserve current defaults."""
    from openconf.tuning import is_clash_exempt_move, resolve_forced_move, resolve_move_probabilities

    probs = {
        "single_rotor": 0.3,
        "multi_rotor": 0.2,
        "global_shake": 0.1,
        "ring_flip": 0.15,
        "crankshaft": 0.25,
    }

    constrained = resolve_move_probabilities(
        probs,
        constrained=True,
        has_ring_flips=False,
        has_crankshaft=False,
    )
    assert "global_shake" not in constrained
    assert "ring_flip" not in constrained
    assert "crankshaft" not in constrained
    assert constrained["single_rotor"] == pytest.approx(0.8)

    assert resolve_forced_move(20, 20, constrained=False) == "global_shake"
    assert resolve_forced_move(20, 20, constrained=True) is None

    assert is_clash_exempt_move("ring_flip") is True
    assert is_clash_exempt_move("crankshaft") is True
    assert is_clash_exempt_move("single_rotor") is False


def test_runtime_tuning_keeps_tm_moves_without_rotors():
    """TM ligand moves can receive budget when no torsion rotors are available."""
    from openconf.tuning import resolve_move_probabilities

    resolved = resolve_move_probabilities(
        {"single_rotor": 0.5, "tm_ligand_rotate": 0.5},
        constrained=True,
        has_ring_flips=False,
        has_crankshaft=False,
        has_tm_moves=True,
        has_rotors=False,
    )

    positive = {move_type: prob for move_type, prob in resolved.items() if prob > 0.0}
    assert positive == {"tm_ligand_rotate": pytest.approx(1.0)}


def test_runtime_tuning_falls_back_from_unavailable_tm_moves():
    """Unavailable TM-specialized moves fall back to simpler metal-ligand moves."""
    from openconf.tuning import resolve_move_probabilities

    resolved = resolve_move_probabilities(
        {"tm_haptic_rotate": 0.3, "tm_ligand_rotate": 0.7},
        constrained=True,
        has_ring_flips=False,
        has_crankshaft=False,
        has_tm_moves=True,
        has_tm_haptic=False,
    )

    positive = {move_type: prob for move_type, prob in resolved.items() if prob > 0.0}
    assert positive == {"tm_ligand_rotate": pytest.approx(1.0)}


def test_transition_metal_preset_config_values():
    """Transition-metal preset enables TM-specific exploration knobs."""
    from openconf.config import preset_config

    config = preset_config("transition_metal")

    assert config.use_low_mode_following is True
    assert config.parent_strategy == "uniform"
    assert config.do_final_refine is False
    assert config.minimize_batch_size == 1
    assert config.dedupe_rmsd_threshold == pytest.approx(0.25)
    assert config.tm_seed_move_attempts == 2
    assert config.final_select == "diverse"
    assert config.move_probs["tm_ligand_rotate"] == pytest.approx(0.25)
    assert config.move_probs["tm_haptic_rotate"] == pytest.approx(0.1)


def test_auto_transition_metal_sampling_adds_tm_budget_for_metal_inputs():
    """Metal inputs receive automatic TM move budget unless already configured."""
    from openconf import ConformerConfig
    from openconf.api import _with_auto_transition_metal_sampling

    config = ConformerConfig(move_probs={"single_rotor": 1.0}, tm_seed_move_attempts=0)
    resolved = _with_auto_transition_metal_sampling(config, has_metal=True, has_metal_input=True)

    assert resolved is not config
    assert resolved.move_probs["single_rotor"] == pytest.approx(0.65)
    assert resolved.move_probs["tm_ligand_rotate"] == pytest.approx(0.2625)
    assert resolved.move_probs["tm_haptic_rotate"] == pytest.approx(0.0875)
    assert sum(resolved.move_probs.values()) == pytest.approx(1.0)
    assert resolved.tm_seed_move_attempts == 2
    assert config.move_probs == {"single_rotor": 1.0}
    assert config.tm_seed_move_attempts == 0


def test_auto_transition_metal_sampling_respects_opt_out_and_existing_tm_budget():
    """Automatic TM move overlay preserves explicit user choices."""
    from openconf import ConformerConfig
    from openconf.api import _with_auto_transition_metal_sampling

    opt_out = ConformerConfig(
        move_probs={"single_rotor": 1.0},
        auto_transition_metal_moves=False,
    )
    assert _with_auto_transition_metal_sampling(opt_out, has_metal=True, has_metal_input=True) is opt_out

    existing_tm = ConformerConfig(move_probs={"single_rotor": 0.5, "tm_ligand_rotate": 0.5})
    assert _with_auto_transition_metal_sampling(existing_tm, has_metal=True, has_metal_input=True) is existing_tm
    assert _with_auto_transition_metal_sampling(existing_tm, has_metal=False, has_metal_input=False) is existing_tm


def test_generate_candidate_uses_operator_table_and_clash_checker(monkeypatch):
    """Candidate generation dispatches through the operator table and clash helper."""
    from rdkit.Chem import AllChem

    from openconf.config import ConformerConfig
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.pool import ConformerPool
    from openconf.propose.hybrid import HybridProposer
    from openconf.torsionlib import TorsionLibrary

    mol = prepare_molecule(Chem.MolFromSmiles("CCCC"))
    AllChem.EmbedMolecule(mol, randomSeed=0)
    rm = build_rotor_model(mol)
    config = ConformerConfig(max_out=5, pool_max=10, random_seed=0)
    proposer = HybridProposer(mol, rm, TorsionLibrary(), config)
    pool = ConformerPool(mol, config)
    pool.insert(mol.GetConformers()[0].GetId(), 0.0, source="seed")

    calls: list[tuple[str, int | str | bool]] = []

    monkeypatch.setattr(proposer, "_select_move_type", lambda step: "single_rotor")
    proposer._move_operators["single_rotor"] = lambda conf_id: calls.append(("operator", conf_id))

    def fake_has_clash(
        conf_id: int,
        move_type: str,
        skip_check: bool = False,
    ) -> bool:
        calls.extend(
            [
                ("move_type", move_type),
                ("skip_check", skip_check),
                ("clash_conf_id", conf_id),
            ]
        )
        return True

    monkeypatch.setattr(proposer._clash_checker, "has_clash", fake_has_clash)

    result = proposer._generate_candidate(pool, 0)

    assert result is None
    assert any(kind == "operator" for kind, _ in calls)
    assert ("move_type", "single_rotor") in calls
    assert ("skip_check", False) in calls


def test_generate_candidate_uses_torsion_multitry(monkeypatch):
    """Torsion candidate generation keeps best clash-scored trial."""
    from rdkit.Chem import AllChem

    from openconf.config import ConformerConfig
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.pool import ConformerPool
    from openconf.propose.hybrid import HybridProposer
    from openconf.propose.stats import new_generation_stats
    from openconf.torsionlib import TorsionLibrary

    mol = prepare_molecule(Chem.MolFromSmiles("CCCC"))
    AllChem.EmbedMolecule(mol, randomSeed=0)
    rm = build_rotor_model(mol)
    config = ConformerConfig(max_out=5, pool_max=10, random_seed=0, torsion_multitry_attempts=3)
    stats = new_generation_stats()
    proposer = HybridProposer(mol, rm, TorsionLibrary(), config, stats=stats)
    pool = ConformerPool(mol, config)
    pool.insert(mol.GetConformers()[0].GetId(), 0.0, source="seed")

    scores = iter([5.0, 2.0, 0.0])
    monkeypatch.setattr(proposer, "_select_move_type", lambda step: "single_rotor")
    proposer._move_operators["single_rotor"] = lambda conf_id: None
    monkeypatch.setattr(proposer._clash_checker, "clash_score", lambda conf_id: next(scores))
    monkeypatch.setattr(proposer._clash_checker, "has_clash", lambda conf_id, move_type, skip_check=False: False)

    result = proposer._generate_candidate(pool, 0)

    assert result is not None
    assert stats["n_torsion_multitry_trials"] == 3


def test_generate_conformers_butylbenzene():
    """Test conformer generation for a larger molecule."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(
        max_out=20,
        n_seeds=10,
        n_steps=50,
        pool_max=100,
    )

    # Butylbenzene - a typical druglike fragment
    ensemble = generate_conformers("CCCCc1ccccc1", config=config)

    assert ensemble.n_conformers > 0
    assert ensemble.n_conformers <= 20


def test_sdf_io(tmp_path):
    """Test SDF writing."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(
        max_out=5,
        n_seeds=3,
        n_steps=10,
        pool_max=20,
    )

    ensemble = generate_conformers("CCO", config=config)

    output_file = tmp_path / "test.sdf"
    ensemble.to_sdf(str(output_file))

    assert output_file.exists()

    # Read back
    supplier = Chem.SDMolSupplier(str(output_file))
    count = sum(1 for mol in supplier if mol is not None)

    assert count == ensemble.n_conformers


def test_sdf_roundtrip_preserves_metadata(tmp_path):
    """ConformerEnsemble.from_sdf recovers energies, source, and custom tags."""
    from openconf import ConformerConfig, ConformerEnsemble, generate_conformers

    config = ConformerConfig(max_out=3, n_seeds=3, n_steps=10, pool_max=20, random_seed=1)
    ensemble = generate_conformers("CCCC", config=config)

    # Attach a custom tag so we can verify round-trip fidelity.
    for i, record in enumerate(ensemble.records):
        record.tags["rank"] = str(i)

    out = tmp_path / "rt.sdf"
    ensemble.to_sdf(str(out))
    loaded = ConformerEnsemble.from_sdf(str(out))

    assert loaded.n_conformers == ensemble.n_conformers
    for orig, back in zip(ensemble.records, loaded.records, strict=True):
        orig_energy = orig.energy_kcal if orig.energy_kcal is not None else 0.0
        back_energy = back.energy_kcal if back.energy_kcal is not None else 0.0
        assert abs(orig_energy - back_energy) < 1e-3
        assert back.source == orig.source
        assert back.tags.get("rank") == orig.tags["rank"]


def test_boltzmann_weights_sum_to_one():
    """Boltzmann weights normalize to 1 and favor the lowest-energy conformer."""
    import numpy as np

    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(max_out=5, n_seeds=3, n_steps=20, pool_max=30, random_seed=7)
    ensemble = generate_conformers("CCCCC", config=config)

    weights = ensemble.boltzmann_weights()
    assert weights.shape == (ensemble.n_conformers,)
    assert abs(weights.sum() - 1.0) < 1e-9

    # Lowest-energy conformer should have the largest weight.
    min_idx = int(np.argmin(ensemble.energies))
    assert int(np.argmax(weights)) == min_idx

    # Higher temperature should flatten the distribution (max weight decreases).
    hot = ensemble.boltzmann_weights(temperature=1000.0)
    assert hot.max() <= weights.max() + 1e-9


def test_boltzmann_weights_reject_non_positive_temperature():
    """Boltzmann weights require a positive temperature."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(max_out=5, n_seeds=3, n_steps=20, pool_max=30, random_seed=7)
    ensemble = generate_conformers("CCCCC", config=config)

    with pytest.raises(ValueError, match="temperature"):
        ensemble.boltzmann_weights(temperature=0.0)


def test_rmsd_to_and_pairwise():
    """rmsd_to and pairwise_rmsd are consistent and non-negative."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(max_out=4, n_seeds=3, n_steps=20, pool_max=30, random_seed=3)
    ensemble = generate_conformers("CCCCc1ccccc1", config=config)

    if ensemble.n_conformers < 2:
        pytest.skip("Need at least 2 conformers for RMSD checks")

    rmsds = ensemble.rmsd_to(ref_idx=0)
    assert len(rmsds) == ensemble.n_conformers
    assert rmsds[0] == 0.0
    assert all(r >= 0.0 for r in rmsds)

    matrix = ensemble.pairwise_rmsd()
    n = ensemble.n_conformers
    assert matrix.shape == (n, n)
    # Symmetric, zero diagonal.
    assert (matrix.diagonal() == 0).all()
    assert ((matrix - matrix.T) == 0).all()
    # Row 0 of the matrix should match rmsd_to(ref_idx=0).
    for i, r in enumerate(rmsds):
        assert abs(matrix[0, i] - r) < 1e-6


def test_zero_energy_is_preserved():
    """Zero-valued energies are not treated as missing data."""
    from openconf import ConformerConfig, ConformerEnsemble
    from openconf.pool import ConformerPool, ConformerRecord

    ensemble = ConformerEnsemble(
        mol=Chem.AddHs(Chem.MolFromSmiles("CC")),
        records=[
            ConformerRecord(conf_id=0, energy_kcal=0.0),
            ConformerRecord(conf_id=1, energy_kcal=1.5),
        ],
    )
    assert ensemble.energies == [0.0, 1.5]

    pool = ConformerPool(mol=Chem.AddHs(Chem.MolFromSmiles("CCCC")), config=ConformerConfig(max_out=1, pool_max=2))
    pool.records = {
        0: ConformerRecord(conf_id=0, energy_kcal=0.0),
        1: ConformerRecord(conf_id=1, energy_kcal=1.5),
    }
    assert pool.energies == [0.0, 1.5]
    assert pool.get_parent(strategy="best") == 0


def test_pool_overflow_preserves_protected_conformer():
    """Pool eviction should not remove protected input conformers."""
    from openconf import ConformerConfig
    from openconf.pool import ConformerPool

    mol = Chem.AddHs(Chem.MolFromSmiles("CC"))
    for _ in range(3):
        mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)

    pool = ConformerPool(mol=mol, config=ConformerConfig(max_out=1, pool_max=2, energy_window_kcal=20.0))
    assert pool.insert(0, 10.0, source="seed", tags={"protected": True})
    assert pool.insert(1, 1.0, source="seed")
    assert pool.insert(2, 0.5, source="hybrid")

    assert 0 in pool.records
    assert 1 not in pool.records
    assert 2 in pool.records


def test_diverse_final_selection_preserves_protected_seed():
    """Diverse final selection should work with protected conformers."""
    from pathlib import Path

    from openconf import ConformerConfig
    from openconf.io import read_xyz
    from openconf.pool import ConformerPool

    mol = read_xyz(Path(__file__).resolve().parent / "data" / "ru_pcymene_aqua.xyz")
    base_conf = mol.GetConformer(0)
    for offset in (0.15, -0.15):
        conf = Chem.Conformer(base_conf)
        pos = conf.GetAtomPosition(0)
        conf.SetAtomPosition(0, (pos.x + offset, pos.y, pos.z))
        mol.AddConformer(conf, assignId=True)

    config = ConformerConfig(max_out=2, pool_max=3, final_select="diverse")
    pool = ConformerPool(mol=mol, config=config)
    assert pool.insert(0, 10.0, source="seed", tags={"protected": True})
    assert pool.insert(1, 1.0, source="hybrid")
    assert pool.insert(2, 2.0, source="hybrid")

    selected = pool.select_final()

    assert len(selected) == 2
    assert selected[0] == 0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_out": 0}, "max_out"),
        ({"pool_max": 4, "max_out": 5}, "pool_max"),
        ({"parent_softmax_temperature_kcal": 0.0}, "parent_softmax_temperature_kcal"),
        ({"move_probs": {}}, "move_probs"),
        ({"move_probs": {"unknown": 1.0}}, "unsupported move types"),
        ({"dedupe_rmsd_threshold": 0.0}, "dedupe_rmsd_threshold"),
        ({"dedupe_rmsd_threshold": float("nan")}, "dedupe_rmsd_threshold"),
        ({"dedupe_max_atom_deviation": 0.0}, "dedupe_max_atom_deviation"),
        ({"seed_prune_rms_thresh": -0.5}, "seed_prune_rms_thresh"),
        ({"seed_minimization_iters": -1}, "seed_minimization_iters"),
    ],
)
def test_config_validation_rejects_invalid_values(kwargs, match):
    """ConformerConfig rejects invalid runtime values."""
    from openconf import ConformerConfig

    with pytest.raises(ValueError, match=match):
        ConformerConfig(**kwargs)


def test_collect_stats_populates_generation_stats():
    """Enabling stats collection records benchmark timings and counters."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(max_out=5, n_seeds=3, n_steps=20, pool_max=30, random_seed=5, collect_stats=True)
    ensemble = generate_conformers("CCCC", config=config)

    assert ensemble.generation_stats
    assert float(ensemble.generation_stats["total_time_s"]) >= 0.0
    assert float(ensemble.generation_stats["seed_time_s"]) >= 0.0
    assert float(ensemble.generation_stats["parent_selection_time_s"]) >= 0.0
    assert float(ensemble.generation_stats["move_selection_time_s"]) >= 0.0
    assert float(ensemble.generation_stats["move_apply_time_s"]) >= 0.0
    assert float(ensemble.generation_stats["clash_check_time_s"]) >= 0.0
    assert float(ensemble.generation_stats["batch_staging_time_s"]) >= 0.0
    assert float(ensemble.generation_stats["batch_commit_time_s"]) >= 0.0
    assert int(ensemble.generation_stats["n_seed_conformers"]) >= 1
    assert int(ensemble.generation_stats["n_steps_executed"]) >= 0


def test_hybrid_collect_stats_populates_proposal_breakdown():
    """Flexible molecules record nonzero proposal-stage timing components."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(
        max_out=5,
        n_seeds=4,
        n_steps=20,
        pool_max=30,
        random_seed=5,
        collect_stats=True,
        move_probs={"single_rotor": 1.0},
    )
    ensemble = generate_conformers("CCCCc1ccccc1", config=config)

    assert float(ensemble.generation_stats["proposal_stage_time_s"]) > 0.0
    assert float(ensemble.generation_stats["parent_selection_time_s"]) > 0.0
    assert float(ensemble.generation_stats["move_selection_time_s"]) > 0.0
    assert float(ensemble.generation_stats["move_apply_time_s"]) > 0.0
    assert float(ensemble.generation_stats["clash_check_time_s"]) > 0.0
    assert float(ensemble.generation_stats["batch_staging_time_s"]) >= 0.0
    assert float(ensemble.generation_stats["batch_commit_time_s"]) >= 0.0
    assert int(ensemble.generation_stats["n_steps_executed"]) > 0
    assert int(ensemble.generation_stats["move_selected_single_rotor"]) > 0
    assert int(ensemble.generation_stats["move_clash_passed_single_rotor"]) > 0
    assert int(ensemble.generation_stats["move_pool_accepted_single_rotor"]) > 0


def test_large_flexible_defaults_are_topology_tuned():
    """Large flexible molecules use tuned default-equivalent runtime settings."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(max_out=5, n_steps=20, pool_max=30, random_seed=5, collect_stats=True)
    ensemble = generate_conformers("CCCCCCCCCCCCCCCC", config=config)

    assert int(ensemble.generation_stats["topology_tuned_defaults_applied"]) == 1
    assert int(ensemble.generation_stats["effective_seed_n_per_rotor"]) == 2
    assert float(ensemble.generation_stats["effective_seed_prune_rms_thresh"]) == 1.75
    assert int(ensemble.generation_stats["effective_seed_minimization_iters"]) == 10
    assert float(ensemble.generation_stats["effective_seed_budget_scale"]) == 0.5
    assert int(ensemble.generation_stats["effective_seed_budget_floor"]) == 12
    assert int(ensemble.generation_stats["requested_n_seeds"]) < int(
        ensemble.generation_stats["seed_plan_base_n_seeds"]
    )
    assert int(ensemble.generation_stats["effective_dedupe_period"]) == 100
    assert int(ensemble.generation_stats["effective_minimize_batch_size"]) == 16


def test_macrocycles_do_not_use_large_flexible_tuning():
    """Macrocycles keep the default scheduling knobs."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(max_out=5, n_steps=20, pool_max=30, random_seed=5, collect_stats=True)
    ensemble = generate_conformers("C1CCCCCCCCCCC1", config=config)

    assert int(ensemble.generation_stats["topology_tuned_defaults_applied"]) == 0
    assert int(ensemble.generation_stats["effective_seed_n_per_rotor"]) == 3
    assert float(ensemble.generation_stats["effective_seed_prune_rms_thresh"]) == -1.0
    assert int(ensemble.generation_stats["effective_seed_minimization_iters"]) == 10
    assert float(ensemble.generation_stats["effective_seed_budget_scale"]) == 1.0
    assert int(ensemble.generation_stats["effective_seed_budget_floor"]) == 20
    assert int(ensemble.generation_stats["effective_dedupe_period"]) == 50
    assert int(ensemble.generation_stats["effective_minimize_batch_size"]) == 8


def test_large_flexible_tuning_respects_overrides_and_opt_out():
    """Explicit overrides and opt-out disable the topology tuning path."""
    from openconf import ConformerConfig, generate_conformers

    overridden = ConformerConfig(
        max_out=5,
        n_steps=20,
        pool_max=30,
        random_seed=5,
        collect_stats=True,
        seed_n_per_rotor=5,
        seed_minimization_iters=5,
        dedupe_period=25,
        minimize_batch_size=4,
        topology_aware_seed_pruning=False,
        topology_aware_seed_budget=False,
    )
    overridden_ensemble = generate_conformers("CCCCCCCCCCCCCCCC", config=overridden)
    assert int(overridden_ensemble.generation_stats["topology_tuned_defaults_applied"]) == 0
    assert int(overridden_ensemble.generation_stats["effective_seed_n_per_rotor"]) == 5
    assert float(overridden_ensemble.generation_stats["effective_seed_prune_rms_thresh"]) == 1.0
    assert int(overridden_ensemble.generation_stats["effective_seed_minimization_iters"]) == 5
    assert float(overridden_ensemble.generation_stats["effective_seed_budget_scale"]) == 1.0
    assert int(overridden_ensemble.generation_stats["effective_seed_budget_floor"]) == 20
    assert int(overridden_ensemble.generation_stats["effective_dedupe_period"]) == 25
    assert int(overridden_ensemble.generation_stats["effective_minimize_batch_size"]) == 4

    opt_out = ConformerConfig(
        max_out=5,
        n_steps=20,
        pool_max=30,
        random_seed=5,
        collect_stats=True,
        auto_tune_large_flexible=False,
    )
    opt_out_ensemble = generate_conformers("CCCCCCCCCCCCCCCC", config=opt_out)
    assert int(opt_out_ensemble.generation_stats["topology_tuned_defaults_applied"]) == 0
    assert int(opt_out_ensemble.generation_stats["effective_seed_n_per_rotor"]) == 3
    assert float(opt_out_ensemble.generation_stats["effective_seed_prune_rms_thresh"]) == 1.0
    assert int(opt_out_ensemble.generation_stats["effective_seed_minimization_iters"]) == 10
    assert float(opt_out_ensemble.generation_stats["effective_seed_budget_scale"]) == 1.0
    assert int(opt_out_ensemble.generation_stats["effective_seed_budget_floor"]) == 20
    assert int(opt_out_ensemble.generation_stats["effective_dedupe_period"]) == 50
    assert int(opt_out_ensemble.generation_stats["effective_minimize_batch_size"]) == 8


def test_seed_experiment_knobs_are_reflected_in_stats():
    """Seed experiment overrides are reflected in the collected stats."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(
        max_out=5,
        n_steps=20,
        pool_max=30,
        random_seed=5,
        collect_stats=True,
        topology_aware_seed_pruning=True,
        topology_aware_seed_budget=True,
        seed_minimization_iters=5,
    )
    ensemble = generate_conformers("CCCCCCCCCCCCCCCC", config=config)

    assert float(ensemble.generation_stats["effective_seed_prune_rms_thresh"]) > 1.0
    assert int(ensemble.generation_stats["effective_seed_minimization_iters"]) == 5
    assert float(ensemble.generation_stats["effective_seed_budget_scale"]) < 1.0


def test_xyz_io(tmp_path):
    """Test XYZ writing."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(
        max_out=5,
        n_seeds=3,
        n_steps=10,
        pool_max=20,
    )

    ensemble = generate_conformers("CCO", config=config)

    output_file = tmp_path / "test.xyz"
    ensemble.to_xyz(str(output_file))

    assert output_file.exists()

    # Check content
    content = output_file.read_text()
    assert "conf_" in content


def test_reproducibility():
    """Test that random seed makes generation reproducible."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(
        max_out=10,
        n_seeds=5,
        n_steps=20,
        pool_max=50,
        random_seed=42,
    )

    ensemble1 = generate_conformers("CCCC", config=config)
    ensemble2 = generate_conformers("CCCC", config=config)

    # Should have same number of conformers
    assert ensemble1.n_conformers == ensemble2.n_conformers

    # Energies should match
    for e1, e2 in zip(ensemble1.energies, ensemble2.energies, strict=True):
        assert abs(e1 - e2) < 0.01


def test_rmsd_dedupe():
    """Test that Cartesian RMSD deduplication works."""
    from rdkit.Chem import AllChem

    from openconf.dedupe import rmsd_dedupe

    mol = Chem.MolFromSmiles("CCCC")
    mol = Chem.AddHs(mol)

    AllChem.EmbedMultipleConfs(mol, numConfs=50)
    for cid in range(mol.GetNumConformers()):
        AllChem.MMFFOptimizeMolecule(mol, confId=cid)

    conf_ids = [c.GetId() for c in mol.GetConformers()]
    keep_ids = rmsd_dedupe(mol, conf_ids)

    assert len(keep_ids) > 0
    assert len(keep_ids) < len(conf_ids)


# ---------------------------------------------------------------------------
# Torsion library
# ---------------------------------------------------------------------------


def test_torsion_library_loads_from_json():
    """Default library loads 365 CrystalFF rules from the bundled JSON."""
    from openconf import TorsionLibrary

    lib = TorsionLibrary()
    assert len(lib) == 365
    assert len(lib._compiled) == 365


def test_torsion_library_amide_preference():
    """Amide C-N bond should prefer planar conformation (0°), not staggered."""
    from rdkit.Chem import AllChem

    from openconf import TorsionLibrary
    from openconf.perceive import build_rotor_model, prepare_molecule

    lib = TorsionLibrary()
    mol = prepare_molecule(Chem.MolFromSmiles("CC(=O)NC"))
    AllChem.EmbedMolecule(mol, randomSeed=0)
    rm = build_rotor_model(mol)

    # Find the C-N rotor (amide bond)
    for rotor in rm.rotors:
        syms = [mol.GetAtomWithIdx(i).GetSymbol() for i in rotor.atom_idxs]
        if set(syms) == {"C", "N"}:
            angles, _ = lib.get_preferred_angles(mol, rotor.dihedral_atoms)
            # Should be planar (0° or 180°), not three staggered conformations
            assert angles != [60.0, 180.0, 300.0], "Amide should not fall back to generic staggered angles"
            assert any(abs(a) < 5 or abs(a - 180) < 5 for a in angles), f"Expected planar preference, got {angles}"
            return

    pytest.skip("No C-N rotor found in test molecule")


def _find_carbonyl_rotor_index(mol, rotor_model, hetero_symbol):
    """Find a rotor between a carbonyl carbon and a heteroatom (O ester or N amide)."""
    for idx, rotor in enumerate(rotor_model.rotors):
        a, b = (mol.GetAtomWithIdx(i) for i in rotor.atom_idxs)
        if {a.GetSymbol(), b.GetSymbol()} != {"C", hetero_symbol}:
            continue
        c_atom = a if a.GetSymbol() == "C" else b
        if any(
            nb.GetSymbol() == "O"
            and mol.GetBondBetweenAtoms(c_atom.GetIdx(), nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
            for nb in c_atom.GetNeighbors()
        ):
            return idx
    return None


def test_torsion_library_applies_angles_to_mapped_dihedral(monkeypatch):
    """Torsion moves set the SMARTS-mapped dihedral, not arbitrary rotor neighbors."""
    from rdkit.Chem import AllChem

    from openconf import ConformerConfig, TorsionLibrary
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose import moves
    from openconf.propose.moves import MoveExecutor

    mol = prepare_molecule(Chem.MolFromSmiles("CC(=O)OC"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    rm = build_rotor_model(mol)
    lib = TorsionLibrary()

    ester_idx = _find_carbonyl_rotor_index(mol, rm, "O")
    assert ester_idx is not None
    rotor = rm.rotors[ester_idx]
    rule = lib.match_rotor(mol, rotor.dihedral_atoms)
    assert rule is not None

    # Derive the SMARTS-mapped dihedral for this rotor.
    pattern = Chem.MolFromSmarts(rule.smarts)
    positions = {}
    for i in range(pattern.GetNumAtoms()):
        m = pattern.GetAtomWithIdx(i).GetAtomMapNum()
        if m in (1, 2, 3, 4):
            positions[m] = i
    central = (rotor.dihedral_atoms[1], rotor.dihedral_atoms[2])
    mapped = None
    for match in mol.GetSubstructMatches(pattern):
        mc = (match[positions[2]], match[positions[3]])
        if mc == central:
            mapped = (match[positions[1]], match[positions[2]], match[positions[3]], match[positions[4]])
            break
        if mc == central[::-1]:
            mapped = (match[positions[4]], match[positions[3]], match[positions[2]], match[positions[1]])
            break
    assert mapped is not None
    assert mapped != rotor.dihedral_atoms
    assert mapped != rotor.dihedral_atoms[::-1]

    executor = MoveExecutor(mol, rm, lib, ConformerConfig(random_seed=0))
    monkeypatch.setattr(moves.random, "randrange", lambda _n: ester_idx)
    monkeypatch.setattr(executor, "sample_angle", lambda _idx: 0.0)
    executor.apply_single_rotor_move(0)

    actual = rdMolTransforms.GetDihedralDeg(mol.GetConformer(0), *mapped)
    assert abs(actual) < 1e-3, f"expected mapped dihedral 0°, got {actual:.2f}°"


def test_torsion_library_symmetric_rotor_unchanged(monkeypatch):
    """A symmetric C-C rotor (butane) keeps using the standard dihedral path."""
    from rdkit.Chem import AllChem

    from openconf import ConformerConfig, TorsionLibrary
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose import moves
    from openconf.propose.moves import MoveExecutor

    mol = prepare_molecule(Chem.MolFromSmiles("CCCC"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    rm = build_rotor_model(mol)
    lib = TorsionLibrary()

    def heavy_degree(idx: int) -> int:
        return sum(nb.GetAtomicNum() > 1 for nb in mol.GetAtomWithIdx(idx).GetNeighbors())

    rotor_idx = next(i for i, rotor in enumerate(rm.rotors) if all(heavy_degree(a) >= 2 for a in rotor.atom_idxs))
    rotor = rm.rotors[rotor_idx]
    angles, _weights, mapped = lib.get_preferred_angles_for_rotor(mol, rotor.dihedral_atoms)
    assert angles == [60.0, 180.0, 300.0]
    assert mapped in (rotor.dihedral_atoms, rotor.dihedral_atoms[::-1])

    executor = MoveExecutor(mol, rm, lib, ConformerConfig(random_seed=0))
    monkeypatch.setattr(moves.random, "randrange", lambda _n: rotor_idx)
    monkeypatch.setattr(executor, "sample_angle", lambda _idx: 60.0)
    executor.apply_single_rotor_move(0)

    actual = rdMolTransforms.GetDihedralDeg(mol.GetConformer(0), *mapped)
    assert abs(actual - 60.0) < 1e-3, f"expected mapped dihedral 60°, got {actual:.2f}°"


def test_torsion_library_amide_mapped_dihedral(monkeypatch):
    """Amide C-N rotor applies the mapped carbonyl-O dihedral, not an arbitrary neighbor."""
    from rdkit.Chem import AllChem

    from openconf import ConformerConfig, TorsionLibrary
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose import moves
    from openconf.propose.moves import MoveExecutor

    mol = prepare_molecule(Chem.MolFromSmiles("CC(=O)NC"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    rm = build_rotor_model(mol)
    lib = TorsionLibrary()

    amide_idx = _find_carbonyl_rotor_index(mol, rm, "N")
    assert amide_idx is not None
    rotor = rm.rotors[amide_idx]
    rule = lib.match_rotor(mol, rotor.dihedral_atoms)
    assert rule is not None
    angles, _weights, mapped = lib.get_preferred_angles_for_rotor(mol, rotor.dihedral_atoms)
    assert angles == [0.0]
    assert mapped != rotor.dihedral_atoms
    assert mapped != rotor.dihedral_atoms[::-1]

    executor = MoveExecutor(mol, rm, lib, ConformerConfig(random_seed=0))
    monkeypatch.setattr(moves.random, "randrange", lambda _n: amide_idx)
    monkeypatch.setattr(executor, "sample_angle", lambda _idx: 0.0)
    executor.apply_single_rotor_move(0)

    actual = rdMolTransforms.GetDihedralDeg(mol.GetConformer(0), *mapped)
    assert abs(actual) < 1e-3, f"expected mapped dihedral 0°, got {actual:.2f}°"


def test_torsion_library_reversed_smarts_match(monkeypatch):
    """A rule whose :2-:3 match is reversed applies its angle to the standard dihedral."""
    from rdkit.Chem import AllChem

    from openconf import ConformerConfig
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose import moves
    from openconf.propose.moves import MoveExecutor
    from openconf.torsionlib import TorsionLibrary, TorsionRule

    mol = prepare_molecule(Chem.MolFromSmiles("CC(=O)OC"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    rm = build_rotor_model(mol)
    lib = TorsionLibrary(
        rules=[TorsionRule(smarts="[C:1][O:2][C:3](=[O:4])", angles_deg=[120.0], name="reversed-match")]
    )

    ester_idx = _find_carbonyl_rotor_index(mol, rm, "O")
    assert ester_idx is not None
    rotor = rm.rotors[ester_idx]
    angles, _weights, mapped = lib.get_preferred_angles_for_rotor(mol, rotor.dihedral_atoms)
    assert angles == [120.0]
    assert mapped == (2, 1, 3, 4)

    executor = MoveExecutor(mol, rm, lib, ConformerConfig(random_seed=0))
    monkeypatch.setattr(moves.random, "randrange", lambda _n: ester_idx)
    monkeypatch.setattr(executor, "sample_angle", lambda _idx: 120.0)
    executor.apply_single_rotor_move(0)

    actual = rdMolTransforms.GetDihedralDeg(mol.GetConformer(0), *mapped)
    assert abs(actual - 120.0) < 1e-3, f"expected mapped dihedral 120°, got {actual:.2f}°"


def test_torsion_library_incomplete_rule_falls_back(monkeypatch):
    """A rule missing :1/:4 is skipped and rotor uses the generic fallback."""
    from rdkit.Chem import AllChem

    from openconf import ConformerConfig
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose import moves
    from openconf.propose.moves import MoveExecutor
    from openconf.torsionlib import TorsionLibrary, TorsionRule

    mol = prepare_molecule(Chem.MolFromSmiles("CC(=O)OC"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    rm = build_rotor_model(mol)
    lib = TorsionLibrary(rules=[TorsionRule(smarts="[C:2]-[O:3]", angles_deg=[0.0], name="incomplete")])
    assert len(lib._compiled) == 0

    ester_idx = _find_carbonyl_rotor_index(mol, rm, "O")
    assert ester_idx is not None
    rotor = rm.rotors[ester_idx]
    assert lib.match_rotor(mol, rotor.dihedral_atoms) is None
    angles, weights, mapped = lib.get_preferred_angles_for_rotor(mol, rotor.dihedral_atoms)
    assert angles == [60.0, 180.0, 300.0]
    assert weights == [1.0, 1.0, 1.0]
    assert mapped == rotor.dihedral_atoms

    executor = MoveExecutor(mol, rm, lib, ConformerConfig(random_seed=0))
    monkeypatch.setattr(moves.random, "randrange", lambda _n: ester_idx)
    monkeypatch.setattr(executor, "sample_angle", lambda _idx: 60.0)
    executor.apply_single_rotor_move(0)

    actual = rdMolTransforms.GetDihedralDeg(mol.GetConformer(0), *rotor.dihedral_atoms)
    assert abs(actual - 60.0) < 1e-3, f"expected fallback dihedral 60°, got {actual:.2f}°"


def test_torsion_library_roundtrip(tmp_path):
    """to_json / from_json preserves all rules."""
    from openconf import TorsionLibrary

    lib = TorsionLibrary()
    out = tmp_path / "lib.json"
    lib.to_json(out)

    lib2 = TorsionLibrary.from_json(out)
    assert len(lib2) == len(lib)
    assert lib2.rules[0].smarts == lib.rules[0].smarts


def test_torsion_library_custom_rules():
    """A custom single-rule library is respected."""
    from openconf.torsionlib import TorsionLibrary, TorsionRule

    rule = TorsionRule(smarts="[CX4:1][CX4:2][CX4:3][CX4:4]", angles_deg=[60.0, 180.0], weights=[0.3, 0.7])
    lib = TorsionLibrary(rules=[rule])
    assert len(lib) == 1


# ---------------------------------------------------------------------------
# Ring perception
# ---------------------------------------------------------------------------


def test_ring_flips_cyclohexane():
    """Cyclohexane should have exactly one flippable ring."""
    from openconf.perceive import build_rotor_model, prepare_molecule

    mol = prepare_molecule(Chem.MolFromSmiles("C1CCCCC1"))
    rm = build_rotor_model(mol)
    assert len(rm.ring_flips) == 1
    assert rm.ring_flips[0].ring_size == 6


def test_ring_flips_benzene_excluded():
    """Aromatic rings must not appear as ring flips."""
    from openconf.perceive import build_rotor_model, prepare_molecule

    mol = prepare_molecule(Chem.MolFromSmiles("c1ccccc1"))
    rm = build_rotor_model(mol)
    assert len(rm.ring_flips) == 0


def test_ring_flips_mixed():
    """Saturated ring in a fused aromatic/saturated system gets a flip; aromatic ring does not."""
    from openconf.perceive import build_rotor_model, prepare_molecule

    # tetralin: benzene fused to cyclohexane — only the saturated ring is eligible
    mol = prepare_molecule(Chem.MolFromSmiles("C1CCc2ccccc2C1"))
    rm = build_rotor_model(mol)
    assert len(rm.ring_flips) == 1
    assert rm.ring_flips[0].ring_size == 6
    assert len(rm.ring_flips[0].junction_atoms) == 2


def test_ring_flips_mark_specified_ring_stereocenters_stereo_sensitive():
    """Ring flips touching specified ring stereocenters use stereo-preserving moves."""
    from openconf.perceive import build_rotor_model, prepare_molecule

    mol = prepare_molecule(Chem.MolFromSmiles("C[C@H]1CCCC[C@H]1F"))
    rm = build_rotor_model(mol)

    assert len(rm.ring_flips) == 1
    assert rm.ring_flips[0].stereo_sensitive is True


def test_ring_flips_mark_specified_chiral_subtrees_stereo_sensitive():
    """Ring flips touching specified chiral substituents use stereo-preserving moves."""
    from openconf.perceive import build_rotor_model, prepare_molecule

    mol = prepare_molecule(Chem.MolFromSmiles("F[C@H](Cl)C1CCCCC1"))
    rm = build_rotor_model(mol)

    assert len(rm.ring_flips) == 1
    assert rm.ring_flips[0].stereo_sensitive is True


def test_ring_info_macrocycle():
    """Macrocycle flag is set for large rings."""
    from openconf.perceive import build_rotor_model, prepare_molecule

    mol = prepare_molecule(Chem.MolFromSmiles("C1CCCCCCCCCCC1"))  # cyclododecane
    rm = build_rotor_model(mol)
    assert rm.ring_info["has_macrocycle"] is True
    assert rm.ring_info["max_ring_size"] == 12


def test_ring_info_no_macrocycle():
    """Ordinary rings do not trigger the macrocycle flag."""
    from openconf.perceive import build_rotor_model, prepare_molecule

    mol = prepare_molecule(Chem.MolFromSmiles("c1ccccc1"))
    rm = build_rotor_model(mol)
    assert rm.ring_info["has_macrocycle"] is False


# ---------------------------------------------------------------------------
# Adaptive seed count
# ---------------------------------------------------------------------------


def test_adaptive_seeds_scales_with_rotors():
    """More rotatable bonds → more seeds."""
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose.hybrid import _compute_n_seeds

    small = prepare_molecule(Chem.MolFromSmiles("CC"))
    large = prepare_molecule(Chem.MolFromSmiles("CCCCCCCCCCCC"))
    seeds_small = _compute_n_seeds(build_rotor_model(small))
    seeds_large = _compute_n_seeds(build_rotor_model(large))
    assert seeds_large > seeds_small


def test_adaptive_seeds_macrocycle_bonus():
    """Macrocycle ring adds substantial extra seeds beyond a linear chain."""
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose.hybrid import _compute_n_seeds

    chain = prepare_molecule(Chem.MolFromSmiles("CCCCCCCCCCCC"))  # 12 carbons, no ring
    macro = prepare_molecule(Chem.MolFromSmiles("C1CCCCCCCCCCC1"))  # cyclododecane
    seeds_chain = _compute_n_seeds(build_rotor_model(chain))
    seeds_macro = _compute_n_seeds(build_rotor_model(macro))
    assert seeds_macro > seeds_chain


def test_adaptive_seeds_ring_flip_bonus():
    """Non-aromatic rings add seeds beyond a rigid molecule."""
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose.hybrid import _compute_n_seeds

    rigid = prepare_molecule(Chem.MolFromSmiles("c1ccccc1"))  # benzene, 0 flips
    cyclo = prepare_molecule(Chem.MolFromSmiles("C1CCCCC1"))  # cyclohexane, 1 flip
    seeds_rigid = _compute_n_seeds(build_rotor_model(rigid))
    seeds_cyclo = _compute_n_seeds(build_rotor_model(cyclo))
    assert seeds_cyclo > seeds_rigid


def test_n_seeds_none_runs():
    """n_seeds=None (default) triggers auto-computation without error."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(max_out=5, n_steps=20, pool_max=50, collect_stats=True)
    assert config.n_seeds is None
    ens = generate_conformers("CCCC", config=config)
    assert ens.n_conformers > 0
    assert ens.generation_stats["seed_plan_reason"] == "low_flex_acyclic"
    assert int(ens.generation_stats["requested_n_seeds"]) < int(ens.generation_stats["seed_plan_base_n_seeds"])


def test_n_seeds_explicit_overrides_auto():
    """An explicit n_seeds value is respected as-is."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(n_seeds=7, max_out=5, n_steps=10, pool_max=30, random_seed=1, collect_stats=True)
    ens = generate_conformers("CCCC", config=config)
    assert ens.n_conformers > 0
    assert ens.generation_stats["seed_plan_reason"] == "explicit"
    assert int(ens.generation_stats["requested_n_seeds"]) == 7


def test_resolve_seed_plan_preserves_macrocycle_budget():
    """Macrocycles keep dense seed budgets for ring-pucker discovery."""
    from openconf import ConformerConfig
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose.hybrid import resolve_seed_plan

    mol = prepare_molecule(Chem.MolFromSmiles("C1CCCCCCCCCCC1"))
    rotor_model = build_rotor_model(mol)
    seed_plan = resolve_seed_plan(mol, rotor_model, ConformerConfig(max_out=5))

    assert seed_plan.reason == "auto"
    assert seed_plan.n_seeds == seed_plan.base_n_seeds
    assert seed_plan.n_seeds > 100


# ---------------------------------------------------------------------------
# Ring flip move
# ---------------------------------------------------------------------------


def test_ring_flip_changes_coords():
    """_apply_ring_flip_move should change ring atom positions."""
    import numpy as np
    from rdkit.Chem import AllChem

    from openconf.config import ConformerConfig
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose.hybrid import HybridProposer, _copy_conformer
    from openconf.torsionlib import TorsionLibrary

    mol = prepare_molecule(Chem.MolFromSmiles("C1CCCCC1"))
    AllChem.EmbedMolecule(mol, randomSeed=42)

    rm = build_rotor_model(mol)
    assert rm.ring_flips, "Need at least one ring flip for this test"

    config = ConformerConfig(random_seed=0)
    proposer = HybridProposer(mol, rm, TorsionLibrary(), config)

    orig_id = mol.GetConformers()[0].GetId()
    new_id = _copy_conformer(mol, orig_id)

    proposer._moves.apply_ring_flip_move(new_id)

    orig_pos = np.array([list(mol.GetConformer(orig_id).GetAtomPosition(i)) for i in rm.ring_flips[0].ring_atoms])
    new_pos = np.array([list(mol.GetConformer(new_id).GetAtomPosition(i)) for i in rm.ring_flips[0].ring_atoms])

    # At least some atoms should have moved
    assert not np.allclose(orig_pos, new_pos, atol=0.01), "Ring flip did not change any coordinates"


def test_ring_flip_moves_attached_subtrees():
    """Ring flip should reflect substituents with their host ring atoms."""
    import numpy as np
    from rdkit.Chem import AllChem

    from openconf.config import ConformerConfig
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose.hybrid import HybridProposer, _copy_conformer
    from openconf.torsionlib import TorsionLibrary

    mol = prepare_molecule(Chem.MolFromSmiles("CC1CCCCC1"))
    AllChem.EmbedMolecule(mol, randomSeed=42)

    rm = build_rotor_model(mol)
    assert rm.ring_flips, "Need at least one ring flip for this test"

    proposer = HybridProposer(mol, rm, TorsionLibrary(), ConformerConfig(random_seed=0))
    orig_id = mol.GetConformers()[0].GetId()
    new_id = _copy_conformer(mol, orig_id)
    methyl_idx = 0

    before = np.array(mol.GetConformer(orig_id).GetAtomPosition(methyl_idx))
    proposer._moves.apply_ring_flip_move(new_id)
    after = np.array(mol.GetConformer(new_id).GetAtomPosition(methyl_idx))

    assert not np.allclose(before, after, atol=0.01), "Ring flip did not move attached substituent"


def test_stereo_sensitive_ring_flip_preserves_chiral_labels():
    """Stereo-sensitive ring move should change coordinates without changing specified chirality."""
    import numpy as np
    from rdkit.Chem import AllChem

    from openconf.config import ConformerConfig
    from openconf.perceive import build_rotor_model, conformer_matches_specified_stereochemistry, prepare_molecule
    from openconf.propose.hybrid import HybridProposer, _copy_conformer
    from openconf.torsionlib import TorsionLibrary

    smiles = "[C@@H]1(C2C=CC=CC=2)CC[C@@H]([C@@H](C(=O)N)Cl)CC1"
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    AllChem.EmbedMolecule(mol, params)
    AllChem.MMFFOptimizeMolecule(mol)
    mol = prepare_molecule(mol)

    rm = build_rotor_model(mol)
    assert len(rm.ring_flips) == 1
    assert rm.ring_flips[0].stereo_sensitive is True

    proposer = HybridProposer(mol, rm, TorsionLibrary(), ConformerConfig(random_seed=1))
    orig_id = mol.GetConformers()[0].GetId()
    new_id = _copy_conformer(mol, orig_id)

    before = mol.GetConformer(orig_id).GetPositions().copy()
    proposer._moves.apply_ring_flip_move(new_id)
    after = mol.GetConformer(new_id).GetPositions()

    ring_idx = list(rm.ring_flips[0].ring_atoms)
    assert not np.allclose(before[ring_idx], after[ring_idx], atol=0.01)
    assert conformer_matches_specified_stereochemistry(mol, new_id, proposer._moves.reference_stereo)


def test_fused_ring_flips_decalin():
    """Decalin should get two ring flips, one per ring, each with two junction atoms."""
    from openconf.perceive import build_rotor_model, prepare_molecule

    mol = prepare_molecule(Chem.MolFromSmiles("C1CCC2CCCCC2C1"))
    rm = build_rotor_model(mol)

    assert len(rm.ring_flips) == 2
    for flip in rm.ring_flips:
        assert flip.ring_size == 6
        assert len(flip.junction_atoms) == 2


def test_fused_ring_flip_preserves_junction_atoms():
    """Ring flip in a fused system must not move junction atoms."""
    import numpy as np
    from rdkit.Chem import AllChem

    from openconf.config import ConformerConfig
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose.hybrid import HybridProposer, _copy_conformer
    from openconf.torsionlib import TorsionLibrary

    mol = prepare_molecule(Chem.MolFromSmiles("C1CCC2CCCCC2C1"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    rm = build_rotor_model(mol)
    assert rm.ring_flips, "Decalin should have ring flips after fix"

    proposer = HybridProposer(mol, rm, TorsionLibrary(), ConformerConfig(random_seed=0))
    orig_id = mol.GetConformers()[0].GetId()
    new_id = _copy_conformer(mol, orig_id)

    junction_atoms: set[int] = set()
    for flip in rm.ring_flips:
        junction_atoms |= flip.junction_atoms

    orig_positions = {idx: np.array(mol.GetConformer(orig_id).GetAtomPosition(idx)) for idx in junction_atoms}

    proposer._moves.apply_ring_flip_move(new_id)

    for idx, orig_pos in orig_positions.items():
        new_pos = np.array(mol.GetConformer(new_id).GetAtomPosition(idx))
        assert np.allclose(orig_pos, new_pos, atol=1e-6), f"Junction atom {idx} moved during fused ring flip"

    # At least some non-junction ring atoms should have moved.
    all_ring_atoms = {a for flip in rm.ring_flips for a in flip.ring_atoms}
    free_atoms = all_ring_atoms - junction_atoms
    any_moved = any(
        not np.allclose(
            np.array(mol.GetConformer(orig_id).GetAtomPosition(idx)),
            np.array(mol.GetConformer(new_id).GetAtomPosition(idx)),
            atol=0.01,
        )
        for idx in free_atoms
    )
    assert any_moved, "Ring flip should displace at least one non-junction ring atom"


def test_ring_flip_in_generation():
    """Generation on a ring-containing molecule completes and returns conformers."""
    from openconf import ConformerConfig, generate_conformers

    config = ConformerConfig(max_out=10, n_steps=50, pool_max=100, random_seed=42)
    ens = generate_conformers("C1CCCCC1", config=config)
    assert ens.n_conformers > 0


def test_final_stereo_filter_rejects_inverted_tetrahedral_conformer():
    """Final stereochemistry filter rejects inverted tetrahedral geometry."""
    from rdkit.Chem import AllChem

    from openconf.api import _filter_stereochemistry_consistent_conformers
    from openconf.perceive import prepare_molecule, specified_stereochemistry

    mol = prepare_molecule(Chem.MolFromSmiles("F[C@H](Cl)Br"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    reference_stereo = specified_stereochemistry(mol)

    original_id = mol.GetConformer(0).GetId()
    inverted_id = mol.AddConformer(Chem.Conformer(mol.GetConformer(original_id)), assignId=True)
    inverted_conf = mol.GetConformer(inverted_id)
    for atom_idx in range(mol.GetNumAtoms()):
        pos = inverted_conf.GetAtomPosition(atom_idx)
        inverted_conf.SetAtomPosition(atom_idx, (-pos.x, pos.y, pos.z))

    conf_ids, energies = _filter_stereochemistry_consistent_conformers(
        mol,
        [original_id, inverted_id],
        [0.0, 1.0],
        reference_stereo,
    )

    assert conf_ids == [original_id]
    assert energies == [0.0]
    assert inverted_id not in {conf.GetId() for conf in mol.GetConformers()}


def test_final_stereo_filter_rejects_inverted_alkene_conformer():
    """Final stereochemistry filter rejects inverted double-bond geometry."""
    from rdkit.Chem import AllChem

    from openconf.api import _filter_stereochemistry_consistent_conformers
    from openconf.perceive import prepare_molecule, specified_stereochemistry

    trans_mol = prepare_molecule(Chem.MolFromSmiles("F/C=C/Cl"))
    cis_mol = prepare_molecule(Chem.MolFromSmiles("F/C=C\\Cl"))
    AllChem.EmbedMolecule(trans_mol, randomSeed=1)
    AllChem.EmbedMolecule(cis_mol, randomSeed=2)
    reference_stereo = specified_stereochemistry(trans_mol)

    original_id = trans_mol.GetConformer(0).GetId()
    inverted_id = trans_mol.AddConformer(Chem.Conformer(trans_mol.GetConformer(original_id)), assignId=True)
    inverted_conf = trans_mol.GetConformer(inverted_id)
    cis_conf = cis_mol.GetConformer(0)
    for atom_idx in range(trans_mol.GetNumAtoms()):
        inverted_conf.SetAtomPosition(atom_idx, cis_conf.GetAtomPosition(atom_idx))

    conf_ids, energies = _filter_stereochemistry_consistent_conformers(
        trans_mol,
        [original_id, inverted_id],
        [0.0, 1.0],
        reference_stereo,
    )

    assert conf_ids == [original_id]
    assert energies == [0.0]
    assert inverted_id not in {conf.GetId() for conf in trans_mol.GetConformers()}


def test_bridged_bicyclic_norbornane_ring_flips():
    """Norbornane's two 5-membered rings each get an envelope flip with the correct junction atoms."""
    from openconf.perceive import build_rotor_model, prepare_molecule

    mol = prepare_molecule(Chem.MolFromSmiles("C1CC2CCC1C2"))  # bicyclo[2.2.1]heptane
    rm = build_rotor_model(mol)

    assert len(rm.ring_flips) == 2
    for flip in rm.ring_flips:
        assert flip.ring_size == 5
        # two bridgeheads + the one-carbon bridge = 3 junction atoms
        assert len(flip.junction_atoms) == 3
        # two carbons from each two-carbon bridge are free to flip
        assert flip.ring_size - len(flip.junction_atoms) == 2


def test_bridged_bicyclic_envelope_flip_preserves_junction_atoms():
    """Envelope flip in norbornane must not move the bridgehead or bridge-tip atoms."""
    import numpy as np
    from rdkit.Chem import AllChem

    from openconf.config import ConformerConfig
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose.hybrid import HybridProposer, _copy_conformer
    from openconf.torsionlib import TorsionLibrary

    mol = prepare_molecule(Chem.MolFromSmiles("C1CC2CCC1C2"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    rm = build_rotor_model(mol)
    assert rm.ring_flips

    proposer = HybridProposer(mol, rm, TorsionLibrary(), ConformerConfig(random_seed=0))
    orig_id = mol.GetConformers()[0].GetId()
    new_id = _copy_conformer(mol, orig_id)

    junction_atoms: set[int] = set()
    for flip in rm.ring_flips:
        junction_atoms |= flip.junction_atoms

    orig_pos = {idx: np.array(mol.GetConformer(orig_id).GetAtomPosition(idx)) for idx in junction_atoms}
    proposer._moves.apply_ring_flip_move(new_id)

    for idx, pos in orig_pos.items():
        assert np.allclose(pos, mol.GetConformer(new_id).GetAtomPosition(idx), atol=1e-6), f"Junction atom {idx} moved"


# ---------------------------------------------------------------------------
# Metal-ligand torsions
# ---------------------------------------------------------------------------


def test_metal_ligand_rotors_included():
    """Metal-ligand bonds should appear as metal_ligand rotors, not be skipped."""
    from openconf.perceive import build_rotor_model, prepare_molecule

    # Dimethylzinc: two Zn-C bonds that should be sampled as metal_ligand rotors.
    mol = prepare_molecule(Chem.MolFromSmiles("[Zn](C)C"), add_hs=True)
    rm = build_rotor_model(mol)
    metal_rotors = [r for r in rm.rotors if r.rotor_type == "metal_ligand"]
    assert len(metal_rotors) == 2


def test_metal_ligand_flat_angles():
    """metal_ligand rotors should get 12 equally-spaced angles, not torsion library angles."""
    import numpy as np
    from rdkit.Chem import AllChem

    from openconf.config import ConformerConfig
    from openconf.perceive import build_rotor_model, prepare_molecule
    from openconf.propose.hybrid import HybridProposer
    from openconf.torsionlib import TorsionLibrary

    mol = prepare_molecule(Chem.MolFromSmiles("[Zn](C)C"), add_hs=True)
    AllChem.EmbedMolecule(mol, randomSeed=0)
    rm = build_rotor_model(mol)

    proposer = HybridProposer(mol, rm, TorsionLibrary(), ConformerConfig(random_seed=0))

    metal_indices = [i for i, r in enumerate(rm.rotors) if r.rotor_type == "metal_ligand"]
    for idx in metal_indices:
        angles_arr, weights_arr = proposer._moves._rotor_angles[idx]
        assert len(angles_arr) == 12
        assert np.allclose(weights_arr, 1.0 / 12.0)
        # Equally spaced across [0, 360)
        assert np.allclose(np.diff(angles_arr), 30.0)


@pytest.mark.parametrize(
    "xyz_name",
    [
        "dppf_ni_ph_aniline.xyz",
        "hydrocupration_ts.xyz",
        "ru_pcymene_aqua.xyz",
    ],
)
def test_xyz_metals_remain_pinned_during_generation(xyz_name: str):
    """Ensure untyped metals from XYZ stay at input coordinates."""
    from pathlib import Path

    import numpy as np

    from openconf import ConformerConfig, generate_conformers
    from openconf.io import read_xyz
    from openconf.perceive import _is_metal

    mol = read_xyz(Path(__file__).resolve().parent / "data" / xyz_name)
    ref_positions = mol.GetConformer().GetPositions().copy()
    metal_indices = [atom.GetIdx() for atom in mol.GetAtoms() if _is_metal(atom)]
    metal_ligand_pairs = [
        (atom.GetIdx(), neighbor.GetIdx())
        for atom in mol.GetAtoms()
        if _is_metal(atom)
        for neighbor in atom.GetNeighbors()
    ]
    ref_distances = {
        pair: float(np.linalg.norm(ref_positions[pair[0]] - ref_positions[pair[1]])) for pair in metal_ligand_pairs
    }

    config = ConformerConfig(
        max_out=3,
        n_steps=5,
        n_seeds=1,
        random_seed=1,
        num_threads=1,
        skip_clash_check=True,
        max_minimization_iters=50,
    )
    ensemble = generate_conformers(mol, config=config, add_hs=False)

    assert ensemble.n_conformers > 0
    for conf_id in ensemble.conf_ids:
        positions = ensemble.mol.GetConformer(conf_id).GetPositions()
        assert np.allclose(positions[metal_indices], ref_positions[metal_indices], atol=1e-8)
        max_shell_delta = max(
            abs(float(np.linalg.norm(positions[i] - positions[j])) - distance)
            for (i, j), distance in ref_distances.items()
        )
        assert max_shell_delta < 0.35


def test_tm_ligand_rotate_moves_ligand_and_keeps_metal_fixed():
    """TM ligand rotation changes donor-side atoms while leaving metal fixed."""
    from pathlib import Path

    import numpy as np

    from openconf.config import ConformerConfig
    from openconf.io import read_xyz
    from openconf.perceive import _is_metal, build_rotor_model
    from openconf.propose.hybrid import HybridProposer, _copy_conformer
    from openconf.torsionlib import TorsionLibrary

    mol = read_xyz(Path(__file__).resolve().parent / "data" / "ru_pcymene_aqua.xyz")
    rotor_model = build_rotor_model(mol)
    proposer = HybridProposer(mol, rotor_model, TorsionLibrary(), ConformerConfig(random_seed=2))
    assert proposer._moves.tm_ligand_rotations

    parent_id = mol.GetConformer(0).GetId()
    new_id = _copy_conformer(mol, parent_id)
    before = mol.GetConformer(new_id).GetPositions().copy()

    proposer._moves.apply_tm_ligand_rotate_move(new_id)

    after = mol.GetConformer(new_id).GetPositions()
    metal_indices = [atom.GetIdx() for atom in mol.GetAtoms() if _is_metal(atom)]
    nonmetal_indices = [atom.GetIdx() for atom in mol.GetAtoms() if not _is_metal(atom)]

    assert np.allclose(after[metal_indices], before[metal_indices], atol=1e-8)
    assert max(float(np.linalg.norm(after[idx] - before[idx])) for idx in nonmetal_indices) > 0.05


def test_tm_specific_move_sites_detected_from_xyz():
    """TM move chemotypes are detected conservatively from XYZ connectivity."""
    from pathlib import Path

    from openconf.config import ConformerConfig
    from openconf.io import read_xyz
    from openconf.perceive import build_rotor_model
    from openconf.propose.hybrid import HybridProposer
    from openconf.torsionlib import TorsionLibrary

    ru_mol = read_xyz(Path(__file__).resolve().parent / "data" / "ru_pcymene_aqua.xyz")
    ru_moves = HybridProposer(
        ru_mol,
        build_rotor_model(ru_mol),
        TorsionLibrary(),
        ConformerConfig(random_seed=0),
    )._moves

    assert ru_moves.tm_ligand_rotations
    assert len(ru_moves.tm_haptic_rotations) == 1

    dppf_mol = read_xyz(Path(__file__).resolve().parent / "data" / "dppf_ni_ph_aniline.xyz")
    dppf_moves = HybridProposer(
        dppf_mol,
        build_rotor_model(dppf_mol),
        TorsionLibrary(),
        ConformerConfig(random_seed=0),
    )._moves

    assert not dppf_moves.tm_haptic_rotations
    assert dppf_moves.tm_ligand_rotations


def test_tm_haptic_rotate_moves_eta_ligand():
    """Haptic ligand rotation moves eta-bound ligand while keeping metal fixed."""
    from pathlib import Path

    import numpy as np

    from openconf.config import ConformerConfig
    from openconf.io import read_xyz
    from openconf.perceive import _is_metal, build_rotor_model
    from openconf.propose.hybrid import HybridProposer, _copy_conformer
    from openconf.torsionlib import TorsionLibrary

    mol = read_xyz(Path(__file__).resolve().parent / "data" / "ru_pcymene_aqua.xyz")
    proposer = HybridProposer(mol, build_rotor_model(mol), TorsionLibrary(), ConformerConfig(random_seed=4))
    assert proposer._moves.tm_haptic_rotations

    parent_id = mol.GetConformer(0).GetId()
    new_id = _copy_conformer(mol, parent_id)
    before = mol.GetConformer(new_id).GetPositions().copy()
    metal_indices = [atom.GetIdx() for atom in mol.GetAtoms() if _is_metal(atom)]
    _metal_idx, _haptic_arr, moving_arr = proposer._moves.tm_haptic_rotations[0]

    proposer._moves.apply_tm_haptic_rotate_move(new_id)

    after = mol.GetConformer(new_id).GetPositions()
    assert np.allclose(after[metal_indices], before[metal_indices], atol=1e-8)
    assert max(float(np.linalg.norm(after[int(idx)] - before[int(idx)])) for idx in moving_arr) > 0.05


def test_xyz_metal_input_seed_is_retained():
    """Metal XYZ generation should preserve input conformer basin."""
    from pathlib import Path

    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    from openconf import ConformerConfig, generate_conformers
    from openconf.io import read_xyz

    mol = read_xyz(Path(__file__).resolve().parent / "data" / "ru_pcymene_aqua.xyz")
    ref_mol = Chem.Mol(mol)
    heavy_map = [(atom.GetIdx(), atom.GetIdx()) for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]

    config = ConformerConfig(
        max_out=3,
        n_steps=0,
        n_seeds=1,
        random_seed=1,
        num_threads=1,
        skip_clash_check=True,
        seed_minimization_iters=20,
        collect_stats=True,
    )
    ensemble = generate_conformers(mol, config=config, add_hs=False)

    best_rmsd = min(
        rdMolAlign.AlignMol(Chem.Mol(ensemble.mol), ref_mol, prbCid=conf_id, refCid=0, atomMap=heavy_map)
        for conf_id in ensemble.conf_ids
    )
    assert best_rmsd < 0.8
    assert ensemble.generation_stats["seed_plan_reason"] == "seed_input_metal"


def test_xyz_metal_unminimized_input_seed_fallback(monkeypatch):
    """Metal XYZ input seed should survive force-field setup failure."""
    from pathlib import Path

    from openconf import ConformerConfig, generate_conformers
    from openconf.io import read_xyz
    from openconf.propose import hybrid

    mol = read_xyz(Path(__file__).resolve().parent / "data" / "ru_pcymene_aqua.xyz")

    def fail_seed_from_conformer(self: hybrid.HybridProposer, conf_id: int) -> list[tuple[int, float]]:
        return []

    monkeypatch.setattr(hybrid.HybridProposer, "seed_from_conformer", fail_seed_from_conformer)

    config = ConformerConfig(
        max_out=1,
        n_steps=0,
        n_seeds=1,
        random_seed=1,
        num_threads=1,
        do_final_refine=False,
        collect_stats=True,
    )
    ensemble = generate_conformers(mol, config=config, add_hs=False)

    assert ensemble.n_conformers == 1
    assert ensemble.energies == [float("inf")]
    assert ensemble.generation_stats["seed_plan_reason"] == "seed_input_metal"
    assert int(ensemble.generation_stats["n_unminimized_input_seeds"]) == 1


def test_xyz_metal_low_mode_runs_with_uff_backend():
    """Low-mode seeding should run for metal XYZ inputs without MMFF typing."""
    from pathlib import Path

    from rdkit.Chem import AllChem

    from openconf import ConformerConfig, generate_conformers
    from openconf.io import read_xyz

    mol = read_xyz(Path(__file__).resolve().parent / "data" / "ru_pcymene_aqua.xyz")
    assert AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s") is None

    config = ConformerConfig(
        max_out=4,
        n_steps=0,
        n_seeds=1,
        random_seed=1,
        num_threads=1,
        skip_clash_check=True,
        seed_minimization_iters=5,
        fast_minimization_iters=5,
        use_low_mode_following=True,
        low_mode_max_modes=1,
        low_mode_scan_max_steps=1,
        low_mode_n_source_seeds=1,
        collect_stats=True,
    )
    ensemble = generate_conformers(mol, config=config, add_hs=False)

    assert ensemble.n_conformers > 0
    assert "low_mode_time_s" in ensemble.generation_stats


def test_xyz_metal_tm_move_seeds_are_generated():
    """TM move seeding should augment input-seeded metal generation."""
    from pathlib import Path

    from openconf import ConformerConfig, generate_conformers
    from openconf.io import read_xyz

    mol = read_xyz(Path(__file__).resolve().parent / "data" / "ru_pcymene_aqua.xyz")
    config = ConformerConfig(
        max_out=8,
        n_steps=0,
        n_seeds=1,
        random_seed=2,
        num_threads=1,
        skip_clash_check=True,
        seed_minimization_iters=5,
        fast_minimization_iters=5,
        use_low_mode_following=False,
        tm_seed_move_attempts=1,
        energy_window_kcal=100.0,
        collect_stats=True,
    )

    ensemble = generate_conformers(mol, config=config, add_hs=False)

    assert ensemble.generation_stats["seed_plan_reason"] == "seed_input_metal"
    assert int(ensemble.generation_stats["n_tm_move_seed_attempts"]) > 0
    assert int(ensemble.generation_stats["n_tm_move_seeds"]) > 0
    assert ensemble.n_conformers > 1
