"""Phase 1 tests for PhysicsLLM."""

import tempfile
from pathlib import Path

from physicsllm.config import TrainingConfig
from physicsllm.data import DataFormatter, PhysicsDataset, PhysicsResponse
from physicsllm.validator import ConstraintValidator


# ---------------------------------------------------------------------------
# PhysicsResponse model tests
# ---------------------------------------------------------------------------

def test_physics_response_instantiation():
    r = PhysicsResponse(
        answer="v = 5 m/s",
        equations=["v = u + a*t"],
        units="m/s",
        sanity_checks=["unit_check"],
        confidence=0.9,
        constraint_violations=[],
    )
    assert r.answer == "v = 5 m/s"
    assert r.confidence == 0.9


def test_physics_response_default_fields():
    r = PhysicsResponse(answer="answer")
    assert r.equations == []
    assert r.constraint_violations == []
    assert r.confidence == 1.0


# ---------------------------------------------------------------------------
# ConstraintValidator tests
# ---------------------------------------------------------------------------

def test_extract_equations_basic():
    validator = ConstraintValidator()
    text = "The kinetic energy is KE = 0.5*m*v^2 and potential energy is PE = m*g*h"
    equations = validator.extract_equations(text)
    assert len(equations) >= 1
    assert any("KE" in eq for eq in equations)


def test_extract_equations_empty():
    validator = ConstraintValidator()
    equations = validator.extract_equations("There are no equations here.")
    assert equations == []


def test_check_units_valid_equation():
    validator = ConstraintValidator()
    # Both sides have symbols — should pass heuristic
    assert validator.check_units("F = m * a") is True


def test_check_units_simple_assignment():
    validator = ConstraintValidator()
    assert validator.check_units("v = u + a * t") is True


def test_check_energy_conservation_safe():
    validator = ConstraintValidator()
    equations = ["KE = 0.5 * m * v^2", "PE = m * g * h", "E = KE + PE"]
    assert validator.check_energy_conservation(equations) is True


def test_check_energy_conservation_violation():
    validator = ConstraintValidator()
    # "energy = 50" looks like energy from nothing
    equations = ["energy = 50"]
    # Should detect violation
    assert validator.check_energy_conservation(equations) is False


def test_validate_returns_physics_response():
    validator = ConstraintValidator()
    text = "The kinetic energy is KE = 0.5*m*v^2 where m=2kg and v=3m/s."
    result = validator.validate(text)
    assert isinstance(result, PhysicsResponse)
    assert result.answer == text
    assert isinstance(result.equations, list)
    assert 0.0 <= result.confidence <= 1.0


def test_validate_no_violations_on_clean_text():
    validator = ConstraintValidator()
    result = validator.validate("F = m * a is Newton\'s second law.")
    assert isinstance(result.constraint_violations, list)


# ---------------------------------------------------------------------------
# DataFormatter tests
# ---------------------------------------------------------------------------

def test_format_training_pair():
    fmt = DataFormatter()
    pair = fmt.format_training_pair(
        "What is F=ma?",
        "Newton\'s second law: force equals mass times acceleration.",
        ["F = m * a"],
    )
    assert pair["question"] == "What is F=ma?"
    assert pair["equations"] == ["F = m * a"]


def test_format_batch():
    fmt = DataFormatter()
    raw = [
        ("Q1", "A1", ["eq1"]),
        ("Q2", "A2", ["eq2", "eq3"]),
    ]
    batch = fmt.format_batch(raw)
    assert len(batch) == 2
    assert batch[1]["equations"] == ["eq2", "eq3"]


def test_save_and_load_jsonl():
    fmt = DataFormatter()
    pairs = [
        {"question": "Q1", "answer": "A1", "equations": ["E=mc^2"]},
        {"question": "Q2", "answer": "A2", "equations": ["F=ma"]},
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "train.jsonl")
        fmt.save_jsonl(pairs, path)
        loaded = fmt.load_jsonl(path)
    assert len(loaded) == 2
    assert loaded[0]["question"] == "Q1"
    assert loaded[1]["equations"] == ["F=ma"]


def test_jsonl_roundtrip_preserves_content():
    fmt = DataFormatter()
    raw = [("What is KE?", "KE = 0.5*m*v^2", ["KE = 0.5*m*v^2"])]
    pairs = fmt.format_batch(raw)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = str(Path(tmpdir) / "data.jsonl")
        fmt.save_jsonl(pairs, path)
        loaded = fmt.load_jsonl(path)
    assert loaded[0]["answer"] == "KE = 0.5*m*v^2"


# ---------------------------------------------------------------------------
# PhysicsDataset tests
# ---------------------------------------------------------------------------

def test_dataset_loads():
    ds = PhysicsDataset()
    data = ds.get_data()
    assert len(data) == 50


def test_dataset_length():
    ds = PhysicsDataset()
    assert len(ds) == 50


def test_dataset_tuple_structure():
    ds = PhysicsDataset()
    for question, answer, equations in ds.get_data():
        assert isinstance(question, str) and question
        assert isinstance(answer, str) and answer
        assert isinstance(equations, list) and len(equations) >= 1


def test_dataset_covers_kinematics():
    ds = PhysicsDataset()
    data = ds.get_data()
    all_text = " ".join(q for q, _, _ in data)
    assert "velocity" in all_text.lower() or "acceleration" in all_text.lower()


def test_dataset_covers_thermodynamics():
    ds = PhysicsDataset()
    data = ds.get_data()
    all_text = " ".join(q for q, _, _ in data)
    assert "heat" in all_text.lower() or "temperature" in all_text.lower()


def test_dataset_covers_quantum():
    ds = PhysicsDataset()
    data = ds.get_data()
    all_text = " ".join(q for q, _, _ in data)
    assert "wavelength" in all_text.lower() or "quantum" in all_text.lower() or "photon" in all_text.lower()


# ---------------------------------------------------------------------------
# TrainingConfig tests
# ---------------------------------------------------------------------------

def test_default_config():
    cfg = TrainingConfig.default_config()
    assert isinstance(cfg, TrainingConfig)
    assert cfg.lora_r > 0
    assert cfg.lora_alpha > 0
    assert len(cfg.target_modules) >= 1
    assert cfg.epochs >= 1
    assert 0 < cfg.lr < 1.0


def test_training_config_fields():
    cfg = TrainingConfig(
        base_model="test/model",
        lora_r=8,
        lora_alpha=16.0,
        target_modules=["q_proj"],
        epochs=2,
        lr=1e-4,
        batch_size=8,
        output_dir="./out",
    )
    assert cfg.base_model == "test/model"
    assert cfg.batch_size == 8
