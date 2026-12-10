"""Test where the GROMACS engine takes its mdrun command from."""

import pathlib

import pytest

from infretis.classes.engines.gromacs import MDRUN_VARIABLE, GromacsEngine

HERE = pathlib.Path(__file__).resolve().parent
INPUT = HERE / "../../examples/gromacs/H2/gromacs_input"


@pytest.fixture
def engine() -> GromacsEngine:
    """An engine whose GROMACS is `echo`: __init__ runs it."""
    return GromacsEngine(
        "echo", INPUT.resolve(), 0, 0, 300, masses=[1.008, 1.008]
    )


def test_wmdrun_comes_first(engine, monkeypatch) -> None:
    monkeypatch.setenv(MDRUN_VARIABLE, "from-env mdrun")
    engine.set_mdrun({"wmdrun": "gmx mdrun -ntomp 2", "exe_dir": "x"})
    assert engine.mdrun == "gmx mdrun -ntomp 2 -s {} -deffnm {} -c {}"
    assert engine.exe_dir == "x"


def test_without_wmdrun_the_environment(engine, monkeypatch) -> None:
    monkeypatch.setenv(MDRUN_VARIABLE, "gmx mdrun -ntmpi 1 -ntomp 4")
    engine.set_mdrun({"exe_dir": "x"})
    assert engine.mdrun == "gmx mdrun -ntmpi 1 -ntomp 4 -s {} -deffnm {} -c {}"


def test_without_either_gmx_mdrun(engine, monkeypatch) -> None:
    monkeypatch.delenv(MDRUN_VARIABLE, raising=False)
    engine.set_mdrun({"exe_dir": "x"})
    assert engine.mdrun == "echo mdrun -s {} -deffnm {} -c {}"


def test_the_environment_variables_in_it_are_expanded(
    engine, monkeypatch
) -> None:
    monkeypatch.setenv("HQ_NODE_FILE", "/task/nodes")
    monkeypatch.setenv(
        MDRUN_VARIABLE, "srun --nodefile=$HQ_NODE_FILE gmx_mpi mdrun"
    )
    engine.set_mdrun({"exe_dir": "x"})
    assert engine.mdrun == (
        "srun --nodefile=/task/nodes gmx_mpi mdrun -s {} -deffnm {} -c {}"
    )
