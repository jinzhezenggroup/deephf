"""CPU checks of the projected orbital adjoint and the actual GMRES work budget."""

from unittest.mock import Mock

import numpy as np
import pytest

from deepks.deephf.gpu_df_ks import _gpu_preconditioned_gmres, _project_zvector


def test_spin_projection_in_nonorthogonal_ao_bases():
    """Rotate and flip occupied/virtual gauges independently in each spin."""
    rng = np.random.default_rng(452)
    n = 5
    old = np.eye(n) + 0.2 * np.tril(rng.normal(size=(n, n)))
    new = np.eye(n) + 0.2 * np.triu(rng.normal(size=(n, n)))
    # The physical orthonormal frames have diagonal cross overlaps. Express
    # each in a different nonorthogonal AO basis to expose transpose errors.
    overlap = np.array([0.99, 0.98, 0.97, 0.95, 0.89])
    cross = new.T @ np.diag(overlap) @ old
    occ = (np.array([0, 1, 0, 1, 0], bool), np.array([0, 0, 1, 0, 0], bool))
    vir = tuple(~mask for mask in occ)
    transitions, coeffs, expected = [], [], []
    for occupied in occ:
        k = occupied.sum()
        u = np.linalg.qr(rng.normal(size=(k, k)))[0]
        u[:, 0] *= -1
        v = np.linalg.qr(rng.normal(size=(n - k, n - k)))[0]
        z = rng.normal(size=(n - k, k))
        old_coeff = np.linalg.inv(old)
        transitions.append(old_coeff[:, k:] @ z @ old_coeff[:, :k].T)
        new_frame = np.zeros((n, n))
        new_frame[:k, occupied] = u
        new_frame[k:, ~occupied] = v
        coeffs.append(np.linalg.solve(new, new_frame))
        damped = overlap[k:, None] * z * overlap[None, :k]
        expected.append((v.T @ damped @ u).ravel())

    actual = _project_zvector(tuple(transitions), cross, tuple(coeffs), occ, vir, np)
    np.testing.assert_allclose(actual, np.concatenate(expected), rtol=1e-13, atol=1e-13)


def test_projected_start_already_meets_original_preconditioned_target():
    # Only the second component is imperfect. It passes the original target,
    # but would fail with an unscaled norm or a denominator based on r0.
    rhs = np.array([1., 2.])
    x0 = np.array([1., 1. - 1e-6])
    scale = np.array([1., 1e-3])
    diagonal = np.array([1., 2.])
    mv = Mock(side_effect=lambda x: diagonal * x)
    info = {}
    x, ok, calls, rel = _gpu_preconditioned_gmres(
        mv, rhs, lambda r: scale * r, np, rtol=1e-8, max_iter=4, x0=x0, info=info
    )
    expected = np.linalg.norm(scale * (rhs - diagonal * x0)) / np.linalg.norm(scale * rhs)
    assert ok and calls == mv.call_count == 1
    assert info["z_start"] == "projected"
    assert rel == pytest.approx(expected, abs=1e-16)
    assert info["z_initial_relative_residual"] == pytest.approx(expected, abs=1e-16)
    np.testing.assert_array_equal(x, x0)


@pytest.mark.parametrize("budget", [4, 100])
def test_warm_restart_and_probe_share_one_matvec_budget(budget):
    matrix = np.diag([1., 2., 3., 4.])
    scale = np.array([1., 1., 0.5, 0.75])
    rhs = np.ones(4)
    x0 = np.array([0.9, 0.48, 0.3, 0.2])
    original = x0.copy()
    mv = Mock(side_effect=matrix.__matmul__)
    info = {}
    x, ok, calls, rel = _gpu_preconditioned_gmres(
        mv, rhs, lambda r: r * scale, np, rtol=1e-11, max_iter=budget,
        restart=2, x0=x0, info=info,
    )
    # The first cycle uses one seed evaluation, two Arnoldi products and
    # one explicit residual evaluation. Only the larger budget can continue.
    assert info["z_start"] == "projected"
    assert calls == mv.call_count <= budget
    assert ok == (budget == 100)
    assert calls == 4 if budget == 4 else calls > 4
    actual = np.linalg.norm(scale * (rhs - matrix @ x)) / np.linalg.norm(scale * rhs)
    assert rel == pytest.approx(actual, abs=1e-15)
    np.testing.assert_array_equal(x0, original)
    if ok:
        np.testing.assert_allclose(x, np.linalg.solve(matrix, rhs), rtol=0, atol=1e-10)


@pytest.mark.parametrize("factor,ratio", [(1., 1.), (-1., 3.)])
def test_unhelpful_start_is_discarded_but_charged(factor, ratio):
    rhs = np.array([2., 0.])
    mv = Mock(side_effect=lambda x: 2 * x)
    info = {}
    x, ok, calls, _ = _gpu_preconditioned_gmres(
        mv, rhs, lambda r: r, np, rtol=1e-12, max_iter=2, x0=factor * rhs, info=info
    )
    assert ok and calls == mv.call_count == 2
    assert info["z_start"] == "rejected"
    assert info["z_initial_relative_residual"] == pytest.approx(ratio)
    np.testing.assert_array_equal(x, rhs / 2)


def test_nonfinite_projection_never_reaches_matvec():
    rhs = np.array([2., 0.])
    mv = Mock(side_effect=lambda x: 2 * x)
    info = {}
    x, ok, calls, _ = _gpu_preconditioned_gmres(
        mv, rhs, lambda r: r, np, rtol=1e-12, max_iter=2, x0=np.array([np.nan, 1.]), info=info
    )
    assert info["z_start"] == "rejected" and info["z_initial_relative_residual"] is None
    assert ok and mv.call_count == calls == 1
    np.testing.assert_array_equal(x, rhs / 2)


@pytest.mark.parametrize("value,budget,expected", [(0., 5, 0), (2., 1, 1)])
def test_no_probe_for_zero_rhs_or_one_remaining_call(value, budget, expected):
    rhs = np.array([value, 0.])
    mv = Mock(side_effect=lambda x: 2 * x)
    x, ok, calls, rel = _gpu_preconditioned_gmres(
        mv, rhs, lambda r: r, np, rtol=1e-12, max_iter=budget, x0=np.ones(2)
    )
    assert ok and calls == mv.call_count == expected and rel == 0.
    np.testing.assert_array_equal(x, rhs / 2)


def test_bad_start_shape_fails_before_operator_call():
    mv = Mock()
    with pytest.raises(ValueError):
        _gpu_preconditioned_gmres(
            mv, np.ones(2), lambda r: r, np, rtol=1e-12, max_iter=5, x0=np.ones((2, 1))
        )
    mv.assert_not_called()


@pytest.mark.parametrize("force_mode", ["analytic", "central_finite_difference"])
@pytest.mark.parametrize("bad", [0, 1, None, "", np.bool_(False)])
def test_ase_calculator_validates_warm_start_z_bool(force_mode, bad):
    from deepks.deephf.ase import DeePHFCalculator
    from deepks.deephf.gpu_method import GPUDeePHF

    method = GPUDeePHF.__new__(GPUDeePHF)
    with pytest.raises(ValueError, match="warm_start_z must be a bool"):
        DeePHFCalculator(method, backend="zvector", force_mode=force_mode, warm_start_z=bad)


def test_ase_calculator_warm_start_z_routing(monkeypatch):
    from types import SimpleNamespace
    from deepks.deephf.ase import DeePHFCalculator
    from deepks.deephf.gpu_method import GPUDeePHF

    mol = SimpleNamespace(copy=lambda: mol, atom_charges=lambda: np.array([1, 1]))
    method = GPUDeePHF.__new__(GPUDeePHF)
    method.reference = SimpleNamespace(mol=mol)
    captured = {}

    class DummyDriver:
        def as_scanner(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(kwargs=kwargs)

    method.nuc_grad_method = lambda **kwargs: (captured.setdefault("grad", kwargs), DummyDriver())[1]
    calc = DeePHFCalculator(method, backend="zvector", warm_start_z=True)
    assert captured["grad"] == {"backend": "zvector", "retain_details": False}
    assert captured["warm_start_z"] is True
    assert calc.scanner.kwargs["warm_start_z"] is True
    with pytest.raises(ValueError, match="warm_start_z requires analytic Z-vector forces"):
        DeePHFCalculator(method, force_mode="central_finite_difference", warm_start_z=True)


def test_zero_sensitivity_marks_z_start_skipped(monkeypatch):
    import sys
    import torch
    from types import SimpleNamespace
    from deepks.deephf.gpu_method import GPUUKSDeePHF

    monkeypatch.setitem(sys.modules, "cupy", np)
    method = GPUUKSDeePHF.__new__(GPUUKSDeePHF)
    method.reference = SimpleNamespace(mol=SimpleNamespace(natm=1))
    method.response_options = {}
    method._gradient = None
    method._cache_token = object()
    method._evaluate_model = Mock()
    method._is_spin_model = False
    method._sensitivity = torch.zeros((1, 2), dtype=torch.float64)
    method._native_gradient_driver = Mock(
        return_value=SimpleNamespace(kernel=lambda: np.zeros((1, 3)))
    )
    z_context = {}
    grad = method._analytic_gradient(backend="zvector", z_context=z_context)
    np.testing.assert_array_equal(grad, np.zeros((1, 3)))
    assert z_context == {"z_start": "skipped"}
    cached_context = {}
    method._analytic_gradient(backend="zvector", z_context=cached_context)
    assert cached_context == {}


def test_scanner_accept_reference_is_atomic_on_copy_failure():
    from types import SimpleNamespace
    from deepks.deephf.gpu_scanner import GPUDeePHFGradientScanner

    scanner = GPUDeePHFGradientScanner.__new__(GPUDeePHFGradientScanner)
    old_ref = SimpleNamespace(mol=object())
    old_density = np.eye(2)
    old_occ = np.array([[1.0, 0.0], [1.0, 0.0]])
    old_occupied = (np.ones((2, 1)), np.ones((2, 1)))
    old_fp = "old-fp"
    old_z = (np.zeros((2, 2)), np.zeros((2, 2)))
    scanner._anchor_reference = old_ref
    scanner._anchor_density = old_density
    scanner._anchor_occupations = old_occ
    scanner._anchor_occupied = old_occupied
    scanner._anchor_state_fingerprint = old_fp
    scanner._anchor_z = old_z
    scanner._initial_method = object()

    class FailingDensity:
        def copy(self):
            raise MemoryError("copy failed")

    bad_ref = SimpleNamespace(mol=object(), make_rdm1=lambda: FailingDensity())
    with pytest.raises(MemoryError, match="copy failed"):
        scanner._accept_reference(
            bad_ref, object(), np.array([[1.0, 0.0], [0.0, 1.0]]),
            (np.zeros((2, 1)), np.zeros((2, 1))), "new-fp",
        )
    assert scanner._anchor_reference is old_ref
    assert scanner._anchor_density is old_density
    assert scanner._anchor_occupations is old_occ
    assert scanner._anchor_occupied is old_occupied
    assert scanner._anchor_state_fingerprint == old_fp
    assert scanner._anchor_z is old_z


@pytest.mark.gpu
def test_scanner_advances_z_only_on_success(monkeypatch):
    """A failed trial must preserve both the previous electronic root and its Z."""
    import torch
    from pyscf import gto
    from deepks.deephf.gpu_df_ks import build_gpu_df_ks_reference
    from deepks.deephf.gpu_method import GPUUKSDeePHF
    from deepks.model import SpinCorrNet

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("gpu4pyscf")
    mol = gto.M(atom="O 0 0 0; H 0.97 0 0", basis="def2-svp", spin=1, verbose=0)
    ref = build_gpu_df_ks_reference(mol, xc="wb97x", disp=None, atom_grid=(50, 194))
    torch.manual_seed(23)
    method = GPUUKSDeePHF(ref, SpinCorrNet([[0, [0.6, 1.0]]], (5,)).double())
    with pytest.raises(ValueError, match="zvector"):
        method.nuc_grad_method().as_scanner(warm_start_z=True)
    driver = method.nuc_grad_method(backend="zvector", cphf_tolerance=1e-10)
    scanner = driver.as_scanner(warm_start_z=True)
    scanner(mol)
    assert scanner.records[-1]["z_start"] == "zero"
    anchor = scanner._anchor_z
    assert len(anchor) == 2
    displaced = mol.set_geom_(mol.atom_coords()*1.001, unit="Bohr", inplace=False)

    def fail_publication(self, reference):
        raise RuntimeError("discard candidate")

    with monkeypatch.context() as scope:
        scope.setattr(type(scanner), "_state_fingerprint", fail_publication)
        with pytest.raises(RuntimeError, match="discard candidate"):
            scanner(displaced)
    assert scanner._anchor_z is anchor and scanner._anchor_reference is ref
    assert not scanner.converged and len(scanner.records) == 1
    e_warm, g_warm = scanner(displaced)
    record = scanner.records[-1]
    assert scanner._anchor_z is not anchor and record["z_start"] == "projected"
    assert record["z_initial_relative_residual"] < 1
    assert record["z_relative_residual"] <= 1e-10
    cold = driver.as_scanner()
    cold(mol)
    e_zero, g_zero = cold(displaced)
    assert cold._anchor_z is None and "z_start" not in cold.records[-1]
    np.testing.assert_allclose(e_warm, e_zero, rtol=0, atol=1e-8)
    np.testing.assert_allclose(g_warm, g_zero, rtol=0, atol=1e-7)
