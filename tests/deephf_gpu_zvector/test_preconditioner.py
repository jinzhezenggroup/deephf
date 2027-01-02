"""Test the physical solution and the original stopping norm with right preconditioning."""

import numpy as np
import pytest

from deepks.deephf.gpu_df_ks import _gpu_preconditioned_gmres


@pytest.mark.parametrize("restart", [2, 6])
@pytest.mark.parametrize("seed", [False, True])
def test_gmres_right_map_preserves_physical_residual(restart, seed):
    rng = np.random.default_rng(283)
    q = rng.normal(size=(6, 3))
    d = np.arange(1., 7.)
    a = np.diag(d) + .15 * q @ q.T
    rhs = rng.normal(size=len(d))
    exact = np.linalg.solve(a, rhs)
    p = np.diag(d) + .10 * q @ q.T
    actions = []

    def matvec(x):
        actions.append(x.copy())
        return a @ x

    x0 = .9 * exact if seed else None
    info = {}
    sol, ok, count, _ = _gpu_preconditioned_gmres(
        matvec, rhs, lambda r: r/d, np, right=lambda v: np.linalg.solve(p, d*v),
        x0=x0, info=info, restart=restart, rtol=1e-11, max_iter=60,
    )
    assert ok and len(actions) == count
    if seed:
        np.testing.assert_array_equal(actions[0], x0)
        assert info["z_initial_relative_residual"] == pytest.approx(.1)
    if restart == 2:
        assert count > restart
    assert np.linalg.norm((rhs-a@sol)/d) <= 1e-11 * np.linalg.norm(rhs/d)
    np.testing.assert_allclose(sol, exact, rtol=1e-10, atol=1e-11)


def test_df_preconditioner_controls_are_opt_in():
    from deepks.deephf.gpu_method import GPUUKSDeePHF

    method = GPUUKSDeePHF.__new__(GPUUKSDeePHF)
    method.response_options = {}
    method.reference_family = "uks"
    assert "df_precond" not in method._gradient_solver_options("zvector", {})
    for value in [None, 0, 1, np.bool_(True), "auto"]:
        with pytest.raises(ValueError, match="df_precond"):
            method._gradient_solver_options("zvector", {"df_precond": value})
    with pytest.raises(ValueError, match="df_precond"):
        method._gradient_solver_options("direct", {"df_precond": True})
    method.adjoint_options = {"df_precond": True}
    assert method._gradient_solver_options("zvector", {})["df_precond"]
    assert not method._gradient_solver_options("zvector", {"df_precond": False})["df_precond"]
    method.reference_family = "rks"
    with pytest.raises(ValueError, match="UKS"):
        method._gradient_solver_options("zvector", {})


def test_df_preconditioner_is_skipped_on_zero_rhs(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from deepks.deephf import gpu_df_ks

    monkeypatch.setitem(sys.modules, "cupy", np)
    build_precond = Mock(side_effect=AssertionError("should skip preconditioner on zero RHS"))
    monkeypatch.setattr(gpu_df_ks, "_df_preconditioner", build_precond)
    mol = SimpleNamespace(natm=1)
    ref = SimpleNamespace(
        mol=mol, mo_coeff=np.eye(2)[None].repeat(2, axis=0),
        mo_occ=np.array([[1., 0.], [1., 0.]]),
        mo_energy=np.array([[-1., 1.], [-1., 1.]]),
    )
    h1 = (np.zeros((1, 3, 2, 1)), np.zeros((1, 3, 2, 1)))
    hessian = SimpleNamespace(base=ref, gen_vind=lambda *_: np.zeros_like, make_h1=lambda *_: h1)
    grad, matvecs = gpu_df_ks.solve_gpu_zvector_response(
        ref, np.zeros((2, 2, 2)), {"df_precond": True, "direct_h1": False},
        restricted=False, prepare_hessian=lambda: hessian,
        overlap_derivative=lambda *_: h1,
    )
    assert matvecs == 0
    np.testing.assert_array_equal(grad, np.zeros((1, 3)))
    build_precond.assert_not_called()


@pytest.mark.gpu
def test_df_preconditioner_against_native_vo_columns(monkeypatch):
    """Compare the Woodbury action to a dense solve built with native J/K calls."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("gpu4pyscf")
    import cupy as cp
    from gpu4pyscf.__config__ import num_devices
    from gpu4pyscf.lib import cupy_helper
    from pyscf import gto

    from deepks.deephf.capabilities import DeePHFCapabilityError
    from deepks.deephf.gpu_df_ks import build_gpu_df_ks_reference
    from deepks.deephf.gpu_uks_jk import _df_preconditioner

    if num_devices != 1:
        pytest.skip("requires a single GPU")
    mol = gto.M(atom="H 0.14 -0.22 0.93; O 0 0 0", spin=1, basis="sto-3g", verbose=0)
    mf = build_gpu_df_ks_reference(mol, xc="wb97x", disp=None, atom_grid=(50, 194))
    h = mf.Hessian()
    omega, alpha, hybrid = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
    assert omega and alpha != hybrid
    idx = cp.concatenate([cp.broadcast_to((o == 0)[:, None], (mol.nao, n)).ravel()
                          for o, n in zip(mf.mo_occ, mol.nelec)])
    d = cp.concatenate([(e[o == 0, None] - e[None, o > 0]).ravel()
                        for e, o in zip(mf.mo_energy, mf.mo_occ)])
    assert bool(cp.all(d > 0))
    columns = []

    def record_jk(*args, **kwargs):
        j, k = h.get_jk_mo(*args, **kwargs)
        _, lr = h.get_jk_mo(*args, with_j=False, omega=omega, **kwargs)
        columns.append((j[0, idx], (hybrid*k + (alpha-hybrid)*lr)[0, idx]))
        return j

    monkeypatch.setattr(h, "get_veff_resp_mo", record_jk)
    vind = h.gen_vind(mf.mo_coeff, mf.mo_occ)
    for vector in cp.eye(d.size):
        full = cp.zeros((1, idx.size))
        full[0, idx] = vector
        vind(full)
    j, k = (cp.stack(col, axis=1) for col in zip(*columns))
    p = j + cp.diag(cp.maximum(d - cp.diag(k), .25*d))
    # Force many DF blocks in both full and long-range metrics.
    monkeypatch.setattr(type(mf.with_df), "get_blksize", lambda *a, **kw: 27)
    right = _df_preconditioner(h, d)
    for x in cp.asarray(np.random.default_rng(384).normal(size=(2, d.size))):
        cp.testing.assert_allclose(right(x), cp.linalg.solve(p, d*x), rtol=1e-10, atol=1e-11)
    with pytest.raises(DeePHFCapabilityError, match="positive"):
        _df_preconditioner(h, -d)
    monkeypatch.setattr(cupy_helper, "get_avail_mem", lambda: 1)
    with pytest.raises(DeePHFCapabilityError, match="bytes"):
        _df_preconditioner(h, d)


@pytest.mark.gpu
def test_preconditioned_scanner_matches_unaccelerated_gradient():
    """Exercise the combined path, including a nonzero initial Z on the next frame."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("gpu4pyscf")
    from gpu4pyscf.__config__ import num_devices
    from pyscf import gto

    from deepks.deephf.gpu_df_ks import build_gpu_df_ks_reference
    from deepks.deephf.gpu_method import GPUUKSDeePHF
    from deepks.model import SpinCorrNet

    if num_devices != 1:
        pytest.skip("requires a single GPU")
    mol = gto.M(atom="O 0 0 0; H 0.97 0 0", basis="def2-svp", spin=1, verbose=0)
    torch.manual_seed(23)
    net = SpinCorrNet([[0, [0.6, 1.0]]], (5,)).double()
    mf = build_gpu_df_ks_reference(mol, atom_grid=(50, 194), disp=None, scf_xc=True)
    scanner = GPUUKSDeePHF(mf, net).nuc_grad_method(
        backend="zvector", direct_h1=True, direct_xc=True, cache_occ=True,
        cache_jk=True, direct_jk=True, df_precond=True, cphf_tolerance=1e-10,
    ).as_scanner(warm_start_z=True)
    displaced = mol.set_geom_(mol.atom_coords()*1.001, unit="Bohr", inplace=False)
    for molecule in (mol, displaced):
        energy, actual = scanner(molecule)
        # Compare on the identical SCF state to isolate the response.
        ref = GPUUKSDeePHF(scanner.reference, net)
        np.testing.assert_allclose(energy, ref.kernel(), rtol=0, atol=1e-10)
        expected = ref.gradient(backend="zvector", direct_h1=True, cphf_tolerance=1e-10)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
        assert scanner.reference._deepks_df_ks_spec["scf_xc"]
        assert scanner.records[-1]["z_relative_residual"] <= 1e-10
    assert scanner.records[-1]["z_start"] == "projected"
