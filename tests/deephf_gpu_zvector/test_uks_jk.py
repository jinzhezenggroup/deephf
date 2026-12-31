"""DF-UKS orbital-response and nuclear-derivative J/K regression checks."""

import weakref

import numpy as np
import pytest
import torch
from pyscf import gto

from deepks.deephf import gpu_df_ks
from deepks.deephf.capabilities import DeePHFCapabilityError
from deepks.deephf.gpu_method import GPUUKSDeePHF
from deepks.model import SpinCorrNet


@pytest.mark.parametrize("name", ["cache_jk", "direct_jk"])
def test_uks_jk_controls(name):
    method = GPUUKSDeePHF.__new__(GPUUKSDeePHF)
    method.response_options = {}
    for bad in (None, 0, 1, "true", np.bool_(True)):
        with pytest.raises(ValueError, match=name):
            method._gradient_solver_options("zvector", {name: bad})
    with pytest.raises(ValueError, match=name):
        method._gradient_solver_options("direct", {name: True})
    method.reference_family = "rks"
    with pytest.raises(ValueError, match="UKS"):
        method._gradient_solver_options("zvector", {name: True})


def test_direct_jk_requires_direct_h1_after_merging_options():
    method = GPUUKSDeePHF.__new__(GPUUKSDeePHF)
    method.response_options = {}
    method.adjoint_options = {"direct_jk": True}
    with pytest.raises(ValueError, match="direct_h1"):
        method._gradient_solver_options("zvector", {"direct_h1": False})


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_uks_jk_response_and_gradients_on_same_doublet(monkeypatch):
    """Exercise both exchange ranges and unequal occupations on a shared SCF root."""
    pytest.importorskip("gpu4pyscf")
    import cupy as cp
    from gpu4pyscf.__config__ import num_devices

    from deepks.deephf.gpu_uks_jk import UKSJKResponse, uks_jk_response

    if num_devices != 1:
        pytest.skip("requires single-device GPU4PySCF")
    mol = gto.M(atom="H 0.14 -0.22 0.93; O 0 0 0", spin=1, basis="def2-svp", verbose=0)
    mf = gpu_df_ks.build_gpu_df_ks_reference(mol, xc="wb97x", disp=None, atom_grid=(50, 194))
    assert mol.nelec == (5, 4)
    torch.manual_seed(23)
    method = GPUUKSDeePHF(mf, SpinCorrNet([[0, [0.6, 1.0]]], (5,)).double())
    hessian = method._prepare_hessian_driver()
    # direct_jk can be used without the cache. Reject incompatible source
    # orbitals before padding them in a real double-precision workspace.
    for dtype in (cp.float32, cp.complex128):
        with monkeypatch.context() as patch:
            patch.setattr(mf, "mo_coeff", mf.mo_coeff.astype(dtype))
            with pytest.raises(DeePHFCapabilityError, match="float64 reference orbitals"):
                gpu_df_ks.solve_gpu_zvector_response(
                    mf, None, {"direct_jk": True}, restricted=False,
                    prepare_hessian=lambda: hessian, overlap_derivative=None,
                )
    vind = hessian.gen_vind(mf.mo_coeff, mf.mo_occ)
    original = hessian.get_jk_mo
    # Keep occupied rows in both inputs and outputs. These enter the final
    # overlap contribution, even though GMRES iterates on VO rows only.
    rng = np.random.default_rng(317)
    probes = cp.asarray(rng.standard_normal((2, mol.nao * mol.nelectron)))
    expected = [vind(x) for x in probes]
    with uks_jk_response(hessian):
        assert hessian.get_jk_mo != original
        owner = hessian.get_jk_mo.__self__
        cached = {}
        for x, y in zip(probes, expected, strict=True):
            cp.testing.assert_allclose(vind(x), y, rtol=1e-11, atol=1e-11)
            # Both Coulomb ranges have their own metric and projection.
            assert len(owner.blocks) == 2
            for key, (_, blocks) in owner.blocks.items():
                projection = blocks[0][0]
                assert cached.setdefault(key, weakref.ref(projection))() is projection
        del blocks, projection
    assert not owner.blocks and all(ref() is None for ref in cached.values())
    assert hessian.get_jk_mo == original
    with pytest.raises(RuntimeError, match="interrupted"):
        with uks_jk_response(hessian):
            vind(probes[0])
            raise RuntimeError("interrupted")
    assert hessian.get_jk_mo == original and "get_jk_mo" not in vars(hessian)

    # Verify routing too: silently falling back to the reference algorithm
    # would otherwise satisfy all numerical comparisons.
    apply = UKSJKResponse.apply
    derivative = gpu_df_ks._direct_jk_contraction
    calls = set()

    def observe_response(*args, **kwargs):
        calls.add("cache_jk")
        return apply(*args, **kwargs)

    def observe_derivative(*args, **kwargs):
        calls.add("direct_jk")
        return derivative(*args, **kwargs)

    monkeypatch.setattr(UKSJKResponse, "apply", observe_response)
    monkeypatch.setattr(gpu_df_ks, "_direct_jk_contraction", observe_derivative)
    controls = dict(backend="zvector", direct_h1=True, direct_xc=True, cache_occ=True)
    baseline = method.gradient(**controls)
    assert not calls and baseline.shape == (mol.natm, 3) and np.isfinite(baseline).all()
    for cache, direct in ((True, False), (False, True), (True, True), (False, False)):
        calls.clear()
        flags = dict(cache_jk=cache, direct_jk=direct)
        gradient = method.gradient(**controls, **flags)
        assert calls == {name for name, enabled in flags.items() if enabled}
        np.testing.assert_allclose(gradient, baseline, rtol=0, atol=1e-7)
