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


def test_direct_jk_rejects_multi_gpu_before_gmres(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    df_cls = type("DF", (), {"__module__": "gpu4pyscf.df.df"})
    monkeypatch.setitem(sys.modules, "cupy", np)
    monkeypatch.setitem(sys.modules, "gpu4pyscf.__config__", SimpleNamespace(num_devices=2))
    mol = SimpleNamespace(natm=1)
    ref = SimpleNamespace(
        mol=mol, xc="wb97x", with_df=df_cls(),
        mo_coeff=np.eye(2)[None].repeat(2, axis=0),
        mo_occ=np.array([[1., 0.], [1., 0.]]),
        mo_energy=np.array([[-1., 1.], [-1., 1.]]),
    )
    hessian = SimpleNamespace(base=ref, gen_vind=Mock())
    with pytest.raises(DeePHFCapabilityError, match="single-GPU"):
        gpu_df_ks.solve_gpu_zvector_response(
            ref, np.zeros((2, 2, 2)), {"direct_jk": True, "direct_h1": True},
            restricted=False, prepare_hessian=lambda: hessian, overlap_derivative=None,
        )
    hessian.gen_vind.assert_not_called()


def test_cache_jk_pure_gga_reuse_atomic_retry_and_memory_guard(monkeypatch):
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace
    from deepks.deephf.gpu_uks_jk import UKSJKResponse

    def contract(expr, a, b, beta=0, out=None):
        val = np.einsum(expr, a, b)
        if out is not None:
            if beta:
                out[...] = beta * out + val
            else:
                out[...] = val
            return out
        return val

    avail_mem = [10**9]
    pool_state = [0, 0]
    fake_cp = SimpleNamespace(
        float64=np.float64,
        zeros_like=np.zeros_like,
        concatenate=np.concatenate,
        einsum=np.einsum,
        get_default_memory_pool=lambda: SimpleNamespace(
            get_limit=lambda: pool_state[0], used_bytes=lambda: pool_state[1]
        ),
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    monkeypatch.setitem(sys.modules, "gpu4pyscf.__config__", SimpleNamespace(num_devices=1))
    monkeypatch.setitem(
        sys.modules, "gpu4pyscf.lib.cupy_helper",
        SimpleNamespace(contract=contract, get_avail_mem=lambda: avail_mem[0]),
    )
    FakeHess = type("Hessian", (), {})
    monkeypatch.setitem(sys.modules, "gpu4pyscf.df.hessian", SimpleNamespace(uks=SimpleNamespace(Hessian=FakeHess)))

    rng = np.random.default_rng(719)
    nao, naux = 4, 6
    raw = rng.normal(size=(naux, nao, nao))
    b_full = 0.5 * (raw + raw.swapaxes(1, 2))
    mo_coeff = np.stack([np.linalg.qr(rng.normal(size=(nao, nao)))[0] for _ in range(2)])
    occ_a = mo_coeff[0, :, :2]
    occ_b = np.pad(mo_coeff[1, :, :1], ((0, 0), (0, 1)))
    occupied = np.stack([occ_a, occ_b], axis=0)
    trial = rng.normal(size=(2, 1, nao, 2))
    trial[1, 0, :, 1] = 0.0

    mol = SimpleNamespace(nao=nao, nelec=(2, 1))
    fail_second_block = [True]
    loop_calls = [0]

    class FakeDF:
        def __init__(self):
            self.mol = mol
            self._cderi = {0: np.zeros((naux, nao * (nao + 1) // 2))}

        def get_blksize(self, mem_fraction=0.2):
            return 3

        @contextmanager
        def range_coulomb(self, omega):
            yield self

        def loop(self, blksize=None):
            loop_calls[0] += 1
            for start in range(0, naux, blksize):
                if fail_second_block[0] and start > 0:
                    raise RuntimeError("transient OOM")
                yield b_full[start:start + blksize], None

    mf = SimpleNamespace(mol=mol, mo_coeff=mo_coeff, with_df=FakeDF())
    hessian = FakeHess()
    hessian.base = mf
    response = UKSJKResponse(hessian)
    dms = SimpleNamespace(mo1=trial, occ_coeff=occupied)

    # Mid-loop error must not commit partial blocks.
    with pytest.raises(RuntimeError, match="transient OOM"):
        response.apply(mol, dms, mo_coeff, None, with_j=True, with_k=False)
    assert response.blocks == {}

    # Retry succeeds and populates the full pure-GGA cache.
    fail_second_block[0] = False
    vj1, vk1 = response.apply(mol, dms, mo_coeff, None, with_j=True, with_k=False)
    assert vk1 is None and loop_calls[0] == 2
    assert (None, False) in response.blocks

    # Second call reuses cached bo without invoking df.loop again.
    vj2, vk2 = response.apply(mol, dms, mo_coeff, None, with_j=True, with_k=False)
    assert vk2 is None and loop_calls[0] == 2
    np.testing.assert_allclose(vj1, vj2, rtol=1e-14, atol=1e-14)

    # Compare against explicit AO Coulomb response.
    dm1 = np.einsum("spi,sqi->spq", trial[:, 0], occupied)
    dm1 = dm1 + dm1.swapaxes(1, 2)
    j_ao = np.einsum("Lpq,Lrs,rs->pq", b_full, b_full, dm1.sum(axis=0))
    expected = np.concatenate([
        (mo_coeff[0].T @ j_ao @ mo_coeff[0, :, :2]).ravel(),
        (mo_coeff[1].T @ j_ao @ mo_coeff[1, :, :1]).ravel(),
    ])[None, :]
    np.testing.assert_allclose(vj1, expected, rtol=1e-12, atol=1e-12)

    # Memory guard rejects oversized cache cleanly (device free or pool headroom).
    response.blocks.clear()
    avail_mem[0] = 1
    with pytest.raises(DeePHFCapabilityError, match="bytes"):
        response.apply(mol, dms, mo_coeff, None, with_j=True, with_k=False)
    avail_mem[0] = 10**9
    # 768-byte cache fits within 4096 // 4 = 1024 B when pool usage is zero,
    # but exceeds (4096 - 2048) // 4 = 512 B once usage reduces headroom.
    pool_state[:] = [4096, 0]
    response.apply(mol, dms, mo_coeff, None, with_j=True, with_k=False)
    response.blocks.clear()
    pool_state[:] = [4096, 2048]
    with pytest.raises(DeePHFCapabilityError, match="bytes"):
        response.apply(mol, dms, mo_coeff, None, with_j=True, with_k=False)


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
