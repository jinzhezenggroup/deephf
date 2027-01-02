"""Numerical equivalence and solve-local lifetime of the UKS XC response."""

import gc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pyscf import gto

from deepks.deephf.gpu_df_ks import build_gpu_df_ks_reference
from deepks.deephf.gpu_method import GPUUKSDeePHF
from deepks.deephf.capabilities import DeePHFCapabilityError
from deepks.deephf.gpu_uks_xc import (
    UKSXCResponse, _gga_weights, _response_weights, scf_xc_context, uks_xc_response,
)
from deepks.model import SpinCorrNet


def test_response_weights_skip_fully_screened_middle_block():
    grids = SimpleNamespace(size=5, weights=np.arange(1., 6.))
    ni = SimpleNamespace(gdftopt=SimpleNamespace(_sorted_mol=object()))
    np.testing.assert_array_equal(_response_weights(ni, grids, 5, np), grids.weights)

    def blocks(mol, grid, **kwargs):
        assert mol is ni.gdftopt._sorted_mol and grid is grids
        for start, mask in [(0, [0]), (2, []), (4, [1])]:
            yield None, np.asarray(mask), grid.weights[start:start+2], None

    ni.block_loop = blocks
    np.testing.assert_array_equal(_response_weights(ni, grids, 3, np), [1., 2., 5.])
    with pytest.raises(DeePHFCapabilityError, match="sizes differ"):
        _response_weights(ni, grids, 4, np)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_gga_spin_coupling_and_grid_offsets():
    """An asymmetric test kernel detects input/output axis swaps even at the tail."""
    import cupy as cp

    rng = np.random.default_rng(302)
    fxc = rng.normal(size=(2, 4, 2, 4, 4231))
    data = cp.asarray(fxc)
    for start, stop in ((0, 4096), (4096, 4231), (4230, 4231)):
        rho = rng.normal(size=(2, 4, stop - start))
        expected = np.einsum("tysxg,sxg->tyg", fxc[..., start:stop], 2 * rho)
        expected[:, 0] *= .5
        actual = _gga_weights(cp.asarray(rho), data, start)
        np.testing.assert_allclose(cp.asnumpy(actual), expected, rtol=2e-14, atol=2e-14)

    block = cp.zeros((2, 4, 8))
    for bad, offset in ((block, -1), (block, 4224), (block[..., ::2], 0), (block.astype(cp.float32), 0)):
        with pytest.raises(DeePHFCapabilityError, match="packed"):
            _gga_weights(bad, data, offset)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_uks_xc_options_on_same_doublet(monkeypatch):
    """Exercise all four paths on one reference, then restore the native path."""
    pytest.importorskip("gpu4pyscf")
    import cupy as cp
    from gpu4pyscf.dft import numint

    if numint.num_devices != 1:
        pytest.skip("requires single-device GPU4PySCF")

    # Unequal spin occupations, nontrivial shell sorting and multiple grid blocks.
    mol = gto.M(atom="H 0.97 0 0; O 0 0 0; H -0.23 0.94 0",
                charge=1, spin=1, basis="def2-svp", verbose=0)
    mf = build_gpu_df_ks_reference(mol, xc="wb97x", disp=None, atom_grid=(50, 194))
    assert mf.grids.size > numint.MIN_BLK_SIZE
    torch.manual_seed(23)
    method = GPUUKSDeePHF(mf, SpinCorrNet([[0, [0.6, 1.0]]], (5,)).double())
    # Check the entire operator (including occupied rows) independently of
    # the network's particular right-hand side and the GMRES stopping point.
    hessian = method._prepare_hessian_driver()
    vind = hessian.gen_vind(mf.mo_coeff, mf.mo_occ)
    rng = np.random.default_rng(813)
    probes = cp.asarray(rng.standard_normal((2, mol.nao * mol.nelectron)))
    expected = [vind(x) for x in probes]
    # gen_vind aligns beta columns to alpha. Deliberately poison unused
    # padding and use a second perturbation to catch stale trial projections.
    response = UKSXCResponse(hessian, direct_xc=True, cache_occ=True)
    na, nb = mol.nelec
    assert na > nb
    with pytest.raises(DeePHFCapabilityError, match="shape"):
        response.apply(SimpleNamespace(mo1=cp.zeros((2, 1, mol.nao, nb))))
    with cp.cuda.Stream(non_blocking=True):
        with pytest.raises(DeePHFCapabilityError, match="default CUDA stream"):
            UKSXCResponse(hessian, direct_xc=True, cache_occ=True)
        with pytest.raises(DeePHFCapabilityError, match="default CUDA stream"):
            with scf_xc_context(mf):
                pytest.fail("unsafe XC override installed")
    for _ in range(2):
        trial = cp.asarray(rng.standard_normal((2, 1, mol.nao, na)))
        ref = response.apply(SimpleNamespace(mo1=trial))
        trial[1, 0, :, nb:] = cp.nan
        actual = response.apply(SimpleNamespace(mo1=trial))
        assert cp.isfinite(actual).all()
        cp.testing.assert_allclose(actual, ref, rtol=1e-12, atol=1e-12)
    del response
    with pytest.raises(RuntimeError, match="interrupted"):
        with uks_xc_response(hessian, dict(direct_xc=True, cache_occ=True)):
            for x, y in zip(probes, expected):
                cp.testing.assert_allclose(vind(x), y, rtol=1e-11, atol=1e-11)
            raise RuntimeError("interrupted")
    assert "get_veff_resp_mo" not in vars(hessian)

    apply = UKSXCResponse.apply
    seen = []
    cached_blocks = []

    def observe(response, *args, **kwargs):
        assert response.direct is direct
        assert (response.projections is not None) is cache
        if seen:
            assert seen[0]() is response
        seen.append(weakref.ref(response))
        result = apply(response, *args, **kwargs)
        if cache:
            blocks = list(response.projections.values())
            if not cached_blocks:
                assert len(blocks) > 1
                cached_blocks.extend(weakref.ref(block[0]) for block in blocks)
            assert all(ref() is block[0] for ref, block in zip(cached_blocks, blocks, strict=True))
        return result

    monkeypatch.setattr(UKSXCResponse, "apply", observe)
    native = method.gradient(backend="zvector", direct_h1=True)
    assert not seen and native.shape == (mol.natm, 3) and np.isfinite(native).all()
    for direct, cache in ((True, False), (False, True), (True, True)):
        gradient = method.gradient(backend="zvector", direct_h1=True,
                                   direct_xc=direct, cache_occ=cache)
        np.testing.assert_allclose(gradient, native, rtol=0, atol=1e-7)
        # Include the final residual/occupied-block evaluation after GMRES.
        assert len(seen) == method.operation_counts["gpu_zvector_matvecs"] + 1 > 2
        gc.collect()
        assert seen[0]() is None
        assert all(ref() is None for ref in cached_blocks)
        cached_blocks.clear()
        seen.clear()

    restored = method.gradient(backend="zvector", direct_h1=True)
    assert not seen and mf.cphf_grids is None
    np.testing.assert_allclose(restored, native, rtol=0, atol=1e-7)


@pytest.mark.parametrize("name", ["direct_xc", "cache_occ"])
def test_xc_controls_require_uks_zvector_and_boolean(name):
    method = GPUUKSDeePHF.__new__(GPUUKSDeePHF)
    method.response_options = {}
    for bad in (0, 1, None, "yes"):
        with pytest.raises(ValueError, match=name):
            method._gradient_solver_options("zvector", {name: bad})
    with pytest.raises(ValueError, match=name):
        method._gradient_solver_options("direct", {name: True})
    method.reference_family = "rks"
    with pytest.raises(ValueError, match="UKS"):
        method._gradient_solver_options("zvector", {name: True})


@pytest.mark.parametrize("hybrid,rsh,expected_calls,expected_val", [
    (False, (0.0, 0.0, 0.0), [(True, False, None)], 11.0),
    (True, (0.0, 0.25, 0.25), [(True, True, None)], 11.0 - 0.25 * 4.0),
    (True, (0.3, 1.0, 0.2), [(True, True, None), (False, True, 0.3)], 11.0 - 0.2 * 4.0 - 0.8 * 5.0),
    (True, (0.4, 1.0, 0.0), [(True, False, None), (False, True, 0.4)], 11.0 - 1.0 * 5.0),
    (True, (0.3, 5e-11, 0.0), [(True, False, None), (False, True, 0.3)], 11.0 - 5e-11 * 5.0),
    (True, (0.3, 1.0, 1.0), [(True, True, None)], 11.0 - 1.0 * 4.0),
])
def test_uks_xc_effective_potential_rsh_routing(hybrid, rsh, expected_calls, expected_val):
    response = UKSXCResponse.__new__(UKSXCResponse)
    response.hybrid = hybrid
    response.rsh = rsh
    response.apply = lambda dms: np.array([[1.0]])
    calls = []

    def get_jk_mo(mol, dms, mo_coeff, mo_occ, hermi=1, with_j=True, with_k=True, omega=None):
        calls.append((with_j, with_k, omega))
        j = np.array([[10.0]]) if with_j else None
        k = (np.array([[5.0]]) if omega else np.array([[4.0]])) if with_k else None
        return j, k

    hessian = SimpleNamespace(get_jk_mo=get_jk_mo)
    actual = response.effective_potential(hessian, None, None, None, None, hermi=1)
    assert calls == expected_calls
    np.testing.assert_allclose(actual, [[expected_val]], rtol=1e-15, atol=1e-15)


def test_uks_xc_guards_cache_occ_memory_and_finally_cleanup(monkeypatch):
    import sys

    stream_ptr = [0]
    pool_state = [0, 0]

    class FakeCupy:
        float64 = np.float64
        cuda = SimpleNamespace(
            get_current_stream=lambda: SimpleNamespace(ptr=stream_ptr[0]),
            Stream=SimpleNamespace(null=SimpleNamespace(ptr=0)),
        )
        asarray = staticmethod(np.asarray)
        ascontiguousarray = staticmethod(np.ascontiguousarray)
        concatenate = staticmethod(np.concatenate)
        get_default_memory_pool = staticmethod(
            lambda: SimpleNamespace(get_limit=lambda: pool_state[0], used_bytes=lambda: pool_state[1])
        )

    FakeHess = type("Hessian", (), {})
    FakeNumInt = type("NumInt", (), {})
    avail_mem = [10**9]
    monkeypatch.setitem(sys.modules, "cupy", FakeCupy)
    monkeypatch.setitem(sys.modules, "gpu4pyscf.df.hessian", SimpleNamespace(uks=SimpleNamespace(Hessian=FakeHess)))
    monkeypatch.setitem(sys.modules, "gpu4pyscf.dft", SimpleNamespace(numint=SimpleNamespace(NumInt=FakeNumInt, num_devices=1)))
    monkeypatch.setitem(sys.modules, "gpu4pyscf.lib.cupy_helper", SimpleNamespace(get_avail_mem=lambda: avail_mem[0]))

    def make_hessian(*, custom_ni=False, only_dfj=False):
        ni_cls = type("SubNumInt", (FakeNumInt,), {}) if custom_ni else FakeNumInt
        ni = ni_cls()
        ni._xc_type = lambda xc: "GGA"
        ni.gdftopt = SimpleNamespace(sort_orbitals=lambda x, axis=None: x)
        ni.cache_xc_kernel = lambda *a: (None, None, np.ones((2, 4, 2, 4, 8)))
        ni.rsh_and_hybrid_coeff = lambda xc, spin: (0.0, 0.0, 0.0)
        ni.libxc = SimpleNamespace(is_hybrid_xc=lambda xc: False)
        mf = SimpleNamespace(
            _numint=ni, xc="pbe", mol=SimpleNamespace(spin=1), only_dfj=only_dfj,
            do_nlc=lambda: False, cphf_grids=None,
            grids=SimpleNamespace(size=8, coords=np.zeros((8, 3)), weights=np.ones(8)),
            mo_coeff=np.eye(2)[None].repeat(2, axis=0),
            mo_occ=np.array([[1.0, 0.0], [1.0, 0.0]]),
        )
        h = FakeHess()
        h.base = mf
        return h

    with pytest.raises(DeePHFCapabilityError, match="single-GPU"):
        UKSXCResponse(make_hessian(custom_ni=True), direct_xc=True, cache_occ=False)
    with pytest.raises(DeePHFCapabilityError, match="single-GPU"):
        UKSXCResponse(make_hessian(only_dfj=True), direct_xc=True, cache_occ=False)

    avail_mem[0] = 1
    with pytest.raises(DeePHFCapabilityError, match="occupied cache needs"):
        UKSXCResponse(make_hessian(), direct_xc=False, cache_occ=True)

    # Pool headroom tighter than get_avail_mem triggers the guard via used_bytes().
    # 512-byte cache fits in 4096 // 4 = 1024 B at zero usage, but not at 2052 B used.
    avail_mem[0] = 10**9
    pool_state[:] = [4096, 0]
    UKSXCResponse(make_hessian(), direct_xc=False, cache_occ=True)
    pool_state[:] = [4096, 2052]
    with pytest.raises(DeePHFCapabilityError, match="occupied cache needs"):
        UKSXCResponse(make_hessian(), direct_xc=False, cache_occ=True)
    pool_state[:] = [0, 0]

    avail_mem[0] = 10**9
    h = make_hessian()
    resp = UKSXCResponse(h, direct_xc=False, cache_occ=True)
    with pytest.raises(DeePHFCapabilityError, match="perturbation of shape"):
        resp.apply(SimpleNamespace())
    stream_ptr[0] = 7
    with pytest.raises(DeePHFCapabilityError, match="default CUDA stream"):
        resp.apply(SimpleNamespace(mo1=np.zeros((2, 1, 2, 1))))
    stream_ptr[0] = 0

    holder = []
    with pytest.raises(RuntimeError, match="boom"):
        with uks_xc_response(h, {"direct_xc": False, "cache_occ": True}):
            owner = h.get_veff_resp_mo.func.__self__
            owner.projections[0] = (np.zeros((4, 1, 8)), np.zeros((4, 1, 8)))
            holder.append(owner)
            raise RuntimeError("boom")
    assert "get_veff_resp_mo" not in vars(h)
    assert holder[0].projections == {} and holder[0].weighted_fxc is None
