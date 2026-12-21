"""Shared inference-only fp16 views of the projections that inference autocast runs in float16.

Source parameters remain fp32 for retries. In-place mutation of fitted weights is unsupported;
device moves and replaced parameters invalidate the shared view on the next fit.
"""

import copy
import weakref

import torch


# fp16 views of the projections, per source network: classifiers sharing one folded network (AutoGluon
# SharedWeights, one classifier per bagging fold) reuse the same view instead of rebuilding it at every fit
# (~9 ms on an RX 7900 XT, the whole fp16 fit overhead on small tables). The signature catches device moves and
# replaced parameters; in-place edits of the weights of a fitted network remain unsupported (see _inference_net).
_FP16_VIEWS = weakref.WeakKeyDictionary()
# Modules whose projections inference keeps in float32 (autocast disabled): never converted.
_FP32_MODULES = ("decoder", "reg")


def _iter_modules_fast(root, skip_attrs=()):
    """Iterative unique submodule walk without named_modules string formatting (~10x faster)."""
    skip_ids = set()
    for name in skip_attrs:
        sub = getattr(root, name, None)
        if isinstance(sub, torch.nn.Module):
            skip_ids.add(id(sub))
    seen = {id(root)}
    stack = [root]
    while stack:
        m = stack.pop()
        if id(m) in skip_ids:
            continue
        yield m
        for child in m._modules.values():
            if child is not None:
                cid = id(child)
                if cid not in seen:
                    seen.add(cid)
                    stack.append(child)


def _half_linears(net):
    """The projections an fp16 view stores in half precision: every nn.Linear that inference autocast runs in
    float16 (blocks, cell embedding, categorical adapter, attention scaling MLPs). Autocast would cast their
    float32 weights at every call, with the same rounding as one cast here; the retrieval decoder and the
    regression modules run in float32 and stay shared."""
    return [m for m in _iter_modules_fast(net, _FP32_MODULES) if isinstance(m, torch.nn.Linear)]


def _half_signature(net):
    sig = []
    for m in _iter_modules_fast(net, _FP32_MODULES):
        if isinstance(m, torch.nn.Linear):
            w = m.weight
            if w is not None:
                sig.append((w.data_ptr(), w.device, w.dtype, w.shape))
            b = m.bias
            if b is not None:
                sig.append((b.data_ptr(), b.device, b.dtype, b.shape))
    return tuple(sig)


def shared_fp16_view(net):
    """Return the cached view, sharing untouched modules and tensors with net."""
    signature = _half_signature(net)
    cached = _FP16_VIEWS.get(net)
    if cached is not None and cached[1] == signature:
        half = cached[0]
    else:
        # Copy only the converted projections and the modules that contain them, sharing every other module
        # and all weights/buffers. Extra storage is 2 bytes per converted parameter, not a second network.
        converted = {id(m) for m in _half_linears(net)}
        memo = {id(t): t for t in list(net.parameters()) + list(net.buffers())}
        for module in net.modules():
            if not any(id(m) in converted for m in module.modules()):
                memo[id(module)] = module
        half = copy.deepcopy(net, memo)
        with torch.inference_mode(False), torch.no_grad():
            for linear in _half_linears(half):
                linear.weight = torch.nn.Parameter(linear.weight.detach().half(), requires_grad=False)
                if linear.bias is not None:
                    linear.bias = torch.nn.Parameter(linear.bias.detach().half(), requires_grad=False)
        half.eval()  # inference-only view, whatever the source network's mode when it was built
        _FP16_VIEWS[net] = (half, signature)
    return half


# Inference copies of a user-supplied network, per source module, torch device and folding. Every fit used to
# deep-copy the source and fold the copy again (~30 ms for the 27.5M model on an RX 7900 XT, a third of a
# 1000-row fit); estimators built from the same source (AutoGluon SharedWeights, one estimator per fold) now
# share one copy. The signature covers every parameter and buffer of the source (storage, version counter,
# device, dtype, shape), so an in-place edit or a device move of the source builds a new copy. The shared
# copies are never moved in place: the estimators' to() copies them first (_owned_for_move).
_INFERENCE_NETS = weakref.WeakKeyDictionary()
# every shared copy ever handed out: it stays shared by its estimators after the cache entry is replaced
_SHARED = weakref.WeakSet()


def _source_signature(module):
    """None when a tensor has no version counter (created under torch.inference_mode): not cacheable."""
    seen_m = {id(module)}
    seen_t = set()
    sig = []
    stack = [module]
    while stack:
        m = stack.pop()
        for p in m._parameters.values():
            if p is not None:
                pid = id(p)
                if pid not in seen_t:
                    seen_t.add(pid)
                    if p.is_inference():
                        return None
                    sig.append((p.data_ptr(), p._version, p.device, p.dtype, p.shape))
        for b in m._buffers.values():
            if b is not None:
                bid = id(b)
                if bid not in seen_t:
                    seen_t.add(bid)
                    if b.is_inference():
                        return None
                    sig.append((b.data_ptr(), b._version, b.device, b.dtype, b.shape))
        for child in m._modules.values():
            if child is not None:
                cid = id(child)
                if cid not in seen_m:
                    seen_m.add(cid)
                    stack.append(child)
    return tuple(sig)


def shared_inference_nets(source, torch_device, fold):
    """(model, net) for a user-supplied torch module: model is an eval copy of source on torch_device, net is
    model.folded() when fold else model. Copies are cached per (source, device, fold) and reused while source
    is unchanged; LIGHTPFN_FUSE_DISABLE=netcache rebuilds them at every call (the previous behaviour)."""
    from .model.layers import fuse_enabled

    def build():
        model = copy.deepcopy(source).to(torch_device).eval()
        return model, (model.folded() if fold else model)

    if not fuse_enabled("netcache"):
        return build()
    try:
        per_source = _INFERENCE_NETS.setdefault(source, {})
    except TypeError:  # not weak-referenceable
        return build()
    key = (str(torch.device(torch_device)), bool(fold))
    signature = _source_signature(source)
    if signature is None:
        per_source.pop(key, None)
        return build()
    cached = per_source.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1], cached[2]
    model, net = build()
    _SHARED.update((model, net))
    per_source[key] = (signature, model, net)
    return model, net


def is_shared_inference_net(module):
    return isinstance(module, torch.nn.Module) and module in _SHARED


def source_state(model):
    """Part of an estimator's backend key: changes when the supplied network's weights are replaced or edited
    through autograd-tracked operations. Tensors made under inference_mode have no version counter: for them only
    a replacement (storage, device, dtype, shape) is seen."""
    if not isinstance(model, torch.nn.Module):
        return None
    signature = _source_signature(model)
    if signature is not None:
        return signature
    return tuple((t.data_ptr(), t.device, t.dtype, t.shape) for t in (*model.parameters(), *model.buffers()))


def owned_for_move(module):
    """module itself, or a private copy when it is a cached shared network (never move it in place)."""
    return copy.deepcopy(module) if is_shared_inference_net(module) else module
