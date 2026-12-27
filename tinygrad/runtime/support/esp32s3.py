from tinygrad.uop.ops import Ops, UOp, AxisType
from tinygrad.codegen.opt import Opt, OptOps
from tinygrad.dtype import dtypes
from tinygrad.helpers import prod

LANES_BYTES = 16
SMALL_INTS = {dtypes.int8, dtypes.uint8, dtypes.int16, dtypes.uint16}
SIMD_DTYPES = SMALL_INTS | {dtypes.int32}

def _axis_stride(idx:UOp, r:UOp) -> int|None:
  """Return constant stride of index expression `idx` with respect to range `r`, or None if non-linear/absent."""
  if idx is r: return 1
  if r not in idx.toposort(): return None
  v0 = idx.substitute({r: UOp.const(0, r.dtype)}).simplify()
  v1 = idx.substitute({r: UOp.const(1, r.dtype)}).simplify()
  diff = (v1 - v0).simplify()
  if diff.op is Ops.CONST and isinstance(diff.arg, int): return diff.arg
  return None

def _find_contiguous_io(ast:UOp, rngs:list[UOp]):
  """In postrange AST, reads are Ops.INDEX (not store dst) and writes are Ops.STORE(INDEX, val)."""
  loads: dict[UOp, list[tuple[int, object]]] = {r: [] for r in rngs}
  stores: dict[UOp, list[tuple[int, object]]] = {r: [] for r in rngs}
  store_dsts = set()
  for u in ast.toposort():
    if u.op is Ops.STORE and u.src[0].op is Ops.INDEX:
      store_dsts.add(u.src[0])
      idx = u.src[0].src[1]
      dt = u.src[1].dtype
      if dt in SIMD_DTYPES:
        for r in rngs:
          if _axis_stride(idx, r) == 1:
            stores[r].append((dt.itemsize, dt))
  for u in ast.toposort():
    if u.op is Ops.INDEX and u not in store_dsts and u.src[0].op is Ops.PARAM:
      dt = u.dtype
      if dt in SIMD_DTYPES:
        raw_idx = u.src[1]
        idx, valid = raw_idx.get_idx(), raw_idx.get_valid()
        valid_deps = set(valid.toposort()) if valid.op is not Ops.CONST else ()
        for r in rngs:
          if r not in valid_deps and _axis_stride(idx, r) == 1:
            loads[r].append((dt.itemsize, dt))
  return loads, stores

def _order_loops(k):
  stores = [u for u in k.ast.toposort() if u.op is Ops.STORE and u.src[0].op is Ops.INDEX]
  if len(stores) != 1: return
  idx = stores[0].src[0].src[1]
  non_red = [i for i in k.axes_of(AxisType.WEAK, reduce=False)]
  if len(non_red) < 2: return
  strides = {i: (_axis_stride(idx, k.rngs[i]) or 0) for i in non_red}
  order = sorted(non_red, key=lambda i: -strides[i])
  if order != non_red and len(non_red) == 2:
    try: k.apply_opt(Opt(OptOps.SWAP, non_red[0], non_red[1]))
    except Exception: pass

def optimize_esp32s3(k):
  """
  General shape- and stride-driven schedule optimizer for ESP32-S3 PIE SIMD.
  No op-specific templates, no weight peeking, no model-specific hooks.
  """
  k = k.copy()
  cores = k.ren.global_max[0] if k.ren.global_max else 1
  if cores > 1 and prod(s for s in k.full_shape if isinstance(s, int)) >= 8192:
    pre_loads, pre_stores = _find_contiguous_io(k.ast, k.rngs)
    def _preserves_simd(i:int) -> bool:
      r = k.rngs[i]
      dts = [dt for _, dt in pre_stores.get(r, [])] + [dt for _, dt in pre_loads.get(r, [])]
      if not dts: return True
      vl = LANES_BYTES // min(dt.itemsize for dt in dts)
      return (k.full_shape[i] // cores) % vl == 0
    non_red = [i for i in k.axes_of(AxisType.WEAK, reduce=False)
               if isinstance(k.full_shape[i], int) and k.full_shape[i] >= cores and k.full_shape[i] not in (1, 3)
               and all(k.rngs[i] in end.src[1:] for end in k.ast.src)]
    if non_red:
      best_g = max(non_red, key=lambda i: (_preserves_simd(i), not pre_stores.get(k.rngs[i]), k.full_shape[i] % cores == 0, k.full_shape[i]))
      try: k.apply_opt(Opt(OptOps.SPLIT, best_g, (cores, AxisType.GLOBAL, True)))
      except Exception: pass

  rngs = k.rngs
  if not rngs: return k
  contig_loads, contig_stores = _find_contiguous_io(k.ast, rngs)

  def axis_of(r:UOp) -> int|None:
    for i, kr in enumerate(k.rngs):
      if kr is r: return i
    return None

  reduce_rngs = [r for r in rngs if r in k.reduce_ranges]
  non_reduce_rngs = [r for r in rngs if r not in k.reduce_ranges]

  best_dot = None
  for r in reduce_rngs:
    small_loads = [dt for _, dt in contig_loads[r] if dt in SMALL_INTS]
    if len(small_loads) >= 2:
      itemsize = max(dt.itemsize for dt in small_loads)
      vec_len = LANES_BYTES // itemsize
      sz = r.vmax + 1 if isinstance(r.vmax, int) else 0
      if sz >= vec_len and sz % vec_len == 0:
        best_dot = (r, vec_len, sz)
        break

  best_vec_out = None
  for r in reversed(non_reduce_rngs):
    stores = contig_stores[r]
    loads = contig_loads[r]
    dts = [dt for _, dt in stores] or ([dt for _, dt in loads] if reduce_rngs else [])
    if not dts: continue
    small_dts = [dt for _, dt in loads if dt in SMALL_INTS]
    itemsize = max(dt.itemsize for dt in small_dts) if (reduce_rngs and small_dts) else max(dt.itemsize for dt in dts)
    vec_len = LANES_BYTES // itemsize
    sz = r.vmax + 1 if isinstance(r.vmax, int) else 0
    if sz >= vec_len and sz % vec_len == 0:
      best_vec_out = (r, vec_len, sz, bool(small_dts))
      break

  if reduce_rngs:
    total_reduce = 1
    for r in reduce_rngs:
      total_reduce *= (r.vmax + 1) if isinstance(r.vmax, int) else 1000

    qacc_safe = False
    if best_vec_out is not None and best_vec_out[3]:
      vec_len = best_vec_out[1]
      qacc_limit = 31 if vec_len == 16 else 511
      if total_reduce <= qacc_limit:
        qacc_safe = True

    if qacc_safe and best_vec_out is not None and best_dot is None:
      r, vec_len, sz, _ = best_vec_out
      ax = axis_of(r)
      if ax is not None:
        try: k.apply_opt(Opt(OptOps.SPLIT, ax, (vec_len, AxisType.UPCAST)))
        except Exception: pass
      # Unroll small spatial/filter reduce axes (<=5) or split a vec_len-divisible contiguous-load reduce axis for VSMULAS
      for rr in list(k.rngs):
        if rr in k.reduce_ranges:
          ax = axis_of(rr)
          rsz = rr.vmax + 1 if isinstance(rr.vmax, int) else 0
          if ax is not None and 1 < rsz <= 5:
            try: k.apply_opt(Opt(OptOps.SPLIT, ax, (rsz, AxisType.UPCAST)))
            except Exception: pass
          elif ax is not None and rsz >= vec_len and rsz % vec_len == 0 and any(dt in SMALL_INTS for _, dt in contig_loads.get(rr, [])):
            try: k.apply_opt(Opt(OptOps.SPLIT, ax, (vec_len, AxisType.UPCAST)))
            except Exception: pass
            break
      return k

    if best_dot is not None:
      r, vec_len, sz = best_dot
      ax = axis_of(r)
      used_amt = 1
      if ax is not None:
        amt = vec_len * 2 if (sz >= vec_len * 2 and sz % (vec_len * 2) == 0 and vec_len * 2 <= 32) else vec_len
        try:
          k.apply_opt(Opt(OptOps.SPLIT, ax, (amt, AxisType.UPCAST)))
          used_amt = amt
        except Exception:
          try:
            k.apply_opt(Opt(OptOps.SPLIT, ax, (vec_len, AxisType.UPCAST)))
            used_amt = vec_len
          except Exception: pass
      # Also unroll a small remaining reduce axis (e.g. kw=3 in 1x3/3x3 Conv2D or K=48=3*16) for weight hoisting + AMAC_LD fusion
      for rr in list(k.rngs):
        if rr in k.reduce_ranges and isinstance(rr.vmax, int):
          rsz = rr.vmax + 1
          if 1 < rsz <= 3 and used_amt * rsz <= vec_len * 3:
            ax = axis_of(rr)
            if ax is not None:
              try: k.apply_opt(Opt(OptOps.SPLIT, ax, (rsz, AxisType.UPCAST)))
              except Exception: pass
              break
      return k

    if best_vec_out is not None:
      r, vec_len, sz, has_small = best_vec_out
      ax = axis_of(r)
      if ax is not None:
        try: k.apply_opt(Opt(OptOps.SPLIT, ax, (vec_len, AxisType.UPCAST)))
        except Exception: pass
      # For large-K reductions with small-int inputs (e.g. Attention Q@K, untransposed MatMul),
      # split K by vec_len (16 for i8, 8 for i16) to trigger Chunked QACC + VSMULAS!
      if has_small:
        qacc_limit = 31 if vec_len == 16 else 511
        split_done = False
        for rr in list(k.rngs):
          if rr in k.reduce_ranges:
            ax = axis_of(rr)
            rsz = rr.vmax + 1 if isinstance(rr.vmax, int) else 0
            if ax is not None and rsz >= vec_len and rsz % vec_len == 0:
              try:
                k.apply_opt(Opt(OptOps.SPLIT, ax, (vec_len, AxisType.UPCAST)))
                split_done = True
              except Exception: pass
              break
        if not split_done:
          # General Chunked QACC divisor selection: find largest divisor d in [4, min(16, qacc_limit)]
          # of any reduce axis (e.g. kw=7 in 7x7 DWConv, d=11 in K=33 MatMul) to trigger Chunked QACC.
          best_choice = None
          max_d = min(16, qacc_limit)
          for rr in list(k.rngs):
            if rr in k.reduce_ranges and isinstance(rr.vmax, int):
              rsz = rr.vmax + 1
              for d in range(min(rsz, max_d), 3, -1):
                if rsz % d == 0:
                  if best_choice is None or d > best_choice[0]:
                    best_choice = (d, rr)
                  break
          if best_choice is not None:
            d, rr = best_choice
            ax = axis_of(rr)
            if ax is not None:
              try: k.apply_opt(Opt(OptOps.SPLIT, ax, (d, AxisType.UPCAST)))
              except Exception: pass
      return k
  else:
    if best_vec_out is not None:
      r, vec_len, sz, _ = best_vec_out
      ax = axis_of(r)
      if ax is not None:
        try: k.apply_opt(Opt(OptOps.SPLIT, ax, (vec_len, AxisType.UPCAST)))
        except Exception: pass
    else:
      _order_loops(k)
      # Non-multiple-of-vec_len contiguous axis: PADTO + SPLIT for predicated vector main+tail
      for r in reversed(non_reduce_rngs):
        stores = contig_stores[r]
        loads = contig_loads[r]
        dts = [dt for _, dt in stores] or [dt for _, dt in loads]
        if not dts: continue
        itemsize = max(dt.itemsize for dt in dts)
        vec_len = LANES_BYTES // itemsize
        sz = r.vmax + 1 if isinstance(r.vmax, int) else 0
        if sz > vec_len and sz % vec_len != 0:
          ax = axis_of(r)
          if ax is not None:
            try:
              k.apply_opt(Opt(OptOps.PADTO, ax, vec_len))
              k.apply_opt(Opt(OptOps.SPLIT, ax, (vec_len, AxisType.UPCAST)))
            except Exception: pass
          break
  return k
