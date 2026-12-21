"""Score local candidates without a global sort; reduce equal costs by heap order."""
import torch
import triton
import triton.language as tl


@triton.jit
def _global(T, C, Count, Out, Valid, WIDTH: tl.constexpr, W: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    slots = tl.arange(0, B)
    batch = row // WIDTH
    valid = row % WIDTH < tl.load(Count + batch)
    node = tl.load(T + row * W + slots, slots < W, other=-1)
    rule = tl.load(C + batch * K + tl.maximum(node, 0), valid & (node >= 0) & (slots < W), other=0)
    # Padding needs a valid topology during packed reachability calculation.
    dummy = tl.where(slots < K, 0, tl.where(slots <= 2 * K, -2, -1))
    tl.store(Out + row * W + slots, tl.where(valid, tl.where(node >= 0, rule, node), dummy), slots < W)
    tl.store(Valid + row, valid)


@triton.jit
def _lex(Cost, Trees, Indices, Output, N, W: tl.constexpr, FIRST: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    active = i < N
    if FIRST:
        idx = i
    else:
        idx = tl.load(Indices + i, active, other=0)
    c = tl.load(Cost + idx, active, other=0x7fffffffffffffff)
    active = active & (c == tl.min(c,0))
    for col in range(W):
        val = tl.load(Trees + idx.to(tl.int64)*W + col, active, other=2147483647)
        active = active & (val == tl.min(val,0))
    tl.store(Output + tl.program_id(0), tl.min(tl.where(active,idx,2147483647),0))


def materialize(t,c,counts):
    b,width,w = t.shape
    out=t.new_empty((b*width,w))
    valid=t.new_empty((len(out),),dtype=torch.bool)
    _global[(len(out),)](t.contiguous(),c.contiguous(),counts,out,valid,width,w,c.size(1),triton.next_power_of_2(w))
    return out,valid


def winner(costs,trees):
    n=len(costs)
    indices=trees
    first=True
    while n>1 or first:
        block=64
        out=trees.new_empty(triton.cdiv(n,block),dtype=torch.int32)
        _lex[(len(out),)](costs,trees,indices,out,n,trees.size(1),first,block)
        indices,n,first=out,len(out),False
    return indices.long()
