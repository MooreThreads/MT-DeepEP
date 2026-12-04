"""Independent CPU routing/FP64 combine oracle for legacy ACE (SW-88004).

Run with torchrun --nproc-per-node=8 tests/legacy/test_ace_reference.py.
No reference collective or candidate row_id_map is used. Full D2H is delayed
until the immediate combine consumer has completed. Native timing UT is separate.
"""
import argparse
import json
import os
from pathlib import Path

import torch


def fixture(rank, tokens, hidden, topk, experts, pattern):
    t = torch.arange(tokens, dtype=torch.int64)
    slots = torch.arange(topk, dtype=torch.int64)
    per_rank = experts // 8
    if pattern == 'balanced':
        target = (slots[None, :] + t[:, None]) % 8
    elif pattern == 'four-rank':
        target = (slots[None, :] % 4).expand(tokens, -1)
    elif pattern == 'one-rank':
        target = torch.zeros((tokens, topk), dtype=torch.int64)
    elif pattern == 'zero-recv':
        target = (slots[None, :] % 7).expand(tokens, -1)
    elif pattern == 'skewed':
        target = torch.where(t[:, None] % 16 == 0, slots[None, :] % 8, 0)
    else:
        raise ValueError(pattern)
    ids = target * per_rank + (slots[None, :] + t[:, None] * 3) % per_rank
    x = ((t[:, None] % 31 + torch.arange(hidden)[None, :] % 11 + rank) / 16).to(torch.bfloat16)
    # Base-16 logical identity remains exactly representable in BF16 and E4M3.
    # It lets the oracle ignore legal row permutations without consulting handles.
    assert hidden >= 5 and tokens <= 65536
    x[:, 0] = rank
    for digit in range(4):
        x[:, digit + 1] = ((t // (16 ** digit)) % 16).to(torch.bfloat16)
    weights = ((slots[None, :] + 1).expand(tokens, -1) / 32).float()
    return x, ids.contiguous(), weights.contiguous()


def rank_rows(ids, experts, ranks=8):
    """Rank masks are computed directly from TopK, never from a GPU row map."""
    per_rank = experts // ranks
    return torch.stack([((ids >= r * per_rank) & (ids < (r + 1) * per_rank)).any(1)
                        for r in range(ranks)], 1)


def logical_keys(payload, tokens):
    values = payload[:, :5].float()
    assert torch.isfinite(values).all() and torch.equal(values, values.round())
    values = values.long()
    assert ((values[:, 0] >= 0) & (values[:, 0] < 8)).all()
    assert ((values[:, 1:] >= 0) & (values[:, 1:] < 16)).all()
    token = sum(values[:, i + 1] * 16 ** i for i in range(4))
    assert (token < tokens).all()
    return values[:, 0] * tokens + token


def cpu_checks():
    for k in (8, 16):
        for pattern in ('balanced', 'four-rank', 'one-rank', 'zero-recv', 'skewed'):
            _, ids, _ = fixture(0, 37, 128, k, 896, pattern)
            mask = rank_rows(ids, 896)
            assert (mask.sum(1) <= 8).all()
            rows = torch.where(mask, torch.arange(8).expand(37, -1), -1)
            assert (rows[~mask] == -1).all()
            for t in range(37):
                assert mask[t].nonzero().flatten().tolist() == sorted(set((ids[t] // 112).tolist()))
    x, _, _ = fixture(3, 4097, 128, 16, 896, 'balanced')
    assert torch.equal(logical_keys(x.to(torch.float8_e4m3fn), 4097), 3 * 4097 + torch.arange(4097))
    print(json.dumps({'cpu_reference_contract': 'PASS'}), flush=True)


def main(args):
    cpu_checks()
    if args.cpu_only:
        return
    import torch_musa  # noqa: F401
    import torch.distributed as dist
    import deep_ep
    torch.set_num_threads(4)
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.musa.set_device(local_rank)
    dist.init_process_group('mccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 8
    buffer = deep_ep.Buffer(dist.group.WORLD, int(2e9), 0, use_ace=True, explicitly_destroy=True,
                            token_num=args.tokens + 2, hidden_size=args.hidden, num_topk=args.topk)
    config = deep_ep.Config(24, 8, 256)
    reports = []
    try:
        for pattern in args.patterns.split(','):
            original = [fixture(r, args.tokens, args.hidden, args.topk, args.experts, pattern) for r in range(8)]
            xcpu, idcpu, wcpu = original[rank]
            ids = idcpu.to(device='musa', dtype=deep_ep.topk_idx_t)
            weights = wcpu.to('musa')
            local_mask = rank_rows(idcpu, args.experts)
            layout = buffer.get_dispatch_layout(ids, args.experts)
            expected_x, expected_idx, expected_w = [], [], []
            for x, ix, w in original:
                selected = rank_rows(ix, args.experts)[:, rank]
                per_rank = args.experts // 8
                selected_ix = ix[selected]
                valid = (selected_ix // per_rank) == rank
                expected_x.append(x[selected])
                expected_idx.append(torch.where(valid, selected_ix % per_rank, -1))
                expected_w.append(torch.where(valid, w[selected], 0.0))
            expected_x = torch.cat(expected_x)
            expected_idx = torch.cat(expected_idx)
            expected_w = torch.cat(expected_w)
            for dtype in ('bf16', 'fp8'):
                # FP8 transport oracle uses identical CPU-generated bytes with
                # scale=1, avoiding a shared GPU quantizer hiding copy corruption.
                if dtype == 'fp8':
                    x = (xcpu.to(torch.float8_e4m3fn).to('musa'),
                         torch.ones((args.tokens, args.hidden // 128), device='musa'))
                    expected_payload = expected_x.to(torch.float8_e4m3fn)
                    represented_x = xcpu.to(torch.float8_e4m3fn).float().to(torch.bfloat16)
                else:
                    x = xcpu.to('musa')
                    expected_payload = expected_x
                    represented_x = xcpu
                raw = x[0] if isinstance(x, tuple) else x
                input_storage = torch.full((args.tokens + 2, args.hidden), 13, dtype=raw.dtype, device='musa')
                input_storage[1:-1].copy_(raw)
                x = (input_storage[1:-1], x[1]) if isinstance(x, tuple) else input_storage[1:-1]
                for async_finish in (False, True):
                    for with_weights in (False, True):
                        for iteration in range(args.repeats):
                            recv, ridx, rw, _, handle, event = buffer.dispatch(
                                x=x, topk_idx=ids, topk_weights=weights,
                                num_tokens_per_rank=layout[0], num_tokens_per_expert=layout[2],
                                is_token_in_rank=layout[3], config=config, async_finish=async_finish)
                            if async_finish:
                                event.current_stream_wait()
                            payload, scales = recv if isinstance(recv, tuple) else (recv, None)
                            # Immediate GPU consumer before any full tensor D2H.
                            consumed = payload.to(torch.bfloat16)
                            ace_storage, _ = buffer.get_ace_combine_buffer(consumed.shape[0] + 2, args.hidden, args.topk, with_weights)
                            ace_storage[0].fill_(13)
                            ace_storage[-1].fill_(13)
                            ace_x = ace_storage[1:-1]
                            ace_x.copy_(consumed)
                            output, out_weights, event = buffer.combine(
                                x=ace_x, handle=handle, topk_weights=rw if with_weights else None,
                                config=config, async_finish=async_finish)
                            if async_finish:
                                event.current_stream_wait()
                            torch.musa.synchronize()
                            actual = payload.cpu()
                            assert (input_storage[[0,-1]].float().cpu() == 13).all(), 'input canary'
                            assert (ace_storage[[0,-1]].float().cpu() == 13).all(), 'combine canary'
                            order = logical_keys(actual, args.tokens).argsort()
                            actual = actual[order] if dtype == 'bf16' else actual.view(torch.uint8)[order].view(torch.float8_e4m3fn)
                            assert torch.equal(logical_keys(actual, args.tokens), logical_keys(expected_payload, args.tokens)), 'missing/duplicate logical rows'
                            if not torch.equal(actual.view(torch.uint8), expected_payload.view(torch.uint8)):
                                Path(args.output).mkdir(parents=True, exist_ok=True)
                                torch.save({'actual':actual,'expected':expected_payload,
                                            'actual_idx':ridx.cpu()[order],'expected_idx':expected_idx,
                                            'actual_weights':rw.cpu()[order],'expected_weights':expected_w},
                                           Path(args.output)/f'payload-failure-rank-{rank}.pt')
                                raise AssertionError(f'payload bytes: {dtype}, {pattern}, async={async_finish}, weights={with_weights}')
                            assert torch.equal(ridx.cpu()[order].long(), expected_idx), 'routing IDs'
                            assert torch.equal(rw.cpu()[order][expected_idx >= 0], expected_w[expected_idx >= 0]), 'valid weights'
                            if scales is not None:
                                assert torch.equal(scales.cpu(), torch.ones_like(scales.cpu())), 'FP8 scales'
                            # Combine sums one represented vector per target rank.
                            # There is no multiplication by routing weights in this API.
                            n = local_mask.sum(1, keepdim=True).double()
                            golden = represented_x.double() * n
                            actual_out = output.cpu().double()
                            # FP32 accumulation gamma_n plus final BF16 rounding.
                            u32 = 2.0 ** -24
                            gamma = ((n - 1).clamp_min(0) * u32) / (1 - (n - 1).clamp_min(0) * u32)
                            envelope = gamma * represented_x.double().abs() * n
                            envelope += (2.0 ** -8) * golden.abs() + 2.0 ** -133
                            error = (actual_out - golden).abs()
                            assert torch.isfinite(actual_out).all() and (error <= envelope).all(), 'FP64 combine envelope'
                            if with_weights:
                                assert torch.equal(out_weights.cpu(), wcpu), 'combine weights'
                            row = {'rank':rank, 'pattern':pattern, 'dtype':dtype, 'async':async_finish,
                                   'weights':with_weights, 'iteration':iteration,
                                   'nrmse':float(error.norm()/golden.norm().clamp_min(1e-30)),
                                   'max_abs':float(error.max()), 'passed':True}
                            reports.append(row)
                            print(json.dumps(row), flush=True)
                            del recv, payload, consumed, output, ace_x, handle
            del original
    finally:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output)/f'rank-{rank}.json').write_text(json.dumps(reports, indent=2))
        # Use the public destructor; no os._exit or teardown bypass.
        buffer.destroy()
        del buffer
        dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cpu-only', action='store_true')
    p.add_argument('--tokens', type=int, default=8192)
    p.add_argument('--hidden', type=int, default=3584)
    p.add_argument('--topk', type=int, default=16)
    p.add_argument('--experts', type=int, default=896)
    p.add_argument('--repeats', type=int, default=20)
    p.add_argument('--patterns', default='balanced,four-rank,one-rank,zero-recv,skewed')
    p.add_argument('--output', default='ace-reference-results')
    main(p.parse_args())
