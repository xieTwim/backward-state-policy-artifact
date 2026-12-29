#!/usr/bin/env python3
"""Check CPU execution and deterministic identities; this does not rerun the statistical experiments."""
import torch
import checkpoint
import checkpoint_width512
import logsoftmax
import logsoftmax_eps05
import fp8_attention

def main():
    torch.set_num_threads(1)
    for module in (checkpoint, checkpoint_width512):
        records = {}
        for condition in ("BASE", "OUT_T", "OUT_F", "IN_T", "IN_F"):
            module._reset()
            module._run_trial(condition, 0, stochastic=True)
            assert len(module._DD) == 1
            record = module._DD[0].clone()
            assert torch.isfinite(record).all()
            records[condition] = record
        assert torch.equal(records["BASE"], records["OUT_T"])
        assert torch.equal(records["BASE"], records["IN_T"])
        for condition in ("BASE", "OUT_F", "IN_F"):
            module._reset()
            module._run_trial(condition, 0, stochastic=False, replay=False)
            assert len(module._DD) == 1 and torch.isfinite(module._DD[0]).all()
        print("PASS", module.__name__, "CPU execution and restored-RNG identities")
    for module in (logsoftmax, logsoftmax_eps05):
        values = module.trial(0)
        assert values and all(bool(torch.isfinite(v).all()) for v in values.values())
        assert torch.allclose(values["REAL_A"], values["REAL_A_identity"], rtol=1e-10, atol=1e-15)
        print("PASS", module.__name__, "native backward and bfloat16 identity")
    result = fp8_attention.selftest()
    assert result["ok"], result
    print("PASS fp8_attention CPU self-test (no GPU operator call)")

if __name__ == "__main__":
    main()
