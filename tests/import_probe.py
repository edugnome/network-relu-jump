"""Check import side effects in a new interpreter, before pytest loads the package."""

from importlib import import_module

import torch


def main():
    """Import diagnostics without changing the RNG, thread count or default dtype."""
    start = torch.get_rng_state().clone()
    threads = torch.get_num_threads()
    dtype = torch.get_default_dtype()

    for module in ("check_range", "check_algebra", "check_bound"):
        import_module("relu_jump.diagnostics." + module)

    assert torch.get_default_dtype() == dtype
    assert torch.get_num_threads() == threads
    assert torch.equal(start, torch.get_rng_state())


if __name__ == "__main__":
    main()
