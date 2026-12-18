"""Run Lens interface checks against approved metadata without file access."""

from functools import cache
from pathlib import Path
from typing import cast

import wasmtime as wasm

_LIMIT = 4 * 1024**2


@cache
def _module() -> tuple[wasm.Engine, wasm.Module]:
    config = wasm.Config()
    config.consume_fuel = True
    engine = wasm.Engine(config)
    return engine, wasm.Module(
        engine, Path(__file__).with_name("lens_reader.wasm").read_bytes()
    )


def compatibility(data: bytes) -> bytes:
    """Compare two saved Lens interfaces in a fresh bounded instance.

    >>> json.loads(compatibility(interfaces))["kind"]
    'check'
    """
    if not 0 < len(data) <= _LIMIT:
        raise ValueError("Use at most 4 MiB of interface metadata")
    engine, module = _module()
    try:
        with wasm.Store(engine) as store:
            store.set_limits(memory_size=64 * 1024**2, instances=1, memories=1)
            store.set_fuel(300_000_000)
            # The browser module imports a range reader. Compatibility has no originals.
            i32 = wasm.ValType.i32()
            signature = wasm.FuncType([i32, wasm.ValType.i64(), i32, i32], [i32])

            def unavailable(*_: int) -> int:
                return 0

            reader = wasm.Func(store, signature, unavailable)
            exports = wasm.Instance(store, module, [reader]).exports(store)
            memory = cast(wasm.Memory, exports["memory"])
            address = int(cast(wasm.Func, exports["prepare"])(store, len(data)))
            if address <= 0:
                raise ValueError("Could not allocate interface buffer")
            memory.write(store, data, address)
            start = int(cast(wasm.Func, exports["compatibility"])(store))
            length = int(cast(wasm.Func, exports["result_size"])(store))
            if (
                not 0 < length <= _LIMIT
                or start < 0
                or start + length > memory.data_len(store)
            ):
                raise ValueError("Invalid Lens compatibility response")
            result = bytes(memory.read(store, start, start + length))
            if result.startswith(b'{"error":'):
                raise ValueError("Invalid Lens interfaces")
            return result
    except (wasm.WasmtimeError, wasm.Trap) as exc:
        raise ValueError("The interface comparison exceeded its limits") from exc
