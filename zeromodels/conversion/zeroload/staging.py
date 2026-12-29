"""RAM for weights that are on their way to a GPU.

A weight is put together in RAM and then copied to the GPU. With new memory for every
weight, the system has to clear as much RAM as the model is large, a page at a time,
while the loader threads wait for it. That can take longer than reading the files. So
the memory of a weight that has arrived is used for the next one.

Memory is free again when no array and no tensor uses it any more, not when someone says
so. A framework that copies in the background therefore keeps what it still reads. One
that uses the memory itself, as all three do for a model on the CPU, keeps it for good.
"""

import weakref

import numpy as np

from zeromodels.conversion.zeroload import kernels

ALIGNMENT = 64  # bytes; JAX copies what is not aligned, TensorFlow ends the process
SMALL = 1 << 20  # bytes; the system has no work with less than this
PIN_FROM = 20 << 30  # bytes of weights; for less, pinning takes longer than it saves


class Staging:
    """Hands out uninitialized arrays, in memory that was used before if there is any.

    Args:
        limit: Bytes to keep, at least as much as the arrays that are in use together.
            With less, memory is given back all the time instead of used again.
        pin: Lock the memory in its place. A GPU copies from it about three times as
            fast. For torch with CUDA, which rounds every size up to a power of two. So
            up to twice the limit is kept.
    """

    def __init__(self, limit, pin=False):
        self.limit, self.pin = limit, pin
        self.pinned = False  # whether any memory is
        self.held = 0  # bytes, in use or not
        self.free = []  # blocks that nobody uses, the oldest first

    def empty(self, shape, dtype):
        """An array that starts at a multiple of ``ALIGNMENT``."""
        dtype = kernels.as_dtype(dtype)
        size = int(np.prod(shape, dtype="int64")) * dtype.itemsize
        if size < SMALL:
            block = kernels.empty(size + ALIGNMENT, "uint8")
        else:
            memory = self._take(size)
            block = _array(memory)
            # Every array and tensor made of this one refers to `block`: numpy does not
            # look further than an object that is not an array.
            weakref.finalize(block, self.free.append, memory).atexit = False
        start = -block.ctypes.data % ALIGNMENT  # 0 for pinned memory
        return block[start : start + size].view(dtype).reshape(shape)

    def _take(self, size):
        fits = [
            (memory.nbytes, i)
            for i, memory in enumerate(self.free)
            if size <= _room(memory) <= 2 * size
        ]
        if fits:  # other threads only add at the end, so `i` is still right
            return self.free.pop(min(fits)[1])
        if self.pin:
            size = 1 << (size - 1).bit_length()  # torch takes this much in any case
            limit = 2 * self.limit
        else:
            size += ALIGNMENT
            limit = self.limit
        if self.free and self.held + size > limit:
            while self.free and self.held + size > limit:
                self.held -= self.free.pop(0).nbytes
            self._give_back()
        self.held += size
        return self._pinned(size) if self.pin else _plain(size)

    def _pinned(self, size):
        import torch

        try:
            memory = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        except RuntimeError:  # the system does not lock that much
            self.pin = False
            return _plain(size + ALIGNMENT)
        self.pinned = True
        return memory

    def close(self):
        """Drop what nobody uses."""
        self.free.clear()
        self._give_back()

    def _give_back(self):
        """torch keeps pinned memory that is dropped, in case it needs it again."""
        if self.pinned:
            import torch

            if hasattr(torch.accelerator, "empty_host_cache"):
                torch.accelerator.empty_host_cache()


def _plain(size):
    return memoryview(kernels.empty(size, "uint8"))


def _room(memory):
    """Bytes from the first aligned address on, at least."""
    return memory.nbytes - (ALIGNMENT if isinstance(memory, memoryview) else 0)


def _array(memory):
    if isinstance(memory, memoryview):
        return np.frombuffer(memory, "uint8")
    return memory.numpy()
