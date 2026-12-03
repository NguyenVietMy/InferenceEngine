import torch
import numpy
from pathlib import Path
import struct
from torch import Tensor

def save(path: str, tensor: Tensor):
    tensor = tensor.float().contiguous().cpu()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"GLD1")
        f.write(struct.pack("<i", len(tensor.shape)))
        for dimension in tensor.shape:
            f.write(struct.pack("<i", dimension))
        arr = tensor.numpy().astype("<f4").tobytes()
        f.write(arr)


def load(path: str) -> Tensor:
    with open(path, "rb") as f:
        if f.read(4) != b"GLD1":
            raise ValueError("opened the wrong file")
        ndim = struct.unpack("<i", f.read(4))[0]
        dim = struct.unpack(f"<{ndim}i", f.read(4*ndim))
        data = f.read()
        tensor = torch.from_numpy(numpy.frombuffer(data, dtype="<f4").reshape(dim).copy())
        return tensor



if __name__ == "__main__":
    test = torch.tensor([[1,2,33], [0,21,232]]) # [2,3]
    path = Path(__file__).parent / "golden" / "p0" / "test.bin"
    save(path, test)
    print(load(path))