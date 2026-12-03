import torch
from golden_io import load, save
from pathlib import Path

if __name__ == "__main__":
    path = Path(__file__).parent / "golden" / "test" / "test.bin"
    # test 1
    test = torch.randn((30,50,67))
    save(path, test)
    print(torch.equal(load(path), test))

    # test 2
    test = torch.randn(5)
    save(path, test)
    print(torch.equal(load(path), test))

    # test 3
    test = torch.randn(2,3)
    save(path, test)
    print(torch.equal(load(path), test))