"""Download MNIST and write data/mnist.pkl.gz, the file read for the sequential-MNIST task.

The four files of the MNIST distribution (IDX format) are downloaded from the first mirror that answers, each checked
against its SHA-256, and converted to the layout the code reads: a gzipped pickle of ((images, labels) for training,
validation and test), images (n, 784) float32 = pixel / 255 in [0, 1], labels (n,) int64; training = the first 50000
images of the MNIST training set, validation = its last 10000, test = the 10000 MNIST test images.

Run from the repository root (needs numpy):
    python data/get_mnist.py
"""
import gzip
import hashlib
import os
import pickle
import sys
import urllib.request

import numpy as np

MIRRORS = ("https://ossci-datasets.s3.amazonaws.com/mnist/", "https://storage.googleapis.com/cvdf-datasets/mnist/")
FILES = {   # name: SHA-256 of the .gz file
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist.pkl.gz")


def download(name: str) -> bytes:
    """The bytes of one file, from the first mirror whose copy has the expected SHA-256."""
    for mirror in MIRRORS:
        try:
            with urllib.request.urlopen(mirror + name, timeout=120) as response:
                data = response.read()
        except OSError as error:
            print(f"  {mirror}{name}: {error}")
            continue

        if hashlib.sha256(data).hexdigest() == FILES[name]:
            print(f"  {mirror}{name}: {len(data)} bytes, SHA-256 checked")
            return data

        print(f"  {mirror}{name}: SHA-256 differs, trying the next mirror")

    sys.exit(f"could not download {name} with the expected SHA-256 from any mirror")


def idx(data: bytes) -> np.ndarray:
    """The array stored in a gzipped IDX file (unsigned bytes)."""
    raw = gzip.decompress(data)
    if raw[:3] != b"\x00\x00\x08":
        sys.exit("not an IDX file of unsigned bytes")

    ndim = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(shape)


def main() -> None:
    arrays = {name: idx(download(name)) for name in FILES}
    images = lambda name: (arrays[name].reshape(len(arrays[name]), -1) / np.float32(255)).astype(np.float32)
    labels = lambda name: arrays[name].astype(np.int64)
    train_x, train_y = images("train-images-idx3-ubyte.gz"), labels("train-labels-idx1-ubyte.gz")
    test_x, test_y = images("t10k-images-idx3-ubyte.gz"), labels("t10k-labels-idx1-ubyte.gz")
    splits = ((train_x[:50000], train_y[:50000]), (train_x[50000:], train_y[50000:]), (test_x, test_y))
    with gzip.open(OUTPUT, "wb") as file:
        pickle.dump(splits, file, protocol=4)

    print(f"wrote {OUTPUT}: " + ", ".join(f"{name} {x.shape}" for name, (x, _) in
                                          zip(("training", "validation", "test"), splits)))


if __name__ == "__main__":
    main()
