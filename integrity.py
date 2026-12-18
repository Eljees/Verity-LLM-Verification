from hashlib import sha256

FILES = [
    (
        "tokenizer.json",
        "a86f883318afa11c8c10466f1bf4efaeb6ded28a52cbe57217a8fa0d0a2a87df",
    ),
    (
        "onnx/model_quantized.onnx",
        "3fac2500c45c75af42c7711de0d1b93d59577456100208be0dc1f9e8811946b6",
    ),
]


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest() == digest


def verify(root):
    for name, digest in FILES:
        if not valid(root / name.split("/")[-1], digest):
            raise RuntimeError("Missing or damaged NLI files. Run python download.py")
