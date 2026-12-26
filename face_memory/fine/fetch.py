"""Download only the two missing OpenCV Zoo models, verifying their pinned digests."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
FILES = {
    "sface.onnx": "face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "yunet.onnx": "face_detection_yunet/face_detection_yunet_2023mar.onnx",
}
SOURCES = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/",
    "https://github.com/opencv/opencv_zoo/raw/main/models/",
)

def fetch():
    expected = {name: digest for digest, name in
                (line.split() for line in (ROOT / "asset_checksums.txt").read_text().splitlines())}
    for filename, remote in FILES.items():
        path = ROOT / "assets" / filename
        digest = expected["assets/" + filename]
        if path.exists():
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Existing {filename} differs from the pinned file. Check it manually.")
            continue
        for prefix in SOURCES:
            try:
                with urlopen(prefix + remote, timeout=120) as stream:
                    data = stream.read()
                if sha256(data).hexdigest() != digest:
                    raise ValueError("Unexpected model digest")
                path.write_bytes(data)
                print("Verified", filename)
                break
            except (OSError, ValueError) as error:
                print("Download failed", filename, error)
        else:
            raise RuntimeError(f"Cannot fetch the expected {filename}")

if __name__ == "__main__":
    fetch()
