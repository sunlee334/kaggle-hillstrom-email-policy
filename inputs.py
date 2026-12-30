"""Load just the versioned research inputs. No credentials or raw records in outputs."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import subprocess

DATASET = "bofulee/kevin-hillstrom-minethatdata-e-mailanalytics"
VERSION = 1
INPUTS = {
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv": "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
}


def check_inputs(folder):
    for name, expected in INPUTS.items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected data version for {name}. Use {DATASET} v{VERSION}.")
    return folder


def data_folder():
    """Prefer the attached, read-only Kaggle dataset. Verify the local copy otherwise."""
    root = Path("/kaggle/input")
    if root.is_dir():
        matches = [p.parent for p in root.rglob(next(iter(INPUTS)))
                   if all((p.parent / name).is_file() for name in INPUTS)]
        if len(matches) != 1:
            raise FileNotFoundError(f"Attach exactly one copy of {DATASET} v{VERSION} in Add Input.")
        return check_inputs(matches[0])
    return check_inputs(Path("data"))


def prepare_local(folder=Path("data")):
    """Download the public Kaggle ZIP locally, allowlisting the required filenames."""
    folder.mkdir(exist_ok=True, parents=True)
    if not all((folder / name).is_file() for name in INPUTS):
        archive = folder / "raw.zip"
        if not archive.exists():
            url = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}?datasetVersionNumber={VERSION}"
            payload = subprocess.check_output(["curl", "--fail", "--silent", "--show-error",
                                               "--location", "--max-time", "300", url])
            from io import BytesIO
            archive = BytesIO(payload)
        with ZipFile(archive) as z:
            for name, digest in INPUTS.items():
                dest = folder / name
                if not dest.exists():
                    blob = z.read(name)
                    if sha256(blob).hexdigest() != digest:
                        raise ValueError(f"Kaggle content mismatch for {name}")
                    with dest.open("xb") as target:
                        target.write(blob)
    return check_inputs(folder)


if __name__ == "__main__":
    print("Verified", DATASET, "version", VERSION, "in", prepare_local())
