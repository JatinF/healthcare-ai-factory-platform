"""Architecture diagram definitions.

Writes docs/diagrams/sketch-*.svg. Edit the specs here, never the SVGs.
Output is deterministic (seeded jitter).
"""

from pathlib import Path

from sketch import write_all

OUT = Path(__file__).resolve().parent

DIAGRAMS = {
    "sketch-architecture": {
        "title": "Healthcare AI factory: the executable imaging slice",
        "subtitle": "Pixel data is a 64×64 synthetic sphere. Study ids start with SYN-. "
        "patient_records: 0. The detector is a fixture, not a diagnostic model.",
        "rows": [
            {
                "label": "Imaging path (runs on CPU here)",
                "color": "green",
                "chain": True,
                "boxes": [
                    ("dcm", "Synthetic DICOM", "SYN- study id", "white"),
                    ("deid", "De-identification gate", None, "red"),
                    ("monai", "MONAI preprocess", "1×64×64", "green"),
                    ("det", "phantom-detector", "bright-pixel fixture", "green"),
                ],
            },
            {
                "label": None,
                "boxes": [
                    ("api", "Authenticated API", "FastAPI · bearer · tenant quota", "blue"),
                ],
            },
            {
                "label": "Around the API",
                "color": "blue",
                "boxes": [
                    ("aud", "Audit JSONL", None, "yellow"),
                    ("rag", "Extractive RAG", "3 synthetic notes\nno network call", "purple"),
                    ("apr", "Approver gate", None, "orange"),
                    ("obs", "Metrics + cost page", "$3.50 per GPU-hour\nassumption", "white"),
                    ("rep", "Acceptance report", "decision NO-GO", "white"),
                ],
            },
            {
                "label": "GPU serving (checked in, not started)",
                "color": "gray",
                "fill": "white",
                "dash": "6 5",
                "boxes": [
                    ("tri", "Triton model repo", "replicas 0"),
                    ("nim", "NIM", "off"),
                    ("k8s", "Kubernetes + Helm", "manifests only"),
                ],
            },
        ],
        "edges": [
            ("det", "api", None),
            ("api", "aud", None),
            ("api", "rag", None),
            ("api", "apr", None),
            ("api", "obs", None),
            ("api", "rep", None),
        ],
        "notes": [
            "GPU latency, throughput, utilization and TensorRT or ONNX parity are not measured "
            "yet; they need a GPU host.",
        ],
    },
}

if __name__ == "__main__":
    write_all(DIAGRAMS, OUT)
