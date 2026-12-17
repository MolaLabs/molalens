"""Generate offline inputs with Python, Pillow, PyArrow, ONNX and safetensors."""

import json
import pickle
import shutil
import struct
import zipfile
from pathlib import Path

import numpy as np
import onnx
import pyarrow as pa
import pyarrow.parquet as pq
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
from safetensors.numpy import save_file


def generate(root):
    def path(name):
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def write(name, data):
        path(name).write_text(
            data if isinstance(data, str) else json.dumps(data) + "\n"
        )

    write(
        "quoted.csv",
        'id,label,split,score,name\n1,0,train,0,"a,b"\n2,1,val,,"two\nlines"\n3,1,test,NaN,"</script>"\n',
    )
    write("tiny.tsv", "id\tvalue\n1\t1.5\n2\t2.5\n")
    pq.write_table(
        pa.table(
            {"id": range(100), "label": [0, 1] * 50, "score": [None, 0, 2, 3, 4] * 20}
        ),
        path("tiny.parquet"),
        row_group_size=20,
    )
    turns = [
        {"role": "user", "content": "Hello?"},
        {"role": "assistant", "content": ""},
    ]
    write(
        "chat.jsonl",
        json.dumps({"messages": turns}) + "\n" + json.dumps({"messages": turns}) + "\n",
    )
    pq.write_table(pa.table({"text": ["red", "blue", ""]}), path("text.parquet"))
    write("text.jsonl", '{"text":"local"}\n{"text":""}\n')
    for folder in ("coco", "classes", "labels"):
        photo = path(f"{folder}/train/bus/001.png")
        Image.new("RGB", (48, 32), "teal").save(photo)
        shutil.copyfile(photo, path(f"{folder}/val/bus/001.png"))
        Image.new("RGB", (48, 32), "orange").save(path(f"{folder}/train/taxi/002.png"))
    path("classes/test/bus/broken.png").write_bytes(b"bad")
    write("classes/lens_adapter.py", 'raise RuntimeError("Adapter ran")\n')
    write(
        "labels/labels.csv",
        "path,label\n001.png,bus\ntrain/taxi/002.png,taxi\nmissing.png,van\n",
    )
    write(
        "coco/annotations.json",
        {
            "images": [
                {"id": i, "file_name": n, "width": 48, "height": 32}
                for i, n in enumerate(
                    [
                        "train/bus/001.png",
                        "val/bus/001.png",
                        "train/taxi/002.png",
                        "missing.png",
                    ]
                )
            ],
            "categories": [{"id": 1, "name": "bus"}, {"id": 2, "name": "taxi"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 0,
                    "category_id": 1,
                    "bbox": [1, 2, 22, 17],
                    "segmentation": [[1, 2, 23, 2, 23, 19, 1, 19]],
                    "keypoints": [1, 2, 2],
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "segmentation": {"size": [32, 48], "counts": [32, 64, 1440]},
                },
                {
                    "id": 3,
                    "image_id": 2,
                    "category_id": 2,
                    "segmentation": {"size": [32, 48], "counts": [9999]},
                },
            ],
        },
    )
    with zipfile.ZipFile(path("images.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((root / "classes").rglob("*.png")):
            z.writestr(
                zipfile.ZipInfo(p.relative_to(root / "classes").as_posix()),
                p.read_bytes(),
            )
    weights = np.arange(12, dtype="float32").reshape(3, 4)
    for name, t in (("before", weights), ("after", weights * 2)):
        save_file(
            {
                "layer.weight": t,
                "bias": np.zeros(3 if name == "before" else 4, dtype="float32"),
                name: t.copy(),
            },
            path(name + ".safetensors"),
        )
    write(
        "hf/config.json",
        {"model_type": "tiny", "architectures": ["TinyForCausalLM"], "vocab_size": 2},
    )
    write("hf/tokenizer.json", {"model": {"vocab": {"a": 0, "b": 1}}})
    shards = {"a": "part1.safetensors", "b": "part2.safetensors"}
    write("hf/model.safetensors.index.json", {"weight_map": shards})
    for k, f in shards.items():
        save_file({k: weights}, path("hf/" + f))
    write(
        "trees.json",
        {
            "learner": {
                "learner_model_param": {"num_feature": "2"},
                "feature_names": ["x", "y"],
                "gradient_booster": {},
            }
        },
    )
    path("tiny.gguf").write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 1, 0)
        + struct.pack("<Q", 1)
        + b"x"
        + struct.pack("<IQIQ", 1, 2, 0, 0)
        + bytes(7)
        + struct.pack("<ff", 1, 2)
    )
    path("inert.pkl").write_bytes(b"cos\nsystem\n(S'echo sentinel'\ntR.")
    path("sklearn.pkl").write_bytes(
        pickle.dumps({"steps": [("scaler", None), ("head", None)]}, protocol=4)
    )
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["input", "W"], ["hidden"]),
            helper.make_node("Relu", ["hidden"], ["out"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])],
        [numpy_helper.from_array(weights, "W")],
    )
    model = helper.make_model(graph)
    onnx.save(model, path("tiny.onnx"))
    external = path("external/data.bin")
    if not external.exists():
        onnx.save(
            model,
            path("external/model.onnx"),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=external.name,
            size_threshold=0,
        )
    try:
        import torch
    except ImportError:
        print("Install torch to generate ZIP and legacy checkpoints.")
    else:
        for legacy in (False, True):
            torch.save(
                {"layer.weight": torch.from_numpy(weights)},
                path("legacy.bin" if legacy else "torch.pt"),
                _use_new_zipfile_serialization=not legacy,
            )


if __name__ == "__main__":
    generate(Path(__file__).parent / "inputs")
