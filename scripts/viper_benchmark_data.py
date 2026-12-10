"""Verify standard archives and construct the released ViPER Table 1 cohorts."""

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
import pickle
import tarfile
from types import SimpleNamespace
from zipfile import ZipFile

import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image

from scripts.acquire_viper_benchmarks import ARCHIVES, verify
from scripts.viper_equivalence import UPSTREAM, reference_source
from viper_osr.data import InputTransform
from viper_osr.engine import write_report


BENCHMARKS = {"cifar10": (6, 4), "cifarplus10": (4, 10),
              "cifarplus50": (4, 50), "tinyimagenet": (20, 180)}


def required_archives(benchmarks):
    names = set(benchmarks)
    required = set()
    if names & {"cifar10", "cifarplus10", "cifarplus50"}:
        required.add("cifar-10-python.tar.gz")
    if names & {"cifarplus10", "cifarplus50"}:
        required.add("cifar-100-python.tar.gz")
    if "tinyimagenet" in names:
        required.add("tiny-imagenet-200.zip")
    return required


def literal_setting(root, file, setting):
    tree = ast.parse(reference_source(root, file))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == setting for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing {setting} in pinned {file}")


def class_split(splits, benchmark, trial):
    k, u = BENCHMARKS[benchmark]
    if not 0 <= trial < 5 or len(splits[benchmark]) != 5:
        raise ValueError(f"Expected five released trials for {benchmark}")
    if benchmark.startswith("cifarplus"):
        if len(splits["cifar100"]) != 5:
            raise ValueError("Expected five CIFAR+ known splits")
        known = splits["cifar100"][trial]
        unknown = splits[benchmark][trial]
        known_limit, unknown_limit = 10, 100
    else:
        known = splits[benchmark][trial]
        known_limit = unknown_limit = k + u
        unknown = sorted(set(range(known_limit)) - set(known))
    for classes, count, limit in ((known, k, known_limit), (unknown, u, unknown_limit)):
        if len(classes) != count or len(set(classes)) != count or any(
            type(value) is not int or not 0 <= value < limit for value in classes
        ):
            raise ValueError(f"Invalid class IDs for {benchmark} trial {trial}")
    return known, unknown


@dataclass
class Split:
    dataset: str
    partition: str
    classes: list
    targets: list
    images: object
    archive: Path | None = None

    def identity(self, index):
        value = self.images[index] if self.archive is not None else index
        return f"{self.dataset}:{self.partition}:{value}"


def validate_counts(split, classes, per_class):
    if (len(split.classes) != classes or len(set(split.classes)) != classes
            or len(split.targets) != len(split.images)
            or Counter(split.targets) != Counter({label: per_class for label in range(classes)})):
        raise ValueError(f"Unexpected counts in {split.dataset}/{split.partition}")


def load_cifar(path, hundred):
    label_field = "fine_labels" if hundred else "labels"
    folder = "cifar-100-python" if hundred else "cifar-10-batches-py"
    files = ["train"] if hundred else [f"data_batch_{i}" for i in range(1, 6)]
    test_file, meta_file = ("test", "meta") if hundred else ("test_batch", "batches.meta")
    dataset = "cifar100" if hundred else "cifar10"
    # The published archive checksum must be verified before decoding its pickles.
    with tarfile.open(path, "r:gz") as archive:
        def record(name):
            member = archive.getmember(f"{folder}/{name}")
            if not member.isfile():
                raise ValueError(f"CIFAR record is not a file: {member.name}")
            with archive.extractfile(member) as file:
                return pickle.load(file, encoding="latin1")

        classes = record(meta_file)["fine_label_names" if hundred else "label_names"]
        result = []
        for partition, members in (("train", files), ("test", [test_file])):
            rows = [record(name) for name in members]
            data = np.concatenate([row["data"] for row in rows])
            if data.ndim != 2 or data.shape[1] != 3072 or data.dtype != np.uint8:
                raise ValueError(f"Invalid CIFAR pixels in {path.name}/{partition}")
            targets = [label for row in rows for label in row[label_field]]
            split = Split(dataset, partition, classes, targets, data.reshape(-1, 3, 32, 32))
            count = (500 if hundred else 5000) if partition == "train" else (100 if hundred else 1000)
            validate_counts(split, 100 if hundred else 10, count)
            result.append(split)
    return result


def load_tiny(path, *, decode_all=False):
    base = "tiny-imagenet-200"
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate member in Tiny-ImageNet")
        classes = sorted(archive.read(f"{base}/wnids.txt").decode().split())
        class_ids = {name: index for index, name in enumerate(classes)}
        annotations = {}
        for line in archive.read(f"{base}/val/val_annotations.txt").decode().splitlines():
            name, wnid, *_ = line.split("\t")
            if name in annotations or wnid not in class_ids:
                raise ValueError(f"Invalid Tiny-ImageNet validation annotation: {line}")
            annotations[name] = wnid
        train, test, challenge = {}, {}, []
        for name in names:
            parts = PurePosixPath(name).parts
            if not name.endswith(".JPEG") or not parts or parts[0] != base:
                continue
            if len(parts) == 5 and parts[1] == "train" and parts[3] == "images":
                if parts[2] not in class_ids:
                    raise ValueError(f"Unknown Tiny-ImageNet train class: {name}")
                train[name] = parts[2]
            elif len(parts) == 4 and parts[1:3] == ("val", "images"):
                test[name] = annotations[parts[-1]]
            elif len(parts) == 4 and parts[1:3] == ("test", "images"):
                challenge.append(name)
        if set(annotations) != {PurePosixPath(name).name for name in test} or len(challenge) != 10000:
            raise ValueError("Tiny-ImageNet validation annotations or unlabeled challenge count differ")
        results = []
        for partition, mapping, count in (("train", train, 500), ("val", test, 50)):
            # Match ImageFolder's class ordering and per-class filename ordering.
            images = sorted(mapping, key=lambda name: (mapping[name], name))
            split = Split("tinyimagenet", partition, classes, [class_ids[mapping[name]]
                          for name in images], images, path)
            validate_counts(split, 200, count)
            results.append(split)
        if decode_all:
            for name in (*train, *test, *challenge):
                with Image.open(BytesIO(archive.read(name))) as image:
                    if image.format != "JPEG" or image.size != (64, 64):
                        raise ValueError(f"Invalid Tiny-ImageNet format or dimensions: {name}")
                    image.load()
    return results


def cohort_indices(targets, classes, limit=None):
    class_map = {label: index for index, label in enumerate(classes)}
    count = Counter()
    rows = []
    for index, original in enumerate(targets):
        if original in class_map and (limit is None or count[original] < limit):
            rows.append((index, class_map[original]))
            count[original] += 1
    if set(count) != set(classes) or (limit is not None and set(count.values()) != {limit}):
        raise ValueError("Cohort has missing classes or too few training samples")
    return rows


class BenchmarkDataset(Dataset):
    def __init__(self, split, rows, config, *, training=False, unknown=False):
        self.split = split
        self.rows = rows
        self.unknown = unknown
        self.transform = InputTransform(config, training=training)
        self.archive = None

    def __len__(self):
        return len(self.rows)

    def image(self, original):
        image = self.split.images[original]
        if self.split.archive is None:
            return Image.fromarray(image.transpose(1, 2, 0))
        if self.archive is None:
            self.archive = ZipFile(self.split.archive)
        with Image.open(BytesIO(self.archive.read(image))) as decoded:
            return decoded.convert("RGB")

    def __getitem__(self, index):
        original, label = self.rows[index]
        return {"image": self.transform(self.image(original)), "label": -1 if self.unknown else label,
                "sample_id": self.split.identity(original), "class_id": self.split.targets[original]}

    def __getstate__(self):
        return {**self.__dict__, "archive": None}


def prepare(root, *, decode_all=False, required=None):
    data, reports = {}, {}
    for archive, (_, length, md5, _) in ARCHIVES.items():
        if required is not None and archive not in required:
            continue
        path = root / archive
        sha = verify(path, length, md5)
        if archive == "tiny-imagenet-200.zip":
            train, test = load_tiny(path, decode_all=decode_all)
        else:
            train, test = load_cifar(path, archive.startswith("cifar-100"))
        data[train.dataset] = train, test
        reports[train.dataset] = {
            "archive": archive, "bytes": length, "md5": md5, "sha256": sha,
            "class_names": train.classes, "train": len(train.targets),
            "evaluation": len(test.targets), "evaluation_partition": test.partition,
            "train_per_class": dict(Counter(train.targets)),
            "evaluation_per_class": dict(Counter(test.targets)),
            "decoded_challenge_images": 10000 if archive.endswith(".zip") and decode_all else None,
        }
    return data, reports


def trial_datasets(data, splits, stats, cap, benchmark, trial):
    known, unknown = class_split(splits, benchmark, trial)
    same_source = not benchmark.startswith("cifarplus")
    source = benchmark if same_source else "cifar10"
    train, test = data[source]
    out = test if same_source else data["cifar100"][1]
    config = {"resolution": 224, "input_policy": "released_cifar10",
              "mean": stats[benchmark]["mean"], "std": stats[benchmark]["std"]}
    train_rows = cohort_indices(train.targets, known, cap)
    known_rows = cohort_indices(test.targets, known)
    unknown_rows = cohort_indices(out.targets, unknown)
    return (
        BenchmarkDataset(train, train_rows, config, training=True),
        BenchmarkDataset(test, known_rows, config),
        BenchmarkDataset(out, unknown_rows, config, unknown=True),
    )


def manifest(dataset):
    return [{"id": dataset.split.identity(index), "class_id": dataset.split.targets[index],
             "label": -1 if dataset.unknown else label} for index, label in dataset.rows]


def verify_transforms(dataset, transform):
    image = dataset.image(dataset.rows[0][0])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(223)
        expected = transform(image)
        torch.random.default_generator.manual_seed(223)
        actual = dataset[0]["image"]
    if actual.shape != (3, 224, 224) or not actual.isfinite().all():
        raise ValueError("Benchmark transform produced invalid values")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def verify_membership(dataset, classes, cap, factory):
    """Run the released filter against trusted labels and stand-in row IDs."""
    split = dataset.split

    class ArchiveView:
        def __init__(self, *_args, **_kwargs):
            self.targets = split.targets
            self.data = np.arange(len(split.targets))
            if split.archive is not None:
                self.samples = list(zip(split.images, split.targets, strict=True))

    names = {"cifar10": "CIFAR10_Filtered", "cifar100": "CIFAR100_Filtered",
             "tinyimagenet": "Tiny_ImageNet_Filtered"}
    scope = {"datasets": SimpleNamespace(CIFAR10=ArchiveView, CIFAR100=ArchiveView),
             "ImageFolder": ArchiveView, "np": np}
    exec(factory, scope)
    reference = scope[names[split.dataset]](
        root="archive", train=cap is not None, classes=classes, num_samples_per_class=cap)
    if split.archive is None:
        expected = list(zip(reference.data.tolist(), reference.targets.tolist(), strict=True))
        actual = dataset.rows
    else:
        expected = reference.samples
        actual = [(split.images[index], label) for index, label in dataset.rows]
    if actual != expected:
        raise ValueError(f"Membership or mapped labels differ for {split.dataset}/{split.partition}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=list(BENCHMARKS))
    args = parser.parse_args()
    torch.set_num_threads(4)
    splits = literal_setting(args.upstream, "split.py", "splits_AUROC")
    stats = literal_setting(args.upstream, "stats.py", "dataset_stats")
    reference = {}
    source = reference_source(args.upstream, "datasets/augmentation.py")
    exec(compile(source, "viper/datasets/augmentation.py", "exec"), reference)
    factory_tree = ast.parse(reference_source(args.upstream, "datasets/factory.py"))
    subset_names = {"CIFAR10_Filtered", "CIFAR100_Filtered", "Tiny_ImageNet_Filtered"}
    factory_tree.body = [node for node in factory_tree.body if getattr(node, "name", None) in subset_names]
    factory = compile(factory_tree, "viper/datasets/factory.py", "exec")
    import yaml
    cap = yaml.safe_load(reference_source(args.upstream, "default_configs.yaml"))["DATASET"]["num_samples_per_class"]
    benchmarks = list(dict.fromkeys(args.benchmarks))
    data, reports = prepare(args.archives, decode_all=True, required=required_archives(benchmarks))
    cohort_summary = {}
    for benchmark in benchmarks:
        cohort_summary[benchmark] = []
        for trial in range(5):
            known, unknown = class_split(splits, benchmark, trial)
            datasets = trial_datasets(data, splits, stats, cap, benchmark, trial)
            cohort = {key: manifest(dataset) for key, dataset in
                      zip(("train", "known_test", "unknown_test"), datasets, strict=True)}
            for index, dataset in enumerate(datasets):
                transform = "test_augmentation" if index else "train_augmentation"
                verify_membership(dataset, unknown if index == 2 else known, None if index else cap, factory)
                verify_transforms(dataset, reference[transform](
                    224, stats[benchmark]["mean"], stats[benchmark]["std"]))
            target = args.output / benchmark / f"trial-{trial:02}.json"
            write_report(target, {"upstream": UPSTREAM, "benchmark": benchmark, "trial": trial,
                                  "known": known, "unknown": unknown, "samples": cohort})
            with target.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            cohort_summary[benchmark].append({"trial": trial, "sha256": digest,
                                              "counts": {name: len(rows) for name, rows in cohort.items()}})
    write_report(args.output / "inventory.json", {"upstream": UPSTREAM, "sources": reports,
                                                 "cohorts": cohort_summary,
                                                 "exact_membership_comparisons": 15 * len(benchmarks),
                                                 "exact_transform_comparisons": 15 * len(benchmarks)})
    print(f"Verified {len(reports)} archives and wrote {5 * len(benchmarks)} trial manifests")


if __name__ == "__main__":
    main()
