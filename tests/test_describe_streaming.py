"""Describe with a store keeps its memory to one block of rows, and gives the same matrix.

The store, the model server and the Ersilia engine are replaced by fakes: a stored molecule's
value is ``1000 + its length`` and a computed one's is ``len`` (every feature adds its position),
so a row says which side it came from.
"""

import sys
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from zairachem.base.utils import isaura_report
from zairachem.base.utils.matrices import ChunkedH5Store
from zairachem.describe.descriptors import api
from zairachem.describe.descriptors.api import BinaryStreamClient

COLS = ["f0", "f1", "f2", "f3"]


def _value(smiles, stored):
  return (1000.0 if stored else 0.0) + len(smiles) + np.arange(len(COLS), dtype="float32")


class _Reader:
  """Like isaura's: keeps the first inputs it is given, and returns them on every later read."""

  calls = []

  def __init__(self, **kwargs):
    self.first = None

  def read(self, df):
    self.first = df if self.first is None else self.first
    inputs = list(self.first["input"])
    type(self).calls.append(len(inputs))
    rows = np.array([_value(s, True) for s in inputs]).reshape(len(inputs), len(COLS))
    out = pd.DataFrame(rows, columns=COLS)
    out.insert(0, "input", inputs)
    out.insert(0, "key", inputs)
    # isaura returns one row per stored molecule, not one per request.
    return out.drop_duplicates(subset="input")


def _client(monkeypatch, tmp_path, inputs, stored, batch_size=7):
  """A client whose store holds ``stored`` and whose model server computes the rest."""
  _Reader.calls = []
  monkeypatch.setattr(api, "_isaura_classes", lambda: (_Reader, None))
  client = BinaryStreamClient.__new__(BinaryStreamClient)
  client.model_id, client.version, client.read_store = "eosxxxx", "v1", "bucket"
  client.path = str(tmp_path)
  client.logger = api.logger
  client.input_data = list(inputs)
  client.schema = (COLS, ["float"] * len(COLS), len(COLS))
  client._feature_len = None
  client.sampler = None
  client.batch_size = batch_size
  client.splittable = True
  client._show_progress = False
  client._progress_cb = lambda *event: None
  client._provenance_kind = "featurizers"
  client._stored_inputs = lambda: set(stored)
  client.computed_batches = []

  def fetch(batch, idx_offset):
    client.computed_batches.append(list(batch))
    return [_value(s, False) for s in batch], None

  client._fetch_batch = fetch
  return client


def _molecules(n):
  return ["C" * (1 + i % 9) + "N" * (i // 9) for i in range(n)]


def _both_ways(client, tmp_path, batch_size):
  """The same run with and without an output H5: ``(in-memory result, H5 result)``."""
  memory = client._run_hybrid(output_h5=None, isaura_batch_size=batch_size)
  client._computed_results = None
  h5 = client._run_hybrid(output_h5=str(tmp_path / "out.h5"), isaura_batch_size=batch_size)
  return memory, h5


def _same_matrix(memory, h5, batch_size):
  store = ChunkedH5Store(h5["h5_file"])
  assert h5["data"] is None and h5["h5_file"].endswith("out.h5")
  assert h5["shape"] == memory["shape"] == store.shape()
  assert h5["dims"] == memory["dims"] == store.features() == COLS
  assert h5["dtype"] == memory["dtype"]
  assert h5["inputs"] == memory["inputs"] == store.inputs()
  assert np.array_equal(store.values(), memory["data"], equal_nan=True)
  assert store.values().dtype == np.float32
  sizes = [v.shape[0] for v in store.iter_values()]
  assert max(sizes) <= batch_size and len(sizes) == -(-memory["shape"][0] // batch_size)


@pytest.mark.parametrize("n", [30, 33, 8])  # a multiple of the batch size, not one, one block
def test_an_all_stored_run_gives_the_in_memory_matrix(monkeypatch, tmp_path, n):
  inputs = _molecules(n)
  client = _client(monkeypatch, tmp_path, inputs, stored=inputs)
  memory, h5 = _both_ways(client, tmp_path, batch_size=10)
  _same_matrix(memory, h5, 10)
  assert client.computed_batches == []
  assert client._computed_results is None


def test_a_mixed_run_takes_each_row_from_its_own_side(monkeypatch, tmp_path):
  inputs = _molecules(47)
  stored = inputs[::3] + inputs[5:9]
  client = _client(monkeypatch, tmp_path, inputs, stored)
  memory, h5 = _both_ways(client, tmp_path, batch_size=10)
  _same_matrix(memory, h5, 10)
  values = ChunkedH5Store(h5["h5_file"]).values()
  from_store = values[:, 0] >= 1000
  assert from_store.tolist() == [s in set(stored) for s in inputs]
  # What is contributed back is only the cache misses, and the in-memory run agrees.
  assert client._computed_results["inputs"] == [s for s in inputs if s not in set(stored)]


def test_the_computed_rows_are_removed_after_contributing(monkeypatch, tmp_path):
  inputs = _molecules(25)
  client = _client(monkeypatch, tmp_path, inputs, stored=inputs[:10])
  client.contribute_store = "bucket"
  seen = {}

  def contribute(results, batch_size):
    store = ChunkedH5Store(results["h5_file"])
    seen["inputs"] = store.inputs()
    seen["rows"] = store.shape()[0]

  client._contribute = contribute
  client.resolve_version = lambda model_id, bucket: "v1"
  client.run(output_h5=str(tmp_path / "out.h5"), isaura_batch_size=10)
  assert seen["inputs"] == inputs[10:] and seen["rows"] == 15  # the writer could read them
  assert sorted(p.name for p in tmp_path.iterdir() if "computed" in p.name) == []
  assert ChunkedH5Store(str(tmp_path / "out.h5")).shape() == (25, len(COLS))


def test_a_failed_read_leaves_no_computed_rows_behind(monkeypatch, tmp_path):
  inputs = _molecules(25)
  client = _client(monkeypatch, tmp_path, inputs, stored=inputs[:10])

  class _Failing(_Reader):
    def read(self, df):
      raise SystemExit("query failed")  # what isaura does on a read error

  monkeypatch.setattr(api, "_isaura_classes", lambda: (_Failing, None))
  with pytest.raises(SystemExit):
    client._run_hybrid(output_h5=str(tmp_path / "out.h5"), isaura_batch_size=10)
  assert [p.name for p in tmp_path.iterdir() if "computed" in p.name] == []


def test_repeated_molecules_come_out_one_row_each(monkeypatch, tmp_path):
  inputs = ["CC", "CCC", "CC", "CCN", "CCC", "CC", "CCCC", "CCN", "CCCC", "CC", "CCC", "CCN"]
  client = _client(monkeypatch, tmp_path, inputs, stored=["CC", "CCN"])
  memory, h5 = _both_ways(client, tmp_path, batch_size=5)
  _same_matrix(memory, h5, 5)
  assert h5["shape"][0] == len(inputs)


def test_an_input_that_is_not_a_smiles_stays_a_row_of_nan(monkeypatch, tmp_path):
  inputs = ["CC", "C  C", "CCC", "CCN", "C  C", "CCCC", "CCO"]
  client = _client(monkeypatch, tmp_path, inputs, stored=["CCN", "CCO"])
  memory, h5 = _both_ways(client, tmp_path, batch_size=3)
  _same_matrix(memory, h5, 3)
  values = ChunkedH5Store(h5["h5_file"]).values()
  assert np.isnan(values[[1, 4]]).all() and not np.isnan(values[[0, 2, 3, 5, 6]]).any()


def test_only_the_blocks_own_stored_molecules_are_read(monkeypatch, tmp_path):
  inputs = _molecules(40)
  stored = inputs[:12] + inputs[30:]  # blocks of 10: 10, 2, 0, 10
  client = _client(monkeypatch, tmp_path, inputs, stored)
  client._run_hybrid(output_h5=str(tmp_path / "out.h5"), isaura_batch_size=10)
  # One reader per block with stored molecules (+ one molecule read first to learn the columns).
  assert _Reader.calls == [1, 10, 2, 10]


def test_no_matrix_of_all_the_rows_is_built_with_an_output_h5(monkeypatch, tmp_path):
  n, batch = 50, 10
  inputs = _molecules(n)
  client = _client(monkeypatch, tmp_path, inputs, stored=inputs[::2])
  built = []

  def spied(name):
    real = getattr(np, name)

    def wrapper(*args, **kwargs):
      out = real(*args, **kwargs)
      if getattr(out, "ndim", 0) == 2:
        built.append((name, out.shape))
      return out

    return wrapper

  for name in ("full", "vstack", "empty", "zeros", "concatenate"):
    monkeypatch.setattr(np, name, spied(name))
  client._run_hybrid(output_h5=str(tmp_path / "out.h5"), isaura_batch_size=batch)
  assert built and max(rows for _, (rows, _) in built) <= batch
  assert max(_Reader.calls) <= batch


def test_the_peak_memory_is_a_block_not_the_matrix(monkeypatch, tmp_path):
  wide = [f"f{i:03d}" for i in range(400)]
  monkeypatch.setattr(sys.modules[__name__], "COLS", wide)
  n, batch = 10000, 500
  inputs = _molecules(n)
  client = _client(monkeypatch, tmp_path, inputs, stored=inputs[: n // 2], batch_size=batch)
  client.schema = (wide, ["float"] * len(wide), len(wide))
  matrix_bytes = n * len(wide) * 4
  tracemalloc.start()
  try:
    client._run_hybrid(output_h5=str(tmp_path / "out.h5"), isaura_batch_size=batch)
    _, peak = tracemalloc.get_traced_memory()
  finally:
    tracemalloc.stop()
  assert peak < matrix_bytes / 2, f"peak {peak / 1e6:.1f} MB vs matrix {matrix_bytes / 1e6:.1f} MB"


def _lake_migration(monkeypatch, tmp_path, n_lake, batch):
  """Run the lake -> project migration for ``n_lake`` molecules; return what the fakes saw."""
  import isaura.base
  import isaura.manage

  lake = _molecules(n_lake)
  seen = {"reads": [], "writes": [], "migrated": None}

  class Store:
    def __init__(self, **kw):
      pass

    def ensure_bucket(self, name):
      pass

    def upload_file(self, *a):
      pass

  class Checker:
    def __init__(self, bucket, model, version):
      self.has = set(lake) if bucket == isaura_report.DEFAULT_ISAURA_BUCKET else set()

    def __enter__(self):
      return self

    def __exit__(self, *a):
      return False

    def seen_many(self, smiles):
      return {s: [s in self.has, None] for s in smiles}

  class Reader:
    def __init__(self, input_csv, **kw):
      self.inputs = list(pd.read_csv(input_csv)["input"])

    def read(self):
      seen["reads"].append(len(self.inputs))
      return pd.DataFrame({"key": self.inputs, "input": self.inputs, "f0": 1.0})

  class Writer:
    def __init__(self, bucket, **kw):
      assert bucket == "proj"

    def write(self, df):
      seen["writes"].append(len(df))

  monkeypatch.setattr(isaura.base, "MinioStore", Store)
  monkeypatch.setattr(isaura.manage, "IsauraChecker", Checker)
  monkeypatch.setattr(isaura.manage, "IsauraReader", Reader)
  monkeypatch.setattr(isaura.manage, "IsauraWriter", Writer)
  monkeypatch.setattr(isaura_report, "_engine_running", lambda: True)
  monkeypatch.setattr(isaura_report, "ersilia_model_version", lambda m: "v1")
  monkeypatch.setattr(isaura_report, "echo", lambda *a, **k: None)
  monkeypatch.setattr(isaura_report, "DEFAULT_ISAURA_BATCH_SIZE", batch, raising=False)
  monkeypatch.setattr(
    isaura_report, "record_migration", lambda out, m, n: seen.update(migrated=(m, n))
  )
  isaura_report.create_and_migrate_project("proj", ["eosaaaa"], [], lake, output_dir=str(tmp_path))
  return seen


def test_the_migration_reads_and_writes_one_block_at_a_time(monkeypatch, tmp_path):
  pytest.importorskip("isaura")
  seen = _lake_migration(monkeypatch, tmp_path, n_lake=23, batch=10)
  assert seen["reads"] == [10, 10, 3]
  assert seen["writes"] == [10, 10, 3]
  assert seen["migrated"] == ("eosaaaa", 23)


def test_the_migration_of_one_block_is_one_read_and_one_write(monkeypatch, tmp_path):
  pytest.importorskip("isaura")
  seen = _lake_migration(monkeypatch, tmp_path, n_lake=10, batch=10)
  assert seen["reads"] == [10] and seen["writes"] == [10] and seen["migrated"] == ("eosaaaa", 10)
