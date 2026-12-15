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


class _Writer:
  """Like isaura's: appends rows to a store that the next run's ``_stored_inputs`` sees."""

  writes = []
  store = set()
  lock = None

  def __init__(self, **kwargs):
    pass

  def write(self, df, show_progress=True):
    # The describe pool shares one store connection, so a write is only safe under the lock.
    assert type(self).lock is None or type(self).lock.depth > 0
    type(self).writes.append(list(df["input"]))
    type(self).store.update(df["input"])


class _Lock:
  """The store lock, counting how deep it is held."""

  def __init__(self):
    self.depth = 0

  def __enter__(self):
    self.depth += 1

  def __exit__(self, *exc):
    self.depth -= 1
    return False


def _client(monkeypatch, tmp_path, inputs, stored, batch_size=7, keep_store=False):
  """A client whose store holds ``stored`` and whose model server computes the rest."""
  _Reader.calls = []
  _Writer.writes = []
  _Writer.store = _Writer.store if keep_store else set()
  _Writer.lock = _Lock()
  monkeypatch.setattr(BinaryStreamClient, "_store_lock", _Writer.lock)
  monkeypatch.setattr(api, "_isaura_classes", lambda: (_Reader, _Writer))
  client = BinaryStreamClient.__new__(BinaryStreamClient)
  client.model_id, client.version, client.read_store = "eosxxxx", "v1", "bucket"
  client.contribute_store = None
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
  already = set(stored)
  client._stored_inputs = lambda: already | _Writer.store
  client.resolve_version = lambda model_id, bucket: "v1"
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
  client.memory_computed = client._computed_results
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
  # The in-memory run hands the cache misses to run() to contribute; this one contributes them
  # itself, block by block, so there is nothing left for run() to write.
  assert client.memory_computed["inputs"] == [s for s in inputs if s not in set(stored)]
  assert client._computed_results is None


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


def _run_with_store(client, tmp_path, batch):
  client.contribute_store = "bucket"
  return client.run(output_h5=str(tmp_path / "out.h5"), isaura_batch_size=batch)


def test_each_block_contributes_its_own_computed_rows_once(monkeypatch, tmp_path):
  inputs = _molecules(47)
  stored = inputs[3:12] + inputs[30:41]
  client = _client(monkeypatch, tmp_path, inputs, stored)
  contributed = []
  real = client._contribute

  def spy(results, batch_size):
    # The block is already a chunk of the output when its rows are written.
    contributed.append((ChunkedH5Store(str(tmp_path / "out.h5")).shape()[0], results))
    real(results, batch_size)

  client._contribute = spy
  _run_with_store(client, tmp_path, 10)
  expected = [[s for s in inputs[lo : lo + 10] if s not in set(stored)] for lo in range(0, 47, 10)]
  expected = [block for block in expected if block]
  assert [list(r["inputs"]) for _, r in contributed] == expected
  assert _Writer.writes == expected  # one write per block, nothing written a second time
  for (rows_saved, results), block in zip(contributed, expected):
    assert results["data"].tolist() == [_value(s, False).tolist() for s in block]
  # Blocks 0-2 and the last compute something; block 3 is all stored, so it writes nothing.
  assert [rows for rows, _ in contributed] == [10, 20, 30, 47]
  assert client._computed_results is None


def test_without_a_contribute_store_nothing_is_written(monkeypatch, tmp_path):
  inputs = _molecules(25)
  client = _client(monkeypatch, tmp_path, inputs, stored=inputs[:5])
  client.run(output_h5=str(tmp_path / "out.h5"), isaura_batch_size=10)
  assert _Writer.writes == []


def test_a_failed_contribute_is_fatal(monkeypatch, tmp_path):
  inputs = _molecules(25)
  client = _client(monkeypatch, tmp_path, inputs, stored=[])

  class _Broken(_Writer):
    def write(self, df, show_progress=True):
      raise SystemExit("bucket missing")  # what isaura does on a missing bucket

  monkeypatch.setattr(api, "_isaura_classes", lambda: (_Reader, _Broken))
  with pytest.raises(RuntimeError, match="isaura contribute failed"):
    _run_with_store(client, tmp_path, 10)
  assert ChunkedH5Store(str(tmp_path / "out.h5")).shape()[0] == 10  # the failing block's chunk


def test_a_run_that_dies_partway_resumes_from_the_finished_blocks(monkeypatch, tmp_path):
  inputs = _molecules(47)
  client = _client(monkeypatch, tmp_path, inputs, stored=[])
  fetch = client._fetch_batch

  def dying(batch, idx_offset):
    if inputs[25] in batch:  # in the third block
      raise RuntimeError("model server crashed")
    return fetch(batch, idx_offset)

  client._fetch_batch = dying
  with pytest.raises(RuntimeError, match="model server crashed"):
    _run_with_store(client, tmp_path, 10)
  assert _Writer.writes == [inputs[0:10], inputs[10:20]]  # finished blocks are in the store
  assert ChunkedH5Store(str(tmp_path / "out.h5")).shape()[0] == 20

  second = _client(monkeypatch, tmp_path, inputs, stored=[], keep_store=True)
  _run_with_store(second, tmp_path, 10)
  # Only what the first run did not reach is computed and contributed.
  assert [s for batch in second.computed_batches for s in batch] == inputs[20:]
  assert _Writer.writes == [inputs[20:30], inputs[30:40], inputs[40:]]
  values = ChunkedH5Store(str(tmp_path / "out.h5")).values()
  assert values.shape == (47, len(COLS))
  assert (values[:20, 0] >= 1000).all() and (values[20:, 0] < 1000).all()


def test_nothing_stored_still_streams_by_block(monkeypatch, tmp_path):
  inputs = _molecules(33)
  client = _client(monkeypatch, tmp_path, inputs, stored=[])
  memory, h5 = _both_ways(client, tmp_path, batch_size=10)
  _same_matrix(memory, h5, 10)


def test_a_block_of_inputs_that_are_not_smiles_does_not_abort_the_run(monkeypatch, tmp_path):
  bad = ["C  C"] * 10
  inputs = _molecules(10) + bad + _molecules(25)[10:]
  client = _client(monkeypatch, tmp_path, inputs, stored=[])
  _run_with_store(client, tmp_path, 10)
  values = ChunkedH5Store(str(tmp_path / "out.h5")).values()
  assert np.isnan(values[10:20]).all() and not np.isnan(values[:10]).any()
  assert not any(s in bad for batch in client.computed_batches for s in batch)
  # Nothing is cached for the inputs the model never saw.
  assert _Writer.writes == [inputs[:10], inputs[20:30], inputs[30:]]


def test_a_model_that_returns_nothing_still_aborts_the_run(monkeypatch, tmp_path):
  inputs = _molecules(40)
  client = _client(monkeypatch, tmp_path, inputs, stored=[])
  client._fetch_batch = lambda batch, idx_offset: ([None] * len(batch), None)
  # Past the run's failure limit after a few blocks, as on main for the same input.
  with pytest.raises(api.DescriptorFailedError):
    _run_with_store(client, tmp_path, 10)
  assert _Writer.writes == []


def test_the_progress_total_is_the_runs_and_does_not_restart_per_block(monkeypatch, tmp_path):
  inputs = _molecules(47)
  stored = inputs[:13]
  client = _client(monkeypatch, tmp_path, inputs, stored)
  events = []
  client._progress_cb = lambda *event: events.append(event)
  client.run(output_h5=str(tmp_path / "out.h5"), isaura_batch_size=10)
  assert [e for e in events if e[1] == "plan"] == [("eosxxxx", "plan", 13, 34)]
  batches = [e[2:] for e in events if e[1] == "batch"]
  # 34 misses fall in four blocks of 7, 10, 10 and 7; server batches of 7 give 1 + 2 + 2 + 1.
  assert len(client.computed_batches) == 6
  assert batches == [(done, 6) for done in range(1, 7)]


def test_the_standalone_bar_counts_the_whole_run(monkeypatch, tmp_path):
  inputs = _molecules(47)
  client = _client(monkeypatch, tmp_path, inputs, stored=inputs[:13])
  client._progress_cb = None
  client._show_progress = True
  bars = []

  class _Bar:
    def __init__(self):
      self.tasks, self.advanced = [], 0
      bars.append(self)

    def __enter__(self):
      return self

    def __exit__(self, *exc):
      return False

    def add_task(self, description, total):
      self.tasks.append(total)
      return 0

    def advance(self, task, n):
      self.advanced += n

  monkeypatch.setattr(client, "_make_progress", _Bar)
  client.run(output_h5=str(tmp_path / "out.h5"), isaura_batch_size=10)
  assert len(bars) == 1 and bars[0].tasks == [34] and bars[0].advanced == 34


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


def _failing_on(client, failing):
  def fetch(batch, idx_offset):
    client.computed_batches.append(list(batch))
    return [None if s in failing else _value(s, False) for s in batch], None

  client._fetch_batch = fetch


def test_the_failure_limit_is_a_share_of_the_whole_run(monkeypatch, tmp_path):
  inputs = _molecules(300)
  client = _client(monkeypatch, tmp_path, inputs, stored=[])
  # 15 failures, all in the second block: over 10% of that block, under 10% of the run.
  _failing_on(client, set(inputs[100:115]))
  _run_with_store(client, tmp_path, 100)
  values = ChunkedH5Store(str(tmp_path / "out.h5")).values()
  assert np.isnan(values[100:115]).all() and not np.isnan(values[115:]).any()


def test_a_run_over_the_failure_limit_still_aborts(monkeypatch, tmp_path):
  inputs = _molecules(300)
  client = _client(monkeypatch, tmp_path, inputs, stored=[])
  _failing_on(client, set(inputs[::8]))  # 38 of 300, over the run's limit of 30
  with pytest.raises(api.DescriptorFailedError, match="limit 10% of 300"):
    _run_with_store(client, tmp_path, 100)


def test_a_small_run_where_the_model_returns_nothing_still_aborts(monkeypatch, tmp_path):
  inputs = _molecules(
    6
  )  # under the minimum failures allowed, so only the end-of-run check can stop it
  client = _client(monkeypatch, tmp_path, inputs, stored=[])
  _failing_on(client, set(inputs))
  with pytest.raises(RuntimeError, match="returned no descriptors for any of 6"):
    _run_with_store(client, tmp_path, 3)


def test_a_block_whose_few_misses_all_fail_does_not_abort_the_run(monkeypatch, tmp_path):
  inputs = _molecules(100)
  stored = [s for i, s in enumerate(inputs) if 10 <= i < 20 and i not in (12, 17)]
  client = _client(monkeypatch, tmp_path, inputs, stored)
  _failing_on(client, {inputs[12], inputs[17]})  # the only misses of the second block
  _run_with_store(client, tmp_path, 10)
  values = ChunkedH5Store(str(tmp_path / "out.h5")).values()
  assert (
    np.isnan(values[[12, 17]]).all() and not np.isnan(np.delete(values, [12, 17], axis=0)).any()
  )


def test_a_molecule_the_model_failed_on_is_not_cached(monkeypatch, tmp_path):
  inputs = _molecules(30)
  client = _client(monkeypatch, tmp_path, inputs, stored=[])
  _failing_on(client, {inputs[4]})
  _run_with_store(client, tmp_path, 10)
  written = [s for block in _Writer.writes for s in block]
  assert inputs[4] not in written and len(written) == 29
