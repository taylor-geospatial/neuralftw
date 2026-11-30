# Add or Recommend a Dataset

CoordBench is a growing benchmark suite—we actively add new georeferenced regression and classification datasets as the community recommends them.

---

## Option 1: Recommend a Dataset (GitHub Issue)

Don't have time to format a Parquet table and PR? [Open a GitHub Issue](https://github.com/taylor-geospatial/neuralftw/issues/new) with:

1. **Dataset name, source paper/URL, and license** (must allow public redistribution or reproducible automated download).
2. **Spatial coverage & sample count** (e.g., global, continental, or regional; approximate `N`).
3. **Target variable(s) & task type** (`regression`, `multi-target regression`, or `classification` with class count).
4. **Why it adds signal**: e.g., fills an underrepresented domain (hydrology, marine/ocean, urban mobility, cryosphere, biodiversity) or tests a specific spatial scale / temporal shift.

---

## Option 2: Contribute a Dataset Directly (PR)

### 1. Required Parquet Schema

Each CoordBench table is a clean Apache Parquet file stored in [`taylor-geospatial/CoordBench`](https://huggingface.co/datasets/taylor-geospatial/CoordBench) under `data/<family>/<name>.parquet`:

| Column | Type | Requirement |
|---|---|---|
| `lat` | `float64` | WGS84 latitude in `[-90, 90]`, finite (no NaNs). |
| `lon` | `float64` | WGS84 longitude in `[-180, 180]`, finite (no NaNs). |
| `<target>` | `float64` / `int64` / `string` | One or more target columns. Regression targets must be numeric; classification labels can be integer or string categories. |
| `is_test` *(optional)* | `bool` | Included only when the upstream benchmark defines an official held-out test split (evaluated under `split='official'`). |

### 2. Quality & Leakage Checklist

Before submitting a dataset, verify:

- [ ] **No duplicate coordinates with conflicting labels** (or document intentional multi-sample design).
- [ ] **Clean coordinate validity**: no `(0.0, 0.0)` null-island placeholders or swapped `(lat, lon)` axes.
- [ ] **Reasonable class balance / non-degenerate targets**: classification datasets have ≥ 2 populated classes across folds; regression targets have non-zero variance.
- [ ] **Clear license & citation**: upstream dataset license permits inclusion in CoordBench and the paper/source citation is verified.

### 3. Register in CoordBench Catalog & Taxonomy

1. Add the dataset specification to `src/neuralftw/coordbench/catalog.py` (family, Parquet path, target column(s), `task_type`, and optional official test column).
2. Map the dataset to its domain family in `src/neuralftw/coordbench/taxonomy.py` (e.g., `climate`, `soil`, `landcover`, `agriculture`, `ecology`, `socioeconomic`, `health`, `infrastructure`, `elevation`, `hydrology`).
3. Add unit tests in `tests/coordbench/test_catalog.py` and verify:

    ```bash
    neuralftw datasets
    neuralftw coord --model xyz --datasets <your-dataset> --split both --cell-deg 10 --dry-run
    ```

4. Open a pull request describing the dataset, its domain, sample count, license, and source citation. Maintainers will upload the Parquet table to `taylor-geospatial/CoordBench` and backfill the leaderboard across all registered models.
