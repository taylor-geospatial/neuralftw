# Add or Recommend a Dataset

CoordBench grows as users suggest new georeferenced regression and classification tasks.
You can either recommend a dataset in an issue or contribute the Parquet table and catalog entry in a pull request.

## Option 1: Recommend a Dataset

[Open a GitHub Issue](https://github.com/taylor-geospatial/neuralftw/issues/new) with four details:

1. Dataset name, source paper or URL, and license (must allow public redistribution or reproducible automated download).
2. Spatial extent (global, continental, or regional) and approximate sample count `N`.
3. Target variable(s) and task type (`regression`, `multi-target regression`, `classification` with class count, or `multilabel`).
4. What gap it fills, such as an underrepresented domain (hydrology, marine, urban mobility, cryosphere, biodiversity) or a distinct spatial scale.

## Option 2: Contribute a Dataset Directly

### 1. Parquet Format

Each CoordBench dataset is an Apache Parquet file stored in [`taylor-geospatial/CoordBench`](https://huggingface.co/datasets/taylor-geospatial/CoordBench) at `data/<family>/<name>.parquet`.

| Column | Type | Requirement |
|---|---|---|
| `lat` | `float64` | Finite WGS84 latitude in `[-90, 90]`. |
| `lon` | `float64` | Finite WGS84 longitude in `[-180, 180]`. |
| `<target>` | `float64` / `int64` / `string` | One or more target columns. Regression targets must be numeric; classification labels may be integers or strings. |
| `is_test` *(optional)* | `bool` | Include only when the upstream benchmark defines an official test split (`split='official'`). |

### 2. Quality Checks

Before opening a PR, verify four conditions:

- [ ] No duplicate coordinates with conflicting labels (or document intentional multi-sample sites).
- [ ] Valid coordinates with no `(0.0, 0.0)` placeholders and no swapped `(lat, lon)` axes.
- [ ] Non-degenerate targets: classification tasks have at least two populated classes per fold, and regression targets have non-zero variance.
- [ ] Verified upstream citation and a license that permits inclusion in CoordBench.

### 3. Register in the Catalog and Taxonomy

1. Add the dataset spec to `src/neuralftw/coordbench/catalog.py` (family, Parquet path, target column(s), `task_type`, and optional official test column).
2. Assign its domain family in `src/neuralftw/coordbench/taxonomy.py` (`climate`, `soil`, `landcover`, `agriculture`, `ecology`, `socioeconomic`, `health`, `infrastructure`, `elevation`, or `hydrology`).
3. Add unit tests in `tests/coordbench/test_catalog.py` and run a dry check:

    ```bash
    neuralftw datasets
    neuralftw coord --model xyz --datasets <your-dataset> --split both --cell-deg 10 --dry-run
    ```

4. Open a pull request listing the domain, sample count, license, and source citation. Maintainers will upload the Parquet file to `taylor-geospatial/CoordBench` and backfill leaderboard scores across registered models.
