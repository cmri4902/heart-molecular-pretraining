# HEART conformer reconstruction

This standalone preparation pipeline reconstructs all exact isomeric molecular identities from the experimental workbook, without needing earlier conformer libraries. Existing V1 datasets are not modified. It uses full product SMILES, not reaction enumeration. No training is performed.

## Run

Use a new output directory. Requirements: Python, NumPy, RDKit (local tests: 2025.09.4), openpyxl. Slurm launcher uses 24 CPU workers, 32 GB and 12 hours by default. Set ROOT, EXCEL, OUT and PYTHON for your environment. Keep the source and workbook unchanged during a build.

```bash
python -m unittest -v test_recovery
python prepare_recovery.py inventory --excel /path/to/workbook.xlsx
sbatch recover.sbatch
```

Generation uses up to 20 independent seeds starting at 1000, stops at 10 accepted geometries, and uses up to 30 extra attempts only if no geometry survived the first 20. The zero-rescue stage stops at its first success. Most ordinary attempts use heavy-atom random-coordinate ETKDGv3; every fifth uses explicit H. Zero-rescue alternates these approaches and increases embedding iteration/timeout budgets. Each candidate is MMFF-optimized (3000 iterations), checked for convergence, finite 3D coordinates, gross bond/clash problems and specified stereo. Fixed-correspondence, proper-rotation heavy-atom Kabsch RMSD below 0.5 angstrom is considered duplicate. This is not symmetry-corrected RMSD or an experimental/thermodynamic validation. No 2D fallback. Unspecified stereochemistry remains unspecified in the molecular identity. Records retain the attempted seed, method, QC and accepted conformer index.

## Outputs

- `records/*.npz`: atoms, coordinates (K,N,3), JSON metadata. Zero-length coordinate arrays denote unresolved structures.
- `samples.csv`: experimental observations and complete sample/product mapping.
- `sample_products.csv`: sample to structure links, primary/secondary role.
- `primary_only.csv`: one primary-product view per observation.
- `all_products.csv`: all product references, sample ID, label and inverse product-count loss weight for a potential independent-product baseline. The shared label is not a measured individual-product label. Group by sample and connectivity for any future split; no folds are generated here.
- `structures.csv`, `generation_attempts.csv`, `coverage.csv`, `manifest.json`, `build_identity.json`: QC, provenance, checksums and count distribution. Both views retain unresolved records; zero conformers are not usable for 3D training.

Run `cat "$OUT/manifest.json"` after the job; `geometry_rechecked` should be true after audit. Exit code 2 indicates incomplete 3D coverage, not necessarily a computational failure. A rerun with identical inputs and script skips completed structure records (including unresolved records); interrupted structures are regenerated. Keep old outputs and use a new directory for changed policies. No automatic retry of completed unresolved records on resume.

This is a fresh reconstruction, not coordinate-identical reproduction of the old library. Keep unpublished data, results, local paths and unapproved code off public repositories. Review Slurm settings and workbook-specific assumptions before publication.
