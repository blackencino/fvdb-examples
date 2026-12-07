# Replaying the sparse-volume study

The measured workloads start with resident arrays in voxel coordinates. The independent package ships deterministic synthetic fixtures. Detailed scans are optional. This checkout has no dependency on a study checkout, compiled fVDB extension, PyTorch, or hosted dataset to run its default tests.

The R11 brief compares the measured wins and shows a mesh-to-field round trip. Open `comparison/index.html` locally or read the two-page PDF. The full R10 study gives the timing boundaries, methods, and Python listings. [Brief (PDF)](comparison/brief.pdf) · [Online scorecard](https://blackencino.github.io/fvdb-examples/warp-spvol/#wins) · [Full study](https://blackencino.github.io/fvdb-examples/warp-spvol/full-report.html)

| Question | Evidence in this repository |
| --- | --- |
| Do the layouts map signed coordinates, masks, and inactive voxels consistently? | Grid tests exercise boundaries between all tree levels, repeated coordinates, empty construction and compact ranks. |
| Can a sparse lookup feed a learnable tensor? | Field tests compare trilinear sample derivatives with known weights, including active/background aliases and external feature addresses with one to four components. |
| Can a mesh be recovered or converted to distances? | Geometry tests exercise shared vertices on leaf boundaries, face connectivity, sign for a closed mesh, unsigned distance on open geometry, paged lookup and derivatives. |
| Do Boolean and differential operators solve the same problem? | Operator tests evaluate level-set arithmetic, morphology and flow against analytic or dense references. The operator ASV suite times end-to-end calls, including temporary allocations. |
| Does extraction work in an optimization loop? | The fit_surface example changes the radius, reclassifies cells, and recovers a target volume. Its test checks the recovered volume, analytic sensitivity, and edge incidence of the final closed mesh. The surface_observations example attaches a capped squared-distance loss to unorganized measured points, with a rebuilt nearest face at each extraction. |
| Can observations constrain a pose? | The registration example estimates three translation components through trilinear field samples. The test checks the recovered pose and residual. |
| Does empty-space traversal produce the correct line integral? | Ray tests check disconnected intervals, boundary ties, forward/backward rays, learned foreground/background densities and finite differences of transmission. Column queries measure subvoxel contact and integrate all negative intervals of a signed field. |
| What does combining device calls save? | Fusion ASV compares staged sample/transfer launches, a single explicitly composed kernel, and CUDA graph replay of each. Setup checks the outputs agree. Graph capture amortizes launch overhead. Only the explicitly composed kernel removes the intermediate array. |
| Which comparisons time a native implementation? | ResidentSampling benchmarks Warp's CUDA NanoVDB index volume and warp-spvol array kernels on identical coordinates, values and queries. The fixture includes a missing region inside the volume. Setup verifies every query, position derivative and accumulated feature-row derivative against an independent trilinear oracle, including the learned exterior row. |

## Conventions

Leaf coordinates count blocks. Voxel coordinates count individual samples. A difference of one voxel is one unit of length. Negative values indicate the interior in level-set operations. Transform vertices, query points, and distances into the same units before constructing a grid. Marching cubes emits triangles only across fully sampled cells. Include neighboring sample blocks at the edge of the surface of interest. `mesh_to_sdf` uses odd/even ray crossings and requires a closed triangle surface bounding a solid. `mesh_to_udf` has no inside/outside requirement. An active index is a rank, independent of a dense leaf slot and independent of a caller's chosen background row.

For gradient comparisons, choose perturbations small enough to keep the local selection unchanged and large enough to resolve float32 rounding. Rebuilding connectivity on subsequent optimization steps is supported. An exact topological transition can have distinct one-sided derivatives.

## Scan replays and native controls

Point `SPVOL_STUDY_DATA` at the existing fixture tree (containing `scans` and `scratch/mesh-field-native`). The fast suite needs none of these files. The slow lane reads the licensed study inputs in place.

```sh
SPVOL_STUDY_DATA=/path/to/study SPVOL_DEVICE=cuda:0 python -m unittest -v tests.test_scans
```

This replays Armadillo, Buddha, Bunny and Dragon at 256 and 512. Extracted meshes are compared to the saved oriented triangle arrays and vertex positions. Mesh-to-field tests compare signed and unsigned distances with the resident NanoVDB control. The UDF replay also uses the original uncapped Bunny, a cut Dragon, and a reversed-winding open mesh. Set `SPVOL_SCAN_RESOLUTIONS=256` for a shorter run. The optional Hairball replay uses a separate open triangle soup and checks active counts and sampled distances against saved native probes. Enable it with `SPVOL_HAIRBALL_PITCH=.003`. The finer `.001` case needs a large-memory accelerator.

Geometry ASV cases include a generated torus, the scans, and an optional paged Hairball. For live timing of the original native Mesh2SDF and Mesh2UDF kernels, set `SPVOL_NANOVDB_DRIVER` to the study's `native/bin/mesh_field_native` executable. Its tracker reports the median of five timed resident builds in milliseconds. ASV host timings for the Python entry points are in seconds. Native controls are external benchmark dependencies.

Portable payload tests cover fixed-point packing at 4, 8 and 16 bits per leaf and coordinate derivatives of decoded trilinear sampling. The NPZ archive stores logical coordinates, activity and payload arrays and can rebuild either lookup layout. This archive is its own versioned format.

## Timing

ASV times completed work by synchronizing the selected Warp device inside the timing method. Kernel compilation and preparation of resident inputs are in setup. Some entry points allocate and synchronize internally to return exactly sized arrays. Those costs are part of their end-to-end timings. Different benchmark families have different scopes, units and sample counts. Record this repository's commit, Warp version, device, benchmark parameters and the exact fVDB or direct NanoVDB revision for new timings.

## Upstream conventions

Public functions and device structs are explicitly re-exported from a private implementation package, following Warp FEM. The suite uses unittest with Warp devices, Ruff formatting with 120 columns, and ASV benchmarks. Upstream references are the [Warp 1.20.0 contributor guide](https://github.com/NVIDIA/warp/blob/v1.20.0/CONTRIBUTING.md), [FEM facade](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/fem/__init__.py), [Ruff configuration](https://github.com/NVIDIA/warp/blob/v1.20.0/pyproject.toml), and [benchmark suite](https://github.com/NVIDIA/warp/tree/v1.20.0/asv).

The optional `SurfaceExtraction` benchmark exercises the installed fVDB marching-cubes operator on a procedurally sampled sphere. Inputs are reordered to fVDB's own voxel order during setup. Each implementation checks vertex positions by source edge, oriented triangle connectivity and radial error. Run it from an environment that already provides fVDB and its compatible PyTorch build.

The optional `UniformDualContour` benchmark compares fVDB 0.7.0's full-detail Hermite/QEF extraction with both Warp layouts on a procedural plane crossing signed leaf boundaries. Run the self-contained CUDA control from the repository root to check all positions, normals and oriented triangles.

```sh
python -m unittest -v benchmarks.test_meshing_control.TestMaskedMeshingControl.test_uniform_dual_contour
```

Three inverse problems share an executable and a small optimizer. `python -m warp_spvol.examples.inverse tomography` recovers densities from transmission, including the background density. `python -m warp_spvol.examples.inverse contact` fits parameters from impact times. The shear problem fits a nonrigid surface from unpaired observations and can expose a deformation that the front view cannot identify. The tests compare observation Jacobians with finite differences. Run it with `python -m warp_spvol.examples.inverse shear`.

`TransformedDifference` times the same fractional rigid cutter on tree and leaf-hash value fields and on actual NanoVDB value grids. Its independent dense reference includes trilinear interpolation. These value-grid controls complement the index-grid trilinear lookup benchmark.

## Running a published scan without the archived study

The Stanford 3D Scanning Repository distributes the Bunny reconstruction in a tarball. The meshes remain subject to the terms on its [dataset page](https://graphics.stanford.edu/data/3Dscanrep/). The Python package contains no Stanford mesh data.

```sh
python -m pip install '.[mesh-io]'
curl --fail --location --output bunny.tar.gz https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz
tar -xOzf bunny.tar.gz bunny/reconstruction/bun_zipper.ply > bunny.ply
python -m warp_spvol.examples.mesh_pipeline bunny.ply bunny-shell.obj --unsigned --resolution 128
```

This uses the uncapped input and extracts an offset surface around it. For the study's original Bunny archive the SHA-256 digest is `a5720bd96d158df403d153381b8411a727a1d73cff2f33dc9b212d6f75455b84`. The saved-control replay requires the additional frozen reference fields and meshes described above.

## Connected regions and surface fitting

`connected_components` labels foreground regions through shared voxel faces. Both directories use the same joining and label-compaction kernels. `dual_contour` places a vertex by fitting tangent planes in each participating cell. Finite differences in the unit suite check how a positional loss changes the source scalar samples.

For arrays in compact voxel-rank order, `warp_spvol.subcell_redistance` applies the fVDB 0.7.0 interface anchor at each strict face crossing. `warp_spvol.redistance` supplies the Peng/Godunov update with frozen signs. Both accept Euler, Heun and third-order SSP steps. `warp_spvol.laplacian_smooth` applies a mean or Taubin pair to scalar or multichannel rows with zero-flux or signed boundaries. `warp_spvol.taubin_smooth` applies the signed-boundary pair to compact scalar samples. The example composes these operators on a noisy sphere.

```sh
python -m unittest tests.test_components tests.test_dual_contour tests.test_subcell_redistance tests.test_taubin_smoothing
python -m warp_spvol.examples.taubin_smoothing --device cpu --subcell
SPVOL_DEVICE=cuda:0 asv run --bench 'ConnectedComponents|DualContour|VoxelTaubin'
```

## Scope of the implementation

`dual_grid` labels each geometric corner by its position plus half a voxel on
each axis, in the source's voxel coordinates. Both border modes use this same
label. For repeated duals, shift the external origin by minus half the voxel
spacing each time. fVDB 0.7.0 labels an interior corner by the lowest of its
eight incident voxel centers, one index lower on each axis, and alternates the
stored primal and dual origins on successive calls. The `DualGeometry`
benchmark accounts for this indexing convention and compares the complete sets.
Its wireframe control checks every corner and all twelve edges per cell.

- Warp Tape differentiates the arithmetic on the selected branch. A nearest triangle or a ray hit still requires an algorithmic choice. The mesh builder saves the nearest feature and evaluates its distance with Warp operations. For a regular isosurface hit, the code explicitly uses the implicit derivative of the field equation at the chosen root. No operator registers a custom backward kernel.
- Topology and index maps are fixed within a differentiation pass. `mesh_point_distances` differentiates a closest-triangle observation. Mesh-to-field construction makes discrete topology and sign decisions and performs host readbacks. Passing trainable mesh vertices to either distance builder records a closest-triangle witness per active site and propagates sample losses back to the mesh. Optional scan tests compare a spatially varying deformation to fresh voxelizations. Its returned UDF payload can also be trained independently.
- Grid leaf slots and ordinary active ranks use signed 32-bit addresses. The paged mesh-to-UDF path uses 64-bit ranks and ordinary 2D Warp arrays. Compact meshes use a dense temporary leaf directory. For widely separated components, the builder can sort candidates from each triangle's expanded leaf bounds. This keeps empty space between components out of the allocation. Sort scratch supports up to 1,073,741,823 proposals, including duplicates. Mesh-to-SDF still uses bounded storage for interior sign classification.
- Surface extraction, topology construction and ray path building allocate exactly sized outputs from device counts. The fusion benchmark captures a resident sampling/transfer pipeline after allocation. Whole-program graph capture is workload dependent.
- Binary dilation allocates touched neighbor leaves and erosion removes empty leaves. Scalar erosion, scalar dilation and CSG operate on destination blocks. Supply enough destination blocks for features moving outside the input band. Volume-preserving curvature flow is a discrete approximation in voxel units, with tests for the constrained update, its adjoint and a closed-surface checkpoint.
- The default suite covers the portable synthetic problems. The optional lanes replay the original scan data and use external native controls. Hardware-specific presentation figures, timing histories and media from the original report remain in the study archive.

The data-backed editing tests compare both storage layouts against the saved, transformed Bunny/Armadillo difference, box morphology and eight-step constrained-flow fields. `ScanEditing` times box opening, spherical dilation and constrained flow on each of the four detailed 256-resolution scans. The original frozen outputs used for field conversion and editing are separate from the publicly downloadable source meshes.
