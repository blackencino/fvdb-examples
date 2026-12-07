# warp-spvol

Sparse single-grid geometry and differentiable volumetric operators in Python, using NVIDIA Warp. A grid is a set of Warp arrays. Pass it into your own kernels, attach scalar values or external feature tensors, and compose lookup with the rest of your calculation.

The two-page comparison follows a Stanford Armadillo from mesh to signed field and back, then shows where Warp, NanoVDB, and fVDB 0.7.0 led across 121 timings. [Read the illustrated brief](https://blackencino.github.io/fvdb-examples/warp-spvol/) · [Download the PDF](https://blackencino.github.io/fvdb-examples/warp-spvol/brief.pdf)

Run the commands below from the `warp-spvol/` directory of this repository.

```sh
python -m pip install .
python -m warp_spvol.examples.fit_surface --device cpu --volume 900 --obj fitted.obj
python -m warp_spvol.examples.registration --device cpu
```

The first example fits a radius to a measured enclosed volume. Each optimizer step extracts a triangle mesh and propagates its volume derivative back to the sampled field and radius. The second estimates a translation from observations of a solid carved with Boolean operations. Both examples accept `--device cuda:0` and `--layout hash`.

To try an open scan or a closed mesh of your own:

```sh
python -m pip install '.[mesh-io]'
python -m warp_spvol.examples.mesh_pipeline scan.ply shell.obj --unsigned --resolution 128 --device cuda:0
python -m warp_spvol.examples.mesh_pipeline fitted.obj smooth.obj --flow-steps 3
```

Unsigned mode extracts the one-voxel offset surface around an open mesh. An NPZ containing `vertices` and integer `faces` works with the base installation. The output OBJ uses the input coordinate system.

## One grid, two layouts

The default `tree` hashes root coordinates, then indexes 32³ upper slots, 16³ lower slots and 8³ leaf slots. An absent child identifies an aligned region that ray traversal can skip. `hash` looks up the same 8³ leaves directly by integer leaf coordinate. Voxel addresses, external feature rows and interpolation follow the same contract with both layouts. Coordinates are in voxel units. An integer coordinate identifies a sample center for interpolation and a lower corner for piecewise-constant ray integration.

A value field stores float32 samples in z-contiguous leaf blocks. An index map returns external feature rows, including an ordinary, caller-chosen background row. Active voxels can share that row or any other row. A second array can map feature rows to coordinates in a tensor of up to four dimensions. In a kernel, `sample_indexed(mapping, coordinates, tensor, position)` interpolates through that map and accumulates gradients into aliased tensor elements, including the background. A signed field can retain the sign of an unallocated interior leaf and distinguish positive and negative inactive samples within one masked leaf.

```python
import warp as wp
import warp_spvol as sv

device = "cpu"
voxels = wp.array([(0, 0, 0), (1, 0, 0)], dtype=wp.vec3i, device=device)
grid = sv.build_from_voxels(voxels)
mapping = sv.index_map(grid, background_row=2)
features = wp.array([0.0, 4.0, 8.0], dtype=float, device=device, requires_grad=True)

@wp.kernel
def evaluate(view: sv.IndexMap, values: wp.array[float], result: wp.array[float]):
    result[0] = sv.sample_indexed(view, values, wp.vec3(1.5, 0.0, 0.0))

result = wp.zeros(1, dtype=float, device=device, requires_grad=True)
with wp.Tape() as tape:
    wp.launch(evaluate, 1, inputs=[mapping, features], outputs=[result], device=device)
tape.backward(loss=result)
print(result.numpy(), features.grad.numpy())  # [6.] and [0., 0.5, 0.5]
```

Save this example in a Python file so Warp can inspect its kernel source. Keep topology arrays immutable after building a grid. Value and external feature arrays can be updated independently.

## Toolbox

| Task | Host entry points or device functions |
| --- | --- |
| Construct topology | `build_blocks` for fully populated leaves, `build_grid` for masked leaves, `build_from_voxels` for individual coordinates, `field_from_function` for a bounded procedural field |
| Edit topology | `active_voxels`, `active_addresses`, `combine_topology`, `clip_topology`, `prune_topology`, `dilate_topology`, `erode_topology` |
| Transfer features | `coarsen_grid`, `refine_grid`, `pool_features` (mean or max), `inject_features`, `inject_from_dense`, `inject_to_dense` |
| Transfer point data | `sample_features` and `deposit_features` with nearest-active, linear or Bézier weights, plus `bin_points` and `scatter_points` |
| Inspect topology and features | `validate_grid`, `field_statistics`, `address_from_rank`, `neighbor_ranks`, `query_boxes`, `connected_components` |
| Transform scalar storage | `value_to_index`, `index_to_value`, `signed_flood_fill`, `level_set_to_fog` |
| Sample derivatives | `face_stencil`, `stencil_gradient`, `stencil_laplacian`, `sample_quadratic`, `sample_cubic`, `weno5_derivatives` |
| Convolve active features | `convolution_stencil`, `sparse_convolution` |
| Fuse depth, RGB or learned channels | `depth_band`, `integrate_tsdf` on a resident grid, `integrate_depth_map` to grow the grid |
| Query | `voxel_address`, `voxel_index`, `probe_extent`, `read_value`, `sample_value`, `sample_indexed` for flat or multidimensional payloads |
| Edit shapes | `level_set_sphere`, `level_set_torus`, `csg_field` for chainable solids, `csg` for specified output blocks, `sdf_shell`, `morphology`, `mean_curvature_flow`, `advect`, `reinitialize_sdf`, `rebuild_band` |
| Evolve samples on fixed active voxels | `redistance` for the frozen Peng/Godunov update, `subcell_redistance` for initial interface anchors, `laplacian_smooth` and `taubin_smooth` |
| Convert geometry | `dual_grid`, `edge_network`, `marching_cubes`, `dual_contour`, `mesh_to_grid` for triangle–cell overlap, `mesh_to_sdf` for closed meshes classified by parity, `mesh_to_udf` for unsigned distance including open triangle soups |
| Pack and restore | `quantize_field`, `read_quantized`, `sample_quantized`, `save_archive`, `load_archive` |
| Trace and project | `first_active`, `trace_rays`, `replay_ray_geometry`, `occupied_intervals`, `uniform_ray_samples`, `intersect_isosurface`, `transmission`, `surface_height`, `surface_thickness` |

These operators run on CPU or CUDA. Warp Tape differentiates smooth arithmetic such as interpolation weights, field payloads, and vertex positions on crossing edges. Activity masks, connectivity, sign decisions and ray paths select discrete branches. Replaying the selected cells differentiates camera geometry through their entry and exit planes. Gradient tests hold those decisions locally fixed. The runtime package imports Warp and NumPy. Native volume controls live in the benchmark suite.

Pass vertices with `requires_grad=True` to `mesh_to_sdf` or `mesh_to_udf` inside a Warp Tape to differentiate grid observations back to the input mesh. The backward pass holds voxel activity, inside/outside classification and nearest-triangle assignment fixed. The smaller `mesh_point_distances` query also differentiates the probe position. To train unsigned grid values directly, use `mesh_to_udf(..., requires_grad=True)`.

To fit a surface threshold from depth observations, run `python -m warp_spvol.examples.fit_isovalue`. A resident scalar receives the derivative through each transverse intersection.

To fit a camera from a depth image and view the result:

```sh
python -m warp_spvol.examples.inverse_render --device cpu --image depth-pair.pgm
```

The image contains target and recovered orthographic depth side by side. The fit estimates two translations in voxel units and a yaw angle in radians.

To reconstruct a surface from fourteen calibrated depth images and estimate a shared sensor bias through the extracted mesh:

```sh
python -m warp_spvol.examples.calibrate_depth --device cuda:0 --obj reconstructed.obj
```

Estimate the extinction coefficient and interior density ramp from two radiographs of a carved solid.

```sh
python -m warp_spvol.examples.fit_attenuation --device cuda:0
```

[Resident NanoVDB utilities and compatibility limits](docs/nanovdb-utilities.md) · [Single-grid capabilities and native comparisons](docs/grid-utilities.md)

## Development

```sh
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python -m unittest discover -s benchmarks -t . -p 'test_*.py' -v
ruff check .
ruff format --check .
asv machine --yes
asv run --quick --show-stderr
```

Use `asv run --bench ResidentSampling --show-stderr` for repeated synchronized timings of identical trilinear queries against the two layouts and the CUDA NanoVDB index-grid control. ASV uses the current Python environment. Activate that environment first. The optional scan fixtures, numerical contracts, coverage and benchmark interpretation are described in [the study replay guide](docs/study.md).
