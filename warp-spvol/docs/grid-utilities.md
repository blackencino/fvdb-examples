# Resident single-grid utilities

A `Grid` describes occupied integer coordinates. Its compact rank identifies one spatial sample. An `IndexMap` can map several ranks to one feature row and binds a row for the background. A `ValueField` stores scalar samples in 8³ blocks, with optional signs for inactive interior tiles. The tree and leaf hash implement these contracts with the same public operators.

| Capability | Interface and scope | Independent check |
| --- | --- | --- |
| Mesh to field | `mesh_to_sdf` classifies a closed surface by parity, including mixtures of face windings. `mesh_to_udf` handles open surfaces and degenerate triangles. Vertices and distances use voxel units. | NanoVDB 14 distance values and signs on the Stanford scans, open cuts and Hairball. A separate finite-difference test deforms the input mesh. |
| Mesh to active cells | `mesh_to_grid` marks each voxel cell touched by a triangle, including a shared face, edge or corner. The result can feed topology or feature operators. | A clipping oracle checks conservative triangle–cell overlap. fVDB 0.6.0 samples points on triangles and rounds them to cells, which can leave gaps on thin geometry. |
| Uniform dual contouring | `dual_contour` returns vertex positions, oriented triangles and unit Hermite normals from a Grid with rank values or an IndexMap with external values. | Box corners, planar normals, missing incident cells and fixed-branch loss gradients have independent geometric checks. |
| Field to mesh | `marching_cubes` accepts blocks, compact active samples or externally indexed samples. All eight corners must exist. Returned endpoint pairs identify spatial ranks even when features alias. | The fVDB CUDA control compares shared edges, vertex positions and oriented triangles for all 256 cell configurations and narrow bands on four scans. An application supervises extracted faces from unorganized 3D observations and differentiates the distance loss into the field. |
| Solid modeling | `csg_field` returns a signed field for further unions, intersections and cuts on a common lattice. `csg` also accepts a rigidly transformed cutter and explicit destination blocks. | A four-scan regression subtracts the union of Buddha and Armadillo from the union of Dragon and Bunny. Tests check inactive interiors, shared lattice samples and gradients back through chained cuts. |
| Face-connected components | `connected_components(grid)` returns compact labels and a count for six-neighbor connectivity. Resolve a coordinate with `voxel_index` before reading its label. | Independent graph searches verify the full partition across leaf boundaries, negative coordinates, sparse bridges and signed lattice endpoints. |
| Topology | Reduce tight active-coordinate bounds, enumerate active coordinates, combine sets, clip an inclusive box, prune by rank, dilate and erode 6-, 18- or 26-connected neighborhoods. | Coordinate-set oracles include negative coordinates and lattice limits. The matching fVDB 26-connected CUDA dilation calls NanoVDB. |
| Resampling and transfer | Resample full leaves directly where possible, build parent/child grids with dyadic or independent integer XYZ factors, pool arbitrary strided boxes, prolong features, or transfer between coordinate lists, aligned active sets and XYZC arrays at a signed origin. | fVDB coordinate and value controls, aliased feature gradients, deterministic max-pooling winners and a multichannel encoder/decoder test. |
| Point–grid transfer | `sample_features` and `deposit_features` form a transpose pair on multichannel data. Grid uses zero padding. IndexMap resolves missing neighbors to its background row. | Nearest-active, trilinear and fVDB Bézier transfers are checked against the native operators. Spatial Jacobians and their feature adjoints have separate controls. The 27-neighbor fVDB basis gives constant fields a gain of eight. |
| Level-set evolution | `mean_curvature_flow` supports a volume constraint. `advect`, `reinitialize_sdf` and `rebuild_band` transport the surface and restore a narrow band. | Analytic fields and archived Armadillo/Bunny curvature-flow checkpoints exercise both layouts. |
| Dual geometry | `dual_grid` builds corners incident to any or all eight source voxels. `edge_network` emits a wireframe for each active voxel. A dual corner labeled c is at c − ½ in the source lattice. | Coordinate-set and wireframe controls compare with fVDB, accounting for its lower-corner labeling in interior-only mode. |
| Sparse convolution | Build a reusable int32 neighbor array for an XYZ kernel. Apply learned (tap, input channel, output channel) weights at the existing active sites. | NumPy cross-correlation and installed fVDB convolution check the values, input adjoints and weight adjoints. Benchmarks separate stencil preparation from execution and training. |
| Depth fusion | `integrate_tsdf` fuses a calibrated image on a fixed grid. `integrate_depth_map` also allocates observed neighborhoods and transfers previous values and weights. Pass registered float feature images or uint8 colors to either operation. | The native controls check rank-reordered distances, weights and active coordinates over successive views. A 14-view example calibrates a depth sensor through surface extraction. An independent fVDB control compares fused RGB and 16-channel features. |
| Ray integration | `trace_rays` and `occupied_intervals` expose active runs. `uniform_ray_samples` emits fixed or cone-stepped bins clipped to active runs or selected by occupied midpoints. `optical_depth` and `transmission` integrate learned densities. | Interval oracles cover gaps and clipping. Density and background gradients are checked through transmission. |
| Surface intersection | `intersect_isosurface` returns the first root of the continuous trilinear field along an arbitrary ray. Regular roots differentiate with respect to sampled values, ray origin, ray direction and an optional resident isovalue. | A cubic root oracle covers multiple hits, tangencies and oblique rays. The fVDB plane control uses a scene where its sampled-sign algorithm gives the same depth. |

## A complete cut on resident triangles

Given two vertex arrays in the same voxel frame and their triangle indices, these calls produce the cut surface. The output mesh has shared vertices. A Warp kernel computing a smooth loss on those vertices can feed `tape.backward(loss)`. Mark the source vertex arrays with `requires_grad=True` before entering the tape to differentiate into either mesh.

```python
with wp.Tape() as tape:
    solid = sv.mesh_to_sdf(solid_vertices, solid_triangles, 3)
    cutter = sv.mesh_to_sdf(cutter_vertices, cutter_triangles, 3)
    cut = sv.csg_field(solid, cutter, "difference")
    vertices, triangles, endpoints = sv.marching_cubes(cut.grid, cut.values)
```

## Point coordinates and locality

Point ranges index a stable permutation of the original IDs. `quantize_point_offsets` stores the subvoxel part of each original position in 3 or 6 bytes. A user kernel can call `decode_point_offset(voxel, packed[ids[i]])` to recover positions in a selected voxel. `spatial_keys` returns a Morton or Hilbert key per active rank for applications that want to sort a traversal or features spatially. Sorting is optional.

## Conventions that affect results

- **Activity and padding.** Indexed sampling, prolongation and indexed dense export read the caller's background row for missing coordinates. Active voxels may share it. Convolution and block averaging are sparse neural operators with zero padding. Block means divide by the full block volume. Max pooling considers active children, returns negative infinity for uncovered blocks and breaks ties by XYZ coordinate. Binary topology morphology changes activity. Scalar morphology changes field values.
- **Differentiability.** The mesh builders record a closest triangle and barycentric coordinates when input vertices require gradients. Warp differentiates distance to that witness. Exact contact and truncation use a zero derivative. Surface extraction differentiates edge positions with case selection held fixed. TSDF fusion differentiates valid depth and confidence values for a fixed projection and classification. A remeshing test differentiates enclosed volume through both conversions to the input scan vertices. Across both layouts and four scans at 128 through 1024, its scale derivative agreed with centered differences within 0.88%.
- **Calibrated depth.** An integer point is a voxel center. The supplied 4×4 transform maps it into camera space. Measurements are camera-axis depths, in the units of the truncation margin. A point with projected horizontal coordinate −0.25 lies outside the image here. fVDB 0.6.0 casts this coordinate to pixel zero before testing visibility. The native control exercises this boundary explicitly.
- **Mesh coordinates.** Marching cubes returns float32 positions in voxel coordinates. Around an absolute offset of 2²⁵, a float32 coordinate cannot distinguish adjacent voxels and extracted triangles can collapse. Center the grid in a local voxel frame for extraction and add the global offset in float64.
- **Cost boundaries.** Topology construction and exact-size meshing include host reads to size their output arrays. A precomputed convolution stencil can be reused across feature updates and channel counts. Trainable mesh voxelization also retains the nearest-face witnesses. The paged unsigned builder supports 64-bit sample ranks and can construct widely separated components from triangle-local leaf proposals. The signed builder uses a bounded parity table. Aligned Booleans can also combine signed components built in separate local domains. Ordinary grids, signed block storage and mesh vertex/face IDs have 32-bit addressing limits.

## Measured comparisons

In a complete fixed-support Dragon redistance and smoothing operation, fVDB 0.6.0 led at resolution 256 and Warp led at 1024. At 256, fVDB and the Warp tree took 4.51 and 8.23 ms. At 1024 they took 53.50 and 50.57 ms. These rankings held in all 17 paired rounds. Each call includes preparation and the output scalar field. The new fVDB 0.7.0 solver uses subcell anchors and a separate smoothing stage. Comparisons for the earlier numerical recipe retain their release labels.

In the original comparison on an RTX PRO 6000 Blackwell Max-Q (96 GiB), the Warp 1.20.0 implementations built the two-voxel distance band faster than the native study driver for each of the four Stanford meshes at 256, 512 and 1024 resolution. The table gives the median of the twelve per-mesh speed ratios at commit `0073e7c`. Each trial starts with resident triangle arrays and includes creation of the output grid. These timings predate the double-precision closed-band predicate in `3aa7c46`. The original float32 cutoff changes some boundary voxels at high resolution.

| Field | Native baseline | Native time / tree time | Native time / hash time |
| --- | --- | ---: | ---: |
| Unsigned | NanoVDB 14 CUDA MeshToGrid, value-on-index UDF | 6.02× | 7.92× |
| Signed | Same UDF builder plus the study driver's CUDA parity pass and conversion to a NanoVDB float value grid | 5.36× | 6.67× |

In the archived validation at 1024, the eleven closed and cut Stanford fixtures produced a maximum distance difference of 0.000081 voxel. Small numerical differences included 89 unsigned activity bits at the truncation threshold and 15 signed samples within 0.0001 voxel of zero. The timings above measure forward field construction. The `MeshDistanceGradients` benchmark separately measures a full build and backward pass to the input vertices.

A second experiment reconstructs each of the four uncapped scans from 18 depth images and evaluates six held-out cameras. The leaf hash finished ahead of fVDB on all 16 model/resolution pairs from 128 through 1024. fVDB finished ahead of the Warp tree on all 16. At 1024 the Armadillo timings were 176 ms (hash), 191 ms (fVDB) and 259 ms (tree). At 512 and 1024 the largest 95th-percentile depth difference between the two implementations was 0.000245 voxel. Against the source triangles, Buddha still had a large error tail on all three backends, reaching 87.64 voxels at the 99th percentile at 1024.

The current double-precision cutoff is slower on the large Hairball. At pitch 0.001 the complete tree build took 48.61 s against 3.81 s for the v14 native index grid and sidecar with two widened counter launches. At Hairball source pitches 0.003 and 0.001, the corrected predicate yields 1,026,187,458 and 9,879,794,576 active sites respectively. An independent nearest-triangle calculation agreed at all 258 and 9,078 sites changed relative to the earlier CUDA masks. The corrected field also agreed at all 6,181 and 192,091 locations where the archived Warp and native masks disagreed.

The later NanoVDB 32.11 release reproduced the ordinary activity mask on the fine Hairball. A 32-bit launch count covered only 1.29 billion of its 9.88 billion distance entries. Widening that argument reduced the worst error on 96 direct triangle-distance probes from 2.00 to 0.000172 voxel. This corrected native build took 3.85 s.

Two native counterexamples bound the claim. For 65,536 resident planar rays, fVDB 0.6.0 took 0.200 ms and the continuous Warp tree query took 0.395 ms. For training a 3³ convolution on 26,266 sites with 64 input and output channels, the Warp tiled operator took 2.82 ms. fVDB's explicitly selected TF32 predicate-gather forward and gather-scatter backward took 2.34 ms. At 32 channels the same comparison measured 0.86 ms for Warp and 2.26 ms for fVDB. These are warmed, synchronized medians on the same GPU. The native convolution choices and precision are explicit benchmark parameters.

The resident geometry and learning pipelines above run on ordinary Warp arrays, including on a Warp build with its native volume entry points removed. They establish that the VDB hierarchy and these algorithms can be developed in Python and differentiated with Warp. Native timings still matter for workload selection. The final section identifies functionality that would need implementation before a broader replacement claim.

## Run the controls

The base install runs the portable CPU and CUDA tests. The additional control suite enables fVDB in an environment where it is already installed. The scan controls use the external fixtures described in the [study replay guide](study.md).

```sh
python -m unittest discover -s tests -v
python -m unittest discover -s benchmarks -t . -p 'test_*.py' -v

SPVOL_DEVICE=cuda:0 asv run --bench 'SurfaceExtraction|GridResampling|SparseConvolution'
SPVOL_SCAN_RESOLUTIONS=256,512,768,1024 python -m unittest \
    tests.test_scan_gradients benchmarks.test_meshing_control
```

Set `SPVOL_STUDY_DATA` to the fixture directory for the last command. ASV's native backends have different domains of support. Each applicable configuration checks its output during setup before timing resident execution.

## Remaining non-I/O work

The library now covers nearest-active point sampling, box containment and intersection, arbitrary-center neighbor ranks, and cone-stepped occupied ray samples. The utility guide maps the remaining operators to their upstream counterparts, including limits on fully materialized interiors and compact ranks. The existing convolution acts at the input sites. An expanded output support, strided convolution and transposed convolution remain open. Ray bounds may be scalars or per-ray arrays. Both libraries support full bins selected by midpoint. The two policies can give different integrated lengths at occupancy boundaries. Additional fVDB level-set integration and padding policies have different numerical contracts. The fixed-support operators `redistance`, `subcell_redistance`, `laplacian_smooth` and `taubin_smooth` operate directly on compact ranks. An affine world-space sampling example covers translated, anisotropic, rotated and reflected grids with ordinary Warp matrices. Batch scheduling, Gaussian primitives and file interoperability have separate contracts. [Resident utility coverage](nanovdb-utilities.md)

The upstream references for the comparison are the [NanoVDB CUDA tools](https://github.com/AcademySoftwareFoundation/openvdb/tree/v14.0.0/nanovdb/nanovdb/tools/cuda) and the [fVDB single-grid operations](https://github.com/openvdb/fvdb-core/blob/v0.6.0/fvdb/grid.py).
