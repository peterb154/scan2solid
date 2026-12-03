# scan2solid

Turn 3D scans and other meshes into solids you can print or edit in Fusion.

- `scan2solid.py`: takes a scan (OBJ/PLY, mm) and makes a watertight solid STL. It fills
  gaps, reduces the face count, can thicken one-sided scans, and can cut holes or add
  bosses offline.
- `quad2tsm.py`: takes a closed mesh, quad-remeshes it, and writes a Fusion T-spline (`.tsm`).
  Fusion turns that into a **smooth B-rep solid** with no triangle facets, and it doesn't
  need the Design Extension. (Organic mesh convert does need the extension.)
- `fusion/load_tsm.py`: a Fusion script that loads the `.tsm` and cuts holes as exact cylinders.
- `measure/`: rough helper scripts for measuring a scan (wall thickness, bore fits, views).

Built for Creality Raptor Pro scans of motorcycle handguards. Tested on two parts so far.

## Setup

```bash
uv sync
```

## 1. Scan to solid mesh

```bash
uv run python scan2solid.py scan.ply part.stl --faces 150000 \
  [--hole X,Y,Z,AX,AY,AZ[,START,END]] [--hole-d 8.8] \
  [--boss X,Y,Z,AX,AY,AZ,R,START,END]
```

The script detects the scan type:
- **Two-sided (closed) scan.** Recommended. It fills small gaps and reduces the face count.
- **One-sided scan.** It fills every hole except the outer outline, trims the ragged fringe
  (`--trim`), then thickens inward (`--thick`).

Hole and boss coordinates are in the scan's own mm frame.

- `--hole X,Y,Z,AX,AY,AZ` cuts a 12 mm tool centered on the point (a through hole).
- Adding `START,END` cuts a blind bore from `center + START*axis` to `center + END*axis`.
- `--boss` unions in a solid cylinder before holes are cut, to rebuild walls the scanner missed.

Check the printout: `boundary_edges 0` and `non_manifold_edges 0` mean the mesh is watertight.
After cutting, `genus` should equal the number of through holes; it goes up if a blind bore breaks through.

## 2. Mesh to smooth solid

```bash
uv run python quad2tsm.py part.stl part.tsm --quad 1.8 --fit 0
```

1. Build the solid without holes. Plug any holes the scan already has with `--boss`,
   using an R slightly bigger than the hole and a span inside the wall. Smoothing makes
   unplugged holes come out oversize.
2. Keep `--quad` under the wall thickness. On 3 mm walls, 2.5–4 mm quads break the rims.
   The script stops on an open or non-manifold remesh; lower `--quad` and run it again.
   `euler 2` in the output means genus 0.
3. In Fusion, edit the settings at the top of `fusion/load_tsm.py` and run it. About 20k
   quads take roughly a minute.
4. Export the STL with high refinement for printing.

## Scanning tips

- Scan **both sides** and merge them in the scanning software. Check the merge with `measure/thick.py`.
- **Check the scale.** One scan came out 2.5% small. Caliper the overall length and one hole
  spacing. Compare the length with the scan's tip-to-tip extent (convex hull), not the
  bounding box, and scale the mesh before running the script if it's off.
- The scanner can't see down small holes. Put bolts or rods through them, or measure
  bore depths with calipers and cut them as blind holes.
- Use scanning spray on dark or glossy plastic.
- Do the heavy mesh work here, not in Fusion. Fusion struggles with 1M-triangle meshes.

## Caveats

- The `.tsm` format was reverse-engineered from a box exported by Fusion. A Fusion update
  could break it.
- `--fit > 0` pulls the smooth surface onto the scan, but so far it has made Fusion report
  self-intersections. `--fit 0` shrinks the part by about 0.04 mm on average and rounds
  sharp tips by up to about 0.5 mm.
- `pynanoinstantmeshes` sometimes leaves vertices with only two neighboring faces. They are
  removed automatically (Fusion rejects them with "T-Spline topology problem").

## Tests

```bash
uv run pytest
```

## License

MIT
