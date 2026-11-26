# measure/ — helpers used on the Pan America guard (rough, edit guesses per part)

Run each with: `uv run --no-project --with pymeshlab --with numpy --with scipy python <script> ...`

- `thick.py scan.ply`: did both sides merge? Should report about 95% of points or more with an opposite wall, plus the wall thickness.
- `render.py scan.ply out/r 3`: shaded PNG views along the principal axes. Also writes `out/r_frame.npy`.
- `tabview.py scan.ply out/r_frame.npy out/t 6`: face-on views of the mount end (the last 55 mm along the long axis), with a 10 mm grid. Writes `out/t_tabframe.npy`.
- `bores.py scan.ply out/t_tabframe.npy`: fits a cylinder to each bore. **Edit `guesses`** to the hole (u, v) positions read off the tabview image (px/6 − 60, 60 − py/6).
