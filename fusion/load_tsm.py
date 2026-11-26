"""Fusion script: load a .tsm from quad2tsm.py as a smooth solid, then cut holes as exact cylinders.

Run from Fusion: Utilities > Add-Ins > Scripts > "+" (point at this folder), after editing the
settings below. The active design must be parametric. Coordinates are in the mesh's mm.
"""

import math

import adsk.core
import adsk.fusion

TSM = "/path/to/part.tsm"
BODY_NAME = "smooth"

# (x, y, z, ax, ay, az, diameter, start, end): the tool runs from center + start*axis
# to center + end*axis. A through hole is e.g. start=-6, end=6. For a blind bore,
# start is the bore bottom and end is a bit past the opening.
HOLES = []


def run(_context):
    design = adsk.fusion.Design.cast(adsk.core.Application.get().activeProduct)
    root = design.rootComponent

    form = root.features.formFeatures.add()
    form.startEdit()
    form.tSplineBodies.addByTSMFile(TSM).name = BODY_NAME
    form.finishEdit()  # turns the T-spline into a B-rep solid; ~1 min for 20k quads
    body = root.bRepBodies.itemByName(BODY_NAME)

    if not HOLES:
        return
    tbm = adsk.fusion.TemporaryBRepManager.get()
    base = root.features.baseFeatures.add()
    base.name = "Hole tools"
    base.startEdit()
    for x, y, z, ax, ay, az, d, s0, s1 in HOLES:
        n = math.sqrt(ax * ax + ay * ay + az * az)
        ax, ay, az = ax / n, ay / n, az / n
        p0 = adsk.core.Point3D.create((x + s0 * ax) / 10, (y + s0 * ay) / 10, (z + s0 * az) / 10)  # mm -> cm
        p1 = adsk.core.Point3D.create((x + s1 * ax) / 10, (y + s1 * ay) / 10, (z + s1 * az) / 10)
        root.bRepBodies.add(tbm.createCylinderOrCone(p0, d / 20, p1, d / 20), base)
    base.finishEdit()

    tools = adsk.core.ObjectCollection.create()
    for b in base.bodies:
        tools.add(b)
    cut = root.features.combineFeatures.createInput(body, tools)
    cut.operation = adsk.fusion.FeatureOperations.CutFeatureOperation
    root.features.combineFeatures.add(cut).name = "Cut holes"
