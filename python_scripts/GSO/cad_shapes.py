# Parametric CAD parts built with CadQuery (https://cadquery.readthedocs.io), for import_cad.py.
#
# A manifest entry describes its part with "shape", e.g.
#   "shape": {"type": "block", "size_mm": 15, "fillet": 0.08}
# - block: a cube of size_mm, every edge filleted at fillet * size_mm
# - cylinder: diameter = height = size_mm, both rims filleted at fillet * size_mm
# The parts are built in millimeters, z-up, centred on the z axis and standing on z = 0 (as the GSO and YCB meshes).
#
# Needs CadQuery, e.g. uv run --no-project --python 3.12 --with cadquery python python_scripts/GSO/import_cad.py

import cadquery as cq

# Chord deviation of the mesh as a fraction of the size, and angular deviation (rad)
LINEAR_TOLERANCE = 1 / 2000
ANGULAR_TOLERANCE = 0.1


def _block(size):
    return cq.Workplane('XY').box(size, size, size, centered=(True, True, False))


def _cylinder(size):
    return cq.Workplane('XY').circle(size / 2).extrude(size)


BUILDERS = {'block': _block, 'cylinder': _cylinder}


def validate(shape):
    errors = []
    if not isinstance(shape, dict) or shape.get('type') not in BUILDERS:
        return ['shape.type must be one of ' + ', '.join(sorted(BUILDERS))]
    size = shape.get('size_mm')
    if not isinstance(size, (int, float)) or size <= 0:
        errors.append('shape.size_mm must be a positive number')
    fillet = shape.get('fillet', 0)
    if not isinstance(fillet, (int, float)) or not 0 <= fillet < 0.5:
        errors.append('shape.fillet must be in [0, 0.5) (fraction of the size)')
    return errors


def build(shape):
    """The solid of a manifest "shape" entry (CadQuery Workplane, millimeters)"""
    solid = BUILDERS[shape['type']](shape['size_mm'])
    fillet = shape.get('fillet', 0)
    return solid.edges().fillet(fillet * shape['size_mm']) if fillet > 0 else solid


def triangles(shape):
    """Surface mesh of a manifest "shape" entry: a list of triangles of (x, y, z) in millimeters, and the volume (mm3)"""
    solid = build(shape).val()
    vertices, faces = solid.tessellate(LINEAR_TOLERANCE * shape['size_mm'], ANGULAR_TOLERANCE)
    points = [(v.x, v.y, v.z) for v in vertices]
    return [[points[i] for i in face] for face in faces], solid.Volume()
