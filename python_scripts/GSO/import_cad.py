# Imports CAD parts as objects to grasp, in the same layout as the GSO and YCB imports, such that the same
# prefab builder (Tools -> Grasp Objects -> Build GSO Prefabs) builds them:
#   Assets/3Dmodels/GSO/$name$/google_16k/textured.obj   (meters, z-up, smooth normals, box-projected UVs)
#   Assets/3Dmodels/GSO/$name$/google_16k/textured.mtl
#   Assets/3Dmodels/GSO/$name$/google_16k/texture_map.png (one colour with a faint grain, see COLOURS)
#   Assets/3Dmodels/GSO/$name$/grasp_spec.json          (from the manifest entry, as import_gso.py writes it)
#   Assets/3Dmodels/GSO/$name$/metadata.pbtxt
# The objects are listed in gso_objects.json with "source": "cad", "colour" (a key of COLOURS) and their geometry,
# either
# - "shape": a parametric part built with CadQuery (see cad_shapes.py), e.g.
#     "shape": {"type": "block", "size_mm": 15, "fillet": 0.08}
#   The manifest is then the whole source of the part: nothing outside the repository is needed. Or
# - "cad_file": an STL file made elsewhere (e.g. exported from CATIA), in millimeters, z-up, standing on z = 0 (as the
#   GSO and YCB meshes, which are in meters). The STL files are not in the repository; pass their folder with --stl-dir.
#
# Usage (CadQuery is only needed for "shape" parts; the STL path uses the standard library only):
#   uv run --no-project --python 3.12 --with cadquery python python_scripts/GSO/import_cad.py      (all "cad" entries)
#   uv run --no-project --python 3.12 --with cadquery python python_scripts/GSO/import_cad.py --names cad_block_20mm
#   python3 python_scripts/GSO/import_cad.py --stl-dir C:/CAD/parts --names my_stl_part

import argparse
import math
import os
import random
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import import_gso  # noqa: E402

# Base colours (sRGB) and the grain added to the texture: "wood" gets stripes, the others a faint noise
COLOURS = {
    'red': ((176, 38, 34), 'noise'),
    'wood': ((196, 154, 102), 'wood'),
    'blue': ((38, 78, 160), 'noise'),
    'green': ((48, 130, 66), 'noise'),
}
TEXTURE_SIZE = 256


def read_stl(path):
    with open(path, 'rb') as f:
        data = f.read()
    triangles = []
    if data[:5] == b'solid' and b'facet' in data[:512]:
        vertex = [tuple(float(x) for x in line.split()[1:4])
                  for line in data.decode('ascii', 'replace').splitlines() if line.strip().startswith('vertex')]
        triangles = [vertex[i:i + 3] for i in range(0, len(vertex), 3)]
    else:
        count = struct.unpack('<I', data[80:84])[0]
        for i in range(count):
            values = struct.unpack('<12f', data[84 + 50 * i:84 + 50 * i + 48])
            triangles.append([values[3:6], values[6:9], values[9:12]])
    return triangles


def weld(triangles, scale):
    # Shared vertices (to the micrometer), such that the normals are smooth across the fillets
    index, vertices, faces = {}, [], []
    for tri in triangles:
        face = []
        for v in tri:
            key = tuple(round(c * scale, 6) for c in v)
            if key not in index:
                index[key] = len(vertices)
                vertices.append(key)
            face.append(index[key])
        if len(set(face)) == 3:
            faces.append(face)
    return vertices, faces


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def normals(vertices, faces):
    # Area-weighted vertex normals; the faces are made counter-clockwise seen from outside
    acc = [[0.0, 0.0, 0.0] for _ in vertices]
    centre = tuple(sum(v[i] for v in vertices) / len(vertices) for i in range(3))
    for face in faces:
        a, b, c = (vertices[i] for i in face)
        n = cross(sub(b, a), sub(c, a))
        mid = tuple((a[i] + b[i] + c[i]) / 3 for i in range(3))
        if sum(n[i] * (mid[i] - centre[i]) for i in range(3)) < 0:  # convex parts: outward is away from the centre
            face[1], face[2] = face[2], face[1]
            n = (-n[0], -n[1], -n[2])
        for i in face:
            for k in range(3):
                acc[i][k] += n[k]
    out = []
    for n in acc:
        length = math.sqrt(sum(c * c for c in n)) or 1.0
        out.append(tuple(c / length for c in n))
    return out


def uvs(vertices, vertex_normals, tile):
    # Box projection along the dominant normal axis, one texture tile per `tile` meters
    out = []
    for v, n in zip(vertices, vertex_normals):
        axis = max(range(3), key=lambda k: abs(n[k]))
        a, b = [k for k in range(3) if k != axis]
        out.append((v[a] / tile, v[b] / tile))
    return out


def write_png(path, size, pixel):
    rows = b''.join(b'\x00' + b''.join(bytes(pixel(x, y)) for x in range(size)) for y in range(size))

    def chunk(kind, body):
        return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body) & 0xffffffff)

    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', size, size, 8, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(rows, 9)) + chunk(b'IEND', b''))


def texture(path, colour, seed):
    (r, g, b), grain = COLOURS[colour]
    rng = random.Random(seed)
    noise = [[rng.uniform(-1, 1) for _ in range(TEXTURE_SIZE)] for _ in range(TEXTURE_SIZE)]
    phase = rng.uniform(0, 2 * math.pi)

    def pixel(x, y):
        if grain == 'wood':
            f = 0.10 * math.sin(2 * math.pi * (y / TEXTURE_SIZE * 9 + 0.15 * math.sin(x / 23.0)) + phase) + 0.03 * noise[y][x]
        else:
            f = 0.035 * noise[y][x]
        return [max(0, min(255, int(round(c * (1 + f))))) for c in (r, g, b)]

    write_png(path, TEXTURE_SIZE, pixel)


def load_geometry(obj, stl_dir):
    """Triangles in millimeters, and a description of the source for metadata.pbtxt"""
    if 'shape' in obj:
        import cad_shapes  # CadQuery, only for the parametric parts
        triangles, volume = cad_shapes.triangles(obj['shape'])
        shape = obj['shape']
        return triangles, 'CadQuery {} {} mm, fillet {} of the size, {:.1f} mm3, made for this project'.format(
            shape['type'], shape['size_mm'], shape.get('fillet', 0), volume)
    return read_stl(os.path.join(stl_dir, obj['cad_file'])), 'CAD part ({}), STL, made for this project'.format(
        obj['cad_file'])


def import_object(obj, stl_dir=None):
    triangles, source = load_geometry(obj, stl_dir)
    vertices, faces = weld(triangles, 0.001)
    vertex_normals = normals(vertices, faces)
    texcoords = uvs(vertices, vertex_normals, tile=0.05)
    object_dir = os.path.join(import_gso.MODELS_DIR, obj['name'])
    mesh_dir = os.path.join(object_dir, 'google_16k')
    os.makedirs(mesh_dir, exist_ok=True)
    with open(os.path.join(mesh_dir, 'textured.obj'), 'w', newline='\n') as f:
        f.write('# {} from {} (millimeters -> meters)\nmtllib textured.mtl\n'.format(obj['name'], source))
        f.writelines('v {:.6f} {:.6f} {:.6f}\n'.format(*v) for v in vertices)
        f.writelines('vt {:.5f} {:.5f}\n'.format(*t) for t in texcoords)
        f.writelines('vn {:.5f} {:.5f} {:.5f}\n'.format(*n) for n in vertex_normals)
        f.write('usemtl material_0\n')
        f.writelines('f {0}/{0}/{0} {1}/{1}/{1} {2}/{2}/{2}\n'.format(*(i + 1 for i in face)) for face in faces)
    with open(os.path.join(mesh_dir, 'textured.mtl'), 'w', newline='\n') as f:
        f.write('newmtl material_0\nKa 1 1 1\nKd 1 1 1\nKs 0.05 0.05 0.05\nNs 10\nmap_Kd texture_map.png\n')
    texture(os.path.join(mesh_dir, 'texture_map.png'), obj['colour'], obj['name'])
    with open(os.path.join(object_dir, 'metadata.pbtxt'), 'w', newline='\n') as f:
        f.write('name: "{}"\nsource: "{}"\ncolour: "{}"\n'.format(obj['name'], source, obj['colour']))
    import_gso.write_grasp_spec(obj)
    size = [max(v[k] for v in vertices) - min(v[k] for v in vertices) for k in range(3)]
    return len(vertices), len(faces), size


def main():
    parser = argparse.ArgumentParser(description='Import CAD parts (CadQuery shapes or STL files) as objects to grasp')
    parser.add_argument('--stl-dir', help='Folder with the STL files named in the manifest (cad_file)')
    parser.add_argument('--names', nargs='+', help='Only these objects')
    args = parser.parse_args()
    objects = [o for o in import_gso.load_manifest()['objects'] if o.get('source') == 'cad'
               and (not args.names or o['name'] in args.names)]
    if not objects:
        sys.exit('No "cad" object selected in the manifest')
    for obj in objects:
        errors = import_gso.validate_object(obj)
        if obj.get('colour') not in COLOURS:
            errors.append('colour must be one of ' + ', '.join(COLOURS))
        if ('shape' in obj) == ('cad_file' in obj):
            errors.append('give either shape (CadQuery) or cad_file (STL)')
        elif 'cad_file' in obj and not args.stl_dir:
            errors.append('cad_file needs --stl-dir')
        elif 'shape' in obj:
            try:
                import cad_shapes
            except ImportError:
                sys.exit(obj['name'] + ' is a CadQuery shape: run with CadQuery, e.g.\n  uv run --no-project --python 3.12 '
                         '--with cadquery python python_scripts/GSO/import_cad.py')
            errors += cad_shapes.validate(obj['shape'])
        if errors:
            sys.exit('Invalid manifest entry {}: {}'.format(obj['name'], '; '.join(errors)))
    for obj in objects:
        nv, nf, size = import_object(obj, args.stl_dir)
        print('{}: {} vertices, {} faces, {:.1f} x {:.1f} x {:.1f} mm, {}'.format(
            obj['name'], nv, nf, *(1000 * s for s in size), obj['colour']), flush=True)
    print('\nDone. Now in Unity: Tools -> Grasp Objects -> Build GSO Prefabs')


if __name__ == '__main__':
    main()
