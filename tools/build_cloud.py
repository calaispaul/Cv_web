"""Construit un nuage de points 3D de la tête à partir de photocv.jpg + repères MediaPipe.
Sortie : head.bin = N x (int16 x, int16 y, int16 z, uint8 lum, uint8 kind) little-endian.
x,y,z dans [-1,1] * 10000 ; y vers le haut ; z vers la caméra.
"""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.interpolate import griddata
from scipy.spatial import ConvexHull, Delaunay
from scipy.ndimage import distance_transform_edt, binary_opening, binary_closing, binary_fill_holes, gaussian_filter

photo, lm_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
rng = np.random.default_rng(7)
img = Image.open(photo).convert('RGB')
W, H = img.size
A = np.asarray(img).astype(np.float32)
lum = (0.299*A[..., 0] + 0.587*A[..., 1] + 0.114*A[..., 2])
lm = np.load(lm_path)               # normalisé (x/W, y/H, z ~ x)
L = np.c_[lm[:, 0]*W, lm[:, 1]*H, -lm[:, 2]*W]   # z positif = vers la caméra (px)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

# ── Masque silhouette ────────────────────────────────────────────
wall = np.array([226, 207, 185], np.float32)
dist = np.linalg.norm(A - wall, axis=2)
# tête/cou : couleur différente du mur, dans une ellipse englobante
head_cx, head_cy = 905, 860
ell = ((xx-head_cx)/360)**2 + ((yy-head_cy)/470)**2 < 1
head_mask = (dist > 38) & ell & (yy < 1330)
head_mask = binary_opening(head_mask, iterations=2)
head_mask = binary_closing(head_mask, iterations=6)
head_mask = binary_fill_holes(head_mask)
# corps (polo blanc ≈ couleur du mur) : polygone tracé à la main sur la photo
body = Image.new('L', (W, H), 0)
ImageDraw.Draw(body).polygon([(700, 1190), (640, 1290), (520, 1370), (330, 1440), (210, 1520), (120, 1660), (60, 1840),
                              (1790, 1840), (1720, 1660), (1640, 1520), (1490, 1430), (1300, 1370), (1170, 1290), (1120, 1190)], fill=255)
body_mask = np.asarray(body) > 0
mask = head_mask | body_mask

# ── Profondeur ──────────────────────────────────────────────────
# 1. crâne + cheveux : ellipsoïde
cx, cy, rx, ry, rz = 905.0, 830.0, 330.0, 420.0, 300.0
q = 1 - ((xx-cx)/rx)**2 - ((yy-cy)/ry)**2
ell_front = rz*np.sqrt(np.clip(q, 0, None))
# 2. visage : maillage MediaPipe interpolé
hull = Delaunay(L[:, :2])
face_in = hull.find_simplex(np.c_[xx.ravel(), yy.ravel()]) >= 0
face_in = face_in.reshape(H, W)
zf = griddata(L[:, :2], L[:, 2], (xx, yy), method='linear')
zn = griddata(L[:, :2], L[:, 2], (xx, yy), method='nearest')
zf = np.where(np.isnan(zf), zn, zf)
# aligner : décalage pour que le bord du visage colle à l'ellipsoïde
hv = ConvexHull(L[:, :2]).vertices
off = np.median(ell_front[L[hv, 1].astype(int), L[hv, 0].astype(int)] - L[hv, 2])
zf = zf + off
d_out = distance_transform_edt(~face_in)
w = np.exp(-d_out/45.0)
z_head = w*zf + (1-w)*ell_front
z_head = np.maximum(z_head, ell_front*0.0 + np.where(face_in, -1e9, 0))
# 3. cou : cylindre
neck_c, neck_r = 910.0, 230.0
z_neck = 0.75*neck_r*np.sqrt(np.clip(1-((xx-neck_c)/neck_r)**2, 0, None)) + off*0.0 + 40
# 4. buste : surface bombée qui recule
z_body = 260*np.sqrt(np.clip(1-((xx-910)/900)**2, 0, None)) - 0.22*np.clip(yy-1250, 0, None) - 60
Z = np.where(yy < 1150, z_head, np.where(yy < 1330, np.maximum(z_head*(yy < 1300), z_neck), np.maximum(z_neck*(yy < 1420), z_body)))
Z = np.where(body_mask & ~head_mask, np.maximum(z_body, np.where(yy < 1420, z_neck, -1e9)), Z)
Z = gaussian_filter(Z, 3)

# ── Échantillonnage ─────────────────────────────────────────────
pts = []
def add(px, py, pz, l, kind):
    pts.append(np.c_[px, py, pz, l, np.full(len(px), kind)])

# avant : grille jitterée, plus dense sur le visage
step = 7.0
gy, gx = np.mgrid[0:H:step, 0:W:step]
gx = gx.ravel() + rng.uniform(0, step, gx.size); gy = gy.ravel() + rng.uniform(0, step, gy.size)
gx = np.clip(gx, 0, W-1); gy = np.clip(gy, 0, H-1)
ix, iy = gx.astype(int), gy.astype(int)
m = mask[iy, ix]
# densité : visage 100 %, cheveux 85 %, polo décroissant vers le bas
keep = np.where(face_in[iy, ix], 1.0, np.where(head_mask[iy, ix], 0.85, np.where(gy < 1680, np.clip(0.9 - (gy-1300)/500, 0.12, 0.4), 0)))
m &= rng.random(gx.size) < keep
gx, gy, ix, iy = gx[m], gy[m], ix[m], iy[m]
# contraste local : renforce les traits (yeux, sourcils, bouche)
lum_s = gaussian_filter(lum, 1.2)
add(gx, gy, Z[iy, ix] + rng.normal(0, 2.5, gx.size), lum_s[iy, ix], 0)
# deuxième passe sur le visage pour plus de détail
fy_, fx_ = np.nonzero(face_in)
sel = rng.choice(len(fx_), 9000, replace=False)
fx_ = fx_[sel] + rng.uniform(0, 1, 9000); fy_ = fy_[sel] + rng.uniform(0, 1, 9000)
add(fx_, fy_, Z[fy_.astype(int), fx_.astype(int)], lum_s[fy_.astype(int), fx_.astype(int)], 0)

# arrière du crâne (cheveux) : coquille arrière de l'ellipsoïde
n_back = 7000
u = rng.uniform(-1, 1, n_back*3); v = rng.uniform(-1, 1, n_back*3)
ok = (u**2 + v**2 < 1)
u, v = u[ok][:n_back], v[ok][:n_back]
bx, by = cx + u*rx*0.97, cy + v*ry*0.97
keepb = (by < 1080) & head_mask[np.clip(by, 0, H-1).astype(int), np.clip(bx, 0, W-1).astype(int)]
bx, by, u, v = bx[keepb], by[keepb], u[keepb], v[keepb]
bz = -rz*np.sqrt(np.clip(1-u**2-v**2, 0, None))*0.95 + rng.normal(0, 4, bx.size)
add(bx, by, bz, rng.uniform(18, 45, bx.size), 1)

# côtés : relie l'avant et l'arrière le long du vrai contour de la silhouette
from scipy.ndimage import binary_erosion
edge = head_mask & ~binary_erosion(head_mask, iterations=3)
ey, ex = np.nonzero(edge & (yy < 1060))
sel = rng.choice(len(ex), 5000)
sx_, sy_ = ex[sel].astype(np.float32), ey[sel].astype(np.float32)
s = rng.uniform(0, 1, len(sx_))
fz = Z[sy_.astype(int), sx_.astype(int)]
qq = 1 - ((sx_-cx)/rx)**2 - ((sy_-cy)/ry)**2
bkz = -0.95*rz*np.sqrt(np.clip(qq, 0, None))
sz_ = (1-s)*fz + s*bkz + rng.normal(0, 4, len(sx_))
add(sx_, sy_, sz_, rng.uniform(15, 50, len(sx_)), 1)

P = np.vstack(pts)
# normalisation : centre sur le visage, échelle ±1
center = np.array([905.0, 960.0, 0.0])
P[:, :3] -= center
scale = 1.0/1000.0
P[:, :3] *= scale
P[:, 1] *= -1           # y vers le haut
P = P[(np.abs(P[:, :3]) < 0.999).all(1)]
rng.shuffle(P)
print('points', len(P), 'ranges', P[:, :3].min(0).round(3), P[:, :3].max(0).round(3))

rec = np.zeros(len(P), dtype=[('x', '<i2'), ('y', '<i2'), ('z', '<i2'), ('l', 'u1'), ('k', 'u1')])
rec['x'] = np.round(P[:, 0]*32000); rec['y'] = np.round(P[:, 1]*32000); rec['z'] = np.round(P[:, 2]*32000)
rec['l'] = np.clip(P[:, 3], 0, 255).astype(np.uint8); rec['k'] = P[:, 4].astype(np.uint8)
rec.tofile(out)
print('bytes', rec.nbytes)

# ── Aperçus ─────────────────────────────────────────────────────
if len(sys.argv) > 4:
    for deg in (0, 35, 75, 180):
        a = np.radians(deg); c, s_ = np.cos(a), np.sin(a)
        x = P[:, 0]*c + P[:, 2]*s_; z = -P[:, 0]*s_ + P[:, 2]*c; y = P[:, 1]
        im = np.zeros((900, 900), np.float32)
        order = np.argsort(z)
        px = (x[order]*420 + 450).astype(int); py = (-y[order]*420 + 470).astype(int)
        ok = (px >= 0) & (px < 900) & (py >= 0) & (py < 900)
        b = 0.25 + 0.75*(P[order, 3]/255.0)
        for dx in (0,1):
            for dy in (0,1):
                im[np.clip(py[ok]+dy,0,899), np.clip(px[ok]+dx,0,899)] = b[ok]
        Image.fromarray((im*255).astype(np.uint8)).save(f'{sys.argv[4]}_{deg}.png')
