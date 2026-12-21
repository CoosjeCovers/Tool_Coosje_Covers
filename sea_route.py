import heapq
import math

import pyproj
import shapely.geometry as sg

TOL_KM = 0.05


class SeaRouter:
    def __init__(self, coast_latlon, sea_latlon):
        lats = [p[0] for p in coast_latlon]
        lons = [p[1] for p in coast_latlon]
        self.origin = (sum(lats) / len(lats), sum(lons) / len(lons))
        aeqd = pyproj.CRS.from_proj4(f"+proj=aeqd +lat_0={self.origin[0]} "
                                     f"+lon_0={self.origin[1]} +datum=WGS84 +units=m")
        self._fwd = pyproj.Transformer.from_crs("EPSG:4326", aeqd, always_xy=True)
        self._inv = pyproj.Transformer.from_crs(aeqd, "EPSG:4326", always_xy=True)
        self.coast = [self._xy(p) for p in coast_latlon]
        self.line = sg.LineString(self.coast)
        sx, _ = self._xy(sea_latlon)
        xs = [p[0] for p in self.coast]
        big = 10 * (max(p[1] for p in self.coast) - min(p[1] for p in self.coast) + 1000)
        land_x = min(xs) - big if sx > sum(xs) / len(xs) else max(xs) + big
        ys = [p[1] for p in self.coast]
        y0, y1 = min(ys) - big, max(ys) + big
        first, last = (self.coast[0], self.coast[-1]) if ys[0] < ys[-1] else (
            self.coast[-1], self.coast[0])
        ring = ([(first[0], y0)] + sorted(self.coast, key=lambda p: p[1])
                + [(last[0], y1), (land_x, y1), (land_x, y0)])
        self.land = sg.Polygon(ring).buffer(0)
        self._inner = self.land.buffer(-TOL_KM)
        self._graph = None
        self._cache = {}

    def _xy(self, latlon):
        x, y = self._fwd.transform(latlon[1], latlon[0])
        return (x / 1000, y / 1000)

    def latlon(self, xy):
        lon, lat = self._inv.transform(xy[0] * 1000, xy[1] * 1000)
        return (lat, lon)

    def _free(self, a, b):
        if a == b:
            return True
        return not sg.LineString([a, b]).intersects(self._inner)

    def _access(self, p):
        if not self.land.buffer(-TOL_KM).contains(sg.Point(p)):
            return p, 0.0
        q = self.line.interpolate(self.line.project(sg.Point(p)))
        return (q.x, q.y), math.dist(p, (q.x, q.y))

    def _vis_graph(self):
        if self._graph is None:
            pts = self.coast
            g = {i: [] for i in range(len(pts))}
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    if self._free(pts[i], pts[j]):
                        d = math.dist(pts[i], pts[j])
                        g[i].append((j, d))
                        g[j].append((i, d))
            self._graph = g
        return self._graph

    def route(self, a_latlon, b_latlon):
        key = (tuple(round(v, 5) for v in a_latlon), tuple(round(v, 5) for v in b_latlon))
        if key in self._cache:
            return self._cache[key]
        a0, b0 = self._xy(a_latlon), self._xy(b_latlon)
        a, la = self._access(a0)
        b, lb = self._access(b0)
        if self._free(a, b):
            path = [a, b]
        else:
            path = self._shortest(a, b)
        pts = ([a0] if la else []) + path + ([b0] if lb else [])
        length = la + lb + sum(math.dist(p, q) for p, q in zip(path, path[1:]))
        out = (length, [self.latlon(p) for p in pts])
        self._cache[key] = out
        return out

    def _shortest(self, a, b):
        pts = self.coast
        g = self._vis_graph()
        n = len(pts)
        A, B = n, n + 1
        extra = {A: [], B: []}
        for k, p in ((A, a), (B, b)):
            for i, q in enumerate(pts):
                if self._free(p, q):
                    extra[k].append((i, math.dist(p, q)))
        dist, prev = {A: 0.0}, {}
        heap = [(0.0, A)]
        done = set()
        while heap:
            d, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if u == B:
                break
            if u == A:
                nbrs = extra[A]
            else:
                nbrs = list(g[u]) + [(B, dd) for i, dd in extra[B] if i == u]
            for v, w in nbrs:
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(heap, (nd, v))
        if B not in dist:
            return [a, b]
        node, path = B, []
        while node != A:
            path.append(node)
            node = prev[node]
        path.append(A)
        coords = {A: a, B: b}
        return [coords.get(k, pts[k] if k < n else None) for k in reversed(path)]
