def nearby_faces(mesh, points: ArrayLike):
    """
    For each point find nearby faces relatively quickly.

    The closest point on the mesh to the queried point is guaranteed to be
    on one of the faces listed.

    Does this by finding the nearest vertex on the mesh to each point, and
    then returns all the faces that intersect the axis aligned bounding box
    centered at the queried point and extending to the nearest vertex.

    Parameters
    ----------
    mesh : trimesh.Trimesh
      Mesh to query.
    points : (n, 3) float
       Points in space

    Returns
    -----------
    candidates : (points,) int
      Sequence of indexes for mesh.faces
    """
    points = np.asanyarray(points, dtype=np.float64)
    # empty points lists should get empty candidates
    if len(points) == 0:
        return []

    # mishapen points should error
    if not util.is_shape(points, (-1, 3)):
        raise ValueError("points must be (n,3)!")

    # an r-tree containing the axis aligned bounding box for every triangle
    rtree = mesh.triangles_tree
    # a kd-tree containing every vertex of the mesh
    kdtree = cKDTree(mesh.vertices[mesh.referenced_vertices])

    # query in chunks of points that can't exceed the limit even if every
    # face is a candidate and stop before `closest_point` uses ~400b each
    chunk = max(1, _MEMORY_LIMIT // (16 * len(mesh.faces)))
    candidates, total = [], 0
    for start in range(0, len(points), chunk):
        query = points[start : start + chunk]
        # the nearest vertex bounds the distance to the surface
        distance = kdtree.query(query)[0].reshape((-1, 1)) + tol.merge
        try:
            # use the batch API added in 1.4.0 and fixed to actually work in 1.4.1
            ids, counts = rtree.intersection_v(query - distance, query + distance)
            hits = np.array_split(ids, np.cumsum(counts)[:-1])
        except BaseException:
            # fall back to a list comprehension
            hits = [
                list(rtree.intersection(b))
                for b in np.hstack((query - distance, query + distance))
            ]
        total += sum(map(len, hits))
        if total * 400 > _MEMORY_LIMIT:
            raise MemoryError(f"{total} candidate faces exceeds `_MEMORY_LIMIT`")
        candidates.extend(hits)
    return candidates
