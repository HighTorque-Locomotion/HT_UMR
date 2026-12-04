    def intersection_v(self, mins, maxs):
        """Bulk intersection query for obtaining the ids of entries
        which intersect with the provided bounding boxes.  The return
        value is a tuple consisting of two 1D NumPy arrays: one of
        intersecting ids and another containing the counts for each
        bounding box.

        :param mins: A NumPy array of shape `(n, d)` containing the
            minima to query.

        :param maxs: A NumPy array of shape `(n, d)` containing the
            maxima to query.
        """
        import numpy as np

        mins, maxs = self._prepare_v_arrays(mins, maxs)

        # Extract counts
        n, d = mins.shape

        # Compute strides
        d_i_stri = mins.strides[0] // mins.itemsize
        d_j_stri = mins.strides[1] // mins.itemsize

        ids = np.empty(2 * n, dtype=np.int64)
        counts = np.empty(n, dtype=np.uint64)
        nr = ctypes.c_int64(0)
        offn, offi = 0, 0

        while True:
            core.rt.Index_Intersects_id_v(
                self.handle,
                n - offn,
                d,
                len(ids) - offi,
                d_i_stri,
                d_j_stri,
                mins[offn:].ctypes.data,
                maxs[offn:].ctypes.data,
                ids[offi:].ctypes.data,
                counts[offn:].ctypes.data,
                ctypes.byref(nr),
            )

            # If we got the expected nuber of results then return
            if nr.value == n - offn:
                return ids[: counts.sum()], counts
            # Otherwise, if our array is too small then resize
            else:
                offi += counts[offn : offn + nr.value].sum()
                offn += nr.value

                ids.resize(2 * len(ids) + counts[offn], refcheck=False)
