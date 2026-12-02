// Adapted from NumPy 1.26.4 npysort; see reference/NumPy-LICENSE.txt.
// Matches the portable argsort path used on the pinned i9-12900K (no AVX512).
#include "umr/sort.hpp"
#include "umr/value.hpp"
#include <cmath>
#include <cstddef>
#include <numeric>
#include <type_traits>
#include <utility>
namespace umr {
namespace {
using npy_intp = ptrdiff_t;
#define NPY_NO_EXPORT
#define NPY_UNLIKELY(x) (x)
#define PYA_QS_STACK (sizeof(npy_intp) * 16)
#define SMALL_QUICKSORT 15
#define NPY_MAX_PIVOT_STACK 50
int npy_get_msb(npy_intp value) {
  int n = 0;
  while (value > 1) {
    value >>= 1;
    ++n;
  }
  return n;
}
struct DoubleTag {
  static bool less(double a, double b) {
    return a < b || (!std::isnan(a) && std::isnan(b));
  }
};
template <typename Tag, typename type>
inline NPY_NO_EXPORT int aheapsort_(type *vv, npy_intp *tosort, npy_intp n) {
  type *v = vv;
  npy_intp i, j, l, tmp;
  /* The arrays need to be offset by one for heapsort indexing */
  auto a = [&](npy_intp index) -> npy_intp & { return tosort[index - 1]; };

  for (l = n >> 1; l > 0; --l) {
    tmp = a(l);
    for (i = l, j = l << 1; j <= n;) {
      if (j < n && Tag::less(v[a(j)], v[a(j + 1)])) {
        j += 1;
      }
      if (Tag::less(v[tmp], v[a(j)])) {
        a(i) = a(j);
        i = j;
        j += j;
      } else {
        break;
      }
    }
    a(i) = tmp;
  }

  for (; n > 1;) {
    tmp = a(n);
    a(n) = a(1);
    n -= 1;
    for (i = 1, j = 2; j <= n;) {
      if (j < n && Tag::less(v[a(j)], v[a(j + 1)])) {
        j++;
      }
      if (Tag::less(v[tmp], v[a(j)])) {
        a(i) = a(j);
        i = j;
        j += j;
      } else {
        break;
      }
    }
    a(i) = tmp;
  }

  return 0;
}
template <typename Tag, typename type>
static int aquicksort_(type *vv, npy_intp *tosort, npy_intp num) {
  type *v = vv;
  type vp;
  npy_intp *pl = tosort;
  npy_intp *pr = tosort + num - 1;
  npy_intp *stack[PYA_QS_STACK];
  npy_intp **sptr = stack;
  npy_intp *pm, *pi, *pj, *pk, vi;
  int depth[PYA_QS_STACK];
  int *psdepth = depth;
  int cdepth = npy_get_msb(num) * 2;

  for (;;) {
    if (NPY_UNLIKELY(cdepth < 0)) {
      aheapsort_<Tag>(vv, pl, pr - pl + 1);
      goto stack_pop;
    }
    while ((pr - pl) > SMALL_QUICKSORT) {
      /* quicksort partition */
      pm = pl + ((pr - pl) >> 1);
      if (Tag::less(v[*pm], v[*pl])) {
        std::swap(*pm, *pl);
      }
      if (Tag::less(v[*pr], v[*pm])) {
        std::swap(*pr, *pm);
      }
      if (Tag::less(v[*pm], v[*pl])) {
        std::swap(*pm, *pl);
      }
      vp = v[*pm];
      pi = pl;
      pj = pr - 1;
      std::swap(*pm, *pj);
      for (;;) {
        do {
          ++pi;
        } while (Tag::less(v[*pi], vp));
        do {
          --pj;
        } while (Tag::less(vp, v[*pj]));
        if (pi >= pj) {
          break;
        }
        std::swap(*pi, *pj);
      }
      pk = pr - 1;
      std::swap(*pi, *pk);
      /* push largest partition on stack */
      if (pi - pl < pr - pi) {
        *sptr++ = pi + 1;
        *sptr++ = pr;
        pr = pi - 1;
      } else {
        *sptr++ = pl;
        *sptr++ = pi - 1;
        pl = pi + 1;
      }
      *psdepth++ = --cdepth;
    }

    /* insertion sort */
    for (pi = pl + 1; pi <= pr; ++pi) {
      vi = *pi;
      vp = v[vi];
      pj = pi;
      pk = pi - 1;
      while (pj > pl && Tag::less(vp, v[*(pj - 1)])) {
        *pj = *(pj - 1);
        --pj;
      }
      *pj = vi;
    }
  stack_pop:
    if (sptr == stack) {
      break;
    }
    pr = *(--sptr);
    pl = *(--sptr);
    cdepth = *(--psdepth);
  }

  return 0;
}
template <typename Tag, bool arg, typename type>
NPY_NO_EXPORT int introselect_(type *v, npy_intp *tosort, npy_intp num,
                               npy_intp kth, npy_intp *pivots, npy_intp *npiv);

/*
 *****************************************************************************
 **                            NUMERIC SORTS                                **
 *****************************************************************************
 */

static inline void store_pivot(npy_intp pivot, npy_intp kth, npy_intp *pivots,
                               npy_intp *npiv) {
  if (pivots == NULL) {
    return;
  }

  /*
   * If pivot is the requested kth store it, overwriting other pivots if
   * required. This must be done so iterative partition can work without
   * manually shifting lower data offset by kth each time
   */
  if (pivot == kth && *npiv == NPY_MAX_PIVOT_STACK) {
    pivots[*npiv - 1] = pivot;
  }
  /*
   * we only need pivots larger than current kth, larger pivots are not
   * useful as partitions on smaller kth would reorder the stored pivots
   */
  else if (pivot >= kth && *npiv < NPY_MAX_PIVOT_STACK) {
    pivots[*npiv] = pivot;
    (*npiv) += 1;
  }
}

template <typename type, bool arg> struct Sortee {
  type *v;
  Sortee(type *v, npy_intp *) : v(v) {}
  type &operator()(npy_intp i) const { return v[i]; }
};

template <bool arg> struct Idx {
  Idx(npy_intp *) {}
  npy_intp operator()(npy_intp i) const { return i; }
};

template <typename type> struct Sortee<type, true> {
  npy_intp *tosort;
  Sortee(type *, npy_intp *tosort) : tosort(tosort) {}
  npy_intp &operator()(npy_intp i) const { return tosort[i]; }
};

template <> struct Idx<true> {
  npy_intp *tosort;
  Idx(npy_intp *tosort) : tosort(tosort) {}
  npy_intp operator()(npy_intp i) const { return tosort[i]; }
};

template <class T> static constexpr bool inexact() {
  return !std::is_integral<T>::value;
}

/*
 * median of 3 pivot strategy
 * gets min and median and moves median to low and min to low + 1
 * for efficient partitioning, see unguarded_partition
 */
template <typename Tag, bool arg, typename type>
static inline void median3_swap_(type *v, npy_intp *tosort, npy_intp low,
                                 npy_intp mid, npy_intp high) {
  Idx<arg> idx(tosort);
  Sortee<type, arg> sortee(v, tosort);

  if (Tag::less(v[idx(high)], v[idx(mid)])) {
    std::swap(sortee(high), sortee(mid));
  }
  if (Tag::less(v[idx(high)], v[idx(low)])) {
    std::swap(sortee(high), sortee(low));
  }
  /* move pivot to low */
  if (Tag::less(v[idx(low)], v[idx(mid)])) {
    std::swap(sortee(low), sortee(mid));
  }
  /* move 3-lowest element to low + 1 */
  std::swap(sortee(mid), sortee(low + 1));
}

/* select index of median of five elements */
template <typename Tag, bool arg, typename type>
static npy_intp median5_(type *v, npy_intp *tosort) {
  Idx<arg> idx(tosort);
  Sortee<type, arg> sortee(v, tosort);

  /* could be optimized as we only need the index (no swaps) */
  if (Tag::less(v[idx(1)], v[idx(0)])) {
    std::swap(sortee(1), sortee(0));
  }
  if (Tag::less(v[idx(4)], v[idx(3)])) {
    std::swap(sortee(4), sortee(3));
  }
  if (Tag::less(v[idx(3)], v[idx(0)])) {
    std::swap(sortee(3), sortee(0));
  }
  if (Tag::less(v[idx(4)], v[idx(1)])) {
    std::swap(sortee(4), sortee(1));
  }
  if (Tag::less(v[idx(2)], v[idx(1)])) {
    std::swap(sortee(2), sortee(1));
  }
  if (Tag::less(v[idx(3)], v[idx(2)])) {
    if (Tag::less(v[idx(3)], v[idx(1)])) {
      return 1;
    } else {
      return 3;
    }
  } else {
    /* v[1] and v[2] swapped into order above */
    return 2;
  }
}

/*
 * partition and return the index were the pivot belongs
 * the data must have following property to avoid bound checks:
 *                  ll ... hh
 * lower-than-pivot [x x x x] larger-than-pivot
 */
template <typename Tag, bool arg, typename type>
static inline void unguarded_partition_(type *v, npy_intp *tosort,
                                        const type pivot, npy_intp *ll,
                                        npy_intp *hh) {
  Idx<arg> idx(tosort);
  Sortee<type, arg> sortee(v, tosort);

  for (;;) {
    do {
      (*ll)++;
    } while (Tag::less(v[idx(*ll)], pivot));
    do {
      (*hh)--;
    } while (Tag::less(pivot, v[idx(*hh)]));

    if (*hh < *ll) {
      break;
    }

    std::swap(sortee(*ll), sortee(*hh));
  }
}

/*
 * select median of median of blocks of 5
 * if used as partition pivot it splits the range into at least 30%/70%
 * allowing linear time worstcase quickselect
 */
template <typename Tag, bool arg, typename type>
static npy_intp median_of_median5_(type *v, npy_intp *tosort,
                                   const npy_intp num, npy_intp *pivots,
                                   npy_intp *npiv) {
  Idx<arg> idx(tosort);
  Sortee<type, arg> sortee(v, tosort);

  npy_intp i, subleft;
  npy_intp right = num - 1;
  npy_intp nmed = (right + 1) / 5;
  for (i = 0, subleft = 0; i < nmed; i++, subleft += 5) {
    npy_intp m = median5_<Tag, arg>(v + (arg ? 0 : subleft),
                                    tosort + (arg ? subleft : 0));
    std::swap(sortee(subleft + m), sortee(i));
  }

  if (nmed > 2) {
    introselect_<Tag, arg>(v, tosort, nmed, nmed / 2, pivots, npiv);
  }
  return nmed / 2;
}

/*
 * N^2 selection, fast only for very small kth
 * useful for close multiple partitions
 * (e.g. even element median, interpolating percentile)
 */
template <typename Tag, bool arg, typename type>
static int dumb_select_(type *v, npy_intp *tosort, npy_intp num, npy_intp kth) {
  Idx<arg> idx(tosort);
  Sortee<type, arg> sortee(v, tosort);

  npy_intp i;
  for (i = 0; i <= kth; i++) {
    npy_intp minidx = i;
    type minval = v[idx(i)];
    npy_intp k;
    for (k = i + 1; k < num; k++) {
      if (Tag::less(v[idx(k)], minval)) {
        minidx = k;
        minval = v[idx(k)];
      }
    }
    std::swap(sortee(i), sortee(minidx));
  }

  return 0;
}

/*
 * iterative median of 3 quickselect with cutoff to median-of-medians-of5
 * receives stack of already computed pivots in v to minimize the
 * partition size were kth is searched in
 *
 * area that needs partitioning in [...]
 * kth 0:  [8  7  6  5  4  3  2  1  0] -> med3 partitions elements [4, 2, 0]
 *          0  1  2  3  4  8  7  5  6  -> pop requested kth -> stack [4, 2]
 * kth 3:   0  1  2 [3] 4  8  7  5  6  -> stack [4]
 * kth 5:   0  1  2  3  4 [8  7  5  6] -> stack [6]
 * kth 8:   0  1  2  3  4  5  6 [8  7] -> stack []
 *
 */
template <typename Tag, bool arg, typename type>
NPY_NO_EXPORT int introselect_(type *v, npy_intp *tosort, npy_intp num,
                               npy_intp kth, npy_intp *pivots, npy_intp *npiv) {
  Idx<arg> idx(tosort);
  Sortee<type, arg> sortee(v, tosort);

  npy_intp low = 0;
  npy_intp high = num - 1;
  int depth_limit;

  if (npiv == NULL) {
    pivots = NULL;
  }

  while (pivots != NULL && *npiv > 0) {
    if (pivots[*npiv - 1] > kth) {
      /* pivot larger than kth set it as upper bound */
      high = pivots[*npiv - 1] - 1;
      break;
    } else if (pivots[*npiv - 1] == kth) {
      /* kth was already found in a previous iteration -> done */
      return 0;
    }

    low = pivots[*npiv - 1] + 1;

    /* pop from stack */
    *npiv -= 1;
  }

  /*
   * use a faster O(n*kth) algorithm for very small kth
   * e.g. for interpolating percentile
   */
  if (kth - low < 3) {
    dumb_select_<Tag, arg>(v + (arg ? 0 : low), tosort + (arg ? low : 0),
                           high - low + 1, kth - low);
    store_pivot(kth, kth, pivots, npiv);
    return 0;
  }

  else if (inexact<type>() && kth == num - 1) {
    /* useful to check if NaN present via partition(d, (x, -1)) */
    npy_intp k;
    npy_intp maxidx = low;
    type maxval = v[idx(low)];
    for (k = low + 1; k < num; k++) {
      if (!Tag::less(v[idx(k)], maxval)) {
        maxidx = k;
        maxval = v[idx(k)];
      }
    }
    std::swap(sortee(kth), sortee(maxidx));
    return 0;
  }

  depth_limit = npy_get_msb(num) * 2;

  /* guarantee three elements */
  for (; low + 1 < high;) {
    npy_intp ll = low + 1;
    npy_intp hh = high;

    /*
     * if we aren't making sufficient progress with median of 3
     * fall back to median-of-median5 pivot for linear worst case
     * med3 for small sizes is required to do unguarded partition
     */
    if (depth_limit > 0 || hh - ll < 5) {
      const npy_intp mid = low + (high - low) / 2;
      /* median of 3 pivot strategy,
       * swapping for efficient partition */
      median3_swap_<Tag, arg>(v, tosort, low, mid, high);
    } else {
      npy_intp mid;
      /* FIXME: always use pivots to optimize this iterative partition */
      mid = ll + median_of_median5_<Tag, arg>(v + (arg ? 0 : ll),
                                              tosort + (arg ? ll : 0), hh - ll,
                                              NULL, NULL);
      std::swap(sortee(mid), sortee(low));
      /* adapt for the larger partition than med3 pivot */
      ll--;
      hh++;
    }

    depth_limit--;

    /*
     * find place to put pivot (in low):
     * previous swapping removes need for bound checks
     * pivot 3-lowest [x x x] 3-highest
     */
    unguarded_partition_<Tag, arg>(v, tosort, v[idx(low)], &ll, &hh);

    /* move pivot into position */
    std::swap(sortee(low), sortee(hh));

    /* kth pivot stored later */
    if (hh != kth) {
      store_pivot(hh, kth, pivots, npiv);
    }

    if (hh >= kth) {
      high = hh - 1;
    }
    if (hh <= kth) {
      low = ll;
    }
  }

  /* two elements */
  if (high == low + 1) {
    if (Tag::less(v[idx(high)], v[idx(low)])) {
      std::swap(sortee(high), sortee(low));
    }
  }
  store_pivot(kth, kth, pivots, npiv);

  return 0;
}

} // namespace
std::vector<size_t> argsort(const std::vector<double> &input) {
  std::vector<double> values = input;
  std::vector<npy_intp> indices(values.size());
  std::iota(indices.begin(), indices.end(), 0);
  if (!values.empty())
    aquicksort_<DoubleTag>(values.data(), indices.data(), indices.size());
  return {indices.begin(), indices.end()};
}
std::vector<size_t> argpartition(const std::vector<double> &input, size_t kth) {
  if (kth >= input.size())
    throw Error("ValueError", "argpartition kth out of bounds");
  std::vector<double> values = input;
  std::vector<npy_intp> indices(values.size());
  std::iota(indices.begin(), indices.end(), 0);
  introselect_<DoubleTag, true>(values.data(), indices.data(), indices.size(),
                                kth, nullptr, nullptr);
  return {indices.begin(), indices.end()};
}
} // namespace umr
