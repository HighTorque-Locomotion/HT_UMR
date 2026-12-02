#define WP_NO_BFLOAT16

#define WP_TILE_BLOCK_DIM 1
#define WP_NO_CRT
#include "builtin.h"
#include "deterministic.h"

#define builtin_tid1d() wp::linear_tid<wp_linear_tid>(task_index, dim)
#define builtin_tid2d(x, y) wp::tid(x, y, task_index, dim)
#define builtin_tid3d(x, y, z) wp::tid(x, y, z, task_index, dim)
#define builtin_tid4d(x, y, z, w) wp::tid(x, y, z, w, task_index, dim)

#define builtin_block_dim() wp::block_dim()


// avoid namespacing of float type for casting to float type, this is to avoid wp::float(x), which is not valid in C++
#define float(x) cast_float(x)
#define adj_float(x, adj_x, adj_ret) adj_cast_float(x, adj_x, adj_ret)

#define int(x) cast_int(x)
#define adj_int(x, adj_x, adj_ret) adj_cast_int(x, adj_x, adj_ret)

struct wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 {
    wp::array_t<wp::mat_t<3, 3, wp::float32>> cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float32>* var_1;
    wp::mat_t<3, 3, wp::float32> var_2;
    wp::mat_t<3, 3, wp::float32> var_3;
    wp::mat_t<3, 3, wp::float32> var_4;
    wp::vec_t<3, wp::float32> var_5;
    wp::mat_t<3, 3, wp::float32> var_6;
    wp::mat_t<3, 3, wp::float32> var_7;
    wp::mat_t<3, 3, wp::float32> var_8;
    wp::float32 var_9;
    const wp::float32 var_10 = 0.0;
    wp::float32 var_11;
    bool var_12;
    const wp::float32 var_13 = 1.0;
    wp::float32 var_14;
    const wp::float32 var_15 = 0.0;
    wp::float32 var_16;
    const wp::float32 var_17 = 0.0;
    wp::float32 var_18;
    const wp::float32 var_19 = 0.0;
    wp::float32 var_20;
    const wp::float32 var_21 = 1.0;
    wp::float32 var_22;
    const wp::float32 var_23 = 0.0;
    wp::float32 var_24;
    const wp::float32 var_25 = 0.0;
    wp::float32 var_26;
    const wp::float32 var_27 = 0.0;
    wp::float32 var_28;
    const wp::float32 var_29 = -1.0;
    wp::float32 var_30;
    wp::mat_t<3, 3, wp::float32> var_31;
    wp::mat_t<3, 3, wp::float32> var_32;
    wp::mat_t<3, 3, wp::float32> var_33;
    wp::mat_t<3, 3, wp::float32> var_34;
    wp::mat_t<3, 3, wp::float32> var_35;
    //---------
    // forward
    // def compute_rotations_from_covariance(                                                 <L 324>
    // tid = wp.tid()                                                                         <L 333>
    var_0 = builtin_tid1d();
    // cov = cov_matrices[tid]                                                                <L 336>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // U = dtype_mat()                                                                        <L 338>
    var_4 = wp::mat_t<3, 3, wp::float32>();
    // S = dtype_vec()                                                                        <L 339>
    var_5 = wp::vec_t<3, wp::float32>();
    // V = dtype_mat()                                                                        <L 340>
    var_6 = wp::mat_t<3, 3, wp::float32>();
    // wp.svd3(cov, U, S, V)                                                                  <L 341>
    wp::svd3(var_2, var_4, var_5, var_6);
    // R = U * wp.transpose(V)                                                                <L 344>
    var_7 = wp::transpose(var_6);
    var_8 = wp::mul(var_4, var_7);
    // if wp.determinant(R) < dtype_scalar(0.0):                                              <L 347>
    var_9 = wp::determinant(var_8);
    var_11 = wp::float32(var_10);
    var_12 = (var_9 < var_11);
    if (var_12) {
        // correction = dtype_mat(                                                            <L 350>
        // dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 351>
        var_14 = wp::float32(var_13);
        var_16 = wp::float32(var_15);
        var_18 = wp::float32(var_17);
        // dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                           <L 352>
        var_20 = wp::float32(var_19);
        var_22 = wp::float32(var_21);
        var_24 = wp::float32(var_23);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(-1.0)                           <L 353>
        var_26 = wp::float32(var_25);
        var_28 = wp::float32(var_27);
        var_30 = wp::float32(var_29);
        var_31 = wp::mat_t<3, 3, wp::float32>(var_14, var_16, var_18, var_20, var_22, var_24, var_26, var_28, var_30);
        // R = U * correction * wp.transpose(V)                                               <L 356>
        var_32 = wp::mul(var_4, var_31);
        var_33 = wp::transpose(var_6);
        var_34 = wp::mul(var_32, var_33);
    }
    var_35 = wp::where(var_12, var_34, var_8);
    // out_rotations[tid] = R                                                                 <L 358>
    wp::array_store(var_out_rotations, var_0, var_35);
}



template <bool wp_linear_contiguous>
static void _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 wp_contiguous_args;
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float32>* var_1;
    wp::mat_t<3, 3, wp::float32> var_2;
    wp::mat_t<3, 3, wp::float32> var_3;
    wp::mat_t<3, 3, wp::float32> var_4;
    wp::vec_t<3, wp::float32> var_5;
    wp::mat_t<3, 3, wp::float32> var_6;
    wp::mat_t<3, 3, wp::float32> var_7;
    wp::mat_t<3, 3, wp::float32> var_8;
    wp::float32 var_9;
    const wp::float32 var_10 = 0.0;
    wp::float32 var_11;
    bool var_12;
    const wp::float32 var_13 = 1.0;
    wp::float32 var_14;
    const wp::float32 var_15 = 0.0;
    wp::float32 var_16;
    const wp::float32 var_17 = 0.0;
    wp::float32 var_18;
    const wp::float32 var_19 = 0.0;
    wp::float32 var_20;
    const wp::float32 var_21 = 1.0;
    wp::float32 var_22;
    const wp::float32 var_23 = 0.0;
    wp::float32 var_24;
    const wp::float32 var_25 = 0.0;
    wp::float32 var_26;
    const wp::float32 var_27 = 0.0;
    wp::float32 var_28;
    const wp::float32 var_29 = -1.0;
    wp::float32 var_30;
    wp::mat_t<3, 3, wp::float32> var_31;
    wp::mat_t<3, 3, wp::float32> var_32;
    wp::mat_t<3, 3, wp::float32> var_33;
    wp::mat_t<3, 3, wp::float32> var_34;
    wp::mat_t<3, 3, wp::float32> var_35;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::mat_t<3, 3, wp::float32> adj_1 = {};
    wp::mat_t<3, 3, wp::float32> adj_2 = {};
    wp::mat_t<3, 3, wp::float32> adj_3 = {};
    wp::mat_t<3, 3, wp::float32> adj_4 = {};
    wp::vec_t<3, wp::float32> adj_5 = {};
    wp::mat_t<3, 3, wp::float32> adj_6 = {};
    wp::mat_t<3, 3, wp::float32> adj_7 = {};
    wp::mat_t<3, 3, wp::float32> adj_8 = {};
    wp::float32 adj_9 = {};
    wp::float32 adj_10 = {};
    wp::float32 adj_11 = {};
    bool adj_12 = {};
    wp::float32 adj_13 = {};
    wp::float32 adj_14 = {};
    wp::float32 adj_15 = {};
    wp::float32 adj_16 = {};
    wp::float32 adj_17 = {};
    wp::float32 adj_18 = {};
    wp::float32 adj_19 = {};
    wp::float32 adj_20 = {};
    wp::float32 adj_21 = {};
    wp::float32 adj_22 = {};
    wp::float32 adj_23 = {};
    wp::float32 adj_24 = {};
    wp::float32 adj_25 = {};
    wp::float32 adj_26 = {};
    wp::float32 adj_27 = {};
    wp::float32 adj_28 = {};
    wp::float32 adj_29 = {};
    wp::float32 adj_30 = {};
    wp::mat_t<3, 3, wp::float32> adj_31 = {};
    wp::mat_t<3, 3, wp::float32> adj_32 = {};
    wp::mat_t<3, 3, wp::float32> adj_33 = {};
    wp::mat_t<3, 3, wp::float32> adj_34 = {};
    wp::mat_t<3, 3, wp::float32> adj_35 = {};
    //---------
    // forward
    // def compute_rotations_from_covariance(                                                 <L 324>
    // tid = wp.tid()                                                                         <L 333>
    var_0 = builtin_tid1d();
    // cov = cov_matrices[tid]                                                                <L 336>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // U = dtype_mat()                                                                        <L 338>
    var_4 = wp::mat_t<3, 3, wp::float32>();
    // S = dtype_vec()                                                                        <L 339>
    var_5 = wp::vec_t<3, wp::float32>();
    // V = dtype_mat()                                                                        <L 340>
    var_6 = wp::mat_t<3, 3, wp::float32>();
    // wp.svd3(cov, U, S, V)                                                                  <L 341>
    wp::svd3(var_2, var_4, var_5, var_6);
    // R = U * wp.transpose(V)                                                                <L 344>
    var_7 = wp::transpose(var_6);
    var_8 = wp::mul(var_4, var_7);
    // if wp.determinant(R) < dtype_scalar(0.0):                                              <L 347>
    var_9 = wp::determinant(var_8);
    var_11 = wp::float32(var_10);
    var_12 = (var_9 < var_11);
    if (var_12) {
        // correction = dtype_mat(                                                            <L 350>
        // dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 351>
        var_14 = wp::float32(var_13);
        var_16 = wp::float32(var_15);
        var_18 = wp::float32(var_17);
        // dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                           <L 352>
        var_20 = wp::float32(var_19);
        var_22 = wp::float32(var_21);
        var_24 = wp::float32(var_23);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(-1.0)                           <L 353>
        var_26 = wp::float32(var_25);
        var_28 = wp::float32(var_27);
        var_30 = wp::float32(var_29);
        var_31 = wp::mat_t<3, 3, wp::float32>(var_14, var_16, var_18, var_20, var_22, var_24, var_26, var_28, var_30);
        // R = U * correction * wp.transpose(V)                                               <L 356>
        var_32 = wp::mul(var_4, var_31);
        var_33 = wp::transpose(var_6);
        var_34 = wp::mul(var_32, var_33);
    }
    var_35 = wp::where(var_12, var_34, var_8);
    // out_rotations[tid] = R                                                                 <L 358>
    // wp::array_store(var_out_rotations, var_0, var_35);
    //---------
    // reverse
    wp::adj_array_store(var_out_rotations, var_0, var_35, adj_out_rotations, adj_0, adj_35);
    // adj: out_rotations[tid] = R                                                            <L 358>
    wp::adj_where(var_12, var_34, var_8, adj_12, adj_34, adj_8, adj_35);
    if (var_12) {
        wp::adj_mul(var_32, var_33, adj_32, adj_33, adj_34);
        wp::adj_transpose(var_6, adj_6, adj_33);
        wp::adj_mul(var_4, var_31, adj_4, adj_31, adj_32);
        // adj: R = U * correction * wp.transpose(V)                                          <L 356>
        wp::adj_mat_t(var_14, var_16, var_18, var_20, var_22, var_24, var_26, var_28, var_30, adj_14, adj_16, adj_18, adj_20, adj_22, adj_24, adj_26, adj_28, adj_30, adj_31);
        wp::adj_float32(var_29, adj_29, adj_30);
        wp::adj_float32(var_27, adj_27, adj_28);
        wp::adj_float32(var_25, adj_25, adj_26);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(-1.0)                      <L 353>
        wp::adj_float32(var_23, adj_23, adj_24);
        wp::adj_float32(var_21, adj_21, adj_22);
        wp::adj_float32(var_19, adj_19, adj_20);
        // adj: dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                      <L 352>
        wp::adj_float32(var_17, adj_17, adj_18);
        wp::adj_float32(var_15, adj_15, adj_16);
        wp::adj_float32(var_13, adj_13, adj_14);
        // adj: dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 351>
        // adj: correction = dtype_mat(                                                       <L 350>
    }
    wp::adj_float32(var_10, adj_10, adj_11);
    wp::adj_determinant(var_8, adj_8, adj_9);
    // adj: if wp.determinant(R) < dtype_scalar(0.0):                                         <L 347>
    wp::adj_mul(var_4, var_7, adj_4, adj_7, adj_8);
    wp::adj_transpose(var_6, adj_6, adj_7);
    // adj: R = U * wp.transpose(V)                                                           <L 344>
    wp::adj_svd3(var_2, var_4, var_5, var_6, adj_2, adj_4, adj_5, adj_6);
    // adj: wp.svd3(cov, U, S, V)                                                             <L 341>
    // adj: V = dtype_mat()                                                                   <L 340>
    // adj: S = dtype_vec()                                                                   <L 339>
    // adj: U = dtype_mat()                                                                   <L 338>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_cov_matrices, var_0, adj_cov_matrices, adj_0, adj_1);
    // adj: cov = cov_matrices[tid]                                                           <L 336>
    // adj: tid = wp.tid()                                                                    <L 333>
    // adj: def compute_rotations_from_covariance(                                            <L 324>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)));
    if (wp_linear_contiguous)
        _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_args)
{
    _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)));
    if (wp_linear_contiguous)
        _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8 *_wp_adj_args)
{
    _create_svd_kernel__locals__compute_rotations_from_covariance_0325c0c8_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 {
    wp::array_t<wp::mat_t<3, 3, wp::float16>> cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float16>* var_1;
    wp::mat_t<3, 3, wp::float16> var_2;
    wp::mat_t<3, 3, wp::float16> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float16 var_6;
    wp::float16 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float16 var_10;
    wp::float16 var_11;
    wp::float16 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float16 var_15;
    wp::float16 var_16;
    wp::float16 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float16 var_20;
    wp::float16 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float16 var_24;
    wp::float16 var_25;
    wp::float16 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float16 var_29;
    wp::float16 var_30;
    wp::float16 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float16 var_34;
    wp::float16 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float16 var_38;
    wp::float16 var_39;
    wp::float16 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float16 var_43;
    wp::float16 var_44;
    wp::float16 var_45;
    wp::float16 var_46;
    wp::float16 var_47;
    const wp::float32 var_48 = 1e-08;
    wp::float16 var_49;
    wp::float16 var_50;
    wp::float16 var_51;
    wp::float16 var_52;
    wp::float16 var_53;
    wp::float16 var_54;
    wp::float16 var_55;
    const wp::float32 var_56 = 1e-06;
    wp::float16 var_57;
    wp::float16 var_58;
    const wp::float32 var_59 = 1e-06;
    wp::float16 var_60;
    wp::float16 var_61;
    const wp::float32 var_62 = 0.0;
    wp::float16 var_63;
    const wp::float32 var_64 = 1.0;
    wp::float16 var_65;
    wp::float16 var_66;
    const wp::float32 var_67 = 0.05;
    wp::float16 var_68;
    wp::float16 var_69;
    wp::float16 var_70;
    const wp::int32 var_71 = 0;
    const wp::int32 var_72 = 0;
    wp::float16 var_73;
    wp::float16 var_74;
    const wp::int32 var_75 = 0;
    const wp::int32 var_76 = 1;
    wp::float16 var_77;
    const wp::int32 var_78 = 0;
    const wp::int32 var_79 = 2;
    wp::float16 var_80;
    const wp::int32 var_81 = 1;
    const wp::int32 var_82 = 0;
    wp::float16 var_83;
    const wp::int32 var_84 = 1;
    const wp::int32 var_85 = 1;
    wp::float16 var_86;
    wp::float16 var_87;
    const wp::int32 var_88 = 1;
    const wp::int32 var_89 = 2;
    wp::float16 var_90;
    const wp::int32 var_91 = 2;
    const wp::int32 var_92 = 0;
    wp::float16 var_93;
    const wp::int32 var_94 = 2;
    const wp::int32 var_95 = 1;
    wp::float16 var_96;
    const wp::int32 var_97 = 2;
    const wp::int32 var_98 = 2;
    wp::float16 var_99;
    wp::float16 var_100;
    wp::mat_t<3, 3, wp::float16> var_101;
    const wp::int32 var_102 = 0;
    const wp::int32 var_103 = 0;
    wp::float16 var_104;
    wp::float32 var_105;
    const wp::int32 var_106 = 0;
    const wp::int32 var_107 = 1;
    wp::float16 var_108;
    wp::float32 var_109;
    const wp::int32 var_110 = 0;
    const wp::int32 var_111 = 2;
    wp::float16 var_112;
    wp::float32 var_113;
    const wp::int32 var_114 = 1;
    const wp::int32 var_115 = 0;
    wp::float16 var_116;
    wp::float32 var_117;
    const wp::int32 var_118 = 1;
    const wp::int32 var_119 = 1;
    wp::float16 var_120;
    wp::float32 var_121;
    const wp::int32 var_122 = 1;
    const wp::int32 var_123 = 2;
    wp::float16 var_124;
    wp::float32 var_125;
    const wp::int32 var_126 = 2;
    const wp::int32 var_127 = 0;
    wp::float16 var_128;
    wp::float32 var_129;
    const wp::int32 var_130 = 2;
    const wp::int32 var_131 = 1;
    wp::float16 var_132;
    wp::float32 var_133;
    const wp::int32 var_134 = 2;
    const wp::int32 var_135 = 2;
    wp::float16 var_136;
    wp::float32 var_137;
    wp::mat_t<3, 3, wp::float32> var_138;
    wp::float32 var_139;
    const wp::float32 var_140 = 0.0;
    wp::float32 var_141;
    bool var_142;
    wp::mat_t<3, 3, wp::float32> var_143;
    wp::vec_t<3, wp::float32> var_144;
    wp::mat_t<3, 3, wp::float32> var_145;
    const wp::float32 var_146 = 1.0;
    wp::float32 var_147;
    const wp::float32 var_148 = 0.0;
    wp::float32 var_149;
    const wp::float32 var_150 = 0.0;
    wp::float32 var_151;
    const wp::float32 var_152 = 0.0;
    wp::float32 var_153;
    const wp::float32 var_154 = 1.0;
    wp::float32 var_155;
    const wp::float32 var_156 = 0.0;
    wp::float32 var_157;
    const wp::float32 var_158 = 0.0;
    wp::float32 var_159;
    const wp::float32 var_160 = 0.0;
    wp::float32 var_161;
    const wp::float32 var_162 = -1.0;
    wp::float32 var_163;
    wp::mat_t<3, 3, wp::float32> var_164;
    wp::mat_t<3, 3, wp::float32> var_165;
    wp::mat_t<3, 3, wp::float32> var_166;
    wp::mat_t<3, 3, wp::float32> var_167;
    const wp::int32 var_168 = 0;
    const wp::int32 var_169 = 0;
    wp::float32 var_170;
    wp::float16 var_171;
    const wp::int32 var_172 = 0;
    const wp::int32 var_173 = 1;
    wp::float32 var_174;
    wp::float16 var_175;
    const wp::int32 var_176 = 0;
    const wp::int32 var_177 = 2;
    wp::float32 var_178;
    wp::float16 var_179;
    const wp::int32 var_180 = 1;
    const wp::int32 var_181 = 0;
    wp::float32 var_182;
    wp::float16 var_183;
    const wp::int32 var_184 = 1;
    const wp::int32 var_185 = 1;
    wp::float32 var_186;
    wp::float16 var_187;
    const wp::int32 var_188 = 1;
    const wp::int32 var_189 = 2;
    wp::float32 var_190;
    wp::float16 var_191;
    const wp::int32 var_192 = 2;
    const wp::int32 var_193 = 0;
    wp::float32 var_194;
    wp::float16 var_195;
    const wp::int32 var_196 = 2;
    const wp::int32 var_197 = 1;
    wp::float32 var_198;
    wp::float16 var_199;
    const wp::int32 var_200 = 2;
    const wp::int32 var_201 = 2;
    wp::float32 var_202;
    wp::float16 var_203;
    wp::mat_t<3, 3, wp::float16> var_204;
    const wp::int32 var_205 = 0;
    const wp::int32 var_206 = 0;
    wp::float16 var_207;
    wp::float16 var_208;
    const wp::int32 var_209 = 0;
    const wp::int32 var_210 = 1;
    wp::float16 var_211;
    wp::float16 var_212;
    wp::float16 var_213;
    const wp::int32 var_214 = 0;
    const wp::int32 var_215 = 2;
    wp::float16 var_216;
    wp::float16 var_217;
    wp::float16 var_218;
    const wp::int32 var_219 = 1;
    const wp::int32 var_220 = 0;
    wp::float16 var_221;
    wp::float16 var_222;
    const wp::int32 var_223 = 1;
    const wp::int32 var_224 = 1;
    wp::float16 var_225;
    wp::float16 var_226;
    wp::float16 var_227;
    const wp::int32 var_228 = 1;
    const wp::int32 var_229 = 2;
    wp::float16 var_230;
    wp::float16 var_231;
    wp::float16 var_232;
    const wp::int32 var_233 = 2;
    const wp::int32 var_234 = 0;
    wp::float16 var_235;
    wp::float16 var_236;
    const wp::int32 var_237 = 2;
    const wp::int32 var_238 = 1;
    wp::float16 var_239;
    wp::float16 var_240;
    wp::float16 var_241;
    const wp::int32 var_242 = 2;
    const wp::int32 var_243 = 2;
    wp::float16 var_244;
    wp::float16 var_245;
    wp::float16 var_246;
    wp::float16 var_247;
    wp::float16 var_248;
    const wp::float32 var_249 = 1e-08;
    wp::float16 var_250;
    wp::float16 var_251;
    const wp::float32 var_252 = 1.0;
    wp::float16 var_253;
    wp::float16 var_254;
    wp::mat_t<3, 3, wp::float16> var_255;
    wp::int32 var_256;
    wp::int32 var_257;
    wp::mat_t<3, 3, wp::float16> var_258;
    wp::mat_t<3, 3, wp::float16> var_259;
    const wp::float32 var_260 = 3.0;
    wp::float16 var_261;
    const wp::int32 var_262 = 0;
    const wp::int32 var_263 = 0;
    wp::float16 var_264;
    wp::float16 var_265;
    const wp::int32 var_266 = 0;
    const wp::int32 var_267 = 1;
    wp::float16 var_268;
    wp::float16 var_269;
    const wp::int32 var_270 = 0;
    const wp::int32 var_271 = 2;
    wp::float16 var_272;
    wp::float16 var_273;
    const wp::int32 var_274 = 1;
    const wp::int32 var_275 = 0;
    wp::float16 var_276;
    wp::float16 var_277;
    const wp::float32 var_278 = 3.0;
    wp::float16 var_279;
    const wp::int32 var_280 = 1;
    const wp::int32 var_281 = 1;
    wp::float16 var_282;
    wp::float16 var_283;
    const wp::int32 var_284 = 1;
    const wp::int32 var_285 = 2;
    wp::float16 var_286;
    wp::float16 var_287;
    const wp::int32 var_288 = 2;
    const wp::int32 var_289 = 0;
    wp::float16 var_290;
    wp::float16 var_291;
    const wp::int32 var_292 = 2;
    const wp::int32 var_293 = 1;
    wp::float16 var_294;
    wp::float16 var_295;
    const wp::float32 var_296 = 3.0;
    wp::float16 var_297;
    const wp::int32 var_298 = 2;
    const wp::int32 var_299 = 2;
    wp::float16 var_300;
    wp::float16 var_301;
    wp::mat_t<3, 3, wp::float16> var_302;
    wp::mat_t<3, 3, wp::float16> var_303;
    const wp::float32 var_304 = 0.5;
    wp::float16 var_305;
    wp::mat_t<3, 3, wp::float16> var_306;
    wp::float16 var_307;
    const wp::float32 var_308 = 0.0;
    wp::float16 var_309;
    bool var_310;
    const wp::float32 var_311 = -1.0;
    wp::float16 var_312;
    const wp::float32 var_313 = 1.0;
    wp::float16 var_314;
    wp::float16 var_315;
    const wp::int32 var_316 = 0;
    const wp::int32 var_317 = 0;
    wp::float16 var_318;
    const wp::int32 var_319 = 0;
    const wp::int32 var_320 = 1;
    wp::float16 var_321;
    const wp::int32 var_322 = 0;
    const wp::int32 var_323 = 2;
    wp::float16 var_324;
    wp::float16 var_325;
    const wp::int32 var_326 = 1;
    const wp::int32 var_327 = 0;
    wp::float16 var_328;
    const wp::int32 var_329 = 1;
    const wp::int32 var_330 = 1;
    wp::float16 var_331;
    const wp::int32 var_332 = 1;
    const wp::int32 var_333 = 2;
    wp::float16 var_334;
    wp::float16 var_335;
    const wp::int32 var_336 = 2;
    const wp::int32 var_337 = 0;
    wp::float16 var_338;
    const wp::int32 var_339 = 2;
    const wp::int32 var_340 = 1;
    wp::float16 var_341;
    const wp::int32 var_342 = 2;
    const wp::int32 var_343 = 2;
    wp::float16 var_344;
    wp::float16 var_345;
    wp::mat_t<3, 3, wp::float16> var_346;
    //---------
    // forward
    // def compute_rotations_auto(                                                            <L 463>
    // tid = wp.tid()                                                                         <L 467>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 468>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 470>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 471>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 472>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // prior_scale = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 473>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    var_49 = wp::float16(var_48);
    var_50 = wp::max(var_47, var_49);
    // volume_score = wp.abs(wp.determinant(H)) / (prior_scale * prior_scale * prior_scale)       <L 474>
    var_51 = wp::determinant(var_2);
    var_52 = wp::abs(var_51);
    var_53 = wp::mul(var_50, var_50);
    var_54 = wp::mul(var_53, var_50);
    var_55 = wp::div(var_52, var_54);
    // rank_weight = wp.clamp(                                                                <L 475>
    // (dtype_scalar(1.0e-6) - volume_score) / dtype_scalar(1.0e-6),                          <L 476>
    var_57 = wp::float16(var_56);
    var_58 = wp::sub(var_57, var_55);
    var_60 = wp::float16(var_59);
    var_61 = wp::div(var_58, var_60);
    // dtype_scalar(0.0),                                                                     <L 477>
    var_63 = wp::float16(var_62);
    // dtype_scalar(1.0),                                                                     <L 478>
    var_65 = wp::float16(var_64);
    var_66 = wp::clamp(var_61, var_63, var_65);
    // prior = dtype_scalar(0.05) * rank_weight * prior_scale                                 <L 480>
    var_68 = wp::float16(var_67);
    var_69 = wp::mul(var_68, var_66);
    var_70 = wp::mul(var_69, var_50);
    // H = dtype_mat(                                                                         <L 486>
    // H[0, 0] + prior, H[0, 1], H[0, 2],                                                     <L 487>
    var_73 = wp::extract(var_2, var_71, var_72);
    var_74 = wp::add(var_73, var_70);
    var_77 = wp::extract(var_2, var_75, var_76);
    var_80 = wp::extract(var_2, var_78, var_79);
    // H[1, 0], H[1, 1] + prior, H[1, 2],                                                     <L 488>
    var_83 = wp::extract(var_2, var_81, var_82);
    var_86 = wp::extract(var_2, var_84, var_85);
    var_87 = wp::add(var_86, var_70);
    var_90 = wp::extract(var_2, var_88, var_89);
    // H[2, 0], H[2, 1], H[2, 2] + prior,                                                     <L 489>
    var_93 = wp::extract(var_2, var_91, var_92);
    var_96 = wp::extract(var_2, var_94, var_95);
    var_99 = wp::extract(var_2, var_97, var_98);
    var_100 = wp::add(var_99, var_70);
    var_101 = wp::mat_t<3, 3, wp::float16>(var_74, var_77, var_80, var_83, var_87, var_90, var_93, var_96, var_100);
    // H_svd = svd_mat(                                                                       <L 499>
    // svd_scalar(H[0, 0]), svd_scalar(H[0, 1]), svd_scalar(H[0, 2]),                         <L 500>
    var_104 = wp::extract(var_101, var_102, var_103);
    var_105 = wp::float32(var_104);
    var_108 = wp::extract(var_101, var_106, var_107);
    var_109 = wp::float32(var_108);
    var_112 = wp::extract(var_101, var_110, var_111);
    var_113 = wp::float32(var_112);
    // svd_scalar(H[1, 0]), svd_scalar(H[1, 1]), svd_scalar(H[1, 2]),                         <L 501>
    var_116 = wp::extract(var_101, var_114, var_115);
    var_117 = wp::float32(var_116);
    var_120 = wp::extract(var_101, var_118, var_119);
    var_121 = wp::float32(var_120);
    var_124 = wp::extract(var_101, var_122, var_123);
    var_125 = wp::float32(var_124);
    // svd_scalar(H[2, 0]), svd_scalar(H[2, 1]), svd_scalar(H[2, 2]),                         <L 502>
    var_128 = wp::extract(var_101, var_126, var_127);
    var_129 = wp::float32(var_128);
    var_132 = wp::extract(var_101, var_130, var_131);
    var_133 = wp::float32(var_132);
    var_136 = wp::extract(var_101, var_134, var_135);
    var_137 = wp::float32(var_136);
    var_138 = wp::mat_t<3, 3, wp::float32>(var_105, var_109, var_113, var_117, var_121, var_125, var_129, var_133, var_137);
    // if wp.determinant(H_svd) < svd_scalar(0.0):                                            <L 505>
    var_139 = wp::determinant(var_138);
    var_141 = wp::float32(var_140);
    var_142 = (var_139 < var_141);
    if (var_142) {
        // U = svd_mat()                                                                      <L 506>
        var_143 = wp::mat_t<3, 3, wp::float32>();
        // S = svd_vec()                                                                      <L 507>
        var_144 = wp::vec_t<3, wp::float32>();
        // V = svd_mat()                                                                      <L 508>
        var_145 = wp::mat_t<3, 3, wp::float32>();
        // wp.svd3(H_svd, U, S, V)                                                            <L 509>
        wp::svd3(var_138, var_143, var_144, var_145);
        // correction = svd_mat(                                                              <L 511>
        // svd_scalar(1.0), svd_scalar(0.0), svd_scalar(0.0),                                 <L 512>
        var_147 = wp::float32(var_146);
        var_149 = wp::float32(var_148);
        var_151 = wp::float32(var_150);
        // svd_scalar(0.0), svd_scalar(1.0), svd_scalar(0.0),                                 <L 513>
        var_153 = wp::float32(var_152);
        var_155 = wp::float32(var_154);
        var_157 = wp::float32(var_156);
        // svd_scalar(0.0), svd_scalar(0.0), svd_scalar(-1.0),                                <L 514>
        var_159 = wp::float32(var_158);
        var_161 = wp::float32(var_160);
        var_163 = wp::float32(var_162);
        var_164 = wp::mat_t<3, 3, wp::float32>(var_147, var_149, var_151, var_153, var_155, var_157, var_159, var_161, var_163);
        // R_svd = U * correction * wp.transpose(V)                                           <L 517>
        var_165 = wp::mul(var_143, var_164);
        var_166 = wp::transpose(var_145);
        var_167 = wp::mul(var_165, var_166);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        // dtype_scalar(R_svd[0, 0]), dtype_scalar(R_svd[0, 1]), dtype_scalar(R_svd[0, 2]),       <L 520>
        var_170 = wp::extract(var_167, var_168, var_169);
        var_171 = wp::float16(var_170);
        var_174 = wp::extract(var_167, var_172, var_173);
        var_175 = wp::float16(var_174);
        var_178 = wp::extract(var_167, var_176, var_177);
        var_179 = wp::float16(var_178);
        // dtype_scalar(R_svd[1, 0]), dtype_scalar(R_svd[1, 1]), dtype_scalar(R_svd[1, 2]),       <L 521>
        var_182 = wp::extract(var_167, var_180, var_181);
        var_183 = wp::float16(var_182);
        var_186 = wp::extract(var_167, var_184, var_185);
        var_187 = wp::float16(var_186);
        var_190 = wp::extract(var_167, var_188, var_189);
        var_191 = wp::float16(var_190);
        // dtype_scalar(R_svd[2, 0]), dtype_scalar(R_svd[2, 1]), dtype_scalar(R_svd[2, 2]),       <L 522>
        var_194 = wp::extract(var_167, var_192, var_193);
        var_195 = wp::float16(var_194);
        var_198 = wp::extract(var_167, var_196, var_197);
        var_199 = wp::float16(var_198);
        var_202 = wp::extract(var_167, var_200, var_201);
        var_203 = wp::float16(var_202);
        var_204 = wp::mat_t<3, 3, wp::float16>(var_171, var_175, var_179, var_183, var_187, var_191, var_195, var_199, var_203);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        wp::array_store(var_out_rotations, var_0, var_204);
        // return                                                                             <L 525>
        return;
    }
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 527>
    var_207 = wp::extract(var_101, var_205, var_206);
    var_208 = wp::abs(var_207);
    var_211 = wp::extract(var_101, var_209, var_210);
    var_212 = wp::abs(var_211);
    var_213 = wp::add(var_208, var_212);
    var_216 = wp::extract(var_101, var_214, var_215);
    var_217 = wp::abs(var_216);
    var_218 = wp::add(var_213, var_217);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 528>
    var_221 = wp::extract(var_101, var_219, var_220);
    var_222 = wp::abs(var_221);
    var_225 = wp::extract(var_101, var_223, var_224);
    var_226 = wp::abs(var_225);
    var_227 = wp::add(var_222, var_226);
    var_230 = wp::extract(var_101, var_228, var_229);
    var_231 = wp::abs(var_230);
    var_232 = wp::add(var_227, var_231);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 529>
    var_235 = wp::extract(var_101, var_233, var_234);
    var_236 = wp::abs(var_235);
    var_239 = wp::extract(var_101, var_237, var_238);
    var_240 = wp::abs(var_239);
    var_241 = wp::add(var_236, var_240);
    var_244 = wp::extract(var_101, var_242, var_243);
    var_245 = wp::abs(var_244);
    var_246 = wp::add(var_241, var_245);
    // max_sum = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 530>
    var_247 = wp::max(var_232, var_246);
    var_248 = wp::max(var_218, var_247);
    var_250 = wp::float16(var_249);
    var_251 = wp::max(var_248, var_250);
    // R = H * (dtype_scalar(1.0) / max_sum)                                                  <L 531>
    var_253 = wp::float16(var_252);
    var_254 = wp::div(var_253, var_251);
    var_255 = wp::mul(var_101, var_254);
    // for _ in range(30):                                                                    <L 533>
    var_256 = 0;
    start_for_1:;
        if (var_256 >= 30) goto end_for_1;
        var_257 = var_256;
        var_256 += 1;
        // RT_R = wp.transpose(R) * R                                                         <L 534>
        var_258 = wp::transpose(var_255);
        var_259 = wp::mul(var_258, var_255);
        // term = dtype_mat(                                                                  <L 536>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 537>
        var_261 = wp::float16(var_260);
        var_264 = wp::extract(var_259, var_262, var_263);
        var_265 = wp::sub(var_261, var_264);
        var_268 = wp::extract(var_259, var_266, var_267);
        var_269 = wp::neg(var_268);
        var_272 = wp::extract(var_259, var_270, var_271);
        var_273 = wp::neg(var_272);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 538>
        var_276 = wp::extract(var_259, var_274, var_275);
        var_277 = wp::neg(var_276);
        var_279 = wp::float16(var_278);
        var_282 = wp::extract(var_259, var_280, var_281);
        var_283 = wp::sub(var_279, var_282);
        var_286 = wp::extract(var_259, var_284, var_285);
        var_287 = wp::neg(var_286);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2],                          <L 539>
        var_290 = wp::extract(var_259, var_288, var_289);
        var_291 = wp::neg(var_290);
        var_294 = wp::extract(var_259, var_292, var_293);
        var_295 = wp::neg(var_294);
        var_297 = wp::float16(var_296);
        var_300 = wp::extract(var_259, var_298, var_299);
        var_301 = wp::sub(var_297, var_300);
        var_302 = wp::mat_t<3, 3, wp::float16>(var_265, var_269, var_273, var_277, var_283, var_287, var_291, var_295, var_301);
        // R = R * term * dtype_scalar(0.5)                                                   <L 542>
        var_303 = wp::mul(var_255, var_302);
        var_305 = wp::float16(var_304);
        var_306 = wp::mul(var_303, var_305);
        wp::assign(var_255, var_306);
        goto start_for_1;
    end_for_1:;
    // det = wp.determinant(R)                                                                <L 544>
    var_307 = wp::determinant(var_255);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 545>
    var_309 = wp::float16(var_308);
    var_310 = (var_307 < var_309);
    var_312 = wp::float16(var_311);
    var_314 = wp::float16(var_313);
    var_315 = wp::where(var_310, var_312, var_314);
    // R = dtype_mat(                                                                         <L 547>
    // R[0, 0], R[0, 1], R[0, 2] * sign_factor,                                               <L 548>
    var_318 = wp::extract(var_255, var_316, var_317);
    var_321 = wp::extract(var_255, var_319, var_320);
    var_324 = wp::extract(var_255, var_322, var_323);
    var_325 = wp::mul(var_324, var_315);
    // R[1, 0], R[1, 1], R[1, 2] * sign_factor,                                               <L 549>
    var_328 = wp::extract(var_255, var_326, var_327);
    var_331 = wp::extract(var_255, var_329, var_330);
    var_334 = wp::extract(var_255, var_332, var_333);
    var_335 = wp::mul(var_334, var_315);
    // R[2, 0], R[2, 1], R[2, 2] * sign_factor,                                               <L 550>
    var_338 = wp::extract(var_255, var_336, var_337);
    var_341 = wp::extract(var_255, var_339, var_340);
    var_344 = wp::extract(var_255, var_342, var_343);
    var_345 = wp::mul(var_344, var_315);
    var_346 = wp::mat_t<3, 3, wp::float16>(var_318, var_321, var_325, var_328, var_331, var_335, var_338, var_341, var_345);
    // out_rotations[tid] = R                                                                 <L 553>
    wp::array_store(var_out_rotations, var_0, var_346);
}



template <bool wp_linear_contiguous>
static void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 wp_contiguous_args;
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float16>* var_1;
    wp::mat_t<3, 3, wp::float16> var_2;
    wp::mat_t<3, 3, wp::float16> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float16 var_6;
    wp::float16 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float16 var_10;
    wp::float16 var_11;
    wp::float16 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float16 var_15;
    wp::float16 var_16;
    wp::float16 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float16 var_20;
    wp::float16 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float16 var_24;
    wp::float16 var_25;
    wp::float16 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float16 var_29;
    wp::float16 var_30;
    wp::float16 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float16 var_34;
    wp::float16 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float16 var_38;
    wp::float16 var_39;
    wp::float16 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float16 var_43;
    wp::float16 var_44;
    wp::float16 var_45;
    wp::float16 var_46;
    wp::float16 var_47;
    const wp::float32 var_48 = 1e-08;
    wp::float16 var_49;
    wp::float16 var_50;
    wp::float16 var_51;
    wp::float16 var_52;
    wp::float16 var_53;
    wp::float16 var_54;
    wp::float16 var_55;
    const wp::float32 var_56 = 1e-06;
    wp::float16 var_57;
    wp::float16 var_58;
    const wp::float32 var_59 = 1e-06;
    wp::float16 var_60;
    wp::float16 var_61;
    const wp::float32 var_62 = 0.0;
    wp::float16 var_63;
    const wp::float32 var_64 = 1.0;
    wp::float16 var_65;
    wp::float16 var_66;
    const wp::float32 var_67 = 0.05;
    wp::float16 var_68;
    wp::float16 var_69;
    wp::float16 var_70;
    const wp::int32 var_71 = 0;
    const wp::int32 var_72 = 0;
    wp::float16 var_73;
    wp::float16 var_74;
    const wp::int32 var_75 = 0;
    const wp::int32 var_76 = 1;
    wp::float16 var_77;
    const wp::int32 var_78 = 0;
    const wp::int32 var_79 = 2;
    wp::float16 var_80;
    const wp::int32 var_81 = 1;
    const wp::int32 var_82 = 0;
    wp::float16 var_83;
    const wp::int32 var_84 = 1;
    const wp::int32 var_85 = 1;
    wp::float16 var_86;
    wp::float16 var_87;
    const wp::int32 var_88 = 1;
    const wp::int32 var_89 = 2;
    wp::float16 var_90;
    const wp::int32 var_91 = 2;
    const wp::int32 var_92 = 0;
    wp::float16 var_93;
    const wp::int32 var_94 = 2;
    const wp::int32 var_95 = 1;
    wp::float16 var_96;
    const wp::int32 var_97 = 2;
    const wp::int32 var_98 = 2;
    wp::float16 var_99;
    wp::float16 var_100;
    wp::mat_t<3, 3, wp::float16> var_101;
    const wp::int32 var_102 = 0;
    const wp::int32 var_103 = 0;
    wp::float16 var_104;
    wp::float32 var_105;
    const wp::int32 var_106 = 0;
    const wp::int32 var_107 = 1;
    wp::float16 var_108;
    wp::float32 var_109;
    const wp::int32 var_110 = 0;
    const wp::int32 var_111 = 2;
    wp::float16 var_112;
    wp::float32 var_113;
    const wp::int32 var_114 = 1;
    const wp::int32 var_115 = 0;
    wp::float16 var_116;
    wp::float32 var_117;
    const wp::int32 var_118 = 1;
    const wp::int32 var_119 = 1;
    wp::float16 var_120;
    wp::float32 var_121;
    const wp::int32 var_122 = 1;
    const wp::int32 var_123 = 2;
    wp::float16 var_124;
    wp::float32 var_125;
    const wp::int32 var_126 = 2;
    const wp::int32 var_127 = 0;
    wp::float16 var_128;
    wp::float32 var_129;
    const wp::int32 var_130 = 2;
    const wp::int32 var_131 = 1;
    wp::float16 var_132;
    wp::float32 var_133;
    const wp::int32 var_134 = 2;
    const wp::int32 var_135 = 2;
    wp::float16 var_136;
    wp::float32 var_137;
    wp::mat_t<3, 3, wp::float32> var_138;
    wp::float32 var_139;
    const wp::float32 var_140 = 0.0;
    wp::float32 var_141;
    bool var_142;
    wp::mat_t<3, 3, wp::float32> var_143;
    wp::vec_t<3, wp::float32> var_144;
    wp::mat_t<3, 3, wp::float32> var_145;
    const wp::float32 var_146 = 1.0;
    wp::float32 var_147;
    const wp::float32 var_148 = 0.0;
    wp::float32 var_149;
    const wp::float32 var_150 = 0.0;
    wp::float32 var_151;
    const wp::float32 var_152 = 0.0;
    wp::float32 var_153;
    const wp::float32 var_154 = 1.0;
    wp::float32 var_155;
    const wp::float32 var_156 = 0.0;
    wp::float32 var_157;
    const wp::float32 var_158 = 0.0;
    wp::float32 var_159;
    const wp::float32 var_160 = 0.0;
    wp::float32 var_161;
    const wp::float32 var_162 = -1.0;
    wp::float32 var_163;
    wp::mat_t<3, 3, wp::float32> var_164;
    wp::mat_t<3, 3, wp::float32> var_165;
    wp::mat_t<3, 3, wp::float32> var_166;
    wp::mat_t<3, 3, wp::float32> var_167;
    const wp::int32 var_168 = 0;
    const wp::int32 var_169 = 0;
    wp::float32 var_170;
    wp::float16 var_171;
    const wp::int32 var_172 = 0;
    const wp::int32 var_173 = 1;
    wp::float32 var_174;
    wp::float16 var_175;
    const wp::int32 var_176 = 0;
    const wp::int32 var_177 = 2;
    wp::float32 var_178;
    wp::float16 var_179;
    const wp::int32 var_180 = 1;
    const wp::int32 var_181 = 0;
    wp::float32 var_182;
    wp::float16 var_183;
    const wp::int32 var_184 = 1;
    const wp::int32 var_185 = 1;
    wp::float32 var_186;
    wp::float16 var_187;
    const wp::int32 var_188 = 1;
    const wp::int32 var_189 = 2;
    wp::float32 var_190;
    wp::float16 var_191;
    const wp::int32 var_192 = 2;
    const wp::int32 var_193 = 0;
    wp::float32 var_194;
    wp::float16 var_195;
    const wp::int32 var_196 = 2;
    const wp::int32 var_197 = 1;
    wp::float32 var_198;
    wp::float16 var_199;
    const wp::int32 var_200 = 2;
    const wp::int32 var_201 = 2;
    wp::float32 var_202;
    wp::float16 var_203;
    wp::mat_t<3, 3, wp::float16> var_204;
    const wp::int32 var_205 = 0;
    const wp::int32 var_206 = 0;
    wp::float16 var_207;
    wp::float16 var_208;
    const wp::int32 var_209 = 0;
    const wp::int32 var_210 = 1;
    wp::float16 var_211;
    wp::float16 var_212;
    wp::float16 var_213;
    const wp::int32 var_214 = 0;
    const wp::int32 var_215 = 2;
    wp::float16 var_216;
    wp::float16 var_217;
    wp::float16 var_218;
    const wp::int32 var_219 = 1;
    const wp::int32 var_220 = 0;
    wp::float16 var_221;
    wp::float16 var_222;
    const wp::int32 var_223 = 1;
    const wp::int32 var_224 = 1;
    wp::float16 var_225;
    wp::float16 var_226;
    wp::float16 var_227;
    const wp::int32 var_228 = 1;
    const wp::int32 var_229 = 2;
    wp::float16 var_230;
    wp::float16 var_231;
    wp::float16 var_232;
    const wp::int32 var_233 = 2;
    const wp::int32 var_234 = 0;
    wp::float16 var_235;
    wp::float16 var_236;
    const wp::int32 var_237 = 2;
    const wp::int32 var_238 = 1;
    wp::float16 var_239;
    wp::float16 var_240;
    wp::float16 var_241;
    const wp::int32 var_242 = 2;
    const wp::int32 var_243 = 2;
    wp::float16 var_244;
    wp::float16 var_245;
    wp::float16 var_246;
    wp::float16 var_247;
    wp::float16 var_248;
    const wp::float32 var_249 = 1e-08;
    wp::float16 var_250;
    wp::float16 var_251;
    const wp::float32 var_252 = 1.0;
    wp::float16 var_253;
    wp::float16 var_254;
    wp::mat_t<3, 3, wp::float16> var_255;
    wp::int32 var_256;
    wp::int32 var_257;
    wp::mat_t<3, 3, wp::float16> var_258;
    wp::mat_t<3, 3, wp::float16> var_259;
    const wp::float32 var_260 = 3.0;
    wp::float16 var_261;
    const wp::int32 var_262 = 0;
    const wp::int32 var_263 = 0;
    wp::float16 var_264;
    wp::float16 var_265;
    const wp::int32 var_266 = 0;
    const wp::int32 var_267 = 1;
    wp::float16 var_268;
    wp::float16 var_269;
    const wp::int32 var_270 = 0;
    const wp::int32 var_271 = 2;
    wp::float16 var_272;
    wp::float16 var_273;
    const wp::int32 var_274 = 1;
    const wp::int32 var_275 = 0;
    wp::float16 var_276;
    wp::float16 var_277;
    const wp::float32 var_278 = 3.0;
    wp::float16 var_279;
    const wp::int32 var_280 = 1;
    const wp::int32 var_281 = 1;
    wp::float16 var_282;
    wp::float16 var_283;
    const wp::int32 var_284 = 1;
    const wp::int32 var_285 = 2;
    wp::float16 var_286;
    wp::float16 var_287;
    const wp::int32 var_288 = 2;
    const wp::int32 var_289 = 0;
    wp::float16 var_290;
    wp::float16 var_291;
    const wp::int32 var_292 = 2;
    const wp::int32 var_293 = 1;
    wp::float16 var_294;
    wp::float16 var_295;
    const wp::float32 var_296 = 3.0;
    wp::float16 var_297;
    const wp::int32 var_298 = 2;
    const wp::int32 var_299 = 2;
    wp::float16 var_300;
    wp::float16 var_301;
    wp::mat_t<3, 3, wp::float16> var_302;
    wp::mat_t<3, 3, wp::float16> var_303;
    const wp::float32 var_304 = 0.5;
    wp::float16 var_305;
    wp::mat_t<3, 3, wp::float16> var_306;
    wp::float16 var_307;
    const wp::float32 var_308 = 0.0;
    wp::float16 var_309;
    bool var_310;
    const wp::float32 var_311 = -1.0;
    wp::float16 var_312;
    const wp::float32 var_313 = 1.0;
    wp::float16 var_314;
    wp::float16 var_315;
    const wp::int32 var_316 = 0;
    const wp::int32 var_317 = 0;
    wp::float16 var_318;
    const wp::int32 var_319 = 0;
    const wp::int32 var_320 = 1;
    wp::float16 var_321;
    const wp::int32 var_322 = 0;
    const wp::int32 var_323 = 2;
    wp::float16 var_324;
    wp::float16 var_325;
    const wp::int32 var_326 = 1;
    const wp::int32 var_327 = 0;
    wp::float16 var_328;
    const wp::int32 var_329 = 1;
    const wp::int32 var_330 = 1;
    wp::float16 var_331;
    const wp::int32 var_332 = 1;
    const wp::int32 var_333 = 2;
    wp::float16 var_334;
    wp::float16 var_335;
    const wp::int32 var_336 = 2;
    const wp::int32 var_337 = 0;
    wp::float16 var_338;
    const wp::int32 var_339 = 2;
    const wp::int32 var_340 = 1;
    wp::float16 var_341;
    const wp::int32 var_342 = 2;
    const wp::int32 var_343 = 2;
    wp::float16 var_344;
    wp::float16 var_345;
    wp::mat_t<3, 3, wp::float16> var_346;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::mat_t<3, 3, wp::float16> adj_1 = {};
    wp::mat_t<3, 3, wp::float16> adj_2 = {};
    wp::mat_t<3, 3, wp::float16> adj_3 = {};
    wp::int32 adj_4 = {};
    wp::int32 adj_5 = {};
    wp::float16 adj_6 = {};
    wp::float16 adj_7 = {};
    wp::int32 adj_8 = {};
    wp::int32 adj_9 = {};
    wp::float16 adj_10 = {};
    wp::float16 adj_11 = {};
    wp::float16 adj_12 = {};
    wp::int32 adj_13 = {};
    wp::int32 adj_14 = {};
    wp::float16 adj_15 = {};
    wp::float16 adj_16 = {};
    wp::float16 adj_17 = {};
    wp::int32 adj_18 = {};
    wp::int32 adj_19 = {};
    wp::float16 adj_20 = {};
    wp::float16 adj_21 = {};
    wp::int32 adj_22 = {};
    wp::int32 adj_23 = {};
    wp::float16 adj_24 = {};
    wp::float16 adj_25 = {};
    wp::float16 adj_26 = {};
    wp::int32 adj_27 = {};
    wp::int32 adj_28 = {};
    wp::float16 adj_29 = {};
    wp::float16 adj_30 = {};
    wp::float16 adj_31 = {};
    wp::int32 adj_32 = {};
    wp::int32 adj_33 = {};
    wp::float16 adj_34 = {};
    wp::float16 adj_35 = {};
    wp::int32 adj_36 = {};
    wp::int32 adj_37 = {};
    wp::float16 adj_38 = {};
    wp::float16 adj_39 = {};
    wp::float16 adj_40 = {};
    wp::int32 adj_41 = {};
    wp::int32 adj_42 = {};
    wp::float16 adj_43 = {};
    wp::float16 adj_44 = {};
    wp::float16 adj_45 = {};
    wp::float16 adj_46 = {};
    wp::float16 adj_47 = {};
    wp::float32 adj_48 = {};
    wp::float16 adj_49 = {};
    wp::float16 adj_50 = {};
    wp::float16 adj_51 = {};
    wp::float16 adj_52 = {};
    wp::float16 adj_53 = {};
    wp::float16 adj_54 = {};
    wp::float16 adj_55 = {};
    wp::float32 adj_56 = {};
    wp::float16 adj_57 = {};
    wp::float16 adj_58 = {};
    wp::float32 adj_59 = {};
    wp::float16 adj_60 = {};
    wp::float16 adj_61 = {};
    wp::float32 adj_62 = {};
    wp::float16 adj_63 = {};
    wp::float32 adj_64 = {};
    wp::float16 adj_65 = {};
    wp::float16 adj_66 = {};
    wp::float32 adj_67 = {};
    wp::float16 adj_68 = {};
    wp::float16 adj_69 = {};
    wp::float16 adj_70 = {};
    wp::int32 adj_71 = {};
    wp::int32 adj_72 = {};
    wp::float16 adj_73 = {};
    wp::float16 adj_74 = {};
    wp::int32 adj_75 = {};
    wp::int32 adj_76 = {};
    wp::float16 adj_77 = {};
    wp::int32 adj_78 = {};
    wp::int32 adj_79 = {};
    wp::float16 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::int32 adj_82 = {};
    wp::float16 adj_83 = {};
    wp::int32 adj_84 = {};
    wp::int32 adj_85 = {};
    wp::float16 adj_86 = {};
    wp::float16 adj_87 = {};
    wp::int32 adj_88 = {};
    wp::int32 adj_89 = {};
    wp::float16 adj_90 = {};
    wp::int32 adj_91 = {};
    wp::int32 adj_92 = {};
    wp::float16 adj_93 = {};
    wp::int32 adj_94 = {};
    wp::int32 adj_95 = {};
    wp::float16 adj_96 = {};
    wp::int32 adj_97 = {};
    wp::int32 adj_98 = {};
    wp::float16 adj_99 = {};
    wp::float16 adj_100 = {};
    wp::mat_t<3, 3, wp::float16> adj_101 = {};
    wp::int32 adj_102 = {};
    wp::int32 adj_103 = {};
    wp::float16 adj_104 = {};
    wp::float32 adj_105 = {};
    wp::int32 adj_106 = {};
    wp::int32 adj_107 = {};
    wp::float16 adj_108 = {};
    wp::float32 adj_109 = {};
    wp::int32 adj_110 = {};
    wp::int32 adj_111 = {};
    wp::float16 adj_112 = {};
    wp::float32 adj_113 = {};
    wp::int32 adj_114 = {};
    wp::int32 adj_115 = {};
    wp::float16 adj_116 = {};
    wp::float32 adj_117 = {};
    wp::int32 adj_118 = {};
    wp::int32 adj_119 = {};
    wp::float16 adj_120 = {};
    wp::float32 adj_121 = {};
    wp::int32 adj_122 = {};
    wp::int32 adj_123 = {};
    wp::float16 adj_124 = {};
    wp::float32 adj_125 = {};
    wp::int32 adj_126 = {};
    wp::int32 adj_127 = {};
    wp::float16 adj_128 = {};
    wp::float32 adj_129 = {};
    wp::int32 adj_130 = {};
    wp::int32 adj_131 = {};
    wp::float16 adj_132 = {};
    wp::float32 adj_133 = {};
    wp::int32 adj_134 = {};
    wp::int32 adj_135 = {};
    wp::float16 adj_136 = {};
    wp::float32 adj_137 = {};
    wp::mat_t<3, 3, wp::float32> adj_138 = {};
    wp::float32 adj_139 = {};
    wp::float32 adj_140 = {};
    wp::float32 adj_141 = {};
    bool adj_142 = {};
    wp::mat_t<3, 3, wp::float32> adj_143 = {};
    wp::vec_t<3, wp::float32> adj_144 = {};
    wp::mat_t<3, 3, wp::float32> adj_145 = {};
    wp::float32 adj_146 = {};
    wp::float32 adj_147 = {};
    wp::float32 adj_148 = {};
    wp::float32 adj_149 = {};
    wp::float32 adj_150 = {};
    wp::float32 adj_151 = {};
    wp::float32 adj_152 = {};
    wp::float32 adj_153 = {};
    wp::float32 adj_154 = {};
    wp::float32 adj_155 = {};
    wp::float32 adj_156 = {};
    wp::float32 adj_157 = {};
    wp::float32 adj_158 = {};
    wp::float32 adj_159 = {};
    wp::float32 adj_160 = {};
    wp::float32 adj_161 = {};
    wp::float32 adj_162 = {};
    wp::float32 adj_163 = {};
    wp::mat_t<3, 3, wp::float32> adj_164 = {};
    wp::mat_t<3, 3, wp::float32> adj_165 = {};
    wp::mat_t<3, 3, wp::float32> adj_166 = {};
    wp::mat_t<3, 3, wp::float32> adj_167 = {};
    wp::int32 adj_168 = {};
    wp::int32 adj_169 = {};
    wp::float32 adj_170 = {};
    wp::float16 adj_171 = {};
    wp::int32 adj_172 = {};
    wp::int32 adj_173 = {};
    wp::float32 adj_174 = {};
    wp::float16 adj_175 = {};
    wp::int32 adj_176 = {};
    wp::int32 adj_177 = {};
    wp::float32 adj_178 = {};
    wp::float16 adj_179 = {};
    wp::int32 adj_180 = {};
    wp::int32 adj_181 = {};
    wp::float32 adj_182 = {};
    wp::float16 adj_183 = {};
    wp::int32 adj_184 = {};
    wp::int32 adj_185 = {};
    wp::float32 adj_186 = {};
    wp::float16 adj_187 = {};
    wp::int32 adj_188 = {};
    wp::int32 adj_189 = {};
    wp::float32 adj_190 = {};
    wp::float16 adj_191 = {};
    wp::int32 adj_192 = {};
    wp::int32 adj_193 = {};
    wp::float32 adj_194 = {};
    wp::float16 adj_195 = {};
    wp::int32 adj_196 = {};
    wp::int32 adj_197 = {};
    wp::float32 adj_198 = {};
    wp::float16 adj_199 = {};
    wp::int32 adj_200 = {};
    wp::int32 adj_201 = {};
    wp::float32 adj_202 = {};
    wp::float16 adj_203 = {};
    wp::mat_t<3, 3, wp::float16> adj_204 = {};
    wp::int32 adj_205 = {};
    wp::int32 adj_206 = {};
    wp::float16 adj_207 = {};
    wp::float16 adj_208 = {};
    wp::int32 adj_209 = {};
    wp::int32 adj_210 = {};
    wp::float16 adj_211 = {};
    wp::float16 adj_212 = {};
    wp::float16 adj_213 = {};
    wp::int32 adj_214 = {};
    wp::int32 adj_215 = {};
    wp::float16 adj_216 = {};
    wp::float16 adj_217 = {};
    wp::float16 adj_218 = {};
    wp::int32 adj_219 = {};
    wp::int32 adj_220 = {};
    wp::float16 adj_221 = {};
    wp::float16 adj_222 = {};
    wp::int32 adj_223 = {};
    wp::int32 adj_224 = {};
    wp::float16 adj_225 = {};
    wp::float16 adj_226 = {};
    wp::float16 adj_227 = {};
    wp::int32 adj_228 = {};
    wp::int32 adj_229 = {};
    wp::float16 adj_230 = {};
    wp::float16 adj_231 = {};
    wp::float16 adj_232 = {};
    wp::int32 adj_233 = {};
    wp::int32 adj_234 = {};
    wp::float16 adj_235 = {};
    wp::float16 adj_236 = {};
    wp::int32 adj_237 = {};
    wp::int32 adj_238 = {};
    wp::float16 adj_239 = {};
    wp::float16 adj_240 = {};
    wp::float16 adj_241 = {};
    wp::int32 adj_242 = {};
    wp::int32 adj_243 = {};
    wp::float16 adj_244 = {};
    wp::float16 adj_245 = {};
    wp::float16 adj_246 = {};
    wp::float16 adj_247 = {};
    wp::float16 adj_248 = {};
    wp::float32 adj_249 = {};
    wp::float16 adj_250 = {};
    wp::float16 adj_251 = {};
    wp::float32 adj_252 = {};
    wp::float16 adj_253 = {};
    wp::float16 adj_254 = {};
    wp::mat_t<3, 3, wp::float16> adj_255 = {};
    wp::int32 adj_256 = {};
    wp::int32 adj_257 = {};
    wp::mat_t<3, 3, wp::float16> adj_258 = {};
    wp::mat_t<3, 3, wp::float16> adj_259 = {};
    wp::float32 adj_260 = {};
    wp::float16 adj_261 = {};
    wp::int32 adj_262 = {};
    wp::int32 adj_263 = {};
    wp::float16 adj_264 = {};
    wp::float16 adj_265 = {};
    wp::int32 adj_266 = {};
    wp::int32 adj_267 = {};
    wp::float16 adj_268 = {};
    wp::float16 adj_269 = {};
    wp::int32 adj_270 = {};
    wp::int32 adj_271 = {};
    wp::float16 adj_272 = {};
    wp::float16 adj_273 = {};
    wp::int32 adj_274 = {};
    wp::int32 adj_275 = {};
    wp::float16 adj_276 = {};
    wp::float16 adj_277 = {};
    wp::float32 adj_278 = {};
    wp::float16 adj_279 = {};
    wp::int32 adj_280 = {};
    wp::int32 adj_281 = {};
    wp::float16 adj_282 = {};
    wp::float16 adj_283 = {};
    wp::int32 adj_284 = {};
    wp::int32 adj_285 = {};
    wp::float16 adj_286 = {};
    wp::float16 adj_287 = {};
    wp::int32 adj_288 = {};
    wp::int32 adj_289 = {};
    wp::float16 adj_290 = {};
    wp::float16 adj_291 = {};
    wp::int32 adj_292 = {};
    wp::int32 adj_293 = {};
    wp::float16 adj_294 = {};
    wp::float16 adj_295 = {};
    wp::float32 adj_296 = {};
    wp::float16 adj_297 = {};
    wp::int32 adj_298 = {};
    wp::int32 adj_299 = {};
    wp::float16 adj_300 = {};
    wp::float16 adj_301 = {};
    wp::mat_t<3, 3, wp::float16> adj_302 = {};
    wp::mat_t<3, 3, wp::float16> adj_303 = {};
    wp::float32 adj_304 = {};
    wp::float16 adj_305 = {};
    wp::mat_t<3, 3, wp::float16> adj_306 = {};
    wp::float16 adj_307 = {};
    wp::float32 adj_308 = {};
    wp::float16 adj_309 = {};
    bool adj_310 = {};
    wp::float32 adj_311 = {};
    wp::float16 adj_312 = {};
    wp::float32 adj_313 = {};
    wp::float16 adj_314 = {};
    wp::float16 adj_315 = {};
    wp::int32 adj_316 = {};
    wp::int32 adj_317 = {};
    wp::float16 adj_318 = {};
    wp::int32 adj_319 = {};
    wp::int32 adj_320 = {};
    wp::float16 adj_321 = {};
    wp::int32 adj_322 = {};
    wp::int32 adj_323 = {};
    wp::float16 adj_324 = {};
    wp::float16 adj_325 = {};
    wp::int32 adj_326 = {};
    wp::int32 adj_327 = {};
    wp::float16 adj_328 = {};
    wp::int32 adj_329 = {};
    wp::int32 adj_330 = {};
    wp::float16 adj_331 = {};
    wp::int32 adj_332 = {};
    wp::int32 adj_333 = {};
    wp::float16 adj_334 = {};
    wp::float16 adj_335 = {};
    wp::int32 adj_336 = {};
    wp::int32 adj_337 = {};
    wp::float16 adj_338 = {};
    wp::int32 adj_339 = {};
    wp::int32 adj_340 = {};
    wp::float16 adj_341 = {};
    wp::int32 adj_342 = {};
    wp::int32 adj_343 = {};
    wp::float16 adj_344 = {};
    wp::float16 adj_345 = {};
    wp::mat_t<3, 3, wp::float16> adj_346 = {};
    //---------
    // forward
    // def compute_rotations_auto(                                                            <L 463>
    // tid = wp.tid()                                                                         <L 467>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 468>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 470>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 471>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 472>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // prior_scale = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 473>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    var_49 = wp::float16(var_48);
    var_50 = wp::max(var_47, var_49);
    // volume_score = wp.abs(wp.determinant(H)) / (prior_scale * prior_scale * prior_scale)       <L 474>
    var_51 = wp::determinant(var_2);
    var_52 = wp::abs(var_51);
    var_53 = wp::mul(var_50, var_50);
    var_54 = wp::mul(var_53, var_50);
    var_55 = wp::div(var_52, var_54);
    // rank_weight = wp.clamp(                                                                <L 475>
    // (dtype_scalar(1.0e-6) - volume_score) / dtype_scalar(1.0e-6),                          <L 476>
    var_57 = wp::float16(var_56);
    var_58 = wp::sub(var_57, var_55);
    var_60 = wp::float16(var_59);
    var_61 = wp::div(var_58, var_60);
    // dtype_scalar(0.0),                                                                     <L 477>
    var_63 = wp::float16(var_62);
    // dtype_scalar(1.0),                                                                     <L 478>
    var_65 = wp::float16(var_64);
    var_66 = wp::clamp(var_61, var_63, var_65);
    // prior = dtype_scalar(0.05) * rank_weight * prior_scale                                 <L 480>
    var_68 = wp::float16(var_67);
    var_69 = wp::mul(var_68, var_66);
    var_70 = wp::mul(var_69, var_50);
    // H = dtype_mat(                                                                         <L 486>
    // H[0, 0] + prior, H[0, 1], H[0, 2],                                                     <L 487>
    var_73 = wp::extract(var_2, var_71, var_72);
    var_74 = wp::add(var_73, var_70);
    var_77 = wp::extract(var_2, var_75, var_76);
    var_80 = wp::extract(var_2, var_78, var_79);
    // H[1, 0], H[1, 1] + prior, H[1, 2],                                                     <L 488>
    var_83 = wp::extract(var_2, var_81, var_82);
    var_86 = wp::extract(var_2, var_84, var_85);
    var_87 = wp::add(var_86, var_70);
    var_90 = wp::extract(var_2, var_88, var_89);
    // H[2, 0], H[2, 1], H[2, 2] + prior,                                                     <L 489>
    var_93 = wp::extract(var_2, var_91, var_92);
    var_96 = wp::extract(var_2, var_94, var_95);
    var_99 = wp::extract(var_2, var_97, var_98);
    var_100 = wp::add(var_99, var_70);
    var_101 = wp::mat_t<3, 3, wp::float16>(var_74, var_77, var_80, var_83, var_87, var_90, var_93, var_96, var_100);
    // H_svd = svd_mat(                                                                       <L 499>
    // svd_scalar(H[0, 0]), svd_scalar(H[0, 1]), svd_scalar(H[0, 2]),                         <L 500>
    var_104 = wp::extract(var_101, var_102, var_103);
    var_105 = wp::float32(var_104);
    var_108 = wp::extract(var_101, var_106, var_107);
    var_109 = wp::float32(var_108);
    var_112 = wp::extract(var_101, var_110, var_111);
    var_113 = wp::float32(var_112);
    // svd_scalar(H[1, 0]), svd_scalar(H[1, 1]), svd_scalar(H[1, 2]),                         <L 501>
    var_116 = wp::extract(var_101, var_114, var_115);
    var_117 = wp::float32(var_116);
    var_120 = wp::extract(var_101, var_118, var_119);
    var_121 = wp::float32(var_120);
    var_124 = wp::extract(var_101, var_122, var_123);
    var_125 = wp::float32(var_124);
    // svd_scalar(H[2, 0]), svd_scalar(H[2, 1]), svd_scalar(H[2, 2]),                         <L 502>
    var_128 = wp::extract(var_101, var_126, var_127);
    var_129 = wp::float32(var_128);
    var_132 = wp::extract(var_101, var_130, var_131);
    var_133 = wp::float32(var_132);
    var_136 = wp::extract(var_101, var_134, var_135);
    var_137 = wp::float32(var_136);
    var_138 = wp::mat_t<3, 3, wp::float32>(var_105, var_109, var_113, var_117, var_121, var_125, var_129, var_133, var_137);
    // if wp.determinant(H_svd) < svd_scalar(0.0):                                            <L 505>
    var_139 = wp::determinant(var_138);
    var_141 = wp::float32(var_140);
    var_142 = (var_139 < var_141);
    if (var_142) {
        // U = svd_mat()                                                                      <L 506>
        var_143 = wp::mat_t<3, 3, wp::float32>();
        // S = svd_vec()                                                                      <L 507>
        var_144 = wp::vec_t<3, wp::float32>();
        // V = svd_mat()                                                                      <L 508>
        var_145 = wp::mat_t<3, 3, wp::float32>();
        // wp.svd3(H_svd, U, S, V)                                                            <L 509>
        wp::svd3(var_138, var_143, var_144, var_145);
        // correction = svd_mat(                                                              <L 511>
        // svd_scalar(1.0), svd_scalar(0.0), svd_scalar(0.0),                                 <L 512>
        var_147 = wp::float32(var_146);
        var_149 = wp::float32(var_148);
        var_151 = wp::float32(var_150);
        // svd_scalar(0.0), svd_scalar(1.0), svd_scalar(0.0),                                 <L 513>
        var_153 = wp::float32(var_152);
        var_155 = wp::float32(var_154);
        var_157 = wp::float32(var_156);
        // svd_scalar(0.0), svd_scalar(0.0), svd_scalar(-1.0),                                <L 514>
        var_159 = wp::float32(var_158);
        var_161 = wp::float32(var_160);
        var_163 = wp::float32(var_162);
        var_164 = wp::mat_t<3, 3, wp::float32>(var_147, var_149, var_151, var_153, var_155, var_157, var_159, var_161, var_163);
        // R_svd = U * correction * wp.transpose(V)                                           <L 517>
        var_165 = wp::mul(var_143, var_164);
        var_166 = wp::transpose(var_145);
        var_167 = wp::mul(var_165, var_166);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        // dtype_scalar(R_svd[0, 0]), dtype_scalar(R_svd[0, 1]), dtype_scalar(R_svd[0, 2]),       <L 520>
        var_170 = wp::extract(var_167, var_168, var_169);
        var_171 = wp::float16(var_170);
        var_174 = wp::extract(var_167, var_172, var_173);
        var_175 = wp::float16(var_174);
        var_178 = wp::extract(var_167, var_176, var_177);
        var_179 = wp::float16(var_178);
        // dtype_scalar(R_svd[1, 0]), dtype_scalar(R_svd[1, 1]), dtype_scalar(R_svd[1, 2]),       <L 521>
        var_182 = wp::extract(var_167, var_180, var_181);
        var_183 = wp::float16(var_182);
        var_186 = wp::extract(var_167, var_184, var_185);
        var_187 = wp::float16(var_186);
        var_190 = wp::extract(var_167, var_188, var_189);
        var_191 = wp::float16(var_190);
        // dtype_scalar(R_svd[2, 0]), dtype_scalar(R_svd[2, 1]), dtype_scalar(R_svd[2, 2]),       <L 522>
        var_194 = wp::extract(var_167, var_192, var_193);
        var_195 = wp::float16(var_194);
        var_198 = wp::extract(var_167, var_196, var_197);
        var_199 = wp::float16(var_198);
        var_202 = wp::extract(var_167, var_200, var_201);
        var_203 = wp::float16(var_202);
        var_204 = wp::mat_t<3, 3, wp::float16>(var_171, var_175, var_179, var_183, var_187, var_191, var_195, var_199, var_203);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        // wp::array_store(var_out_rotations, var_0, var_204);
        // return                                                                             <L 525>
        goto label0;
    }
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 527>
    var_207 = wp::extract(var_101, var_205, var_206);
    var_208 = wp::abs(var_207);
    var_211 = wp::extract(var_101, var_209, var_210);
    var_212 = wp::abs(var_211);
    var_213 = wp::add(var_208, var_212);
    var_216 = wp::extract(var_101, var_214, var_215);
    var_217 = wp::abs(var_216);
    var_218 = wp::add(var_213, var_217);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 528>
    var_221 = wp::extract(var_101, var_219, var_220);
    var_222 = wp::abs(var_221);
    var_225 = wp::extract(var_101, var_223, var_224);
    var_226 = wp::abs(var_225);
    var_227 = wp::add(var_222, var_226);
    var_230 = wp::extract(var_101, var_228, var_229);
    var_231 = wp::abs(var_230);
    var_232 = wp::add(var_227, var_231);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 529>
    var_235 = wp::extract(var_101, var_233, var_234);
    var_236 = wp::abs(var_235);
    var_239 = wp::extract(var_101, var_237, var_238);
    var_240 = wp::abs(var_239);
    var_241 = wp::add(var_236, var_240);
    var_244 = wp::extract(var_101, var_242, var_243);
    var_245 = wp::abs(var_244);
    var_246 = wp::add(var_241, var_245);
    // max_sum = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 530>
    var_247 = wp::max(var_232, var_246);
    var_248 = wp::max(var_218, var_247);
    var_250 = wp::float16(var_249);
    var_251 = wp::max(var_248, var_250);
    // R = H * (dtype_scalar(1.0) / max_sum)                                                  <L 531>
    var_253 = wp::float16(var_252);
    var_254 = wp::div(var_253, var_251);
    var_255 = wp::mul(var_101, var_254);
    // for _ in range(30):                                                                    <L 533>
    var_256 = 0;
    // det = wp.determinant(R)                                                                <L 544>
    var_307 = wp::determinant(var_255);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 545>
    var_309 = wp::float16(var_308);
    var_310 = (var_307 < var_309);
    var_312 = wp::float16(var_311);
    var_314 = wp::float16(var_313);
    var_315 = wp::where(var_310, var_312, var_314);
    // R = dtype_mat(                                                                         <L 547>
    // R[0, 0], R[0, 1], R[0, 2] * sign_factor,                                               <L 548>
    var_318 = wp::extract(var_255, var_316, var_317);
    var_321 = wp::extract(var_255, var_319, var_320);
    var_324 = wp::extract(var_255, var_322, var_323);
    var_325 = wp::mul(var_324, var_315);
    // R[1, 0], R[1, 1], R[1, 2] * sign_factor,                                               <L 549>
    var_328 = wp::extract(var_255, var_326, var_327);
    var_331 = wp::extract(var_255, var_329, var_330);
    var_334 = wp::extract(var_255, var_332, var_333);
    var_335 = wp::mul(var_334, var_315);
    // R[2, 0], R[2, 1], R[2, 2] * sign_factor,                                               <L 550>
    var_338 = wp::extract(var_255, var_336, var_337);
    var_341 = wp::extract(var_255, var_339, var_340);
    var_344 = wp::extract(var_255, var_342, var_343);
    var_345 = wp::mul(var_344, var_315);
    var_346 = wp::mat_t<3, 3, wp::float16>(var_318, var_321, var_325, var_328, var_331, var_335, var_338, var_341, var_345);
    // out_rotations[tid] = R                                                                 <L 553>
    // wp::array_store(var_out_rotations, var_0, var_346);
    //---------
    // reverse
    wp::adj_array_store(var_out_rotations, var_0, var_346, adj_out_rotations, adj_0, adj_346);
    // adj: out_rotations[tid] = R                                                            <L 553>
    wp::adj_mat_t(var_318, var_321, var_325, var_328, var_331, var_335, var_338, var_341, var_345, adj_318, adj_321, adj_325, adj_328, adj_331, adj_335, adj_338, adj_341, adj_345, adj_346);
    wp::adj_mul(var_344, var_315, adj_344, adj_315, adj_345);
    wp::adj_extract(var_255, var_342, var_343, adj_255, adj_342, adj_343, adj_344);
    wp::adj_extract(var_255, var_339, var_340, adj_255, adj_339, adj_340, adj_341);
    wp::adj_extract(var_255, var_336, var_337, adj_255, adj_336, adj_337, adj_338);
    // adj: R[2, 0], R[2, 1], R[2, 2] * sign_factor,                                          <L 550>
    wp::adj_mul(var_334, var_315, adj_334, adj_315, adj_335);
    wp::adj_extract(var_255, var_332, var_333, adj_255, adj_332, adj_333, adj_334);
    wp::adj_extract(var_255, var_329, var_330, adj_255, adj_329, adj_330, adj_331);
    wp::adj_extract(var_255, var_326, var_327, adj_255, adj_326, adj_327, adj_328);
    // adj: R[1, 0], R[1, 1], R[1, 2] * sign_factor,                                          <L 549>
    wp::adj_mul(var_324, var_315, adj_324, adj_315, adj_325);
    wp::adj_extract(var_255, var_322, var_323, adj_255, adj_322, adj_323, adj_324);
    wp::adj_extract(var_255, var_319, var_320, adj_255, adj_319, adj_320, adj_321);
    wp::adj_extract(var_255, var_316, var_317, adj_255, adj_316, adj_317, adj_318);
    // adj: R[0, 0], R[0, 1], R[0, 2] * sign_factor,                                          <L 548>
    // adj: R = dtype_mat(                                                                    <L 547>
    wp::adj_where(var_310, var_312, var_314, adj_310, adj_312, adj_314, adj_315);
    wp::adj_float16(var_313, adj_313, adj_314);
    wp::adj_float16(var_311, adj_311, adj_312);
    wp::adj_float16(var_308, adj_308, adj_309);
    // adj: sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))  <L 545>
    wp::adj_determinant(var_255, adj_255, adj_307);
    // adj: det = wp.determinant(R)                                                           <L 544>
    var_256 = 29;
    start_for_1:;
    	if (var_256 < 0) goto end_for_1;
    	var_257 = var_256;
    	var_256 -= 1;
    	adj_258 = {};
    	adj_259 = {};
    	adj_260 = {};
    	adj_261 = {};
    	adj_262 = {};
    	adj_263 = {};
    	adj_264 = {};
    	adj_265 = {};
    	adj_266 = {};
    	adj_267 = {};
    	adj_268 = {};
    	adj_269 = {};
    	adj_270 = {};
    	adj_271 = {};
    	adj_272 = {};
    	adj_273 = {};
    	adj_274 = {};
    	adj_275 = {};
    	adj_276 = {};
    	adj_277 = {};
    	adj_278 = {};
    	adj_279 = {};
    	adj_280 = {};
    	adj_281 = {};
    	adj_282 = {};
    	adj_283 = {};
    	adj_284 = {};
    	adj_285 = {};
    	adj_286 = {};
    	adj_287 = {};
    	adj_288 = {};
    	adj_289 = {};
    	adj_290 = {};
    	adj_291 = {};
    	adj_292 = {};
    	adj_293 = {};
    	adj_294 = {};
    	adj_295 = {};
    	adj_296 = {};
    	adj_297 = {};
    	adj_298 = {};
    	adj_299 = {};
    	adj_300 = {};
    	adj_301 = {};
    	adj_302 = {};
    	adj_303 = {};
    	adj_304 = {};
    	adj_305 = {};
    	adj_306 = {};
        // RT_R = wp.transpose(R) * R                                                         <L 534>
        var_258 = wp::transpose(var_255);
        var_259 = wp::mul(var_258, var_255);
        // term = dtype_mat(                                                                  <L 536>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 537>
        var_261 = wp::float16(var_260);
        var_264 = wp::extract(var_259, var_262, var_263);
        var_265 = wp::sub(var_261, var_264);
        var_268 = wp::extract(var_259, var_266, var_267);
        var_269 = wp::neg(var_268);
        var_272 = wp::extract(var_259, var_270, var_271);
        var_273 = wp::neg(var_272);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 538>
        var_276 = wp::extract(var_259, var_274, var_275);
        var_277 = wp::neg(var_276);
        var_279 = wp::float16(var_278);
        var_282 = wp::extract(var_259, var_280, var_281);
        var_283 = wp::sub(var_279, var_282);
        var_286 = wp::extract(var_259, var_284, var_285);
        var_287 = wp::neg(var_286);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2],                          <L 539>
        var_290 = wp::extract(var_259, var_288, var_289);
        var_291 = wp::neg(var_290);
        var_294 = wp::extract(var_259, var_292, var_293);
        var_295 = wp::neg(var_294);
        var_297 = wp::float16(var_296);
        var_300 = wp::extract(var_259, var_298, var_299);
        var_301 = wp::sub(var_297, var_300);
        var_302 = wp::mat_t<3, 3, wp::float16>(var_265, var_269, var_273, var_277, var_283, var_287, var_291, var_295, var_301);
        // R = R * term * dtype_scalar(0.5)                                                   <L 542>
        var_303 = wp::mul(var_255, var_302);
        var_305 = wp::float16(var_304);
        var_306 = wp::mul(var_303, var_305);
        wp::assign(var_255, var_306);
        wp::adj_assign(var_255, var_306, adj_255, adj_306);
        wp::adj_mul(var_303, var_305, adj_303, adj_305, adj_306);
        wp::adj_float16(var_304, adj_304, adj_305);
        wp::adj_mul(var_255, var_302, adj_255, adj_302, adj_303);
        // adj: R = R * term * dtype_scalar(0.5)                                              <L 542>
        wp::adj_mat_t(var_265, var_269, var_273, var_277, var_283, var_287, var_291, var_295, var_301, adj_265, adj_269, adj_273, adj_277, adj_283, adj_287, adj_291, adj_295, adj_301, adj_302);
        wp::adj_sub(var_297, var_300, adj_297, adj_300, adj_301);
        wp::adj_extract(var_259, var_298, var_299, adj_259, adj_298, adj_299, adj_300);
        wp::adj_float16(var_296, adj_296, adj_297);
        wp::adj_neg(var_294, adj_294, adj_295);
        wp::adj_extract(var_259, var_292, var_293, adj_259, adj_292, adj_293, adj_294);
        wp::adj_neg(var_290, adj_290, adj_291);
        wp::adj_extract(var_259, var_288, var_289, adj_259, adj_288, adj_289, adj_290);
        // adj: -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2],                     <L 539>
        wp::adj_neg(var_286, adj_286, adj_287);
        wp::adj_extract(var_259, var_284, var_285, adj_259, adj_284, adj_285, adj_286);
        wp::adj_sub(var_279, var_282, adj_279, adj_282, adj_283);
        wp::adj_extract(var_259, var_280, var_281, adj_259, adj_280, adj_281, adj_282);
        wp::adj_float16(var_278, adj_278, adj_279);
        wp::adj_neg(var_276, adj_276, adj_277);
        wp::adj_extract(var_259, var_274, var_275, adj_259, adj_274, adj_275, adj_276);
        // adj: -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                     <L 538>
        wp::adj_neg(var_272, adj_272, adj_273);
        wp::adj_extract(var_259, var_270, var_271, adj_259, adj_270, adj_271, adj_272);
        wp::adj_neg(var_268, adj_268, adj_269);
        wp::adj_extract(var_259, var_266, var_267, adj_259, adj_266, adj_267, adj_268);
        wp::adj_sub(var_261, var_264, adj_261, adj_264, adj_265);
        wp::adj_extract(var_259, var_262, var_263, adj_259, adj_262, adj_263, adj_264);
        wp::adj_float16(var_260, adj_260, adj_261);
        // adj: dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                     <L 537>
        // adj: term = dtype_mat(                                                             <L 536>
        wp::adj_mul(var_258, var_255, adj_258, adj_255, adj_259);
        wp::adj_transpose(var_255, adj_255, adj_258);
        // adj: RT_R = wp.transpose(R) * R                                                    <L 534>
    	goto start_for_1;
    end_for_1:;
    // adj: for _ in range(30):                                                               <L 533>
    wp::adj_mul(var_101, var_254, adj_101, adj_254, adj_255);
    wp::adj_div(var_253, var_251, var_254, adj_253, adj_251, adj_254);
    wp::adj_float16(var_252, adj_252, adj_253);
    // adj: R = H * (dtype_scalar(1.0) / max_sum)                                             <L 531>
    wp::adj_max(var_248, var_250, adj_248, adj_250, adj_251);
    wp::adj_float16(var_249, adj_249, adj_250);
    wp::adj_max(var_218, var_247, adj_218, adj_247, adj_248);
    wp::adj_max(var_232, var_246, adj_232, adj_246, adj_247);
    // adj: max_sum = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))  <L 530>
    wp::adj_add(var_241, var_245, adj_241, adj_245, adj_246);
    wp::adj_abs(var_244, adj_244, adj_245);
    wp::adj_extract(var_101, var_242, var_243, adj_101, adj_242, adj_243, adj_244);
    wp::adj_add(var_236, var_240, adj_236, adj_240, adj_241);
    wp::adj_abs(var_239, adj_239, adj_240);
    wp::adj_extract(var_101, var_237, var_238, adj_101, adj_237, adj_238, adj_239);
    wp::adj_abs(var_235, adj_235, adj_236);
    wp::adj_extract(var_101, var_233, var_234, adj_101, adj_233, adj_234, adj_235);
    // adj: row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                    <L 529>
    wp::adj_add(var_227, var_231, adj_227, adj_231, adj_232);
    wp::adj_abs(var_230, adj_230, adj_231);
    wp::adj_extract(var_101, var_228, var_229, adj_101, adj_228, adj_229, adj_230);
    wp::adj_add(var_222, var_226, adj_222, adj_226, adj_227);
    wp::adj_abs(var_225, adj_225, adj_226);
    wp::adj_extract(var_101, var_223, var_224, adj_101, adj_223, adj_224, adj_225);
    wp::adj_abs(var_221, adj_221, adj_222);
    wp::adj_extract(var_101, var_219, var_220, adj_101, adj_219, adj_220, adj_221);
    // adj: row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                    <L 528>
    wp::adj_add(var_213, var_217, adj_213, adj_217, adj_218);
    wp::adj_abs(var_216, adj_216, adj_217);
    wp::adj_extract(var_101, var_214, var_215, adj_101, adj_214, adj_215, adj_216);
    wp::adj_add(var_208, var_212, adj_208, adj_212, adj_213);
    wp::adj_abs(var_211, adj_211, adj_212);
    wp::adj_extract(var_101, var_209, var_210, adj_101, adj_209, adj_210, adj_211);
    wp::adj_abs(var_207, adj_207, adj_208);
    wp::adj_extract(var_101, var_205, var_206, adj_101, adj_205, adj_206, adj_207);
    // adj: row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                    <L 527>
    if (var_142) {
        label0:;
        // adj: return                                                                        <L 525>
        wp::adj_array_store(var_out_rotations, var_0, var_204, adj_out_rotations, adj_0, adj_204);
        // adj: out_rotations[tid] = dtype_mat(                                               <L 519>
        wp::adj_mat_t(var_171, var_175, var_179, var_183, var_187, var_191, var_195, var_199, var_203, adj_171, adj_175, adj_179, adj_183, adj_187, adj_191, adj_195, adj_199, adj_203, adj_204);
        wp::adj_float16(var_202, adj_202, adj_203);
        wp::adj_extract(var_167, var_200, var_201, adj_167, adj_200, adj_201, adj_202);
        wp::adj_float16(var_198, adj_198, adj_199);
        wp::adj_extract(var_167, var_196, var_197, adj_167, adj_196, adj_197, adj_198);
        wp::adj_float16(var_194, adj_194, adj_195);
        wp::adj_extract(var_167, var_192, var_193, adj_167, adj_192, adj_193, adj_194);
        // adj: dtype_scalar(R_svd[2, 0]), dtype_scalar(R_svd[2, 1]), dtype_scalar(R_svd[2, 2]),  <L 522>
        wp::adj_float16(var_190, adj_190, adj_191);
        wp::adj_extract(var_167, var_188, var_189, adj_167, adj_188, adj_189, adj_190);
        wp::adj_float16(var_186, adj_186, adj_187);
        wp::adj_extract(var_167, var_184, var_185, adj_167, adj_184, adj_185, adj_186);
        wp::adj_float16(var_182, adj_182, adj_183);
        wp::adj_extract(var_167, var_180, var_181, adj_167, adj_180, adj_181, adj_182);
        // adj: dtype_scalar(R_svd[1, 0]), dtype_scalar(R_svd[1, 1]), dtype_scalar(R_svd[1, 2]),  <L 521>
        wp::adj_float16(var_178, adj_178, adj_179);
        wp::adj_extract(var_167, var_176, var_177, adj_167, adj_176, adj_177, adj_178);
        wp::adj_float16(var_174, adj_174, adj_175);
        wp::adj_extract(var_167, var_172, var_173, adj_167, adj_172, adj_173, adj_174);
        wp::adj_float16(var_170, adj_170, adj_171);
        wp::adj_extract(var_167, var_168, var_169, adj_167, adj_168, adj_169, adj_170);
        // adj: dtype_scalar(R_svd[0, 0]), dtype_scalar(R_svd[0, 1]), dtype_scalar(R_svd[0, 2]),  <L 520>
        // adj: out_rotations[tid] = dtype_mat(                                               <L 519>
        wp::adj_mul(var_165, var_166, adj_165, adj_166, adj_167);
        wp::adj_transpose(var_145, adj_145, adj_166);
        wp::adj_mul(var_143, var_164, adj_143, adj_164, adj_165);
        // adj: R_svd = U * correction * wp.transpose(V)                                      <L 517>
        wp::adj_mat_t(var_147, var_149, var_151, var_153, var_155, var_157, var_159, var_161, var_163, adj_147, adj_149, adj_151, adj_153, adj_155, adj_157, adj_159, adj_161, adj_163, adj_164);
        wp::adj_float32(var_162, adj_162, adj_163);
        wp::adj_float32(var_160, adj_160, adj_161);
        wp::adj_float32(var_158, adj_158, adj_159);
        // adj: svd_scalar(0.0), svd_scalar(0.0), svd_scalar(-1.0),                           <L 514>
        wp::adj_float32(var_156, adj_156, adj_157);
        wp::adj_float32(var_154, adj_154, adj_155);
        wp::adj_float32(var_152, adj_152, adj_153);
        // adj: svd_scalar(0.0), svd_scalar(1.0), svd_scalar(0.0),                            <L 513>
        wp::adj_float32(var_150, adj_150, adj_151);
        wp::adj_float32(var_148, adj_148, adj_149);
        wp::adj_float32(var_146, adj_146, adj_147);
        // adj: svd_scalar(1.0), svd_scalar(0.0), svd_scalar(0.0),                            <L 512>
        // adj: correction = svd_mat(                                                         <L 511>
        wp::adj_svd3(var_138, var_143, var_144, var_145, adj_138, adj_143, adj_144, adj_145);
        // adj: wp.svd3(H_svd, U, S, V)                                                       <L 509>
        // adj: V = svd_mat()                                                                 <L 508>
        // adj: S = svd_vec()                                                                 <L 507>
        // adj: U = svd_mat()                                                                 <L 506>
    }
    wp::adj_float32(var_140, adj_140, adj_141);
    wp::adj_determinant(var_138, adj_138, adj_139);
    // adj: if wp.determinant(H_svd) < svd_scalar(0.0):                                       <L 505>
    wp::adj_mat_t(var_105, var_109, var_113, var_117, var_121, var_125, var_129, var_133, var_137, adj_105, adj_109, adj_113, adj_117, adj_121, adj_125, adj_129, adj_133, adj_137, adj_138);
    wp::adj_float32(var_136, adj_136, adj_137);
    wp::adj_extract(var_101, var_134, var_135, adj_101, adj_134, adj_135, adj_136);
    wp::adj_float32(var_132, adj_132, adj_133);
    wp::adj_extract(var_101, var_130, var_131, adj_101, adj_130, adj_131, adj_132);
    wp::adj_float32(var_128, adj_128, adj_129);
    wp::adj_extract(var_101, var_126, var_127, adj_101, adj_126, adj_127, adj_128);
    // adj: svd_scalar(H[2, 0]), svd_scalar(H[2, 1]), svd_scalar(H[2, 2]),                    <L 502>
    wp::adj_float32(var_124, adj_124, adj_125);
    wp::adj_extract(var_101, var_122, var_123, adj_101, adj_122, adj_123, adj_124);
    wp::adj_float32(var_120, adj_120, adj_121);
    wp::adj_extract(var_101, var_118, var_119, adj_101, adj_118, adj_119, adj_120);
    wp::adj_float32(var_116, adj_116, adj_117);
    wp::adj_extract(var_101, var_114, var_115, adj_101, adj_114, adj_115, adj_116);
    // adj: svd_scalar(H[1, 0]), svd_scalar(H[1, 1]), svd_scalar(H[1, 2]),                    <L 501>
    wp::adj_float32(var_112, adj_112, adj_113);
    wp::adj_extract(var_101, var_110, var_111, adj_101, adj_110, adj_111, adj_112);
    wp::adj_float32(var_108, adj_108, adj_109);
    wp::adj_extract(var_101, var_106, var_107, adj_101, adj_106, adj_107, adj_108);
    wp::adj_float32(var_104, adj_104, adj_105);
    wp::adj_extract(var_101, var_102, var_103, adj_101, adj_102, adj_103, adj_104);
    // adj: svd_scalar(H[0, 0]), svd_scalar(H[0, 1]), svd_scalar(H[0, 2]),                    <L 500>
    // adj: H_svd = svd_mat(                                                                  <L 499>
    wp::adj_mat_t(var_74, var_77, var_80, var_83, var_87, var_90, var_93, var_96, var_100, adj_74, adj_77, adj_80, adj_83, adj_87, adj_90, adj_93, adj_96, adj_100, adj_101);
    wp::adj_add(var_99, var_70, adj_99, adj_70, adj_100);
    wp::adj_extract(var_2, var_97, var_98, adj_2, adj_97, adj_98, adj_99);
    wp::adj_extract(var_2, var_94, var_95, adj_2, adj_94, adj_95, adj_96);
    wp::adj_extract(var_2, var_91, var_92, adj_2, adj_91, adj_92, adj_93);
    // adj: H[2, 0], H[2, 1], H[2, 2] + prior,                                                <L 489>
    wp::adj_extract(var_2, var_88, var_89, adj_2, adj_88, adj_89, adj_90);
    wp::adj_add(var_86, var_70, adj_86, adj_70, adj_87);
    wp::adj_extract(var_2, var_84, var_85, adj_2, adj_84, adj_85, adj_86);
    wp::adj_extract(var_2, var_81, var_82, adj_2, adj_81, adj_82, adj_83);
    // adj: H[1, 0], H[1, 1] + prior, H[1, 2],                                                <L 488>
    wp::adj_extract(var_2, var_78, var_79, adj_2, adj_78, adj_79, adj_80);
    wp::adj_extract(var_2, var_75, var_76, adj_2, adj_75, adj_76, adj_77);
    wp::adj_add(var_73, var_70, adj_73, adj_70, adj_74);
    wp::adj_extract(var_2, var_71, var_72, adj_2, adj_71, adj_72, adj_73);
    // adj: H[0, 0] + prior, H[0, 1], H[0, 2],                                                <L 487>
    // adj: H = dtype_mat(                                                                    <L 486>
    wp::adj_mul(var_69, var_50, adj_69, adj_50, adj_70);
    wp::adj_mul(var_68, var_66, adj_68, adj_66, adj_69);
    wp::adj_float16(var_67, adj_67, adj_68);
    // adj: prior = dtype_scalar(0.05) * rank_weight * prior_scale                            <L 480>
    wp::adj_clamp(var_61, var_63, var_65, adj_61, adj_63, adj_65, adj_66);
    wp::adj_float16(var_64, adj_64, adj_65);
    // adj: dtype_scalar(1.0),                                                                <L 478>
    wp::adj_float16(var_62, adj_62, adj_63);
    // adj: dtype_scalar(0.0),                                                                <L 477>
    wp::adj_div(var_58, var_60, var_61, adj_58, adj_60, adj_61);
    wp::adj_float16(var_59, adj_59, adj_60);
    wp::adj_sub(var_57, var_55, adj_57, adj_55, adj_58);
    wp::adj_float16(var_56, adj_56, adj_57);
    // adj: (dtype_scalar(1.0e-6) - volume_score) / dtype_scalar(1.0e-6),                     <L 476>
    // adj: rank_weight = wp.clamp(                                                           <L 475>
    wp::adj_div(var_52, var_54, var_55, adj_52, adj_54, adj_55);
    wp::adj_mul(var_53, var_50, adj_53, adj_50, adj_54);
    wp::adj_mul(var_50, var_50, adj_50, adj_50, adj_53);
    wp::adj_abs(var_51, adj_51, adj_52);
    wp::adj_determinant(var_2, adj_2, adj_51);
    // adj: volume_score = wp.abs(wp.determinant(H)) / (prior_scale * prior_scale * prior_scale)  <L 474>
    wp::adj_max(var_47, var_49, adj_47, adj_49, adj_50);
    wp::adj_float16(var_48, adj_48, adj_49);
    wp::adj_max(var_17, var_46, adj_17, adj_46, adj_47);
    wp::adj_max(var_31, var_45, adj_31, adj_45, adj_46);
    // adj: prior_scale = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))  <L 473>
    wp::adj_add(var_40, var_44, adj_40, adj_44, adj_45);
    wp::adj_abs(var_43, adj_43, adj_44);
    wp::adj_extract(var_2, var_41, var_42, adj_2, adj_41, adj_42, adj_43);
    wp::adj_add(var_35, var_39, adj_35, adj_39, adj_40);
    wp::adj_abs(var_38, adj_38, adj_39);
    wp::adj_extract(var_2, var_36, var_37, adj_2, adj_36, adj_37, adj_38);
    wp::adj_abs(var_34, adj_34, adj_35);
    wp::adj_extract(var_2, var_32, var_33, adj_2, adj_32, adj_33, adj_34);
    // adj: row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                    <L 472>
    wp::adj_add(var_26, var_30, adj_26, adj_30, adj_31);
    wp::adj_abs(var_29, adj_29, adj_30);
    wp::adj_extract(var_2, var_27, var_28, adj_2, adj_27, adj_28, adj_29);
    wp::adj_add(var_21, var_25, adj_21, adj_25, adj_26);
    wp::adj_abs(var_24, adj_24, adj_25);
    wp::adj_extract(var_2, var_22, var_23, adj_2, adj_22, adj_23, adj_24);
    wp::adj_abs(var_20, adj_20, adj_21);
    wp::adj_extract(var_2, var_18, var_19, adj_2, adj_18, adj_19, adj_20);
    // adj: row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                    <L 471>
    wp::adj_add(var_12, var_16, adj_12, adj_16, adj_17);
    wp::adj_abs(var_15, adj_15, adj_16);
    wp::adj_extract(var_2, var_13, var_14, adj_2, adj_13, adj_14, adj_15);
    wp::adj_add(var_7, var_11, adj_7, adj_11, adj_12);
    wp::adj_abs(var_10, adj_10, adj_11);
    wp::adj_extract(var_2, var_8, var_9, adj_2, adj_8, adj_9, adj_10);
    wp::adj_abs(var_6, adj_6, adj_7);
    wp::adj_extract(var_2, var_4, var_5, adj_2, adj_4, adj_5, adj_6);
    // adj: row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                    <L 470>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_cov_matrices, var_0, adj_cov_matrices, adj_0, adj_1);
    // adj: H = cov_matrices[tid]                                                             <L 468>
    // adj: tid = wp.tid()                                                                    <L 467>
    // adj: def compute_rotations_auto(                                                       <L 463>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_args)
{
    _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245 *_wp_adj_args)
{
    _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_1bf4e245_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 {
    wp::array_t<wp::vec_t<3, wp::float64>> tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float64>> src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.tgt_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_args.src_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float64>> var_tgt_vecs = _wp_args->tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float64>> var_src_vecs = _wp_args->src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::vec_t<3, wp::float64>* var_1;
    wp::vec_t<3, wp::float64> var_2;
    wp::vec_t<3, wp::float64> var_3;
    wp::vec_t<3, wp::float64>* var_4;
    wp::vec_t<3, wp::float64> var_5;
    wp::vec_t<3, wp::float64> var_6;
    wp::float64 var_7;
    wp::float64 var_8;
    wp::float64 var_9;
    wp::float64 var_10;
    wp::vec_t<3, wp::float64> var_11;
    wp::float64 var_12;
    wp::vec_t<3, wp::float64> var_13;
    wp::float64 var_14;
    wp::float64 var_15;
    wp::float64 var_16;
    wp::float64 var_17;
    wp::vec_t<3, wp::float64> var_18;
    wp::float64 var_19;
    wp::float64 var_20;
    wp::float64 var_21;
    bool var_22;
    wp::float64 var_23;
    wp::float64 var_24;
    wp::float64 var_25;
    wp::vec_t<3, wp::float64> var_26;
    const wp::int32 var_27 = 0;
    wp::float64 var_28;
    wp::float64 var_29;
    wp::float64 var_30;
    bool var_31;
    wp::float64 var_32;
    wp::float64 var_33;
    wp::float64 var_34;
    wp::vec_t<3, wp::float64> var_35;
    wp::vec_t<3, wp::float64> var_36;
    wp::float64 var_37;
    wp::float64 var_38;
    wp::float64 var_39;
    wp::vec_t<3, wp::float64> var_40;
    wp::vec_t<3, wp::float64> var_41;
    wp::vec_t<3, wp::float64> var_42;
    wp::float64 var_43;
    wp::vec_t<3, wp::float64> var_44;
    wp::float64 var_45;
    const wp::int32 var_46 = 0;
    wp::float64 var_47;
    wp::float64 var_48;
    const wp::int32 var_49 = 0;
    wp::float64 var_50;
    wp::float64 var_51;
    wp::float64 var_52;
    const wp::int32 var_53 = 1;
    wp::float64 var_54;
    wp::float64 var_55;
    const wp::int32 var_56 = 1;
    wp::float64 var_57;
    wp::float64 var_58;
    wp::float64 var_59;
    const wp::int32 var_60 = 2;
    wp::float64 var_61;
    wp::float64 var_62;
    const wp::int32 var_63 = 2;
    wp::float64 var_64;
    wp::float64 var_65;
    wp::float64 var_66;
    const wp::int32 var_67 = 0;
    wp::float64 var_68;
    wp::float64 var_69;
    const wp::int32 var_70 = 1;
    wp::float64 var_71;
    wp::float64 var_72;
    wp::float64 var_73;
    const wp::int32 var_74 = 0;
    wp::float64 var_75;
    wp::float64 var_76;
    const wp::int32 var_77 = 2;
    wp::float64 var_78;
    wp::float64 var_79;
    wp::float64 var_80;
    const wp::int32 var_81 = 1;
    wp::float64 var_82;
    wp::float64 var_83;
    const wp::int32 var_84 = 2;
    wp::float64 var_85;
    wp::float64 var_86;
    wp::float64 var_87;
    wp::float64 var_88;
    wp::float64 var_89;
    wp::float64 var_90;
    wp::float64 var_91;
    wp::float64 var_92;
    wp::mat_t<3, 3, wp::float64> var_93;
    wp::float64 var_94;
    wp::float64 var_95;
    wp::float64 var_96;
    wp::float64 var_97;
    const wp::int32 var_98 = 0;
    wp::float64 var_99;
    const wp::int32 var_100 = 1;
    wp::float64 var_101;
    const wp::int32 var_102 = 2;
    wp::float64 var_103;
    wp::float64 var_104;
    wp::float64 var_105;
    wp::float64 var_106;
    wp::float64 var_107;
    wp::float64 var_108;
    wp::float64 var_109;
    wp::mat_t<3, 3, wp::float64> var_110;
    wp::mat_t<3, 3, wp::float64> var_111;
    wp::float64 var_112;
    wp::float64 var_113;
    wp::float64 var_114;
    wp::float64 var_115;
    wp::float64 var_116;
    wp::float64 var_117;
    wp::float64 var_118;
    wp::float64 var_119;
    wp::float64 var_120;
    wp::mat_t<3, 3, wp::float64> var_121;
    wp::mat_t<3, 3, wp::float64> var_122;
    wp::mat_t<3, 3, wp::float64> var_123;
    wp::mat_t<3, 3, wp::float64> var_124;
    //---------
    // forward
    // def compute_rodrigues_rotation(                                                        <L 140>
    // tid = wp.tid()                                                                         <L 145>
    var_0 = builtin_tid1d();
    // a = src_vecs[tid]                                                                      <L 149>
    var_1 = wp::address(var_src_vecs, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // b = tgt_vecs[tid]                                                                      <L 150>
    var_4 = wp::address(var_tgt_vecs, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // eps = dtype_scalar(1e-8)                                                               <L 152>
    var_7 = 1e-08;
    // a_len = wp.length(a)                                                                   <L 156>
    var_8 = wp::length(var_2);
    // b_len = wp.length(b)                                                                   <L 157>
    var_9 = wp::length(var_5);
    // a_unit = a / wp.max(a_len, eps)                                                        <L 158>
    var_10 = wp::max(var_8, var_7);
    var_11 = wp::div(var_2, var_10);
    // b_unit = b / wp.max(b_len, eps)                                                        <L 159>
    var_12 = wp::max(var_9, var_7);
    var_13 = wp::div(var_5, var_12);
    // dot = wp.dot(a_unit, b_unit)                                                           <L 163>
    var_14 = wp::dot(var_11, var_13);
    // dot = wp.clamp(dot, dtype_scalar(-1.0), dtype_scalar(1.0))                             <L 164>
    var_15 = -1.0;
    var_16 = 1.0;
    var_17 = wp::clamp(var_14, var_15, var_16);
    // axis_vec = wp.cross(a_unit, b_unit)                                                    <L 167>
    var_18 = wp::cross(var_11, var_13);
    // if dot < dtype_scalar(-1.0) + dtype_scalar(1e-6):                                      <L 175>
    var_19 = -1.0;
    var_20 = 1e-06;
    var_21 = wp::add(var_19, var_20);
    var_22 = (var_17 < var_21);
    if (var_22) {
        // perp_axis = dtype_vec(dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0))       <L 182>
        var_23 = 0.0;
        var_24 = 0.0;
        var_25 = 0.0;
        var_26 = wp::vec_t<3, wp::float64>(var_23, var_24, var_25);
        // if wp.abs(a_unit[0]) > dtype_scalar(0.6):                                          <L 184>
        var_28 = wp::extract(var_11, var_27);
        var_29 = wp::abs(var_28);
        var_30 = 0.6;
        var_31 = (var_29 > var_30);
        if (var_31) {
            // perp_axis = wp.cross(                                                          <L 186>
            // a_unit,                                                                        <L 187>
            // dtype_vec(dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0)),            <L 188>
            var_32 = 0.0;
            var_33 = 1.0;
            var_34 = 0.0;
            var_35 = wp::vec_t<3, wp::float64>(var_32, var_33, var_34);
            var_36 = wp::cross(var_11, var_35);
        }
        if (!var_31) {
            // perp_axis = wp.cross(                                                          <L 192>
            // a_unit,                                                                        <L 193>
            // dtype_vec(dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0)),            <L 194>
            var_37 = 1.0;
            var_38 = 0.0;
            var_39 = 0.0;
            var_40 = wp::vec_t<3, wp::float64>(var_37, var_38, var_39);
            var_41 = wp::cross(var_11, var_40);
        }
        var_42 = wp::where(var_31, var_36, var_41);
        // u = perp_axis / wp.length(perp_axis)                                               <L 198>
        var_43 = wp::length(var_42);
        var_44 = wp::div(var_42, var_43);
        // xx = dtype_scalar(2.0) * u[0] * u[0]                                               <L 202>
        var_45 = 2.0;
        var_47 = wp::extract(var_44, var_46);
        var_48 = wp::mul(var_45, var_47);
        var_50 = wp::extract(var_44, var_49);
        var_51 = wp::mul(var_48, var_50);
        // yy = dtype_scalar(2.0) * u[1] * u[1]                                               <L 203>
        var_52 = 2.0;
        var_54 = wp::extract(var_44, var_53);
        var_55 = wp::mul(var_52, var_54);
        var_57 = wp::extract(var_44, var_56);
        var_58 = wp::mul(var_55, var_57);
        // zz = dtype_scalar(2.0) * u[2] * u[2]                                               <L 204>
        var_59 = 2.0;
        var_61 = wp::extract(var_44, var_60);
        var_62 = wp::mul(var_59, var_61);
        var_64 = wp::extract(var_44, var_63);
        var_65 = wp::mul(var_62, var_64);
        // xy = dtype_scalar(2.0) * u[0] * u[1]                                               <L 205>
        var_66 = 2.0;
        var_68 = wp::extract(var_44, var_67);
        var_69 = wp::mul(var_66, var_68);
        var_71 = wp::extract(var_44, var_70);
        var_72 = wp::mul(var_69, var_71);
        // xz = dtype_scalar(2.0) * u[0] * u[2]                                               <L 206>
        var_73 = 2.0;
        var_75 = wp::extract(var_44, var_74);
        var_76 = wp::mul(var_73, var_75);
        var_78 = wp::extract(var_44, var_77);
        var_79 = wp::mul(var_76, var_78);
        // yz = dtype_scalar(2.0) * u[1] * u[2]                                               <L 207>
        var_80 = 2.0;
        var_82 = wp::extract(var_44, var_81);
        var_83 = wp::mul(var_80, var_82);
        var_85 = wp::extract(var_44, var_84);
        var_86 = wp::mul(var_83, var_85);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        // xx - dtype_scalar(1.0), xy, xz,                                                    <L 211>
        var_87 = 1.0;
        var_88 = wp::sub(var_51, var_87);
        // xy, yy - dtype_scalar(1.0), yz,                                                    <L 212>
        var_89 = 1.0;
        var_90 = wp::sub(var_58, var_89);
        // xz, yz, zz - dtype_scalar(1.0)                                                     <L 213>
        var_91 = 1.0;
        var_92 = wp::sub(var_65, var_91);
        var_93 = wp::mat_t<3, 3, wp::float64>(var_88, var_72, var_79, var_72, var_90, var_86, var_79, var_86, var_92);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        wp::array_store(var_out_rotations, var_0, var_93);
    }
    if (!var_22) {
        // factor = dtype_scalar(1.0) / (dtype_scalar(1.0) + dot)                             <L 220>
        var_94 = 1.0;
        var_95 = 1.0;
        var_96 = wp::add(var_95, var_17);
        var_97 = wp::div(var_94, var_96);
        // kx = axis_vec[0]                                                                   <L 223>
        var_99 = wp::extract(var_18, var_98);
        // ky = axis_vec[1]                                                                   <L 224>
        var_101 = wp::extract(var_18, var_100);
        // kz = axis_vec[2]                                                                   <L 225>
        var_103 = wp::extract(var_18, var_102);
        // K = dtype_mat(                                                                     <L 239>
        // dtype_scalar(0.0), -kz, ky,                                                        <L 240>
        var_104 = 0.0;
        var_105 = wp::neg(var_103);
        // kz, dtype_scalar(0.0), -kx,                                                        <L 241>
        var_106 = 0.0;
        var_107 = wp::neg(var_99);
        // -ky, kx, dtype_scalar(0.0)                                                         <L 242>
        var_108 = wp::neg(var_101);
        var_109 = 0.0;
        var_110 = wp::mat_t<3, 3, wp::float64>(var_104, var_105, var_101, var_103, var_106, var_107, var_108, var_99, var_109);
        // K2 = K * K                                                                         <L 246>
        var_111 = wp::mul(var_110, var_110);
        // eye = dtype_mat(                                                                   <L 248>
        // dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 249>
        var_112 = 1.0;
        var_113 = 0.0;
        var_114 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                           <L 250>
        var_115 = 0.0;
        var_116 = 1.0;
        var_117 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(1.0)                            <L 251>
        var_118 = 0.0;
        var_119 = 0.0;
        var_120 = 1.0;
        var_121 = wp::mat_t<3, 3, wp::float64>(var_112, var_113, var_114, var_115, var_116, var_117, var_118, var_119, var_120);
        // out_rotations[tid] = eye + K + factor * K2                                         <L 255>
        var_122 = wp::add(var_121, var_110);
        var_123 = wp::mul(var_97, var_111);
        var_124 = wp::add(var_122, var_123);
        wp::array_store(var_out_rotations, var_0, var_124);
    }
}



template <bool wp_linear_contiguous>
static void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 wp_contiguous_args;
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.tgt_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_adj_args.tgt_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_args.src_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_adj_args.src_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float64>> var_tgt_vecs = _wp_args->tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float64>> var_src_vecs = _wp_args->src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::vec_t<3, wp::float64>> adj_tgt_vecs = _wp_adj_args->tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float64>> adj_src_vecs = _wp_adj_args->src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::vec_t<3, wp::float64>* var_1;
    wp::vec_t<3, wp::float64> var_2;
    wp::vec_t<3, wp::float64> var_3;
    wp::vec_t<3, wp::float64>* var_4;
    wp::vec_t<3, wp::float64> var_5;
    wp::vec_t<3, wp::float64> var_6;
    wp::float64 var_7;
    wp::float64 var_8;
    wp::float64 var_9;
    wp::float64 var_10;
    wp::vec_t<3, wp::float64> var_11;
    wp::float64 var_12;
    wp::vec_t<3, wp::float64> var_13;
    wp::float64 var_14;
    wp::float64 var_15;
    wp::float64 var_16;
    wp::float64 var_17;
    wp::vec_t<3, wp::float64> var_18;
    wp::float64 var_19;
    wp::float64 var_20;
    wp::float64 var_21;
    bool var_22;
    wp::float64 var_23;
    wp::float64 var_24;
    wp::float64 var_25;
    wp::vec_t<3, wp::float64> var_26;
    const wp::int32 var_27 = 0;
    wp::float64 var_28;
    wp::float64 var_29;
    wp::float64 var_30;
    bool var_31;
    wp::float64 var_32;
    wp::float64 var_33;
    wp::float64 var_34;
    wp::vec_t<3, wp::float64> var_35;
    wp::vec_t<3, wp::float64> var_36;
    wp::float64 var_37;
    wp::float64 var_38;
    wp::float64 var_39;
    wp::vec_t<3, wp::float64> var_40;
    wp::vec_t<3, wp::float64> var_41;
    wp::vec_t<3, wp::float64> var_42;
    wp::float64 var_43;
    wp::vec_t<3, wp::float64> var_44;
    wp::float64 var_45;
    const wp::int32 var_46 = 0;
    wp::float64 var_47;
    wp::float64 var_48;
    const wp::int32 var_49 = 0;
    wp::float64 var_50;
    wp::float64 var_51;
    wp::float64 var_52;
    const wp::int32 var_53 = 1;
    wp::float64 var_54;
    wp::float64 var_55;
    const wp::int32 var_56 = 1;
    wp::float64 var_57;
    wp::float64 var_58;
    wp::float64 var_59;
    const wp::int32 var_60 = 2;
    wp::float64 var_61;
    wp::float64 var_62;
    const wp::int32 var_63 = 2;
    wp::float64 var_64;
    wp::float64 var_65;
    wp::float64 var_66;
    const wp::int32 var_67 = 0;
    wp::float64 var_68;
    wp::float64 var_69;
    const wp::int32 var_70 = 1;
    wp::float64 var_71;
    wp::float64 var_72;
    wp::float64 var_73;
    const wp::int32 var_74 = 0;
    wp::float64 var_75;
    wp::float64 var_76;
    const wp::int32 var_77 = 2;
    wp::float64 var_78;
    wp::float64 var_79;
    wp::float64 var_80;
    const wp::int32 var_81 = 1;
    wp::float64 var_82;
    wp::float64 var_83;
    const wp::int32 var_84 = 2;
    wp::float64 var_85;
    wp::float64 var_86;
    wp::float64 var_87;
    wp::float64 var_88;
    wp::float64 var_89;
    wp::float64 var_90;
    wp::float64 var_91;
    wp::float64 var_92;
    wp::mat_t<3, 3, wp::float64> var_93;
    wp::float64 var_94;
    wp::float64 var_95;
    wp::float64 var_96;
    wp::float64 var_97;
    const wp::int32 var_98 = 0;
    wp::float64 var_99;
    const wp::int32 var_100 = 1;
    wp::float64 var_101;
    const wp::int32 var_102 = 2;
    wp::float64 var_103;
    wp::float64 var_104;
    wp::float64 var_105;
    wp::float64 var_106;
    wp::float64 var_107;
    wp::float64 var_108;
    wp::float64 var_109;
    wp::mat_t<3, 3, wp::float64> var_110;
    wp::mat_t<3, 3, wp::float64> var_111;
    wp::float64 var_112;
    wp::float64 var_113;
    wp::float64 var_114;
    wp::float64 var_115;
    wp::float64 var_116;
    wp::float64 var_117;
    wp::float64 var_118;
    wp::float64 var_119;
    wp::float64 var_120;
    wp::mat_t<3, 3, wp::float64> var_121;
    wp::mat_t<3, 3, wp::float64> var_122;
    wp::mat_t<3, 3, wp::float64> var_123;
    wp::mat_t<3, 3, wp::float64> var_124;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::vec_t<3, wp::float64> adj_1 = {};
    wp::vec_t<3, wp::float64> adj_2 = {};
    wp::vec_t<3, wp::float64> adj_3 = {};
    wp::vec_t<3, wp::float64> adj_4 = {};
    wp::vec_t<3, wp::float64> adj_5 = {};
    wp::vec_t<3, wp::float64> adj_6 = {};
    wp::float64 adj_7 = {};
    wp::float64 adj_8 = {};
    wp::float64 adj_9 = {};
    wp::float64 adj_10 = {};
    wp::vec_t<3, wp::float64> adj_11 = {};
    wp::float64 adj_12 = {};
    wp::vec_t<3, wp::float64> adj_13 = {};
    wp::float64 adj_14 = {};
    wp::float64 adj_15 = {};
    wp::float64 adj_16 = {};
    wp::float64 adj_17 = {};
    wp::vec_t<3, wp::float64> adj_18 = {};
    wp::float64 adj_19 = {};
    wp::float64 adj_20 = {};
    wp::float64 adj_21 = {};
    bool adj_22 = {};
    wp::float64 adj_23 = {};
    wp::float64 adj_24 = {};
    wp::float64 adj_25 = {};
    wp::vec_t<3, wp::float64> adj_26 = {};
    wp::int32 adj_27 = {};
    wp::float64 adj_28 = {};
    wp::float64 adj_29 = {};
    wp::float64 adj_30 = {};
    bool adj_31 = {};
    wp::float64 adj_32 = {};
    wp::float64 adj_33 = {};
    wp::float64 adj_34 = {};
    wp::vec_t<3, wp::float64> adj_35 = {};
    wp::vec_t<3, wp::float64> adj_36 = {};
    wp::float64 adj_37 = {};
    wp::float64 adj_38 = {};
    wp::float64 adj_39 = {};
    wp::vec_t<3, wp::float64> adj_40 = {};
    wp::vec_t<3, wp::float64> adj_41 = {};
    wp::vec_t<3, wp::float64> adj_42 = {};
    wp::float64 adj_43 = {};
    wp::vec_t<3, wp::float64> adj_44 = {};
    wp::float64 adj_45 = {};
    wp::int32 adj_46 = {};
    wp::float64 adj_47 = {};
    wp::float64 adj_48 = {};
    wp::int32 adj_49 = {};
    wp::float64 adj_50 = {};
    wp::float64 adj_51 = {};
    wp::float64 adj_52 = {};
    wp::int32 adj_53 = {};
    wp::float64 adj_54 = {};
    wp::float64 adj_55 = {};
    wp::int32 adj_56 = {};
    wp::float64 adj_57 = {};
    wp::float64 adj_58 = {};
    wp::float64 adj_59 = {};
    wp::int32 adj_60 = {};
    wp::float64 adj_61 = {};
    wp::float64 adj_62 = {};
    wp::int32 adj_63 = {};
    wp::float64 adj_64 = {};
    wp::float64 adj_65 = {};
    wp::float64 adj_66 = {};
    wp::int32 adj_67 = {};
    wp::float64 adj_68 = {};
    wp::float64 adj_69 = {};
    wp::int32 adj_70 = {};
    wp::float64 adj_71 = {};
    wp::float64 adj_72 = {};
    wp::float64 adj_73 = {};
    wp::int32 adj_74 = {};
    wp::float64 adj_75 = {};
    wp::float64 adj_76 = {};
    wp::int32 adj_77 = {};
    wp::float64 adj_78 = {};
    wp::float64 adj_79 = {};
    wp::float64 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::float64 adj_82 = {};
    wp::float64 adj_83 = {};
    wp::int32 adj_84 = {};
    wp::float64 adj_85 = {};
    wp::float64 adj_86 = {};
    wp::float64 adj_87 = {};
    wp::float64 adj_88 = {};
    wp::float64 adj_89 = {};
    wp::float64 adj_90 = {};
    wp::float64 adj_91 = {};
    wp::float64 adj_92 = {};
    wp::mat_t<3, 3, wp::float64> adj_93 = {};
    wp::float64 adj_94 = {};
    wp::float64 adj_95 = {};
    wp::float64 adj_96 = {};
    wp::float64 adj_97 = {};
    wp::int32 adj_98 = {};
    wp::float64 adj_99 = {};
    wp::int32 adj_100 = {};
    wp::float64 adj_101 = {};
    wp::int32 adj_102 = {};
    wp::float64 adj_103 = {};
    wp::float64 adj_104 = {};
    wp::float64 adj_105 = {};
    wp::float64 adj_106 = {};
    wp::float64 adj_107 = {};
    wp::float64 adj_108 = {};
    wp::float64 adj_109 = {};
    wp::mat_t<3, 3, wp::float64> adj_110 = {};
    wp::mat_t<3, 3, wp::float64> adj_111 = {};
    wp::float64 adj_112 = {};
    wp::float64 adj_113 = {};
    wp::float64 adj_114 = {};
    wp::float64 adj_115 = {};
    wp::float64 adj_116 = {};
    wp::float64 adj_117 = {};
    wp::float64 adj_118 = {};
    wp::float64 adj_119 = {};
    wp::float64 adj_120 = {};
    wp::mat_t<3, 3, wp::float64> adj_121 = {};
    wp::mat_t<3, 3, wp::float64> adj_122 = {};
    wp::mat_t<3, 3, wp::float64> adj_123 = {};
    wp::mat_t<3, 3, wp::float64> adj_124 = {};
    //---------
    // forward
    // def compute_rodrigues_rotation(                                                        <L 140>
    // tid = wp.tid()                                                                         <L 145>
    var_0 = builtin_tid1d();
    // a = src_vecs[tid]                                                                      <L 149>
    var_1 = wp::address(var_src_vecs, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // b = tgt_vecs[tid]                                                                      <L 150>
    var_4 = wp::address(var_tgt_vecs, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // eps = dtype_scalar(1e-8)                                                               <L 152>
    var_7 = 1e-08;
    // a_len = wp.length(a)                                                                   <L 156>
    var_8 = wp::length(var_2);
    // b_len = wp.length(b)                                                                   <L 157>
    var_9 = wp::length(var_5);
    // a_unit = a / wp.max(a_len, eps)                                                        <L 158>
    var_10 = wp::max(var_8, var_7);
    var_11 = wp::div(var_2, var_10);
    // b_unit = b / wp.max(b_len, eps)                                                        <L 159>
    var_12 = wp::max(var_9, var_7);
    var_13 = wp::div(var_5, var_12);
    // dot = wp.dot(a_unit, b_unit)                                                           <L 163>
    var_14 = wp::dot(var_11, var_13);
    // dot = wp.clamp(dot, dtype_scalar(-1.0), dtype_scalar(1.0))                             <L 164>
    var_15 = -1.0;
    var_16 = 1.0;
    var_17 = wp::clamp(var_14, var_15, var_16);
    // axis_vec = wp.cross(a_unit, b_unit)                                                    <L 167>
    var_18 = wp::cross(var_11, var_13);
    // if dot < dtype_scalar(-1.0) + dtype_scalar(1e-6):                                      <L 175>
    var_19 = -1.0;
    var_20 = 1e-06;
    var_21 = wp::add(var_19, var_20);
    var_22 = (var_17 < var_21);
    if (var_22) {
        // perp_axis = dtype_vec(dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0))       <L 182>
        var_23 = 0.0;
        var_24 = 0.0;
        var_25 = 0.0;
        var_26 = wp::vec_t<3, wp::float64>(var_23, var_24, var_25);
        // if wp.abs(a_unit[0]) > dtype_scalar(0.6):                                          <L 184>
        var_28 = wp::extract(var_11, var_27);
        var_29 = wp::abs(var_28);
        var_30 = 0.6;
        var_31 = (var_29 > var_30);
        if (var_31) {
            // perp_axis = wp.cross(                                                          <L 186>
            // a_unit,                                                                        <L 187>
            // dtype_vec(dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0)),            <L 188>
            var_32 = 0.0;
            var_33 = 1.0;
            var_34 = 0.0;
            var_35 = wp::vec_t<3, wp::float64>(var_32, var_33, var_34);
            var_36 = wp::cross(var_11, var_35);
        }
        if (!var_31) {
            // perp_axis = wp.cross(                                                          <L 192>
            // a_unit,                                                                        <L 193>
            // dtype_vec(dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0)),            <L 194>
            var_37 = 1.0;
            var_38 = 0.0;
            var_39 = 0.0;
            var_40 = wp::vec_t<3, wp::float64>(var_37, var_38, var_39);
            var_41 = wp::cross(var_11, var_40);
        }
        var_42 = wp::where(var_31, var_36, var_41);
        // u = perp_axis / wp.length(perp_axis)                                               <L 198>
        var_43 = wp::length(var_42);
        var_44 = wp::div(var_42, var_43);
        // xx = dtype_scalar(2.0) * u[0] * u[0]                                               <L 202>
        var_45 = 2.0;
        var_47 = wp::extract(var_44, var_46);
        var_48 = wp::mul(var_45, var_47);
        var_50 = wp::extract(var_44, var_49);
        var_51 = wp::mul(var_48, var_50);
        // yy = dtype_scalar(2.0) * u[1] * u[1]                                               <L 203>
        var_52 = 2.0;
        var_54 = wp::extract(var_44, var_53);
        var_55 = wp::mul(var_52, var_54);
        var_57 = wp::extract(var_44, var_56);
        var_58 = wp::mul(var_55, var_57);
        // zz = dtype_scalar(2.0) * u[2] * u[2]                                               <L 204>
        var_59 = 2.0;
        var_61 = wp::extract(var_44, var_60);
        var_62 = wp::mul(var_59, var_61);
        var_64 = wp::extract(var_44, var_63);
        var_65 = wp::mul(var_62, var_64);
        // xy = dtype_scalar(2.0) * u[0] * u[1]                                               <L 205>
        var_66 = 2.0;
        var_68 = wp::extract(var_44, var_67);
        var_69 = wp::mul(var_66, var_68);
        var_71 = wp::extract(var_44, var_70);
        var_72 = wp::mul(var_69, var_71);
        // xz = dtype_scalar(2.0) * u[0] * u[2]                                               <L 206>
        var_73 = 2.0;
        var_75 = wp::extract(var_44, var_74);
        var_76 = wp::mul(var_73, var_75);
        var_78 = wp::extract(var_44, var_77);
        var_79 = wp::mul(var_76, var_78);
        // yz = dtype_scalar(2.0) * u[1] * u[2]                                               <L 207>
        var_80 = 2.0;
        var_82 = wp::extract(var_44, var_81);
        var_83 = wp::mul(var_80, var_82);
        var_85 = wp::extract(var_44, var_84);
        var_86 = wp::mul(var_83, var_85);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        // xx - dtype_scalar(1.0), xy, xz,                                                    <L 211>
        var_87 = 1.0;
        var_88 = wp::sub(var_51, var_87);
        // xy, yy - dtype_scalar(1.0), yz,                                                    <L 212>
        var_89 = 1.0;
        var_90 = wp::sub(var_58, var_89);
        // xz, yz, zz - dtype_scalar(1.0)                                                     <L 213>
        var_91 = 1.0;
        var_92 = wp::sub(var_65, var_91);
        var_93 = wp::mat_t<3, 3, wp::float64>(var_88, var_72, var_79, var_72, var_90, var_86, var_79, var_86, var_92);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        // wp::array_store(var_out_rotations, var_0, var_93);
    }
    if (!var_22) {
        // factor = dtype_scalar(1.0) / (dtype_scalar(1.0) + dot)                             <L 220>
        var_94 = 1.0;
        var_95 = 1.0;
        var_96 = wp::add(var_95, var_17);
        var_97 = wp::div(var_94, var_96);
        // kx = axis_vec[0]                                                                   <L 223>
        var_99 = wp::extract(var_18, var_98);
        // ky = axis_vec[1]                                                                   <L 224>
        var_101 = wp::extract(var_18, var_100);
        // kz = axis_vec[2]                                                                   <L 225>
        var_103 = wp::extract(var_18, var_102);
        // K = dtype_mat(                                                                     <L 239>
        // dtype_scalar(0.0), -kz, ky,                                                        <L 240>
        var_104 = 0.0;
        var_105 = wp::neg(var_103);
        // kz, dtype_scalar(0.0), -kx,                                                        <L 241>
        var_106 = 0.0;
        var_107 = wp::neg(var_99);
        // -ky, kx, dtype_scalar(0.0)                                                         <L 242>
        var_108 = wp::neg(var_101);
        var_109 = 0.0;
        var_110 = wp::mat_t<3, 3, wp::float64>(var_104, var_105, var_101, var_103, var_106, var_107, var_108, var_99, var_109);
        // K2 = K * K                                                                         <L 246>
        var_111 = wp::mul(var_110, var_110);
        // eye = dtype_mat(                                                                   <L 248>
        // dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 249>
        var_112 = 1.0;
        var_113 = 0.0;
        var_114 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                           <L 250>
        var_115 = 0.0;
        var_116 = 1.0;
        var_117 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(1.0)                            <L 251>
        var_118 = 0.0;
        var_119 = 0.0;
        var_120 = 1.0;
        var_121 = wp::mat_t<3, 3, wp::float64>(var_112, var_113, var_114, var_115, var_116, var_117, var_118, var_119, var_120);
        // out_rotations[tid] = eye + K + factor * K2                                         <L 255>
        var_122 = wp::add(var_121, var_110);
        var_123 = wp::mul(var_97, var_111);
        var_124 = wp::add(var_122, var_123);
        // wp::array_store(var_out_rotations, var_0, var_124);
    }
    //---------
    // reverse
    if (!var_22) {
        wp::adj_array_store(var_out_rotations, var_0, var_124, adj_out_rotations, adj_0, adj_124);
        wp::adj_add(var_122, var_123, adj_122, adj_123, adj_124);
        wp::adj_mul(var_97, var_111, adj_97, adj_111, adj_123);
        wp::adj_add(var_121, var_110, adj_121, adj_110, adj_122);
        // adj: out_rotations[tid] = eye + K + factor * K2                                    <L 255>
        wp::adj_mat_t(var_112, var_113, var_114, var_115, var_116, var_117, var_118, var_119, var_120, adj_112, adj_113, adj_114, adj_115, adj_116, adj_117, adj_118, adj_119, adj_120, adj_121);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(1.0)                       <L 251>
        // adj: dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                      <L 250>
        // adj: dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 249>
        // adj: eye = dtype_mat(                                                              <L 248>
        wp::adj_mul(var_110, var_110, adj_110, adj_110, adj_111);
        // adj: K2 = K * K                                                                    <L 246>
        wp::adj_mat_t(var_104, var_105, var_101, var_103, var_106, var_107, var_108, var_99, var_109, adj_104, adj_105, adj_101, adj_103, adj_106, adj_107, adj_108, adj_99, adj_109, adj_110);
        wp::adj_neg(var_101, adj_101, adj_108);
        // adj: -ky, kx, dtype_scalar(0.0)                                                    <L 242>
        wp::adj_neg(var_99, adj_99, adj_107);
        // adj: kz, dtype_scalar(0.0), -kx,                                                   <L 241>
        wp::adj_neg(var_103, adj_103, adj_105);
        // adj: dtype_scalar(0.0), -kz, ky,                                                   <L 240>
        // adj: K = dtype_mat(                                                                <L 239>
        wp::adj_extract(var_18, var_102, adj_18, adj_102, adj_103);
        // adj: kz = axis_vec[2]                                                              <L 225>
        wp::adj_extract(var_18, var_100, adj_18, adj_100, adj_101);
        // adj: ky = axis_vec[1]                                                              <L 224>
        wp::adj_extract(var_18, var_98, adj_18, adj_98, adj_99);
        // adj: kx = axis_vec[0]                                                              <L 223>
        wp::adj_div(var_94, var_96, var_97, adj_94, adj_96, adj_97);
        wp::adj_add(var_95, var_17, adj_95, adj_17, adj_96);
        // adj: factor = dtype_scalar(1.0) / (dtype_scalar(1.0) + dot)                        <L 220>
    }
    if (var_22) {
        wp::adj_array_store(var_out_rotations, var_0, var_93, adj_out_rotations, adj_0, adj_93);
        // adj: out_rotations[tid] = dtype_mat(                                               <L 210>
        wp::adj_mat_t(var_88, var_72, var_79, var_72, var_90, var_86, var_79, var_86, var_92, adj_88, adj_72, adj_79, adj_72, adj_90, adj_86, adj_79, adj_86, adj_92, adj_93);
        wp::adj_sub(var_65, var_91, adj_65, adj_91, adj_92);
        // adj: xz, yz, zz - dtype_scalar(1.0)                                                <L 213>
        wp::adj_sub(var_58, var_89, adj_58, adj_89, adj_90);
        // adj: xy, yy - dtype_scalar(1.0), yz,                                               <L 212>
        wp::adj_sub(var_51, var_87, adj_51, adj_87, adj_88);
        // adj: xx - dtype_scalar(1.0), xy, xz,                                               <L 211>
        // adj: out_rotations[tid] = dtype_mat(                                               <L 210>
        wp::adj_mul(var_83, var_85, adj_83, adj_85, adj_86);
        wp::adj_extract(var_44, var_84, adj_44, adj_84, adj_85);
        wp::adj_mul(var_80, var_82, adj_80, adj_82, adj_83);
        wp::adj_extract(var_44, var_81, adj_44, adj_81, adj_82);
        // adj: yz = dtype_scalar(2.0) * u[1] * u[2]                                          <L 207>
        wp::adj_mul(var_76, var_78, adj_76, adj_78, adj_79);
        wp::adj_extract(var_44, var_77, adj_44, adj_77, adj_78);
        wp::adj_mul(var_73, var_75, adj_73, adj_75, adj_76);
        wp::adj_extract(var_44, var_74, adj_44, adj_74, adj_75);
        // adj: xz = dtype_scalar(2.0) * u[0] * u[2]                                          <L 206>
        wp::adj_mul(var_69, var_71, adj_69, adj_71, adj_72);
        wp::adj_extract(var_44, var_70, adj_44, adj_70, adj_71);
        wp::adj_mul(var_66, var_68, adj_66, adj_68, adj_69);
        wp::adj_extract(var_44, var_67, adj_44, adj_67, adj_68);
        // adj: xy = dtype_scalar(2.0) * u[0] * u[1]                                          <L 205>
        wp::adj_mul(var_62, var_64, adj_62, adj_64, adj_65);
        wp::adj_extract(var_44, var_63, adj_44, adj_63, adj_64);
        wp::adj_mul(var_59, var_61, adj_59, adj_61, adj_62);
        wp::adj_extract(var_44, var_60, adj_44, adj_60, adj_61);
        // adj: zz = dtype_scalar(2.0) * u[2] * u[2]                                          <L 204>
        wp::adj_mul(var_55, var_57, adj_55, adj_57, adj_58);
        wp::adj_extract(var_44, var_56, adj_44, adj_56, adj_57);
        wp::adj_mul(var_52, var_54, adj_52, adj_54, adj_55);
        wp::adj_extract(var_44, var_53, adj_44, adj_53, adj_54);
        // adj: yy = dtype_scalar(2.0) * u[1] * u[1]                                          <L 203>
        wp::adj_mul(var_48, var_50, adj_48, adj_50, adj_51);
        wp::adj_extract(var_44, var_49, adj_44, adj_49, adj_50);
        wp::adj_mul(var_45, var_47, adj_45, adj_47, adj_48);
        wp::adj_extract(var_44, var_46, adj_44, adj_46, adj_47);
        // adj: xx = dtype_scalar(2.0) * u[0] * u[0]                                          <L 202>
        wp::adj_div(var_42, var_43, adj_42, adj_43, adj_44);
        wp::adj_length(var_42, var_43, adj_42, adj_43);
        // adj: u = perp_axis / wp.length(perp_axis)                                          <L 198>
        wp::adj_where(var_31, var_36, var_41, adj_31, adj_36, adj_41, adj_42);
        if (!var_31) {
            wp::adj_cross(var_11, var_40, adj_11, adj_40, adj_41);
            wp::adj_vec_t(var_37, var_38, var_39, adj_37, adj_38, adj_39, adj_40);
            // adj: dtype_vec(dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0)),       <L 194>
            // adj: a_unit,                                                                   <L 193>
            // adj: perp_axis = wp.cross(                                                     <L 192>
        }
        if (var_31) {
            wp::adj_cross(var_11, var_35, adj_11, adj_35, adj_36);
            wp::adj_vec_t(var_32, var_33, var_34, adj_32, adj_33, adj_34, adj_35);
            // adj: dtype_vec(dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0)),       <L 188>
            // adj: a_unit,                                                                   <L 187>
            // adj: perp_axis = wp.cross(                                                     <L 186>
        }
        wp::adj_abs(var_28, adj_28, adj_29);
        wp::adj_extract(var_11, var_27, adj_11, adj_27, adj_28);
        // adj: if wp.abs(a_unit[0]) > dtype_scalar(0.6):                                     <L 184>
        wp::adj_vec_t(var_23, var_24, var_25, adj_23, adj_24, adj_25, adj_26);
        // adj: perp_axis = dtype_vec(dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0))  <L 182>
    }
    wp::adj_add(var_19, var_20, adj_19, adj_20, adj_21);
    // adj: if dot < dtype_scalar(-1.0) + dtype_scalar(1e-6):                                 <L 175>
    wp::adj_cross(var_11, var_13, adj_11, adj_13, adj_18);
    // adj: axis_vec = wp.cross(a_unit, b_unit)                                               <L 167>
    wp::adj_clamp(var_14, var_15, var_16, adj_14, adj_15, adj_16, adj_17);
    // adj: dot = wp.clamp(dot, dtype_scalar(-1.0), dtype_scalar(1.0))                        <L 164>
    wp::adj_dot(var_11, var_13, adj_11, adj_13, adj_14);
    // adj: dot = wp.dot(a_unit, b_unit)                                                      <L 163>
    wp::adj_div(var_5, var_12, adj_5, adj_12, adj_13);
    wp::adj_max(var_9, var_7, adj_9, adj_7, adj_12);
    // adj: b_unit = b / wp.max(b_len, eps)                                                   <L 159>
    wp::adj_div(var_2, var_10, adj_2, adj_10, adj_11);
    wp::adj_max(var_8, var_7, adj_8, adj_7, adj_10);
    // adj: a_unit = a / wp.max(a_len, eps)                                                   <L 158>
    wp::adj_length(var_5, var_9, adj_5, adj_9);
    // adj: b_len = wp.length(b)                                                              <L 157>
    wp::adj_length(var_2, var_8, adj_2, adj_8);
    // adj: a_len = wp.length(a)                                                              <L 156>
    // adj: eps = dtype_scalar(1e-8)                                                          <L 152>
    wp::adj_copy(var_6, adj_4, adj_5);
    wp::adj_address(var_tgt_vecs, var_0, adj_tgt_vecs, adj_0, adj_4);
    // adj: b = tgt_vecs[tid]                                                                 <L 150>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_src_vecs, var_0, adj_src_vecs, adj_0, adj_1);
    // adj: a = src_vecs[tid]                                                                 <L 149>
    // adj: tid = wp.tid()                                                                    <L 145>
    // adj: def compute_rodrigues_rotation(                                                   <L 140>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->tgt_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_args->src_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)));
    if (wp_linear_contiguous)
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_args)
{
    _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->tgt_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_adj_args->tgt_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_args->src_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_adj_args->src_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)));
    if (wp_linear_contiguous)
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26 *_wp_adj_args)
{
    _create_rodrigues_kernel__locals__compute_rodrigues_rotation_20bffa26_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf {
    wp::array_t<wp::mat_t<3, 3, wp::float16>> cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float16>* var_1;
    wp::mat_t<3, 3, wp::float16> var_2;
    wp::mat_t<3, 3, wp::float16> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float16 var_6;
    wp::float16 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float16 var_10;
    wp::float16 var_11;
    wp::float16 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float16 var_15;
    wp::float16 var_16;
    wp::float16 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float16 var_20;
    wp::float16 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float16 var_24;
    wp::float16 var_25;
    wp::float16 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float16 var_29;
    wp::float16 var_30;
    wp::float16 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float16 var_34;
    wp::float16 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float16 var_38;
    wp::float16 var_39;
    wp::float16 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float16 var_43;
    wp::float16 var_44;
    wp::float16 var_45;
    wp::float16 var_46;
    wp::float16 var_47;
    const wp::float32 var_48 = 1.0;
    wp::float16 var_49;
    wp::float16 var_50;
    wp::mat_t<3, 3, wp::float16> var_51;
    wp::int32 var_52;
    wp::int32 var_53;
    wp::mat_t<3, 3, wp::float16> var_54;
    wp::mat_t<3, 3, wp::float16> var_55;
    const wp::float32 var_56 = 3.0;
    wp::float16 var_57;
    const wp::int32 var_58 = 0;
    const wp::int32 var_59 = 0;
    wp::float16 var_60;
    wp::float16 var_61;
    const wp::int32 var_62 = 0;
    const wp::int32 var_63 = 1;
    wp::float16 var_64;
    wp::float16 var_65;
    const wp::int32 var_66 = 0;
    const wp::int32 var_67 = 2;
    wp::float16 var_68;
    wp::float16 var_69;
    const wp::int32 var_70 = 1;
    const wp::int32 var_71 = 0;
    wp::float16 var_72;
    wp::float16 var_73;
    const wp::float32 var_74 = 3.0;
    wp::float16 var_75;
    const wp::int32 var_76 = 1;
    const wp::int32 var_77 = 1;
    wp::float16 var_78;
    wp::float16 var_79;
    const wp::int32 var_80 = 1;
    const wp::int32 var_81 = 2;
    wp::float16 var_82;
    wp::float16 var_83;
    const wp::int32 var_84 = 2;
    const wp::int32 var_85 = 0;
    wp::float16 var_86;
    wp::float16 var_87;
    const wp::int32 var_88 = 2;
    const wp::int32 var_89 = 1;
    wp::float16 var_90;
    wp::float16 var_91;
    const wp::float32 var_92 = 3.0;
    wp::float16 var_93;
    const wp::int32 var_94 = 2;
    const wp::int32 var_95 = 2;
    wp::float16 var_96;
    wp::float16 var_97;
    wp::mat_t<3, 3, wp::float16> var_98;
    wp::mat_t<3, 3, wp::float16> var_99;
    const wp::float32 var_100 = 0.5;
    wp::float16 var_101;
    wp::mat_t<3, 3, wp::float16> var_102;
    wp::float16 var_103;
    const wp::float32 var_104 = 0.0;
    wp::float16 var_105;
    bool var_106;
    const wp::float32 var_107 = -1.0;
    wp::float16 var_108;
    const wp::float32 var_109 = 1.0;
    wp::float16 var_110;
    wp::float16 var_111;
    const wp::int32 var_112 = 0;
    const wp::int32 var_113 = 2;
    wp::float16 var_114;
    wp::float16 var_115;
    const wp::int32 var_116 = 1;
    const wp::int32 var_117 = 2;
    wp::float16 var_118;
    wp::float16 var_119;
    const wp::int32 var_120 = 2;
    const wp::int32 var_121 = 2;
    wp::float16 var_122;
    wp::float16 var_123;
    const wp::int32 var_124 = 0;
    const wp::int32 var_125 = 0;
    wp::float16 var_126;
    const wp::int32 var_127 = 0;
    const wp::int32 var_128 = 1;
    wp::float16 var_129;
    const wp::int32 var_130 = 1;
    const wp::int32 var_131 = 0;
    wp::float16 var_132;
    const wp::int32 var_133 = 1;
    const wp::int32 var_134 = 1;
    wp::float16 var_135;
    const wp::int32 var_136 = 2;
    const wp::int32 var_137 = 0;
    wp::float16 var_138;
    const wp::int32 var_139 = 2;
    const wp::int32 var_140 = 1;
    wp::float16 var_141;
    wp::mat_t<3, 3, wp::float16> var_142;
    //---------
    // forward
    // def compute_rotations_newton_schulz(                                                   <L 374>
    // tid = wp.tid()                                                                         <L 383>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 385>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 389>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 390>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 391>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // max_sum = wp.max(row0_sum, wp.max(row1_sum, row2_sum))                                 <L 392>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    // scale = dtype_scalar(1.0) / max_sum  # Safe, no sqrt needed                            <L 394>
    var_49 = wp::float16(var_48);
    var_50 = wp::div(var_49, var_47);
    // R = H * scale                                                                          <L 396>
    var_51 = wp::mul(var_2, var_50);
    // for _ in range(30):                                                                    <L 402>
    var_52 = 0;
    start_for_0:;
        if (var_52 >= 30) goto end_for_0;
        var_53 = var_52;
        var_52 += 1;
        // RT_R = wp.transpose(R) * R                                                         <L 403>
        var_54 = wp::transpose(var_51);
        var_55 = wp::mul(var_54, var_51);
        // term = dtype_mat(                                                                  <L 407>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 408>
        var_57 = wp::float16(var_56);
        var_60 = wp::extract(var_55, var_58, var_59);
        var_61 = wp::sub(var_57, var_60);
        var_64 = wp::extract(var_55, var_62, var_63);
        var_65 = wp::neg(var_64);
        var_68 = wp::extract(var_55, var_66, var_67);
        var_69 = wp::neg(var_68);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 409>
        var_72 = wp::extract(var_55, var_70, var_71);
        var_73 = wp::neg(var_72);
        var_75 = wp::float16(var_74);
        var_78 = wp::extract(var_55, var_76, var_77);
        var_79 = wp::sub(var_75, var_78);
        var_82 = wp::extract(var_55, var_80, var_81);
        var_83 = wp::neg(var_82);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2]                           <L 410>
        var_86 = wp::extract(var_55, var_84, var_85);
        var_87 = wp::neg(var_86);
        var_90 = wp::extract(var_55, var_88, var_89);
        var_91 = wp::neg(var_90);
        var_93 = wp::float16(var_92);
        var_96 = wp::extract(var_55, var_94, var_95);
        var_97 = wp::sub(var_93, var_96);
        var_98 = wp::mat_t<3, 3, wp::float16>(var_61, var_65, var_69, var_73, var_79, var_83, var_87, var_91, var_97);
        // R = R * term * dtype_scalar(0.5)                                                   <L 415>
        var_99 = wp::mul(var_51, var_98);
        var_101 = wp::float16(var_100);
        var_102 = wp::mul(var_99, var_101);
        wp::assign(var_51, var_102);
        goto start_for_0;
    end_for_0:;
    // det = wp.determinant(R)                                                                <L 418>
    var_103 = wp::determinant(var_51);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 424>
    var_105 = wp::float16(var_104);
    var_106 = (var_103 < var_105);
    var_108 = wp::float16(var_107);
    var_110 = wp::float16(var_109);
    var_111 = wp::where(var_106, var_108, var_110);
    // c02 = R[0, 2] * sign_factor                                                            <L 428>
    var_114 = wp::extract(var_51, var_112, var_113);
    var_115 = wp::mul(var_114, var_111);
    // c12 = R[1, 2] * sign_factor                                                            <L 429>
    var_118 = wp::extract(var_51, var_116, var_117);
    var_119 = wp::mul(var_118, var_111);
    // c22 = R[2, 2] * sign_factor                                                            <L 430>
    var_122 = wp::extract(var_51, var_120, var_121);
    var_123 = wp::mul(var_122, var_111);
    // R = dtype_mat(                                                                         <L 434>
    // R[0,0], R[0,1], c02,                                                                   <L 435>
    var_126 = wp::extract(var_51, var_124, var_125);
    var_129 = wp::extract(var_51, var_127, var_128);
    // R[1,0], R[1,1], c12,                                                                   <L 436>
    var_132 = wp::extract(var_51, var_130, var_131);
    var_135 = wp::extract(var_51, var_133, var_134);
    // R[2,0], R[2,1], c22                                                                    <L 437>
    var_138 = wp::extract(var_51, var_136, var_137);
    var_141 = wp::extract(var_51, var_139, var_140);
    var_142 = wp::mat_t<3, 3, wp::float16>(var_126, var_129, var_115, var_132, var_135, var_119, var_138, var_141, var_123);
    // out_rotations[tid] = R                                                                 <L 441>
    wp::array_store(var_out_rotations, var_0, var_142);
}



template <bool wp_linear_contiguous>
static void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf wp_contiguous_args;
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float16>* var_1;
    wp::mat_t<3, 3, wp::float16> var_2;
    wp::mat_t<3, 3, wp::float16> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float16 var_6;
    wp::float16 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float16 var_10;
    wp::float16 var_11;
    wp::float16 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float16 var_15;
    wp::float16 var_16;
    wp::float16 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float16 var_20;
    wp::float16 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float16 var_24;
    wp::float16 var_25;
    wp::float16 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float16 var_29;
    wp::float16 var_30;
    wp::float16 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float16 var_34;
    wp::float16 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float16 var_38;
    wp::float16 var_39;
    wp::float16 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float16 var_43;
    wp::float16 var_44;
    wp::float16 var_45;
    wp::float16 var_46;
    wp::float16 var_47;
    const wp::float32 var_48 = 1.0;
    wp::float16 var_49;
    wp::float16 var_50;
    wp::mat_t<3, 3, wp::float16> var_51;
    wp::int32 var_52;
    wp::int32 var_53;
    wp::mat_t<3, 3, wp::float16> var_54;
    wp::mat_t<3, 3, wp::float16> var_55;
    const wp::float32 var_56 = 3.0;
    wp::float16 var_57;
    const wp::int32 var_58 = 0;
    const wp::int32 var_59 = 0;
    wp::float16 var_60;
    wp::float16 var_61;
    const wp::int32 var_62 = 0;
    const wp::int32 var_63 = 1;
    wp::float16 var_64;
    wp::float16 var_65;
    const wp::int32 var_66 = 0;
    const wp::int32 var_67 = 2;
    wp::float16 var_68;
    wp::float16 var_69;
    const wp::int32 var_70 = 1;
    const wp::int32 var_71 = 0;
    wp::float16 var_72;
    wp::float16 var_73;
    const wp::float32 var_74 = 3.0;
    wp::float16 var_75;
    const wp::int32 var_76 = 1;
    const wp::int32 var_77 = 1;
    wp::float16 var_78;
    wp::float16 var_79;
    const wp::int32 var_80 = 1;
    const wp::int32 var_81 = 2;
    wp::float16 var_82;
    wp::float16 var_83;
    const wp::int32 var_84 = 2;
    const wp::int32 var_85 = 0;
    wp::float16 var_86;
    wp::float16 var_87;
    const wp::int32 var_88 = 2;
    const wp::int32 var_89 = 1;
    wp::float16 var_90;
    wp::float16 var_91;
    const wp::float32 var_92 = 3.0;
    wp::float16 var_93;
    const wp::int32 var_94 = 2;
    const wp::int32 var_95 = 2;
    wp::float16 var_96;
    wp::float16 var_97;
    wp::mat_t<3, 3, wp::float16> var_98;
    wp::mat_t<3, 3, wp::float16> var_99;
    const wp::float32 var_100 = 0.5;
    wp::float16 var_101;
    wp::mat_t<3, 3, wp::float16> var_102;
    wp::float16 var_103;
    const wp::float32 var_104 = 0.0;
    wp::float16 var_105;
    bool var_106;
    const wp::float32 var_107 = -1.0;
    wp::float16 var_108;
    const wp::float32 var_109 = 1.0;
    wp::float16 var_110;
    wp::float16 var_111;
    const wp::int32 var_112 = 0;
    const wp::int32 var_113 = 2;
    wp::float16 var_114;
    wp::float16 var_115;
    const wp::int32 var_116 = 1;
    const wp::int32 var_117 = 2;
    wp::float16 var_118;
    wp::float16 var_119;
    const wp::int32 var_120 = 2;
    const wp::int32 var_121 = 2;
    wp::float16 var_122;
    wp::float16 var_123;
    const wp::int32 var_124 = 0;
    const wp::int32 var_125 = 0;
    wp::float16 var_126;
    const wp::int32 var_127 = 0;
    const wp::int32 var_128 = 1;
    wp::float16 var_129;
    const wp::int32 var_130 = 1;
    const wp::int32 var_131 = 0;
    wp::float16 var_132;
    const wp::int32 var_133 = 1;
    const wp::int32 var_134 = 1;
    wp::float16 var_135;
    const wp::int32 var_136 = 2;
    const wp::int32 var_137 = 0;
    wp::float16 var_138;
    const wp::int32 var_139 = 2;
    const wp::int32 var_140 = 1;
    wp::float16 var_141;
    wp::mat_t<3, 3, wp::float16> var_142;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::mat_t<3, 3, wp::float16> adj_1 = {};
    wp::mat_t<3, 3, wp::float16> adj_2 = {};
    wp::mat_t<3, 3, wp::float16> adj_3 = {};
    wp::int32 adj_4 = {};
    wp::int32 adj_5 = {};
    wp::float16 adj_6 = {};
    wp::float16 adj_7 = {};
    wp::int32 adj_8 = {};
    wp::int32 adj_9 = {};
    wp::float16 adj_10 = {};
    wp::float16 adj_11 = {};
    wp::float16 adj_12 = {};
    wp::int32 adj_13 = {};
    wp::int32 adj_14 = {};
    wp::float16 adj_15 = {};
    wp::float16 adj_16 = {};
    wp::float16 adj_17 = {};
    wp::int32 adj_18 = {};
    wp::int32 adj_19 = {};
    wp::float16 adj_20 = {};
    wp::float16 adj_21 = {};
    wp::int32 adj_22 = {};
    wp::int32 adj_23 = {};
    wp::float16 adj_24 = {};
    wp::float16 adj_25 = {};
    wp::float16 adj_26 = {};
    wp::int32 adj_27 = {};
    wp::int32 adj_28 = {};
    wp::float16 adj_29 = {};
    wp::float16 adj_30 = {};
    wp::float16 adj_31 = {};
    wp::int32 adj_32 = {};
    wp::int32 adj_33 = {};
    wp::float16 adj_34 = {};
    wp::float16 adj_35 = {};
    wp::int32 adj_36 = {};
    wp::int32 adj_37 = {};
    wp::float16 adj_38 = {};
    wp::float16 adj_39 = {};
    wp::float16 adj_40 = {};
    wp::int32 adj_41 = {};
    wp::int32 adj_42 = {};
    wp::float16 adj_43 = {};
    wp::float16 adj_44 = {};
    wp::float16 adj_45 = {};
    wp::float16 adj_46 = {};
    wp::float16 adj_47 = {};
    wp::float32 adj_48 = {};
    wp::float16 adj_49 = {};
    wp::float16 adj_50 = {};
    wp::mat_t<3, 3, wp::float16> adj_51 = {};
    wp::int32 adj_52 = {};
    wp::int32 adj_53 = {};
    wp::mat_t<3, 3, wp::float16> adj_54 = {};
    wp::mat_t<3, 3, wp::float16> adj_55 = {};
    wp::float32 adj_56 = {};
    wp::float16 adj_57 = {};
    wp::int32 adj_58 = {};
    wp::int32 adj_59 = {};
    wp::float16 adj_60 = {};
    wp::float16 adj_61 = {};
    wp::int32 adj_62 = {};
    wp::int32 adj_63 = {};
    wp::float16 adj_64 = {};
    wp::float16 adj_65 = {};
    wp::int32 adj_66 = {};
    wp::int32 adj_67 = {};
    wp::float16 adj_68 = {};
    wp::float16 adj_69 = {};
    wp::int32 adj_70 = {};
    wp::int32 adj_71 = {};
    wp::float16 adj_72 = {};
    wp::float16 adj_73 = {};
    wp::float32 adj_74 = {};
    wp::float16 adj_75 = {};
    wp::int32 adj_76 = {};
    wp::int32 adj_77 = {};
    wp::float16 adj_78 = {};
    wp::float16 adj_79 = {};
    wp::int32 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::float16 adj_82 = {};
    wp::float16 adj_83 = {};
    wp::int32 adj_84 = {};
    wp::int32 adj_85 = {};
    wp::float16 adj_86 = {};
    wp::float16 adj_87 = {};
    wp::int32 adj_88 = {};
    wp::int32 adj_89 = {};
    wp::float16 adj_90 = {};
    wp::float16 adj_91 = {};
    wp::float32 adj_92 = {};
    wp::float16 adj_93 = {};
    wp::int32 adj_94 = {};
    wp::int32 adj_95 = {};
    wp::float16 adj_96 = {};
    wp::float16 adj_97 = {};
    wp::mat_t<3, 3, wp::float16> adj_98 = {};
    wp::mat_t<3, 3, wp::float16> adj_99 = {};
    wp::float32 adj_100 = {};
    wp::float16 adj_101 = {};
    wp::mat_t<3, 3, wp::float16> adj_102 = {};
    wp::float16 adj_103 = {};
    wp::float32 adj_104 = {};
    wp::float16 adj_105 = {};
    bool adj_106 = {};
    wp::float32 adj_107 = {};
    wp::float16 adj_108 = {};
    wp::float32 adj_109 = {};
    wp::float16 adj_110 = {};
    wp::float16 adj_111 = {};
    wp::int32 adj_112 = {};
    wp::int32 adj_113 = {};
    wp::float16 adj_114 = {};
    wp::float16 adj_115 = {};
    wp::int32 adj_116 = {};
    wp::int32 adj_117 = {};
    wp::float16 adj_118 = {};
    wp::float16 adj_119 = {};
    wp::int32 adj_120 = {};
    wp::int32 adj_121 = {};
    wp::float16 adj_122 = {};
    wp::float16 adj_123 = {};
    wp::int32 adj_124 = {};
    wp::int32 adj_125 = {};
    wp::float16 adj_126 = {};
    wp::int32 adj_127 = {};
    wp::int32 adj_128 = {};
    wp::float16 adj_129 = {};
    wp::int32 adj_130 = {};
    wp::int32 adj_131 = {};
    wp::float16 adj_132 = {};
    wp::int32 adj_133 = {};
    wp::int32 adj_134 = {};
    wp::float16 adj_135 = {};
    wp::int32 adj_136 = {};
    wp::int32 adj_137 = {};
    wp::float16 adj_138 = {};
    wp::int32 adj_139 = {};
    wp::int32 adj_140 = {};
    wp::float16 adj_141 = {};
    wp::mat_t<3, 3, wp::float16> adj_142 = {};
    //---------
    // forward
    // def compute_rotations_newton_schulz(                                                   <L 374>
    // tid = wp.tid()                                                                         <L 383>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 385>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 389>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 390>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 391>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // max_sum = wp.max(row0_sum, wp.max(row1_sum, row2_sum))                                 <L 392>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    // scale = dtype_scalar(1.0) / max_sum  # Safe, no sqrt needed                            <L 394>
    var_49 = wp::float16(var_48);
    var_50 = wp::div(var_49, var_47);
    // R = H * scale                                                                          <L 396>
    var_51 = wp::mul(var_2, var_50);
    // for _ in range(30):                                                                    <L 402>
    var_52 = 0;
    // det = wp.determinant(R)                                                                <L 418>
    var_103 = wp::determinant(var_51);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 424>
    var_105 = wp::float16(var_104);
    var_106 = (var_103 < var_105);
    var_108 = wp::float16(var_107);
    var_110 = wp::float16(var_109);
    var_111 = wp::where(var_106, var_108, var_110);
    // c02 = R[0, 2] * sign_factor                                                            <L 428>
    var_114 = wp::extract(var_51, var_112, var_113);
    var_115 = wp::mul(var_114, var_111);
    // c12 = R[1, 2] * sign_factor                                                            <L 429>
    var_118 = wp::extract(var_51, var_116, var_117);
    var_119 = wp::mul(var_118, var_111);
    // c22 = R[2, 2] * sign_factor                                                            <L 430>
    var_122 = wp::extract(var_51, var_120, var_121);
    var_123 = wp::mul(var_122, var_111);
    // R = dtype_mat(                                                                         <L 434>
    // R[0,0], R[0,1], c02,                                                                   <L 435>
    var_126 = wp::extract(var_51, var_124, var_125);
    var_129 = wp::extract(var_51, var_127, var_128);
    // R[1,0], R[1,1], c12,                                                                   <L 436>
    var_132 = wp::extract(var_51, var_130, var_131);
    var_135 = wp::extract(var_51, var_133, var_134);
    // R[2,0], R[2,1], c22                                                                    <L 437>
    var_138 = wp::extract(var_51, var_136, var_137);
    var_141 = wp::extract(var_51, var_139, var_140);
    var_142 = wp::mat_t<3, 3, wp::float16>(var_126, var_129, var_115, var_132, var_135, var_119, var_138, var_141, var_123);
    // out_rotations[tid] = R                                                                 <L 441>
    // wp::array_store(var_out_rotations, var_0, var_142);
    //---------
    // reverse
    wp::adj_array_store(var_out_rotations, var_0, var_142, adj_out_rotations, adj_0, adj_142);
    // adj: out_rotations[tid] = R                                                            <L 441>
    wp::adj_mat_t(var_126, var_129, var_115, var_132, var_135, var_119, var_138, var_141, var_123, adj_126, adj_129, adj_115, adj_132, adj_135, adj_119, adj_138, adj_141, adj_123, adj_142);
    wp::adj_extract(var_51, var_139, var_140, adj_51, adj_139, adj_140, adj_141);
    wp::adj_extract(var_51, var_136, var_137, adj_51, adj_136, adj_137, adj_138);
    // adj: R[2,0], R[2,1], c22                                                               <L 437>
    wp::adj_extract(var_51, var_133, var_134, adj_51, adj_133, adj_134, adj_135);
    wp::adj_extract(var_51, var_130, var_131, adj_51, adj_130, adj_131, adj_132);
    // adj: R[1,0], R[1,1], c12,                                                              <L 436>
    wp::adj_extract(var_51, var_127, var_128, adj_51, adj_127, adj_128, adj_129);
    wp::adj_extract(var_51, var_124, var_125, adj_51, adj_124, adj_125, adj_126);
    // adj: R[0,0], R[0,1], c02,                                                              <L 435>
    // adj: R = dtype_mat(                                                                    <L 434>
    wp::adj_mul(var_122, var_111, adj_122, adj_111, adj_123);
    wp::adj_extract(var_51, var_120, var_121, adj_51, adj_120, adj_121, adj_122);
    // adj: c22 = R[2, 2] * sign_factor                                                       <L 430>
    wp::adj_mul(var_118, var_111, adj_118, adj_111, adj_119);
    wp::adj_extract(var_51, var_116, var_117, adj_51, adj_116, adj_117, adj_118);
    // adj: c12 = R[1, 2] * sign_factor                                                       <L 429>
    wp::adj_mul(var_114, var_111, adj_114, adj_111, adj_115);
    wp::adj_extract(var_51, var_112, var_113, adj_51, adj_112, adj_113, adj_114);
    // adj: c02 = R[0, 2] * sign_factor                                                       <L 428>
    wp::adj_where(var_106, var_108, var_110, adj_106, adj_108, adj_110, adj_111);
    wp::adj_float16(var_109, adj_109, adj_110);
    wp::adj_float16(var_107, adj_107, adj_108);
    wp::adj_float16(var_104, adj_104, adj_105);
    // adj: sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))  <L 424>
    wp::adj_determinant(var_51, adj_51, adj_103);
    // adj: det = wp.determinant(R)                                                           <L 418>
    var_52 = 29;
    start_for_0:;
    	if (var_52 < 0) goto end_for_0;
    	var_53 = var_52;
    	var_52 -= 1;
    	adj_54 = {};
    	adj_55 = {};
    	adj_56 = {};
    	adj_57 = {};
    	adj_58 = {};
    	adj_59 = {};
    	adj_60 = {};
    	adj_61 = {};
    	adj_62 = {};
    	adj_63 = {};
    	adj_64 = {};
    	adj_65 = {};
    	adj_66 = {};
    	adj_67 = {};
    	adj_68 = {};
    	adj_69 = {};
    	adj_70 = {};
    	adj_71 = {};
    	adj_72 = {};
    	adj_73 = {};
    	adj_74 = {};
    	adj_75 = {};
    	adj_76 = {};
    	adj_77 = {};
    	adj_78 = {};
    	adj_79 = {};
    	adj_80 = {};
    	adj_81 = {};
    	adj_82 = {};
    	adj_83 = {};
    	adj_84 = {};
    	adj_85 = {};
    	adj_86 = {};
    	adj_87 = {};
    	adj_88 = {};
    	adj_89 = {};
    	adj_90 = {};
    	adj_91 = {};
    	adj_92 = {};
    	adj_93 = {};
    	adj_94 = {};
    	adj_95 = {};
    	adj_96 = {};
    	adj_97 = {};
    	adj_98 = {};
    	adj_99 = {};
    	adj_100 = {};
    	adj_101 = {};
    	adj_102 = {};
        // RT_R = wp.transpose(R) * R                                                         <L 403>
        var_54 = wp::transpose(var_51);
        var_55 = wp::mul(var_54, var_51);
        // term = dtype_mat(                                                                  <L 407>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 408>
        var_57 = wp::float16(var_56);
        var_60 = wp::extract(var_55, var_58, var_59);
        var_61 = wp::sub(var_57, var_60);
        var_64 = wp::extract(var_55, var_62, var_63);
        var_65 = wp::neg(var_64);
        var_68 = wp::extract(var_55, var_66, var_67);
        var_69 = wp::neg(var_68);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 409>
        var_72 = wp::extract(var_55, var_70, var_71);
        var_73 = wp::neg(var_72);
        var_75 = wp::float16(var_74);
        var_78 = wp::extract(var_55, var_76, var_77);
        var_79 = wp::sub(var_75, var_78);
        var_82 = wp::extract(var_55, var_80, var_81);
        var_83 = wp::neg(var_82);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2]                           <L 410>
        var_86 = wp::extract(var_55, var_84, var_85);
        var_87 = wp::neg(var_86);
        var_90 = wp::extract(var_55, var_88, var_89);
        var_91 = wp::neg(var_90);
        var_93 = wp::float16(var_92);
        var_96 = wp::extract(var_55, var_94, var_95);
        var_97 = wp::sub(var_93, var_96);
        var_98 = wp::mat_t<3, 3, wp::float16>(var_61, var_65, var_69, var_73, var_79, var_83, var_87, var_91, var_97);
        // R = R * term * dtype_scalar(0.5)                                                   <L 415>
        var_99 = wp::mul(var_51, var_98);
        var_101 = wp::float16(var_100);
        var_102 = wp::mul(var_99, var_101);
        wp::assign(var_51, var_102);
        wp::adj_assign(var_51, var_102, adj_51, adj_102);
        wp::adj_mul(var_99, var_101, adj_99, adj_101, adj_102);
        wp::adj_float16(var_100, adj_100, adj_101);
        wp::adj_mul(var_51, var_98, adj_51, adj_98, adj_99);
        // adj: R = R * term * dtype_scalar(0.5)                                              <L 415>
        wp::adj_mat_t(var_61, var_65, var_69, var_73, var_79, var_83, var_87, var_91, var_97, adj_61, adj_65, adj_69, adj_73, adj_79, adj_83, adj_87, adj_91, adj_97, adj_98);
        wp::adj_sub(var_93, var_96, adj_93, adj_96, adj_97);
        wp::adj_extract(var_55, var_94, var_95, adj_55, adj_94, adj_95, adj_96);
        wp::adj_float16(var_92, adj_92, adj_93);
        wp::adj_neg(var_90, adj_90, adj_91);
        wp::adj_extract(var_55, var_88, var_89, adj_55, adj_88, adj_89, adj_90);
        wp::adj_neg(var_86, adj_86, adj_87);
        wp::adj_extract(var_55, var_84, var_85, adj_55, adj_84, adj_85, adj_86);
        // adj: -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2]                      <L 410>
        wp::adj_neg(var_82, adj_82, adj_83);
        wp::adj_extract(var_55, var_80, var_81, adj_55, adj_80, adj_81, adj_82);
        wp::adj_sub(var_75, var_78, adj_75, adj_78, adj_79);
        wp::adj_extract(var_55, var_76, var_77, adj_55, adj_76, adj_77, adj_78);
        wp::adj_float16(var_74, adj_74, adj_75);
        wp::adj_neg(var_72, adj_72, adj_73);
        wp::adj_extract(var_55, var_70, var_71, adj_55, adj_70, adj_71, adj_72);
        // adj: -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                     <L 409>
        wp::adj_neg(var_68, adj_68, adj_69);
        wp::adj_extract(var_55, var_66, var_67, adj_55, adj_66, adj_67, adj_68);
        wp::adj_neg(var_64, adj_64, adj_65);
        wp::adj_extract(var_55, var_62, var_63, adj_55, adj_62, adj_63, adj_64);
        wp::adj_sub(var_57, var_60, adj_57, adj_60, adj_61);
        wp::adj_extract(var_55, var_58, var_59, adj_55, adj_58, adj_59, adj_60);
        wp::adj_float16(var_56, adj_56, adj_57);
        // adj: dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                     <L 408>
        // adj: term = dtype_mat(                                                             <L 407>
        wp::adj_mul(var_54, var_51, adj_54, adj_51, adj_55);
        wp::adj_transpose(var_51, adj_51, adj_54);
        // adj: RT_R = wp.transpose(R) * R                                                    <L 403>
    	goto start_for_0;
    end_for_0:;
    // adj: for _ in range(30):                                                               <L 402>
    wp::adj_mul(var_2, var_50, adj_2, adj_50, adj_51);
    // adj: R = H * scale                                                                     <L 396>
    wp::adj_div(var_49, var_47, var_50, adj_49, adj_47, adj_50);
    wp::adj_float16(var_48, adj_48, adj_49);
    // adj: scale = dtype_scalar(1.0) / max_sum  # Safe, no sqrt needed                       <L 394>
    wp::adj_max(var_17, var_46, adj_17, adj_46, adj_47);
    wp::adj_max(var_31, var_45, adj_31, adj_45, adj_46);
    // adj: max_sum = wp.max(row0_sum, wp.max(row1_sum, row2_sum))                            <L 392>
    wp::adj_add(var_40, var_44, adj_40, adj_44, adj_45);
    wp::adj_abs(var_43, adj_43, adj_44);
    wp::adj_extract(var_2, var_41, var_42, adj_2, adj_41, adj_42, adj_43);
    wp::adj_add(var_35, var_39, adj_35, adj_39, adj_40);
    wp::adj_abs(var_38, adj_38, adj_39);
    wp::adj_extract(var_2, var_36, var_37, adj_2, adj_36, adj_37, adj_38);
    wp::adj_abs(var_34, adj_34, adj_35);
    wp::adj_extract(var_2, var_32, var_33, adj_2, adj_32, adj_33, adj_34);
    // adj: row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                    <L 391>
    wp::adj_add(var_26, var_30, adj_26, adj_30, adj_31);
    wp::adj_abs(var_29, adj_29, adj_30);
    wp::adj_extract(var_2, var_27, var_28, adj_2, adj_27, adj_28, adj_29);
    wp::adj_add(var_21, var_25, adj_21, adj_25, adj_26);
    wp::adj_abs(var_24, adj_24, adj_25);
    wp::adj_extract(var_2, var_22, var_23, adj_2, adj_22, adj_23, adj_24);
    wp::adj_abs(var_20, adj_20, adj_21);
    wp::adj_extract(var_2, var_18, var_19, adj_2, adj_18, adj_19, adj_20);
    // adj: row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                    <L 390>
    wp::adj_add(var_12, var_16, adj_12, adj_16, adj_17);
    wp::adj_abs(var_15, adj_15, adj_16);
    wp::adj_extract(var_2, var_13, var_14, adj_2, adj_13, adj_14, adj_15);
    wp::adj_add(var_7, var_11, adj_7, adj_11, adj_12);
    wp::adj_abs(var_10, adj_10, adj_11);
    wp::adj_extract(var_2, var_8, var_9, adj_2, adj_8, adj_9, adj_10);
    wp::adj_abs(var_6, adj_6, adj_7);
    wp::adj_extract(var_2, var_4, var_5, adj_2, adj_4, adj_5, adj_6);
    // adj: row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                    <L 389>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_cov_matrices, var_0, adj_cov_matrices, adj_0, adj_1);
    // adj: H = cov_matrices[tid]                                                             <L 385>
    // adj: tid = wp.tid()                                                                    <L 383>
    // adj: def compute_rotations_newton_schulz(                                              <L 374>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_args)
{
    _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf *_wp_adj_args)
{
    _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_23ef4cdf_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b {
    wp::array_t<wp::mat_t<3, 3, wp::float64>> cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float64>* var_1;
    wp::mat_t<3, 3, wp::float64> var_2;
    wp::mat_t<3, 3, wp::float64> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float64 var_6;
    wp::float64 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float64 var_10;
    wp::float64 var_11;
    wp::float64 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float64 var_15;
    wp::float64 var_16;
    wp::float64 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float64 var_20;
    wp::float64 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float64 var_24;
    wp::float64 var_25;
    wp::float64 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float64 var_29;
    wp::float64 var_30;
    wp::float64 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float64 var_34;
    wp::float64 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float64 var_38;
    wp::float64 var_39;
    wp::float64 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float64 var_43;
    wp::float64 var_44;
    wp::float64 var_45;
    wp::float64 var_46;
    wp::float64 var_47;
    wp::float64 var_48;
    wp::float64 var_49;
    wp::float64 var_50;
    wp::float64 var_51;
    wp::float64 var_52;
    wp::float64 var_53;
    wp::float64 var_54;
    wp::float64 var_55;
    wp::float64 var_56;
    wp::float64 var_57;
    wp::float64 var_58;
    wp::float64 var_59;
    wp::float64 var_60;
    wp::float64 var_61;
    wp::float64 var_62;
    wp::float64 var_63;
    wp::float64 var_64;
    const wp::int32 var_65 = 0;
    const wp::int32 var_66 = 0;
    wp::float64 var_67;
    wp::float64 var_68;
    const wp::int32 var_69 = 0;
    const wp::int32 var_70 = 1;
    wp::float64 var_71;
    const wp::int32 var_72 = 0;
    const wp::int32 var_73 = 2;
    wp::float64 var_74;
    const wp::int32 var_75 = 1;
    const wp::int32 var_76 = 0;
    wp::float64 var_77;
    const wp::int32 var_78 = 1;
    const wp::int32 var_79 = 1;
    wp::float64 var_80;
    wp::float64 var_81;
    const wp::int32 var_82 = 1;
    const wp::int32 var_83 = 2;
    wp::float64 var_84;
    const wp::int32 var_85 = 2;
    const wp::int32 var_86 = 0;
    wp::float64 var_87;
    const wp::int32 var_88 = 2;
    const wp::int32 var_89 = 1;
    wp::float64 var_90;
    const wp::int32 var_91 = 2;
    const wp::int32 var_92 = 2;
    wp::float64 var_93;
    wp::float64 var_94;
    wp::mat_t<3, 3, wp::float64> var_95;
    const wp::int32 var_96 = 0;
    const wp::int32 var_97 = 0;
    wp::float64 var_98;
    wp::float64 var_99;
    const wp::int32 var_100 = 0;
    const wp::int32 var_101 = 1;
    wp::float64 var_102;
    wp::float64 var_103;
    const wp::int32 var_104 = 0;
    const wp::int32 var_105 = 2;
    wp::float64 var_106;
    wp::float64 var_107;
    const wp::int32 var_108 = 1;
    const wp::int32 var_109 = 0;
    wp::float64 var_110;
    wp::float64 var_111;
    const wp::int32 var_112 = 1;
    const wp::int32 var_113 = 1;
    wp::float64 var_114;
    wp::float64 var_115;
    const wp::int32 var_116 = 1;
    const wp::int32 var_117 = 2;
    wp::float64 var_118;
    wp::float64 var_119;
    const wp::int32 var_120 = 2;
    const wp::int32 var_121 = 0;
    wp::float64 var_122;
    wp::float64 var_123;
    const wp::int32 var_124 = 2;
    const wp::int32 var_125 = 1;
    wp::float64 var_126;
    wp::float64 var_127;
    const wp::int32 var_128 = 2;
    const wp::int32 var_129 = 2;
    wp::float64 var_130;
    wp::float64 var_131;
    wp::mat_t<3, 3, wp::float64> var_132;
    wp::float64 var_133;
    wp::float64 var_134;
    bool var_135;
    wp::mat_t<3, 3, wp::float64> var_136;
    wp::vec_t<3, wp::float64> var_137;
    wp::mat_t<3, 3, wp::float64> var_138;
    wp::float64 var_139;
    wp::float64 var_140;
    wp::float64 var_141;
    wp::float64 var_142;
    wp::float64 var_143;
    wp::float64 var_144;
    wp::float64 var_145;
    wp::float64 var_146;
    wp::float64 var_147;
    wp::mat_t<3, 3, wp::float64> var_148;
    wp::mat_t<3, 3, wp::float64> var_149;
    wp::mat_t<3, 3, wp::float64> var_150;
    wp::mat_t<3, 3, wp::float64> var_151;
    const wp::int32 var_152 = 0;
    const wp::int32 var_153 = 0;
    wp::float64 var_154;
    wp::float64 var_155;
    const wp::int32 var_156 = 0;
    const wp::int32 var_157 = 1;
    wp::float64 var_158;
    wp::float64 var_159;
    const wp::int32 var_160 = 0;
    const wp::int32 var_161 = 2;
    wp::float64 var_162;
    wp::float64 var_163;
    const wp::int32 var_164 = 1;
    const wp::int32 var_165 = 0;
    wp::float64 var_166;
    wp::float64 var_167;
    const wp::int32 var_168 = 1;
    const wp::int32 var_169 = 1;
    wp::float64 var_170;
    wp::float64 var_171;
    const wp::int32 var_172 = 1;
    const wp::int32 var_173 = 2;
    wp::float64 var_174;
    wp::float64 var_175;
    const wp::int32 var_176 = 2;
    const wp::int32 var_177 = 0;
    wp::float64 var_178;
    wp::float64 var_179;
    const wp::int32 var_180 = 2;
    const wp::int32 var_181 = 1;
    wp::float64 var_182;
    wp::float64 var_183;
    const wp::int32 var_184 = 2;
    const wp::int32 var_185 = 2;
    wp::float64 var_186;
    wp::float64 var_187;
    wp::mat_t<3, 3, wp::float64> var_188;
    const wp::int32 var_189 = 0;
    const wp::int32 var_190 = 0;
    wp::float64 var_191;
    wp::float64 var_192;
    const wp::int32 var_193 = 0;
    const wp::int32 var_194 = 1;
    wp::float64 var_195;
    wp::float64 var_196;
    wp::float64 var_197;
    const wp::int32 var_198 = 0;
    const wp::int32 var_199 = 2;
    wp::float64 var_200;
    wp::float64 var_201;
    wp::float64 var_202;
    const wp::int32 var_203 = 1;
    const wp::int32 var_204 = 0;
    wp::float64 var_205;
    wp::float64 var_206;
    const wp::int32 var_207 = 1;
    const wp::int32 var_208 = 1;
    wp::float64 var_209;
    wp::float64 var_210;
    wp::float64 var_211;
    const wp::int32 var_212 = 1;
    const wp::int32 var_213 = 2;
    wp::float64 var_214;
    wp::float64 var_215;
    wp::float64 var_216;
    const wp::int32 var_217 = 2;
    const wp::int32 var_218 = 0;
    wp::float64 var_219;
    wp::float64 var_220;
    const wp::int32 var_221 = 2;
    const wp::int32 var_222 = 1;
    wp::float64 var_223;
    wp::float64 var_224;
    wp::float64 var_225;
    const wp::int32 var_226 = 2;
    const wp::int32 var_227 = 2;
    wp::float64 var_228;
    wp::float64 var_229;
    wp::float64 var_230;
    wp::float64 var_231;
    wp::float64 var_232;
    wp::float64 var_233;
    wp::float64 var_234;
    wp::float64 var_235;
    wp::float64 var_236;
    wp::mat_t<3, 3, wp::float64> var_237;
    wp::int32 var_238;
    wp::int32 var_239;
    wp::mat_t<3, 3, wp::float64> var_240;
    wp::mat_t<3, 3, wp::float64> var_241;
    wp::float64 var_242;
    const wp::int32 var_243 = 0;
    const wp::int32 var_244 = 0;
    wp::float64 var_245;
    wp::float64 var_246;
    const wp::int32 var_247 = 0;
    const wp::int32 var_248 = 1;
    wp::float64 var_249;
    wp::float64 var_250;
    const wp::int32 var_251 = 0;
    const wp::int32 var_252 = 2;
    wp::float64 var_253;
    wp::float64 var_254;
    const wp::int32 var_255 = 1;
    const wp::int32 var_256 = 0;
    wp::float64 var_257;
    wp::float64 var_258;
    wp::float64 var_259;
    const wp::int32 var_260 = 1;
    const wp::int32 var_261 = 1;
    wp::float64 var_262;
    wp::float64 var_263;
    const wp::int32 var_264 = 1;
    const wp::int32 var_265 = 2;
    wp::float64 var_266;
    wp::float64 var_267;
    const wp::int32 var_268 = 2;
    const wp::int32 var_269 = 0;
    wp::float64 var_270;
    wp::float64 var_271;
    const wp::int32 var_272 = 2;
    const wp::int32 var_273 = 1;
    wp::float64 var_274;
    wp::float64 var_275;
    wp::float64 var_276;
    const wp::int32 var_277 = 2;
    const wp::int32 var_278 = 2;
    wp::float64 var_279;
    wp::float64 var_280;
    wp::mat_t<3, 3, wp::float64> var_281;
    wp::mat_t<3, 3, wp::float64> var_282;
    wp::float64 var_283;
    wp::mat_t<3, 3, wp::float64> var_284;
    wp::float64 var_285;
    wp::float64 var_286;
    bool var_287;
    wp::float64 var_288;
    wp::float64 var_289;
    wp::float64 var_290;
    const wp::int32 var_291 = 0;
    const wp::int32 var_292 = 0;
    wp::float64 var_293;
    const wp::int32 var_294 = 0;
    const wp::int32 var_295 = 1;
    wp::float64 var_296;
    const wp::int32 var_297 = 0;
    const wp::int32 var_298 = 2;
    wp::float64 var_299;
    wp::float64 var_300;
    const wp::int32 var_301 = 1;
    const wp::int32 var_302 = 0;
    wp::float64 var_303;
    const wp::int32 var_304 = 1;
    const wp::int32 var_305 = 1;
    wp::float64 var_306;
    const wp::int32 var_307 = 1;
    const wp::int32 var_308 = 2;
    wp::float64 var_309;
    wp::float64 var_310;
    const wp::int32 var_311 = 2;
    const wp::int32 var_312 = 0;
    wp::float64 var_313;
    const wp::int32 var_314 = 2;
    const wp::int32 var_315 = 1;
    wp::float64 var_316;
    const wp::int32 var_317 = 2;
    const wp::int32 var_318 = 2;
    wp::float64 var_319;
    wp::float64 var_320;
    wp::mat_t<3, 3, wp::float64> var_321;
    //---------
    // forward
    // def compute_rotations_auto(                                                            <L 463>
    // tid = wp.tid()                                                                         <L 467>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 468>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 470>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 471>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 472>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // prior_scale = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 473>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    var_48 = 1e-08;
    var_49 = wp::max(var_47, var_48);
    // volume_score = wp.abs(wp.determinant(H)) / (prior_scale * prior_scale * prior_scale)       <L 474>
    var_50 = wp::determinant(var_2);
    var_51 = wp::abs(var_50);
    var_52 = wp::mul(var_49, var_49);
    var_53 = wp::mul(var_52, var_49);
    var_54 = wp::div(var_51, var_53);
    // rank_weight = wp.clamp(                                                                <L 475>
    // (dtype_scalar(1.0e-6) - volume_score) / dtype_scalar(1.0e-6),                          <L 476>
    var_55 = 1e-06;
    var_56 = wp::sub(var_55, var_54);
    var_57 = 1e-06;
    var_58 = wp::div(var_56, var_57);
    // dtype_scalar(0.0),                                                                     <L 477>
    var_59 = 0.0;
    // dtype_scalar(1.0),                                                                     <L 478>
    var_60 = 1.0;
    var_61 = wp::clamp(var_58, var_59, var_60);
    // prior = dtype_scalar(0.05) * rank_weight * prior_scale                                 <L 480>
    var_62 = 0.05;
    var_63 = wp::mul(var_62, var_61);
    var_64 = wp::mul(var_63, var_49);
    // H = dtype_mat(                                                                         <L 486>
    // H[0, 0] + prior, H[0, 1], H[0, 2],                                                     <L 487>
    var_67 = wp::extract(var_2, var_65, var_66);
    var_68 = wp::add(var_67, var_64);
    var_71 = wp::extract(var_2, var_69, var_70);
    var_74 = wp::extract(var_2, var_72, var_73);
    // H[1, 0], H[1, 1] + prior, H[1, 2],                                                     <L 488>
    var_77 = wp::extract(var_2, var_75, var_76);
    var_80 = wp::extract(var_2, var_78, var_79);
    var_81 = wp::add(var_80, var_64);
    var_84 = wp::extract(var_2, var_82, var_83);
    // H[2, 0], H[2, 1], H[2, 2] + prior,                                                     <L 489>
    var_87 = wp::extract(var_2, var_85, var_86);
    var_90 = wp::extract(var_2, var_88, var_89);
    var_93 = wp::extract(var_2, var_91, var_92);
    var_94 = wp::add(var_93, var_64);
    var_95 = wp::mat_t<3, 3, wp::float64>(var_68, var_71, var_74, var_77, var_81, var_84, var_87, var_90, var_94);
    // H_svd = svd_mat(                                                                       <L 499>
    // svd_scalar(H[0, 0]), svd_scalar(H[0, 1]), svd_scalar(H[0, 2]),                         <L 500>
    var_98 = wp::extract(var_95, var_96, var_97);
    var_99 = wp::float64(var_98);
    var_102 = wp::extract(var_95, var_100, var_101);
    var_103 = wp::float64(var_102);
    var_106 = wp::extract(var_95, var_104, var_105);
    var_107 = wp::float64(var_106);
    // svd_scalar(H[1, 0]), svd_scalar(H[1, 1]), svd_scalar(H[1, 2]),                         <L 501>
    var_110 = wp::extract(var_95, var_108, var_109);
    var_111 = wp::float64(var_110);
    var_114 = wp::extract(var_95, var_112, var_113);
    var_115 = wp::float64(var_114);
    var_118 = wp::extract(var_95, var_116, var_117);
    var_119 = wp::float64(var_118);
    // svd_scalar(H[2, 0]), svd_scalar(H[2, 1]), svd_scalar(H[2, 2]),                         <L 502>
    var_122 = wp::extract(var_95, var_120, var_121);
    var_123 = wp::float64(var_122);
    var_126 = wp::extract(var_95, var_124, var_125);
    var_127 = wp::float64(var_126);
    var_130 = wp::extract(var_95, var_128, var_129);
    var_131 = wp::float64(var_130);
    var_132 = wp::mat_t<3, 3, wp::float64>(var_99, var_103, var_107, var_111, var_115, var_119, var_123, var_127, var_131);
    // if wp.determinant(H_svd) < svd_scalar(0.0):                                            <L 505>
    var_133 = wp::determinant(var_132);
    var_134 = 0.0;
    var_135 = (var_133 < var_134);
    if (var_135) {
        // U = svd_mat()                                                                      <L 506>
        var_136 = wp::mat_t<3, 3, wp::float64>();
        // S = svd_vec()                                                                      <L 507>
        var_137 = wp::vec_t<3, wp::float64>();
        // V = svd_mat()                                                                      <L 508>
        var_138 = wp::mat_t<3, 3, wp::float64>();
        // wp.svd3(H_svd, U, S, V)                                                            <L 509>
        wp::svd3(var_132, var_136, var_137, var_138);
        // correction = svd_mat(                                                              <L 511>
        // svd_scalar(1.0), svd_scalar(0.0), svd_scalar(0.0),                                 <L 512>
        var_139 = 1.0;
        var_140 = 0.0;
        var_141 = 0.0;
        // svd_scalar(0.0), svd_scalar(1.0), svd_scalar(0.0),                                 <L 513>
        var_142 = 0.0;
        var_143 = 1.0;
        var_144 = 0.0;
        // svd_scalar(0.0), svd_scalar(0.0), svd_scalar(-1.0),                                <L 514>
        var_145 = 0.0;
        var_146 = 0.0;
        var_147 = -1.0;
        var_148 = wp::mat_t<3, 3, wp::float64>(var_139, var_140, var_141, var_142, var_143, var_144, var_145, var_146, var_147);
        // R_svd = U * correction * wp.transpose(V)                                           <L 517>
        var_149 = wp::mul(var_136, var_148);
        var_150 = wp::transpose(var_138);
        var_151 = wp::mul(var_149, var_150);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        // dtype_scalar(R_svd[0, 0]), dtype_scalar(R_svd[0, 1]), dtype_scalar(R_svd[0, 2]),       <L 520>
        var_154 = wp::extract(var_151, var_152, var_153);
        var_155 = wp::float64(var_154);
        var_158 = wp::extract(var_151, var_156, var_157);
        var_159 = wp::float64(var_158);
        var_162 = wp::extract(var_151, var_160, var_161);
        var_163 = wp::float64(var_162);
        // dtype_scalar(R_svd[1, 0]), dtype_scalar(R_svd[1, 1]), dtype_scalar(R_svd[1, 2]),       <L 521>
        var_166 = wp::extract(var_151, var_164, var_165);
        var_167 = wp::float64(var_166);
        var_170 = wp::extract(var_151, var_168, var_169);
        var_171 = wp::float64(var_170);
        var_174 = wp::extract(var_151, var_172, var_173);
        var_175 = wp::float64(var_174);
        // dtype_scalar(R_svd[2, 0]), dtype_scalar(R_svd[2, 1]), dtype_scalar(R_svd[2, 2]),       <L 522>
        var_178 = wp::extract(var_151, var_176, var_177);
        var_179 = wp::float64(var_178);
        var_182 = wp::extract(var_151, var_180, var_181);
        var_183 = wp::float64(var_182);
        var_186 = wp::extract(var_151, var_184, var_185);
        var_187 = wp::float64(var_186);
        var_188 = wp::mat_t<3, 3, wp::float64>(var_155, var_159, var_163, var_167, var_171, var_175, var_179, var_183, var_187);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        wp::array_store(var_out_rotations, var_0, var_188);
        // return                                                                             <L 525>
        return;
    }
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 527>
    var_191 = wp::extract(var_95, var_189, var_190);
    var_192 = wp::abs(var_191);
    var_195 = wp::extract(var_95, var_193, var_194);
    var_196 = wp::abs(var_195);
    var_197 = wp::add(var_192, var_196);
    var_200 = wp::extract(var_95, var_198, var_199);
    var_201 = wp::abs(var_200);
    var_202 = wp::add(var_197, var_201);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 528>
    var_205 = wp::extract(var_95, var_203, var_204);
    var_206 = wp::abs(var_205);
    var_209 = wp::extract(var_95, var_207, var_208);
    var_210 = wp::abs(var_209);
    var_211 = wp::add(var_206, var_210);
    var_214 = wp::extract(var_95, var_212, var_213);
    var_215 = wp::abs(var_214);
    var_216 = wp::add(var_211, var_215);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 529>
    var_219 = wp::extract(var_95, var_217, var_218);
    var_220 = wp::abs(var_219);
    var_223 = wp::extract(var_95, var_221, var_222);
    var_224 = wp::abs(var_223);
    var_225 = wp::add(var_220, var_224);
    var_228 = wp::extract(var_95, var_226, var_227);
    var_229 = wp::abs(var_228);
    var_230 = wp::add(var_225, var_229);
    // max_sum = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 530>
    var_231 = wp::max(var_216, var_230);
    var_232 = wp::max(var_202, var_231);
    var_233 = 1e-08;
    var_234 = wp::max(var_232, var_233);
    // R = H * (dtype_scalar(1.0) / max_sum)                                                  <L 531>
    var_235 = 1.0;
    var_236 = wp::div(var_235, var_234);
    var_237 = wp::mul(var_95, var_236);
    // for _ in range(30):                                                                    <L 533>
    var_238 = 0;
    start_for_1:;
        if (var_238 >= 30) goto end_for_1;
        var_239 = var_238;
        var_238 += 1;
        // RT_R = wp.transpose(R) * R                                                         <L 534>
        var_240 = wp::transpose(var_237);
        var_241 = wp::mul(var_240, var_237);
        // term = dtype_mat(                                                                  <L 536>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 537>
        var_242 = 3.0;
        var_245 = wp::extract(var_241, var_243, var_244);
        var_246 = wp::sub(var_242, var_245);
        var_249 = wp::extract(var_241, var_247, var_248);
        var_250 = wp::neg(var_249);
        var_253 = wp::extract(var_241, var_251, var_252);
        var_254 = wp::neg(var_253);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 538>
        var_257 = wp::extract(var_241, var_255, var_256);
        var_258 = wp::neg(var_257);
        var_259 = 3.0;
        var_262 = wp::extract(var_241, var_260, var_261);
        var_263 = wp::sub(var_259, var_262);
        var_266 = wp::extract(var_241, var_264, var_265);
        var_267 = wp::neg(var_266);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2],                          <L 539>
        var_270 = wp::extract(var_241, var_268, var_269);
        var_271 = wp::neg(var_270);
        var_274 = wp::extract(var_241, var_272, var_273);
        var_275 = wp::neg(var_274);
        var_276 = 3.0;
        var_279 = wp::extract(var_241, var_277, var_278);
        var_280 = wp::sub(var_276, var_279);
        var_281 = wp::mat_t<3, 3, wp::float64>(var_246, var_250, var_254, var_258, var_263, var_267, var_271, var_275, var_280);
        // R = R * term * dtype_scalar(0.5)                                                   <L 542>
        var_282 = wp::mul(var_237, var_281);
        var_283 = 0.5;
        var_284 = wp::mul(var_282, var_283);
        wp::assign(var_237, var_284);
        goto start_for_1;
    end_for_1:;
    // det = wp.determinant(R)                                                                <L 544>
    var_285 = wp::determinant(var_237);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 545>
    var_286 = 0.0;
    var_287 = (var_285 < var_286);
    var_288 = -1.0;
    var_289 = 1.0;
    var_290 = wp::where(var_287, var_288, var_289);
    // R = dtype_mat(                                                                         <L 547>
    // R[0, 0], R[0, 1], R[0, 2] * sign_factor,                                               <L 548>
    var_293 = wp::extract(var_237, var_291, var_292);
    var_296 = wp::extract(var_237, var_294, var_295);
    var_299 = wp::extract(var_237, var_297, var_298);
    var_300 = wp::mul(var_299, var_290);
    // R[1, 0], R[1, 1], R[1, 2] * sign_factor,                                               <L 549>
    var_303 = wp::extract(var_237, var_301, var_302);
    var_306 = wp::extract(var_237, var_304, var_305);
    var_309 = wp::extract(var_237, var_307, var_308);
    var_310 = wp::mul(var_309, var_290);
    // R[2, 0], R[2, 1], R[2, 2] * sign_factor,                                               <L 550>
    var_313 = wp::extract(var_237, var_311, var_312);
    var_316 = wp::extract(var_237, var_314, var_315);
    var_319 = wp::extract(var_237, var_317, var_318);
    var_320 = wp::mul(var_319, var_290);
    var_321 = wp::mat_t<3, 3, wp::float64>(var_293, var_296, var_300, var_303, var_306, var_310, var_313, var_316, var_320);
    // out_rotations[tid] = R                                                                 <L 553>
    wp::array_store(var_out_rotations, var_0, var_321);
}



template <bool wp_linear_contiguous>
static void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b wp_contiguous_args;
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float64>* var_1;
    wp::mat_t<3, 3, wp::float64> var_2;
    wp::mat_t<3, 3, wp::float64> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float64 var_6;
    wp::float64 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float64 var_10;
    wp::float64 var_11;
    wp::float64 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float64 var_15;
    wp::float64 var_16;
    wp::float64 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float64 var_20;
    wp::float64 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float64 var_24;
    wp::float64 var_25;
    wp::float64 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float64 var_29;
    wp::float64 var_30;
    wp::float64 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float64 var_34;
    wp::float64 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float64 var_38;
    wp::float64 var_39;
    wp::float64 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float64 var_43;
    wp::float64 var_44;
    wp::float64 var_45;
    wp::float64 var_46;
    wp::float64 var_47;
    wp::float64 var_48;
    wp::float64 var_49;
    wp::float64 var_50;
    wp::float64 var_51;
    wp::float64 var_52;
    wp::float64 var_53;
    wp::float64 var_54;
    wp::float64 var_55;
    wp::float64 var_56;
    wp::float64 var_57;
    wp::float64 var_58;
    wp::float64 var_59;
    wp::float64 var_60;
    wp::float64 var_61;
    wp::float64 var_62;
    wp::float64 var_63;
    wp::float64 var_64;
    const wp::int32 var_65 = 0;
    const wp::int32 var_66 = 0;
    wp::float64 var_67;
    wp::float64 var_68;
    const wp::int32 var_69 = 0;
    const wp::int32 var_70 = 1;
    wp::float64 var_71;
    const wp::int32 var_72 = 0;
    const wp::int32 var_73 = 2;
    wp::float64 var_74;
    const wp::int32 var_75 = 1;
    const wp::int32 var_76 = 0;
    wp::float64 var_77;
    const wp::int32 var_78 = 1;
    const wp::int32 var_79 = 1;
    wp::float64 var_80;
    wp::float64 var_81;
    const wp::int32 var_82 = 1;
    const wp::int32 var_83 = 2;
    wp::float64 var_84;
    const wp::int32 var_85 = 2;
    const wp::int32 var_86 = 0;
    wp::float64 var_87;
    const wp::int32 var_88 = 2;
    const wp::int32 var_89 = 1;
    wp::float64 var_90;
    const wp::int32 var_91 = 2;
    const wp::int32 var_92 = 2;
    wp::float64 var_93;
    wp::float64 var_94;
    wp::mat_t<3, 3, wp::float64> var_95;
    const wp::int32 var_96 = 0;
    const wp::int32 var_97 = 0;
    wp::float64 var_98;
    wp::float64 var_99;
    const wp::int32 var_100 = 0;
    const wp::int32 var_101 = 1;
    wp::float64 var_102;
    wp::float64 var_103;
    const wp::int32 var_104 = 0;
    const wp::int32 var_105 = 2;
    wp::float64 var_106;
    wp::float64 var_107;
    const wp::int32 var_108 = 1;
    const wp::int32 var_109 = 0;
    wp::float64 var_110;
    wp::float64 var_111;
    const wp::int32 var_112 = 1;
    const wp::int32 var_113 = 1;
    wp::float64 var_114;
    wp::float64 var_115;
    const wp::int32 var_116 = 1;
    const wp::int32 var_117 = 2;
    wp::float64 var_118;
    wp::float64 var_119;
    const wp::int32 var_120 = 2;
    const wp::int32 var_121 = 0;
    wp::float64 var_122;
    wp::float64 var_123;
    const wp::int32 var_124 = 2;
    const wp::int32 var_125 = 1;
    wp::float64 var_126;
    wp::float64 var_127;
    const wp::int32 var_128 = 2;
    const wp::int32 var_129 = 2;
    wp::float64 var_130;
    wp::float64 var_131;
    wp::mat_t<3, 3, wp::float64> var_132;
    wp::float64 var_133;
    wp::float64 var_134;
    bool var_135;
    wp::mat_t<3, 3, wp::float64> var_136;
    wp::vec_t<3, wp::float64> var_137;
    wp::mat_t<3, 3, wp::float64> var_138;
    wp::float64 var_139;
    wp::float64 var_140;
    wp::float64 var_141;
    wp::float64 var_142;
    wp::float64 var_143;
    wp::float64 var_144;
    wp::float64 var_145;
    wp::float64 var_146;
    wp::float64 var_147;
    wp::mat_t<3, 3, wp::float64> var_148;
    wp::mat_t<3, 3, wp::float64> var_149;
    wp::mat_t<3, 3, wp::float64> var_150;
    wp::mat_t<3, 3, wp::float64> var_151;
    const wp::int32 var_152 = 0;
    const wp::int32 var_153 = 0;
    wp::float64 var_154;
    wp::float64 var_155;
    const wp::int32 var_156 = 0;
    const wp::int32 var_157 = 1;
    wp::float64 var_158;
    wp::float64 var_159;
    const wp::int32 var_160 = 0;
    const wp::int32 var_161 = 2;
    wp::float64 var_162;
    wp::float64 var_163;
    const wp::int32 var_164 = 1;
    const wp::int32 var_165 = 0;
    wp::float64 var_166;
    wp::float64 var_167;
    const wp::int32 var_168 = 1;
    const wp::int32 var_169 = 1;
    wp::float64 var_170;
    wp::float64 var_171;
    const wp::int32 var_172 = 1;
    const wp::int32 var_173 = 2;
    wp::float64 var_174;
    wp::float64 var_175;
    const wp::int32 var_176 = 2;
    const wp::int32 var_177 = 0;
    wp::float64 var_178;
    wp::float64 var_179;
    const wp::int32 var_180 = 2;
    const wp::int32 var_181 = 1;
    wp::float64 var_182;
    wp::float64 var_183;
    const wp::int32 var_184 = 2;
    const wp::int32 var_185 = 2;
    wp::float64 var_186;
    wp::float64 var_187;
    wp::mat_t<3, 3, wp::float64> var_188;
    const wp::int32 var_189 = 0;
    const wp::int32 var_190 = 0;
    wp::float64 var_191;
    wp::float64 var_192;
    const wp::int32 var_193 = 0;
    const wp::int32 var_194 = 1;
    wp::float64 var_195;
    wp::float64 var_196;
    wp::float64 var_197;
    const wp::int32 var_198 = 0;
    const wp::int32 var_199 = 2;
    wp::float64 var_200;
    wp::float64 var_201;
    wp::float64 var_202;
    const wp::int32 var_203 = 1;
    const wp::int32 var_204 = 0;
    wp::float64 var_205;
    wp::float64 var_206;
    const wp::int32 var_207 = 1;
    const wp::int32 var_208 = 1;
    wp::float64 var_209;
    wp::float64 var_210;
    wp::float64 var_211;
    const wp::int32 var_212 = 1;
    const wp::int32 var_213 = 2;
    wp::float64 var_214;
    wp::float64 var_215;
    wp::float64 var_216;
    const wp::int32 var_217 = 2;
    const wp::int32 var_218 = 0;
    wp::float64 var_219;
    wp::float64 var_220;
    const wp::int32 var_221 = 2;
    const wp::int32 var_222 = 1;
    wp::float64 var_223;
    wp::float64 var_224;
    wp::float64 var_225;
    const wp::int32 var_226 = 2;
    const wp::int32 var_227 = 2;
    wp::float64 var_228;
    wp::float64 var_229;
    wp::float64 var_230;
    wp::float64 var_231;
    wp::float64 var_232;
    wp::float64 var_233;
    wp::float64 var_234;
    wp::float64 var_235;
    wp::float64 var_236;
    wp::mat_t<3, 3, wp::float64> var_237;
    wp::int32 var_238;
    wp::int32 var_239;
    wp::mat_t<3, 3, wp::float64> var_240;
    wp::mat_t<3, 3, wp::float64> var_241;
    wp::float64 var_242;
    const wp::int32 var_243 = 0;
    const wp::int32 var_244 = 0;
    wp::float64 var_245;
    wp::float64 var_246;
    const wp::int32 var_247 = 0;
    const wp::int32 var_248 = 1;
    wp::float64 var_249;
    wp::float64 var_250;
    const wp::int32 var_251 = 0;
    const wp::int32 var_252 = 2;
    wp::float64 var_253;
    wp::float64 var_254;
    const wp::int32 var_255 = 1;
    const wp::int32 var_256 = 0;
    wp::float64 var_257;
    wp::float64 var_258;
    wp::float64 var_259;
    const wp::int32 var_260 = 1;
    const wp::int32 var_261 = 1;
    wp::float64 var_262;
    wp::float64 var_263;
    const wp::int32 var_264 = 1;
    const wp::int32 var_265 = 2;
    wp::float64 var_266;
    wp::float64 var_267;
    const wp::int32 var_268 = 2;
    const wp::int32 var_269 = 0;
    wp::float64 var_270;
    wp::float64 var_271;
    const wp::int32 var_272 = 2;
    const wp::int32 var_273 = 1;
    wp::float64 var_274;
    wp::float64 var_275;
    wp::float64 var_276;
    const wp::int32 var_277 = 2;
    const wp::int32 var_278 = 2;
    wp::float64 var_279;
    wp::float64 var_280;
    wp::mat_t<3, 3, wp::float64> var_281;
    wp::mat_t<3, 3, wp::float64> var_282;
    wp::float64 var_283;
    wp::mat_t<3, 3, wp::float64> var_284;
    wp::float64 var_285;
    wp::float64 var_286;
    bool var_287;
    wp::float64 var_288;
    wp::float64 var_289;
    wp::float64 var_290;
    const wp::int32 var_291 = 0;
    const wp::int32 var_292 = 0;
    wp::float64 var_293;
    const wp::int32 var_294 = 0;
    const wp::int32 var_295 = 1;
    wp::float64 var_296;
    const wp::int32 var_297 = 0;
    const wp::int32 var_298 = 2;
    wp::float64 var_299;
    wp::float64 var_300;
    const wp::int32 var_301 = 1;
    const wp::int32 var_302 = 0;
    wp::float64 var_303;
    const wp::int32 var_304 = 1;
    const wp::int32 var_305 = 1;
    wp::float64 var_306;
    const wp::int32 var_307 = 1;
    const wp::int32 var_308 = 2;
    wp::float64 var_309;
    wp::float64 var_310;
    const wp::int32 var_311 = 2;
    const wp::int32 var_312 = 0;
    wp::float64 var_313;
    const wp::int32 var_314 = 2;
    const wp::int32 var_315 = 1;
    wp::float64 var_316;
    const wp::int32 var_317 = 2;
    const wp::int32 var_318 = 2;
    wp::float64 var_319;
    wp::float64 var_320;
    wp::mat_t<3, 3, wp::float64> var_321;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::mat_t<3, 3, wp::float64> adj_1 = {};
    wp::mat_t<3, 3, wp::float64> adj_2 = {};
    wp::mat_t<3, 3, wp::float64> adj_3 = {};
    wp::int32 adj_4 = {};
    wp::int32 adj_5 = {};
    wp::float64 adj_6 = {};
    wp::float64 adj_7 = {};
    wp::int32 adj_8 = {};
    wp::int32 adj_9 = {};
    wp::float64 adj_10 = {};
    wp::float64 adj_11 = {};
    wp::float64 adj_12 = {};
    wp::int32 adj_13 = {};
    wp::int32 adj_14 = {};
    wp::float64 adj_15 = {};
    wp::float64 adj_16 = {};
    wp::float64 adj_17 = {};
    wp::int32 adj_18 = {};
    wp::int32 adj_19 = {};
    wp::float64 adj_20 = {};
    wp::float64 adj_21 = {};
    wp::int32 adj_22 = {};
    wp::int32 adj_23 = {};
    wp::float64 adj_24 = {};
    wp::float64 adj_25 = {};
    wp::float64 adj_26 = {};
    wp::int32 adj_27 = {};
    wp::int32 adj_28 = {};
    wp::float64 adj_29 = {};
    wp::float64 adj_30 = {};
    wp::float64 adj_31 = {};
    wp::int32 adj_32 = {};
    wp::int32 adj_33 = {};
    wp::float64 adj_34 = {};
    wp::float64 adj_35 = {};
    wp::int32 adj_36 = {};
    wp::int32 adj_37 = {};
    wp::float64 adj_38 = {};
    wp::float64 adj_39 = {};
    wp::float64 adj_40 = {};
    wp::int32 adj_41 = {};
    wp::int32 adj_42 = {};
    wp::float64 adj_43 = {};
    wp::float64 adj_44 = {};
    wp::float64 adj_45 = {};
    wp::float64 adj_46 = {};
    wp::float64 adj_47 = {};
    wp::float64 adj_48 = {};
    wp::float64 adj_49 = {};
    wp::float64 adj_50 = {};
    wp::float64 adj_51 = {};
    wp::float64 adj_52 = {};
    wp::float64 adj_53 = {};
    wp::float64 adj_54 = {};
    wp::float64 adj_55 = {};
    wp::float64 adj_56 = {};
    wp::float64 adj_57 = {};
    wp::float64 adj_58 = {};
    wp::float64 adj_59 = {};
    wp::float64 adj_60 = {};
    wp::float64 adj_61 = {};
    wp::float64 adj_62 = {};
    wp::float64 adj_63 = {};
    wp::float64 adj_64 = {};
    wp::int32 adj_65 = {};
    wp::int32 adj_66 = {};
    wp::float64 adj_67 = {};
    wp::float64 adj_68 = {};
    wp::int32 adj_69 = {};
    wp::int32 adj_70 = {};
    wp::float64 adj_71 = {};
    wp::int32 adj_72 = {};
    wp::int32 adj_73 = {};
    wp::float64 adj_74 = {};
    wp::int32 adj_75 = {};
    wp::int32 adj_76 = {};
    wp::float64 adj_77 = {};
    wp::int32 adj_78 = {};
    wp::int32 adj_79 = {};
    wp::float64 adj_80 = {};
    wp::float64 adj_81 = {};
    wp::int32 adj_82 = {};
    wp::int32 adj_83 = {};
    wp::float64 adj_84 = {};
    wp::int32 adj_85 = {};
    wp::int32 adj_86 = {};
    wp::float64 adj_87 = {};
    wp::int32 adj_88 = {};
    wp::int32 adj_89 = {};
    wp::float64 adj_90 = {};
    wp::int32 adj_91 = {};
    wp::int32 adj_92 = {};
    wp::float64 adj_93 = {};
    wp::float64 adj_94 = {};
    wp::mat_t<3, 3, wp::float64> adj_95 = {};
    wp::int32 adj_96 = {};
    wp::int32 adj_97 = {};
    wp::float64 adj_98 = {};
    wp::float64 adj_99 = {};
    wp::int32 adj_100 = {};
    wp::int32 adj_101 = {};
    wp::float64 adj_102 = {};
    wp::float64 adj_103 = {};
    wp::int32 adj_104 = {};
    wp::int32 adj_105 = {};
    wp::float64 adj_106 = {};
    wp::float64 adj_107 = {};
    wp::int32 adj_108 = {};
    wp::int32 adj_109 = {};
    wp::float64 adj_110 = {};
    wp::float64 adj_111 = {};
    wp::int32 adj_112 = {};
    wp::int32 adj_113 = {};
    wp::float64 adj_114 = {};
    wp::float64 adj_115 = {};
    wp::int32 adj_116 = {};
    wp::int32 adj_117 = {};
    wp::float64 adj_118 = {};
    wp::float64 adj_119 = {};
    wp::int32 adj_120 = {};
    wp::int32 adj_121 = {};
    wp::float64 adj_122 = {};
    wp::float64 adj_123 = {};
    wp::int32 adj_124 = {};
    wp::int32 adj_125 = {};
    wp::float64 adj_126 = {};
    wp::float64 adj_127 = {};
    wp::int32 adj_128 = {};
    wp::int32 adj_129 = {};
    wp::float64 adj_130 = {};
    wp::float64 adj_131 = {};
    wp::mat_t<3, 3, wp::float64> adj_132 = {};
    wp::float64 adj_133 = {};
    wp::float64 adj_134 = {};
    bool adj_135 = {};
    wp::mat_t<3, 3, wp::float64> adj_136 = {};
    wp::vec_t<3, wp::float64> adj_137 = {};
    wp::mat_t<3, 3, wp::float64> adj_138 = {};
    wp::float64 adj_139 = {};
    wp::float64 adj_140 = {};
    wp::float64 adj_141 = {};
    wp::float64 adj_142 = {};
    wp::float64 adj_143 = {};
    wp::float64 adj_144 = {};
    wp::float64 adj_145 = {};
    wp::float64 adj_146 = {};
    wp::float64 adj_147 = {};
    wp::mat_t<3, 3, wp::float64> adj_148 = {};
    wp::mat_t<3, 3, wp::float64> adj_149 = {};
    wp::mat_t<3, 3, wp::float64> adj_150 = {};
    wp::mat_t<3, 3, wp::float64> adj_151 = {};
    wp::int32 adj_152 = {};
    wp::int32 adj_153 = {};
    wp::float64 adj_154 = {};
    wp::float64 adj_155 = {};
    wp::int32 adj_156 = {};
    wp::int32 adj_157 = {};
    wp::float64 adj_158 = {};
    wp::float64 adj_159 = {};
    wp::int32 adj_160 = {};
    wp::int32 adj_161 = {};
    wp::float64 adj_162 = {};
    wp::float64 adj_163 = {};
    wp::int32 adj_164 = {};
    wp::int32 adj_165 = {};
    wp::float64 adj_166 = {};
    wp::float64 adj_167 = {};
    wp::int32 adj_168 = {};
    wp::int32 adj_169 = {};
    wp::float64 adj_170 = {};
    wp::float64 adj_171 = {};
    wp::int32 adj_172 = {};
    wp::int32 adj_173 = {};
    wp::float64 adj_174 = {};
    wp::float64 adj_175 = {};
    wp::int32 adj_176 = {};
    wp::int32 adj_177 = {};
    wp::float64 adj_178 = {};
    wp::float64 adj_179 = {};
    wp::int32 adj_180 = {};
    wp::int32 adj_181 = {};
    wp::float64 adj_182 = {};
    wp::float64 adj_183 = {};
    wp::int32 adj_184 = {};
    wp::int32 adj_185 = {};
    wp::float64 adj_186 = {};
    wp::float64 adj_187 = {};
    wp::mat_t<3, 3, wp::float64> adj_188 = {};
    wp::int32 adj_189 = {};
    wp::int32 adj_190 = {};
    wp::float64 adj_191 = {};
    wp::float64 adj_192 = {};
    wp::int32 adj_193 = {};
    wp::int32 adj_194 = {};
    wp::float64 adj_195 = {};
    wp::float64 adj_196 = {};
    wp::float64 adj_197 = {};
    wp::int32 adj_198 = {};
    wp::int32 adj_199 = {};
    wp::float64 adj_200 = {};
    wp::float64 adj_201 = {};
    wp::float64 adj_202 = {};
    wp::int32 adj_203 = {};
    wp::int32 adj_204 = {};
    wp::float64 adj_205 = {};
    wp::float64 adj_206 = {};
    wp::int32 adj_207 = {};
    wp::int32 adj_208 = {};
    wp::float64 adj_209 = {};
    wp::float64 adj_210 = {};
    wp::float64 adj_211 = {};
    wp::int32 adj_212 = {};
    wp::int32 adj_213 = {};
    wp::float64 adj_214 = {};
    wp::float64 adj_215 = {};
    wp::float64 adj_216 = {};
    wp::int32 adj_217 = {};
    wp::int32 adj_218 = {};
    wp::float64 adj_219 = {};
    wp::float64 adj_220 = {};
    wp::int32 adj_221 = {};
    wp::int32 adj_222 = {};
    wp::float64 adj_223 = {};
    wp::float64 adj_224 = {};
    wp::float64 adj_225 = {};
    wp::int32 adj_226 = {};
    wp::int32 adj_227 = {};
    wp::float64 adj_228 = {};
    wp::float64 adj_229 = {};
    wp::float64 adj_230 = {};
    wp::float64 adj_231 = {};
    wp::float64 adj_232 = {};
    wp::float64 adj_233 = {};
    wp::float64 adj_234 = {};
    wp::float64 adj_235 = {};
    wp::float64 adj_236 = {};
    wp::mat_t<3, 3, wp::float64> adj_237 = {};
    wp::int32 adj_238 = {};
    wp::int32 adj_239 = {};
    wp::mat_t<3, 3, wp::float64> adj_240 = {};
    wp::mat_t<3, 3, wp::float64> adj_241 = {};
    wp::float64 adj_242 = {};
    wp::int32 adj_243 = {};
    wp::int32 adj_244 = {};
    wp::float64 adj_245 = {};
    wp::float64 adj_246 = {};
    wp::int32 adj_247 = {};
    wp::int32 adj_248 = {};
    wp::float64 adj_249 = {};
    wp::float64 adj_250 = {};
    wp::int32 adj_251 = {};
    wp::int32 adj_252 = {};
    wp::float64 adj_253 = {};
    wp::float64 adj_254 = {};
    wp::int32 adj_255 = {};
    wp::int32 adj_256 = {};
    wp::float64 adj_257 = {};
    wp::float64 adj_258 = {};
    wp::float64 adj_259 = {};
    wp::int32 adj_260 = {};
    wp::int32 adj_261 = {};
    wp::float64 adj_262 = {};
    wp::float64 adj_263 = {};
    wp::int32 adj_264 = {};
    wp::int32 adj_265 = {};
    wp::float64 adj_266 = {};
    wp::float64 adj_267 = {};
    wp::int32 adj_268 = {};
    wp::int32 adj_269 = {};
    wp::float64 adj_270 = {};
    wp::float64 adj_271 = {};
    wp::int32 adj_272 = {};
    wp::int32 adj_273 = {};
    wp::float64 adj_274 = {};
    wp::float64 adj_275 = {};
    wp::float64 adj_276 = {};
    wp::int32 adj_277 = {};
    wp::int32 adj_278 = {};
    wp::float64 adj_279 = {};
    wp::float64 adj_280 = {};
    wp::mat_t<3, 3, wp::float64> adj_281 = {};
    wp::mat_t<3, 3, wp::float64> adj_282 = {};
    wp::float64 adj_283 = {};
    wp::mat_t<3, 3, wp::float64> adj_284 = {};
    wp::float64 adj_285 = {};
    wp::float64 adj_286 = {};
    bool adj_287 = {};
    wp::float64 adj_288 = {};
    wp::float64 adj_289 = {};
    wp::float64 adj_290 = {};
    wp::int32 adj_291 = {};
    wp::int32 adj_292 = {};
    wp::float64 adj_293 = {};
    wp::int32 adj_294 = {};
    wp::int32 adj_295 = {};
    wp::float64 adj_296 = {};
    wp::int32 adj_297 = {};
    wp::int32 adj_298 = {};
    wp::float64 adj_299 = {};
    wp::float64 adj_300 = {};
    wp::int32 adj_301 = {};
    wp::int32 adj_302 = {};
    wp::float64 adj_303 = {};
    wp::int32 adj_304 = {};
    wp::int32 adj_305 = {};
    wp::float64 adj_306 = {};
    wp::int32 adj_307 = {};
    wp::int32 adj_308 = {};
    wp::float64 adj_309 = {};
    wp::float64 adj_310 = {};
    wp::int32 adj_311 = {};
    wp::int32 adj_312 = {};
    wp::float64 adj_313 = {};
    wp::int32 adj_314 = {};
    wp::int32 adj_315 = {};
    wp::float64 adj_316 = {};
    wp::int32 adj_317 = {};
    wp::int32 adj_318 = {};
    wp::float64 adj_319 = {};
    wp::float64 adj_320 = {};
    wp::mat_t<3, 3, wp::float64> adj_321 = {};
    //---------
    // forward
    // def compute_rotations_auto(                                                            <L 463>
    // tid = wp.tid()                                                                         <L 467>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 468>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 470>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 471>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 472>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // prior_scale = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 473>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    var_48 = 1e-08;
    var_49 = wp::max(var_47, var_48);
    // volume_score = wp.abs(wp.determinant(H)) / (prior_scale * prior_scale * prior_scale)       <L 474>
    var_50 = wp::determinant(var_2);
    var_51 = wp::abs(var_50);
    var_52 = wp::mul(var_49, var_49);
    var_53 = wp::mul(var_52, var_49);
    var_54 = wp::div(var_51, var_53);
    // rank_weight = wp.clamp(                                                                <L 475>
    // (dtype_scalar(1.0e-6) - volume_score) / dtype_scalar(1.0e-6),                          <L 476>
    var_55 = 1e-06;
    var_56 = wp::sub(var_55, var_54);
    var_57 = 1e-06;
    var_58 = wp::div(var_56, var_57);
    // dtype_scalar(0.0),                                                                     <L 477>
    var_59 = 0.0;
    // dtype_scalar(1.0),                                                                     <L 478>
    var_60 = 1.0;
    var_61 = wp::clamp(var_58, var_59, var_60);
    // prior = dtype_scalar(0.05) * rank_weight * prior_scale                                 <L 480>
    var_62 = 0.05;
    var_63 = wp::mul(var_62, var_61);
    var_64 = wp::mul(var_63, var_49);
    // H = dtype_mat(                                                                         <L 486>
    // H[0, 0] + prior, H[0, 1], H[0, 2],                                                     <L 487>
    var_67 = wp::extract(var_2, var_65, var_66);
    var_68 = wp::add(var_67, var_64);
    var_71 = wp::extract(var_2, var_69, var_70);
    var_74 = wp::extract(var_2, var_72, var_73);
    // H[1, 0], H[1, 1] + prior, H[1, 2],                                                     <L 488>
    var_77 = wp::extract(var_2, var_75, var_76);
    var_80 = wp::extract(var_2, var_78, var_79);
    var_81 = wp::add(var_80, var_64);
    var_84 = wp::extract(var_2, var_82, var_83);
    // H[2, 0], H[2, 1], H[2, 2] + prior,                                                     <L 489>
    var_87 = wp::extract(var_2, var_85, var_86);
    var_90 = wp::extract(var_2, var_88, var_89);
    var_93 = wp::extract(var_2, var_91, var_92);
    var_94 = wp::add(var_93, var_64);
    var_95 = wp::mat_t<3, 3, wp::float64>(var_68, var_71, var_74, var_77, var_81, var_84, var_87, var_90, var_94);
    // H_svd = svd_mat(                                                                       <L 499>
    // svd_scalar(H[0, 0]), svd_scalar(H[0, 1]), svd_scalar(H[0, 2]),                         <L 500>
    var_98 = wp::extract(var_95, var_96, var_97);
    var_99 = wp::float64(var_98);
    var_102 = wp::extract(var_95, var_100, var_101);
    var_103 = wp::float64(var_102);
    var_106 = wp::extract(var_95, var_104, var_105);
    var_107 = wp::float64(var_106);
    // svd_scalar(H[1, 0]), svd_scalar(H[1, 1]), svd_scalar(H[1, 2]),                         <L 501>
    var_110 = wp::extract(var_95, var_108, var_109);
    var_111 = wp::float64(var_110);
    var_114 = wp::extract(var_95, var_112, var_113);
    var_115 = wp::float64(var_114);
    var_118 = wp::extract(var_95, var_116, var_117);
    var_119 = wp::float64(var_118);
    // svd_scalar(H[2, 0]), svd_scalar(H[2, 1]), svd_scalar(H[2, 2]),                         <L 502>
    var_122 = wp::extract(var_95, var_120, var_121);
    var_123 = wp::float64(var_122);
    var_126 = wp::extract(var_95, var_124, var_125);
    var_127 = wp::float64(var_126);
    var_130 = wp::extract(var_95, var_128, var_129);
    var_131 = wp::float64(var_130);
    var_132 = wp::mat_t<3, 3, wp::float64>(var_99, var_103, var_107, var_111, var_115, var_119, var_123, var_127, var_131);
    // if wp.determinant(H_svd) < svd_scalar(0.0):                                            <L 505>
    var_133 = wp::determinant(var_132);
    var_134 = 0.0;
    var_135 = (var_133 < var_134);
    if (var_135) {
        // U = svd_mat()                                                                      <L 506>
        var_136 = wp::mat_t<3, 3, wp::float64>();
        // S = svd_vec()                                                                      <L 507>
        var_137 = wp::vec_t<3, wp::float64>();
        // V = svd_mat()                                                                      <L 508>
        var_138 = wp::mat_t<3, 3, wp::float64>();
        // wp.svd3(H_svd, U, S, V)                                                            <L 509>
        wp::svd3(var_132, var_136, var_137, var_138);
        // correction = svd_mat(                                                              <L 511>
        // svd_scalar(1.0), svd_scalar(0.0), svd_scalar(0.0),                                 <L 512>
        var_139 = 1.0;
        var_140 = 0.0;
        var_141 = 0.0;
        // svd_scalar(0.0), svd_scalar(1.0), svd_scalar(0.0),                                 <L 513>
        var_142 = 0.0;
        var_143 = 1.0;
        var_144 = 0.0;
        // svd_scalar(0.0), svd_scalar(0.0), svd_scalar(-1.0),                                <L 514>
        var_145 = 0.0;
        var_146 = 0.0;
        var_147 = -1.0;
        var_148 = wp::mat_t<3, 3, wp::float64>(var_139, var_140, var_141, var_142, var_143, var_144, var_145, var_146, var_147);
        // R_svd = U * correction * wp.transpose(V)                                           <L 517>
        var_149 = wp::mul(var_136, var_148);
        var_150 = wp::transpose(var_138);
        var_151 = wp::mul(var_149, var_150);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        // dtype_scalar(R_svd[0, 0]), dtype_scalar(R_svd[0, 1]), dtype_scalar(R_svd[0, 2]),       <L 520>
        var_154 = wp::extract(var_151, var_152, var_153);
        var_155 = wp::float64(var_154);
        var_158 = wp::extract(var_151, var_156, var_157);
        var_159 = wp::float64(var_158);
        var_162 = wp::extract(var_151, var_160, var_161);
        var_163 = wp::float64(var_162);
        // dtype_scalar(R_svd[1, 0]), dtype_scalar(R_svd[1, 1]), dtype_scalar(R_svd[1, 2]),       <L 521>
        var_166 = wp::extract(var_151, var_164, var_165);
        var_167 = wp::float64(var_166);
        var_170 = wp::extract(var_151, var_168, var_169);
        var_171 = wp::float64(var_170);
        var_174 = wp::extract(var_151, var_172, var_173);
        var_175 = wp::float64(var_174);
        // dtype_scalar(R_svd[2, 0]), dtype_scalar(R_svd[2, 1]), dtype_scalar(R_svd[2, 2]),       <L 522>
        var_178 = wp::extract(var_151, var_176, var_177);
        var_179 = wp::float64(var_178);
        var_182 = wp::extract(var_151, var_180, var_181);
        var_183 = wp::float64(var_182);
        var_186 = wp::extract(var_151, var_184, var_185);
        var_187 = wp::float64(var_186);
        var_188 = wp::mat_t<3, 3, wp::float64>(var_155, var_159, var_163, var_167, var_171, var_175, var_179, var_183, var_187);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        // wp::array_store(var_out_rotations, var_0, var_188);
        // return                                                                             <L 525>
        goto label0;
    }
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 527>
    var_191 = wp::extract(var_95, var_189, var_190);
    var_192 = wp::abs(var_191);
    var_195 = wp::extract(var_95, var_193, var_194);
    var_196 = wp::abs(var_195);
    var_197 = wp::add(var_192, var_196);
    var_200 = wp::extract(var_95, var_198, var_199);
    var_201 = wp::abs(var_200);
    var_202 = wp::add(var_197, var_201);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 528>
    var_205 = wp::extract(var_95, var_203, var_204);
    var_206 = wp::abs(var_205);
    var_209 = wp::extract(var_95, var_207, var_208);
    var_210 = wp::abs(var_209);
    var_211 = wp::add(var_206, var_210);
    var_214 = wp::extract(var_95, var_212, var_213);
    var_215 = wp::abs(var_214);
    var_216 = wp::add(var_211, var_215);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 529>
    var_219 = wp::extract(var_95, var_217, var_218);
    var_220 = wp::abs(var_219);
    var_223 = wp::extract(var_95, var_221, var_222);
    var_224 = wp::abs(var_223);
    var_225 = wp::add(var_220, var_224);
    var_228 = wp::extract(var_95, var_226, var_227);
    var_229 = wp::abs(var_228);
    var_230 = wp::add(var_225, var_229);
    // max_sum = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 530>
    var_231 = wp::max(var_216, var_230);
    var_232 = wp::max(var_202, var_231);
    var_233 = 1e-08;
    var_234 = wp::max(var_232, var_233);
    // R = H * (dtype_scalar(1.0) / max_sum)                                                  <L 531>
    var_235 = 1.0;
    var_236 = wp::div(var_235, var_234);
    var_237 = wp::mul(var_95, var_236);
    // for _ in range(30):                                                                    <L 533>
    var_238 = 0;
    // det = wp.determinant(R)                                                                <L 544>
    var_285 = wp::determinant(var_237);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 545>
    var_286 = 0.0;
    var_287 = (var_285 < var_286);
    var_288 = -1.0;
    var_289 = 1.0;
    var_290 = wp::where(var_287, var_288, var_289);
    // R = dtype_mat(                                                                         <L 547>
    // R[0, 0], R[0, 1], R[0, 2] * sign_factor,                                               <L 548>
    var_293 = wp::extract(var_237, var_291, var_292);
    var_296 = wp::extract(var_237, var_294, var_295);
    var_299 = wp::extract(var_237, var_297, var_298);
    var_300 = wp::mul(var_299, var_290);
    // R[1, 0], R[1, 1], R[1, 2] * sign_factor,                                               <L 549>
    var_303 = wp::extract(var_237, var_301, var_302);
    var_306 = wp::extract(var_237, var_304, var_305);
    var_309 = wp::extract(var_237, var_307, var_308);
    var_310 = wp::mul(var_309, var_290);
    // R[2, 0], R[2, 1], R[2, 2] * sign_factor,                                               <L 550>
    var_313 = wp::extract(var_237, var_311, var_312);
    var_316 = wp::extract(var_237, var_314, var_315);
    var_319 = wp::extract(var_237, var_317, var_318);
    var_320 = wp::mul(var_319, var_290);
    var_321 = wp::mat_t<3, 3, wp::float64>(var_293, var_296, var_300, var_303, var_306, var_310, var_313, var_316, var_320);
    // out_rotations[tid] = R                                                                 <L 553>
    // wp::array_store(var_out_rotations, var_0, var_321);
    //---------
    // reverse
    wp::adj_array_store(var_out_rotations, var_0, var_321, adj_out_rotations, adj_0, adj_321);
    // adj: out_rotations[tid] = R                                                            <L 553>
    wp::adj_mat_t(var_293, var_296, var_300, var_303, var_306, var_310, var_313, var_316, var_320, adj_293, adj_296, adj_300, adj_303, adj_306, adj_310, adj_313, adj_316, adj_320, adj_321);
    wp::adj_mul(var_319, var_290, adj_319, adj_290, adj_320);
    wp::adj_extract(var_237, var_317, var_318, adj_237, adj_317, adj_318, adj_319);
    wp::adj_extract(var_237, var_314, var_315, adj_237, adj_314, adj_315, adj_316);
    wp::adj_extract(var_237, var_311, var_312, adj_237, adj_311, adj_312, adj_313);
    // adj: R[2, 0], R[2, 1], R[2, 2] * sign_factor,                                          <L 550>
    wp::adj_mul(var_309, var_290, adj_309, adj_290, adj_310);
    wp::adj_extract(var_237, var_307, var_308, adj_237, adj_307, adj_308, adj_309);
    wp::adj_extract(var_237, var_304, var_305, adj_237, adj_304, adj_305, adj_306);
    wp::adj_extract(var_237, var_301, var_302, adj_237, adj_301, adj_302, adj_303);
    // adj: R[1, 0], R[1, 1], R[1, 2] * sign_factor,                                          <L 549>
    wp::adj_mul(var_299, var_290, adj_299, adj_290, adj_300);
    wp::adj_extract(var_237, var_297, var_298, adj_237, adj_297, adj_298, adj_299);
    wp::adj_extract(var_237, var_294, var_295, adj_237, adj_294, adj_295, adj_296);
    wp::adj_extract(var_237, var_291, var_292, adj_237, adj_291, adj_292, adj_293);
    // adj: R[0, 0], R[0, 1], R[0, 2] * sign_factor,                                          <L 548>
    // adj: R = dtype_mat(                                                                    <L 547>
    wp::adj_where(var_287, var_288, var_289, adj_287, adj_288, adj_289, adj_290);
    // adj: sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))  <L 545>
    wp::adj_determinant(var_237, adj_237, adj_285);
    // adj: det = wp.determinant(R)                                                           <L 544>
    var_238 = 29;
    start_for_1:;
    	if (var_238 < 0) goto end_for_1;
    	var_239 = var_238;
    	var_238 -= 1;
    	adj_240 = {};
    	adj_241 = {};
    	adj_242 = {};
    	adj_243 = {};
    	adj_244 = {};
    	adj_245 = {};
    	adj_246 = {};
    	adj_247 = {};
    	adj_248 = {};
    	adj_249 = {};
    	adj_250 = {};
    	adj_251 = {};
    	adj_252 = {};
    	adj_253 = {};
    	adj_254 = {};
    	adj_255 = {};
    	adj_256 = {};
    	adj_257 = {};
    	adj_258 = {};
    	adj_259 = {};
    	adj_260 = {};
    	adj_261 = {};
    	adj_262 = {};
    	adj_263 = {};
    	adj_264 = {};
    	adj_265 = {};
    	adj_266 = {};
    	adj_267 = {};
    	adj_268 = {};
    	adj_269 = {};
    	adj_270 = {};
    	adj_271 = {};
    	adj_272 = {};
    	adj_273 = {};
    	adj_274 = {};
    	adj_275 = {};
    	adj_276 = {};
    	adj_277 = {};
    	adj_278 = {};
    	adj_279 = {};
    	adj_280 = {};
    	adj_281 = {};
    	adj_282 = {};
    	adj_283 = {};
    	adj_284 = {};
        // RT_R = wp.transpose(R) * R                                                         <L 534>
        var_240 = wp::transpose(var_237);
        var_241 = wp::mul(var_240, var_237);
        // term = dtype_mat(                                                                  <L 536>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 537>
        var_242 = 3.0;
        var_245 = wp::extract(var_241, var_243, var_244);
        var_246 = wp::sub(var_242, var_245);
        var_249 = wp::extract(var_241, var_247, var_248);
        var_250 = wp::neg(var_249);
        var_253 = wp::extract(var_241, var_251, var_252);
        var_254 = wp::neg(var_253);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 538>
        var_257 = wp::extract(var_241, var_255, var_256);
        var_258 = wp::neg(var_257);
        var_259 = 3.0;
        var_262 = wp::extract(var_241, var_260, var_261);
        var_263 = wp::sub(var_259, var_262);
        var_266 = wp::extract(var_241, var_264, var_265);
        var_267 = wp::neg(var_266);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2],                          <L 539>
        var_270 = wp::extract(var_241, var_268, var_269);
        var_271 = wp::neg(var_270);
        var_274 = wp::extract(var_241, var_272, var_273);
        var_275 = wp::neg(var_274);
        var_276 = 3.0;
        var_279 = wp::extract(var_241, var_277, var_278);
        var_280 = wp::sub(var_276, var_279);
        var_281 = wp::mat_t<3, 3, wp::float64>(var_246, var_250, var_254, var_258, var_263, var_267, var_271, var_275, var_280);
        // R = R * term * dtype_scalar(0.5)                                                   <L 542>
        var_282 = wp::mul(var_237, var_281);
        var_283 = 0.5;
        var_284 = wp::mul(var_282, var_283);
        wp::assign(var_237, var_284);
        wp::adj_assign(var_237, var_284, adj_237, adj_284);
        wp::adj_mul(var_282, var_283, adj_282, adj_283, adj_284);
        wp::adj_mul(var_237, var_281, adj_237, adj_281, adj_282);
        // adj: R = R * term * dtype_scalar(0.5)                                              <L 542>
        wp::adj_mat_t(var_246, var_250, var_254, var_258, var_263, var_267, var_271, var_275, var_280, adj_246, adj_250, adj_254, adj_258, adj_263, adj_267, adj_271, adj_275, adj_280, adj_281);
        wp::adj_sub(var_276, var_279, adj_276, adj_279, adj_280);
        wp::adj_extract(var_241, var_277, var_278, adj_241, adj_277, adj_278, adj_279);
        wp::adj_neg(var_274, adj_274, adj_275);
        wp::adj_extract(var_241, var_272, var_273, adj_241, adj_272, adj_273, adj_274);
        wp::adj_neg(var_270, adj_270, adj_271);
        wp::adj_extract(var_241, var_268, var_269, adj_241, adj_268, adj_269, adj_270);
        // adj: -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2],                     <L 539>
        wp::adj_neg(var_266, adj_266, adj_267);
        wp::adj_extract(var_241, var_264, var_265, adj_241, adj_264, adj_265, adj_266);
        wp::adj_sub(var_259, var_262, adj_259, adj_262, adj_263);
        wp::adj_extract(var_241, var_260, var_261, adj_241, adj_260, adj_261, adj_262);
        wp::adj_neg(var_257, adj_257, adj_258);
        wp::adj_extract(var_241, var_255, var_256, adj_241, adj_255, adj_256, adj_257);
        // adj: -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                     <L 538>
        wp::adj_neg(var_253, adj_253, adj_254);
        wp::adj_extract(var_241, var_251, var_252, adj_241, adj_251, adj_252, adj_253);
        wp::adj_neg(var_249, adj_249, adj_250);
        wp::adj_extract(var_241, var_247, var_248, adj_241, adj_247, adj_248, adj_249);
        wp::adj_sub(var_242, var_245, adj_242, adj_245, adj_246);
        wp::adj_extract(var_241, var_243, var_244, adj_241, adj_243, adj_244, adj_245);
        // adj: dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                     <L 537>
        // adj: term = dtype_mat(                                                             <L 536>
        wp::adj_mul(var_240, var_237, adj_240, adj_237, adj_241);
        wp::adj_transpose(var_237, adj_237, adj_240);
        // adj: RT_R = wp.transpose(R) * R                                                    <L 534>
    	goto start_for_1;
    end_for_1:;
    // adj: for _ in range(30):                                                               <L 533>
    wp::adj_mul(var_95, var_236, adj_95, adj_236, adj_237);
    wp::adj_div(var_235, var_234, var_236, adj_235, adj_234, adj_236);
    // adj: R = H * (dtype_scalar(1.0) / max_sum)                                             <L 531>
    wp::adj_max(var_232, var_233, adj_232, adj_233, adj_234);
    wp::adj_max(var_202, var_231, adj_202, adj_231, adj_232);
    wp::adj_max(var_216, var_230, adj_216, adj_230, adj_231);
    // adj: max_sum = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))  <L 530>
    wp::adj_add(var_225, var_229, adj_225, adj_229, adj_230);
    wp::adj_abs(var_228, adj_228, adj_229);
    wp::adj_extract(var_95, var_226, var_227, adj_95, adj_226, adj_227, adj_228);
    wp::adj_add(var_220, var_224, adj_220, adj_224, adj_225);
    wp::adj_abs(var_223, adj_223, adj_224);
    wp::adj_extract(var_95, var_221, var_222, adj_95, adj_221, adj_222, adj_223);
    wp::adj_abs(var_219, adj_219, adj_220);
    wp::adj_extract(var_95, var_217, var_218, adj_95, adj_217, adj_218, adj_219);
    // adj: row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                    <L 529>
    wp::adj_add(var_211, var_215, adj_211, adj_215, adj_216);
    wp::adj_abs(var_214, adj_214, adj_215);
    wp::adj_extract(var_95, var_212, var_213, adj_95, adj_212, adj_213, adj_214);
    wp::adj_add(var_206, var_210, adj_206, adj_210, adj_211);
    wp::adj_abs(var_209, adj_209, adj_210);
    wp::adj_extract(var_95, var_207, var_208, adj_95, adj_207, adj_208, adj_209);
    wp::adj_abs(var_205, adj_205, adj_206);
    wp::adj_extract(var_95, var_203, var_204, adj_95, adj_203, adj_204, adj_205);
    // adj: row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                    <L 528>
    wp::adj_add(var_197, var_201, adj_197, adj_201, adj_202);
    wp::adj_abs(var_200, adj_200, adj_201);
    wp::adj_extract(var_95, var_198, var_199, adj_95, adj_198, adj_199, adj_200);
    wp::adj_add(var_192, var_196, adj_192, adj_196, adj_197);
    wp::adj_abs(var_195, adj_195, adj_196);
    wp::adj_extract(var_95, var_193, var_194, adj_95, adj_193, adj_194, adj_195);
    wp::adj_abs(var_191, adj_191, adj_192);
    wp::adj_extract(var_95, var_189, var_190, adj_95, adj_189, adj_190, adj_191);
    // adj: row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                    <L 527>
    if (var_135) {
        label0:;
        // adj: return                                                                        <L 525>
        wp::adj_array_store(var_out_rotations, var_0, var_188, adj_out_rotations, adj_0, adj_188);
        // adj: out_rotations[tid] = dtype_mat(                                               <L 519>
        wp::adj_mat_t(var_155, var_159, var_163, var_167, var_171, var_175, var_179, var_183, var_187, adj_155, adj_159, adj_163, adj_167, adj_171, adj_175, adj_179, adj_183, adj_187, adj_188);
        wp::adj_float64(var_186, adj_186, adj_187);
        wp::adj_extract(var_151, var_184, var_185, adj_151, adj_184, adj_185, adj_186);
        wp::adj_float64(var_182, adj_182, adj_183);
        wp::adj_extract(var_151, var_180, var_181, adj_151, adj_180, adj_181, adj_182);
        wp::adj_float64(var_178, adj_178, adj_179);
        wp::adj_extract(var_151, var_176, var_177, adj_151, adj_176, adj_177, adj_178);
        // adj: dtype_scalar(R_svd[2, 0]), dtype_scalar(R_svd[2, 1]), dtype_scalar(R_svd[2, 2]),  <L 522>
        wp::adj_float64(var_174, adj_174, adj_175);
        wp::adj_extract(var_151, var_172, var_173, adj_151, adj_172, adj_173, adj_174);
        wp::adj_float64(var_170, adj_170, adj_171);
        wp::adj_extract(var_151, var_168, var_169, adj_151, adj_168, adj_169, adj_170);
        wp::adj_float64(var_166, adj_166, adj_167);
        wp::adj_extract(var_151, var_164, var_165, adj_151, adj_164, adj_165, adj_166);
        // adj: dtype_scalar(R_svd[1, 0]), dtype_scalar(R_svd[1, 1]), dtype_scalar(R_svd[1, 2]),  <L 521>
        wp::adj_float64(var_162, adj_162, adj_163);
        wp::adj_extract(var_151, var_160, var_161, adj_151, adj_160, adj_161, adj_162);
        wp::adj_float64(var_158, adj_158, adj_159);
        wp::adj_extract(var_151, var_156, var_157, adj_151, adj_156, adj_157, adj_158);
        wp::adj_float64(var_154, adj_154, adj_155);
        wp::adj_extract(var_151, var_152, var_153, adj_151, adj_152, adj_153, adj_154);
        // adj: dtype_scalar(R_svd[0, 0]), dtype_scalar(R_svd[0, 1]), dtype_scalar(R_svd[0, 2]),  <L 520>
        // adj: out_rotations[tid] = dtype_mat(                                               <L 519>
        wp::adj_mul(var_149, var_150, adj_149, adj_150, adj_151);
        wp::adj_transpose(var_138, adj_138, adj_150);
        wp::adj_mul(var_136, var_148, adj_136, adj_148, adj_149);
        // adj: R_svd = U * correction * wp.transpose(V)                                      <L 517>
        wp::adj_mat_t(var_139, var_140, var_141, var_142, var_143, var_144, var_145, var_146, var_147, adj_139, adj_140, adj_141, adj_142, adj_143, adj_144, adj_145, adj_146, adj_147, adj_148);
        // adj: svd_scalar(0.0), svd_scalar(0.0), svd_scalar(-1.0),                           <L 514>
        // adj: svd_scalar(0.0), svd_scalar(1.0), svd_scalar(0.0),                            <L 513>
        // adj: svd_scalar(1.0), svd_scalar(0.0), svd_scalar(0.0),                            <L 512>
        // adj: correction = svd_mat(                                                         <L 511>
        wp::adj_svd3(var_132, var_136, var_137, var_138, adj_132, adj_136, adj_137, adj_138);
        // adj: wp.svd3(H_svd, U, S, V)                                                       <L 509>
        // adj: V = svd_mat()                                                                 <L 508>
        // adj: S = svd_vec()                                                                 <L 507>
        // adj: U = svd_mat()                                                                 <L 506>
    }
    wp::adj_determinant(var_132, adj_132, adj_133);
    // adj: if wp.determinant(H_svd) < svd_scalar(0.0):                                       <L 505>
    wp::adj_mat_t(var_99, var_103, var_107, var_111, var_115, var_119, var_123, var_127, var_131, adj_99, adj_103, adj_107, adj_111, adj_115, adj_119, adj_123, adj_127, adj_131, adj_132);
    wp::adj_float64(var_130, adj_130, adj_131);
    wp::adj_extract(var_95, var_128, var_129, adj_95, adj_128, adj_129, adj_130);
    wp::adj_float64(var_126, adj_126, adj_127);
    wp::adj_extract(var_95, var_124, var_125, adj_95, adj_124, adj_125, adj_126);
    wp::adj_float64(var_122, adj_122, adj_123);
    wp::adj_extract(var_95, var_120, var_121, adj_95, adj_120, adj_121, adj_122);
    // adj: svd_scalar(H[2, 0]), svd_scalar(H[2, 1]), svd_scalar(H[2, 2]),                    <L 502>
    wp::adj_float64(var_118, adj_118, adj_119);
    wp::adj_extract(var_95, var_116, var_117, adj_95, adj_116, adj_117, adj_118);
    wp::adj_float64(var_114, adj_114, adj_115);
    wp::adj_extract(var_95, var_112, var_113, adj_95, adj_112, adj_113, adj_114);
    wp::adj_float64(var_110, adj_110, adj_111);
    wp::adj_extract(var_95, var_108, var_109, adj_95, adj_108, adj_109, adj_110);
    // adj: svd_scalar(H[1, 0]), svd_scalar(H[1, 1]), svd_scalar(H[1, 2]),                    <L 501>
    wp::adj_float64(var_106, adj_106, adj_107);
    wp::adj_extract(var_95, var_104, var_105, adj_95, adj_104, adj_105, adj_106);
    wp::adj_float64(var_102, adj_102, adj_103);
    wp::adj_extract(var_95, var_100, var_101, adj_95, adj_100, adj_101, adj_102);
    wp::adj_float64(var_98, adj_98, adj_99);
    wp::adj_extract(var_95, var_96, var_97, adj_95, adj_96, adj_97, adj_98);
    // adj: svd_scalar(H[0, 0]), svd_scalar(H[0, 1]), svd_scalar(H[0, 2]),                    <L 500>
    // adj: H_svd = svd_mat(                                                                  <L 499>
    wp::adj_mat_t(var_68, var_71, var_74, var_77, var_81, var_84, var_87, var_90, var_94, adj_68, adj_71, adj_74, adj_77, adj_81, adj_84, adj_87, adj_90, adj_94, adj_95);
    wp::adj_add(var_93, var_64, adj_93, adj_64, adj_94);
    wp::adj_extract(var_2, var_91, var_92, adj_2, adj_91, adj_92, adj_93);
    wp::adj_extract(var_2, var_88, var_89, adj_2, adj_88, adj_89, adj_90);
    wp::adj_extract(var_2, var_85, var_86, adj_2, adj_85, adj_86, adj_87);
    // adj: H[2, 0], H[2, 1], H[2, 2] + prior,                                                <L 489>
    wp::adj_extract(var_2, var_82, var_83, adj_2, adj_82, adj_83, adj_84);
    wp::adj_add(var_80, var_64, adj_80, adj_64, adj_81);
    wp::adj_extract(var_2, var_78, var_79, adj_2, adj_78, adj_79, adj_80);
    wp::adj_extract(var_2, var_75, var_76, adj_2, adj_75, adj_76, adj_77);
    // adj: H[1, 0], H[1, 1] + prior, H[1, 2],                                                <L 488>
    wp::adj_extract(var_2, var_72, var_73, adj_2, adj_72, adj_73, adj_74);
    wp::adj_extract(var_2, var_69, var_70, adj_2, adj_69, adj_70, adj_71);
    wp::adj_add(var_67, var_64, adj_67, adj_64, adj_68);
    wp::adj_extract(var_2, var_65, var_66, adj_2, adj_65, adj_66, adj_67);
    // adj: H[0, 0] + prior, H[0, 1], H[0, 2],                                                <L 487>
    // adj: H = dtype_mat(                                                                    <L 486>
    wp::adj_mul(var_63, var_49, adj_63, adj_49, adj_64);
    wp::adj_mul(var_62, var_61, adj_62, adj_61, adj_63);
    // adj: prior = dtype_scalar(0.05) * rank_weight * prior_scale                            <L 480>
    wp::adj_clamp(var_58, var_59, var_60, adj_58, adj_59, adj_60, adj_61);
    // adj: dtype_scalar(1.0),                                                                <L 478>
    // adj: dtype_scalar(0.0),                                                                <L 477>
    wp::adj_div(var_56, var_57, var_58, adj_56, adj_57, adj_58);
    wp::adj_sub(var_55, var_54, adj_55, adj_54, adj_56);
    // adj: (dtype_scalar(1.0e-6) - volume_score) / dtype_scalar(1.0e-6),                     <L 476>
    // adj: rank_weight = wp.clamp(                                                           <L 475>
    wp::adj_div(var_51, var_53, var_54, adj_51, adj_53, adj_54);
    wp::adj_mul(var_52, var_49, adj_52, adj_49, adj_53);
    wp::adj_mul(var_49, var_49, adj_49, adj_49, adj_52);
    wp::adj_abs(var_50, adj_50, adj_51);
    wp::adj_determinant(var_2, adj_2, adj_50);
    // adj: volume_score = wp.abs(wp.determinant(H)) / (prior_scale * prior_scale * prior_scale)  <L 474>
    wp::adj_max(var_47, var_48, adj_47, adj_48, adj_49);
    wp::adj_max(var_17, var_46, adj_17, adj_46, adj_47);
    wp::adj_max(var_31, var_45, adj_31, adj_45, adj_46);
    // adj: prior_scale = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))  <L 473>
    wp::adj_add(var_40, var_44, adj_40, adj_44, adj_45);
    wp::adj_abs(var_43, adj_43, adj_44);
    wp::adj_extract(var_2, var_41, var_42, adj_2, adj_41, adj_42, adj_43);
    wp::adj_add(var_35, var_39, adj_35, adj_39, adj_40);
    wp::adj_abs(var_38, adj_38, adj_39);
    wp::adj_extract(var_2, var_36, var_37, adj_2, adj_36, adj_37, adj_38);
    wp::adj_abs(var_34, adj_34, adj_35);
    wp::adj_extract(var_2, var_32, var_33, adj_2, adj_32, adj_33, adj_34);
    // adj: row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                    <L 472>
    wp::adj_add(var_26, var_30, adj_26, adj_30, adj_31);
    wp::adj_abs(var_29, adj_29, adj_30);
    wp::adj_extract(var_2, var_27, var_28, adj_2, adj_27, adj_28, adj_29);
    wp::adj_add(var_21, var_25, adj_21, adj_25, adj_26);
    wp::adj_abs(var_24, adj_24, adj_25);
    wp::adj_extract(var_2, var_22, var_23, adj_2, adj_22, adj_23, adj_24);
    wp::adj_abs(var_20, adj_20, adj_21);
    wp::adj_extract(var_2, var_18, var_19, adj_2, adj_18, adj_19, adj_20);
    // adj: row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                    <L 471>
    wp::adj_add(var_12, var_16, adj_12, adj_16, adj_17);
    wp::adj_abs(var_15, adj_15, adj_16);
    wp::adj_extract(var_2, var_13, var_14, adj_2, adj_13, adj_14, adj_15);
    wp::adj_add(var_7, var_11, adj_7, adj_11, adj_12);
    wp::adj_abs(var_10, adj_10, adj_11);
    wp::adj_extract(var_2, var_8, var_9, adj_2, adj_8, adj_9, adj_10);
    wp::adj_abs(var_6, adj_6, adj_7);
    wp::adj_extract(var_2, var_4, var_5, adj_2, adj_4, adj_5, adj_6);
    // adj: row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                    <L 470>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_cov_matrices, var_0, adj_cov_matrices, adj_0, adj_1);
    // adj: H = cov_matrices[tid]                                                             <L 468>
    // adj: tid = wp.tid()                                                                    <L 467>
    // adj: def compute_rotations_auto(                                                       <L 463>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_args)
{
    _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b *_wp_adj_args)
{
    _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_548b3a0b_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 {
    wp::array_t<wp::vec_t<3, wp::float16>> tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float16>> src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.tgt_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_args.src_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float16>> var_tgt_vecs = _wp_args->tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float16>> var_src_vecs = _wp_args->src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::vec_t<3, wp::float16>* var_1;
    wp::vec_t<3, wp::float16> var_2;
    wp::vec_t<3, wp::float16> var_3;
    wp::vec_t<3, wp::float16>* var_4;
    wp::vec_t<3, wp::float16> var_5;
    wp::vec_t<3, wp::float16> var_6;
    const wp::float32 var_7 = 1e-08;
    wp::float16 var_8;
    wp::float16 var_9;
    wp::float16 var_10;
    wp::float16 var_11;
    wp::vec_t<3, wp::float16> var_12;
    wp::float16 var_13;
    wp::vec_t<3, wp::float16> var_14;
    wp::float16 var_15;
    const wp::float32 var_16 = -1.0;
    wp::float16 var_17;
    const wp::float32 var_18 = 1.0;
    wp::float16 var_19;
    wp::float16 var_20;
    wp::vec_t<3, wp::float16> var_21;
    const wp::float32 var_22 = -1.0;
    wp::float16 var_23;
    const wp::float32 var_24 = 1e-06;
    wp::float16 var_25;
    wp::float16 var_26;
    bool var_27;
    const wp::float32 var_28 = 0.0;
    wp::float16 var_29;
    const wp::float32 var_30 = 0.0;
    wp::float16 var_31;
    const wp::float32 var_32 = 0.0;
    wp::float16 var_33;
    wp::vec_t<3, wp::float16> var_34;
    const wp::int32 var_35 = 0;
    wp::float16 var_36;
    wp::float16 var_37;
    const wp::float32 var_38 = 0.6;
    wp::float16 var_39;
    bool var_40;
    const wp::float32 var_41 = 0.0;
    wp::float16 var_42;
    const wp::float32 var_43 = 1.0;
    wp::float16 var_44;
    const wp::float32 var_45 = 0.0;
    wp::float16 var_46;
    wp::vec_t<3, wp::float16> var_47;
    wp::vec_t<3, wp::float16> var_48;
    const wp::float32 var_49 = 1.0;
    wp::float16 var_50;
    const wp::float32 var_51 = 0.0;
    wp::float16 var_52;
    const wp::float32 var_53 = 0.0;
    wp::float16 var_54;
    wp::vec_t<3, wp::float16> var_55;
    wp::vec_t<3, wp::float16> var_56;
    wp::vec_t<3, wp::float16> var_57;
    wp::float16 var_58;
    wp::vec_t<3, wp::float16> var_59;
    const wp::float32 var_60 = 2.0;
    wp::float16 var_61;
    const wp::int32 var_62 = 0;
    wp::float16 var_63;
    wp::float16 var_64;
    const wp::int32 var_65 = 0;
    wp::float16 var_66;
    wp::float16 var_67;
    const wp::float32 var_68 = 2.0;
    wp::float16 var_69;
    const wp::int32 var_70 = 1;
    wp::float16 var_71;
    wp::float16 var_72;
    const wp::int32 var_73 = 1;
    wp::float16 var_74;
    wp::float16 var_75;
    const wp::float32 var_76 = 2.0;
    wp::float16 var_77;
    const wp::int32 var_78 = 2;
    wp::float16 var_79;
    wp::float16 var_80;
    const wp::int32 var_81 = 2;
    wp::float16 var_82;
    wp::float16 var_83;
    const wp::float32 var_84 = 2.0;
    wp::float16 var_85;
    const wp::int32 var_86 = 0;
    wp::float16 var_87;
    wp::float16 var_88;
    const wp::int32 var_89 = 1;
    wp::float16 var_90;
    wp::float16 var_91;
    const wp::float32 var_92 = 2.0;
    wp::float16 var_93;
    const wp::int32 var_94 = 0;
    wp::float16 var_95;
    wp::float16 var_96;
    const wp::int32 var_97 = 2;
    wp::float16 var_98;
    wp::float16 var_99;
    const wp::float32 var_100 = 2.0;
    wp::float16 var_101;
    const wp::int32 var_102 = 1;
    wp::float16 var_103;
    wp::float16 var_104;
    const wp::int32 var_105 = 2;
    wp::float16 var_106;
    wp::float16 var_107;
    const wp::float32 var_108 = 1.0;
    wp::float16 var_109;
    wp::float16 var_110;
    const wp::float32 var_111 = 1.0;
    wp::float16 var_112;
    wp::float16 var_113;
    const wp::float32 var_114 = 1.0;
    wp::float16 var_115;
    wp::float16 var_116;
    wp::mat_t<3, 3, wp::float16> var_117;
    const wp::float32 var_118 = 1.0;
    wp::float16 var_119;
    const wp::float32 var_120 = 1.0;
    wp::float16 var_121;
    wp::float16 var_122;
    wp::float16 var_123;
    const wp::int32 var_124 = 0;
    wp::float16 var_125;
    const wp::int32 var_126 = 1;
    wp::float16 var_127;
    const wp::int32 var_128 = 2;
    wp::float16 var_129;
    const wp::float32 var_130 = 0.0;
    wp::float16 var_131;
    wp::float16 var_132;
    const wp::float32 var_133 = 0.0;
    wp::float16 var_134;
    wp::float16 var_135;
    wp::float16 var_136;
    const wp::float32 var_137 = 0.0;
    wp::float16 var_138;
    wp::mat_t<3, 3, wp::float16> var_139;
    wp::mat_t<3, 3, wp::float16> var_140;
    const wp::float32 var_141 = 1.0;
    wp::float16 var_142;
    const wp::float32 var_143 = 0.0;
    wp::float16 var_144;
    const wp::float32 var_145 = 0.0;
    wp::float16 var_146;
    const wp::float32 var_147 = 0.0;
    wp::float16 var_148;
    const wp::float32 var_149 = 1.0;
    wp::float16 var_150;
    const wp::float32 var_151 = 0.0;
    wp::float16 var_152;
    const wp::float32 var_153 = 0.0;
    wp::float16 var_154;
    const wp::float32 var_155 = 0.0;
    wp::float16 var_156;
    const wp::float32 var_157 = 1.0;
    wp::float16 var_158;
    wp::mat_t<3, 3, wp::float16> var_159;
    wp::mat_t<3, 3, wp::float16> var_160;
    wp::mat_t<3, 3, wp::float16> var_161;
    wp::mat_t<3, 3, wp::float16> var_162;
    //---------
    // forward
    // def compute_rodrigues_rotation(                                                        <L 140>
    // tid = wp.tid()                                                                         <L 145>
    var_0 = builtin_tid1d();
    // a = src_vecs[tid]                                                                      <L 149>
    var_1 = wp::address(var_src_vecs, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // b = tgt_vecs[tid]                                                                      <L 150>
    var_4 = wp::address(var_tgt_vecs, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // eps = dtype_scalar(1e-8)                                                               <L 152>
    var_8 = wp::float16(var_7);
    // a_len = wp.length(a)                                                                   <L 156>
    var_9 = wp::length(var_2);
    // b_len = wp.length(b)                                                                   <L 157>
    var_10 = wp::length(var_5);
    // a_unit = a / wp.max(a_len, eps)                                                        <L 158>
    var_11 = wp::max(var_9, var_8);
    var_12 = wp::div(var_2, var_11);
    // b_unit = b / wp.max(b_len, eps)                                                        <L 159>
    var_13 = wp::max(var_10, var_8);
    var_14 = wp::div(var_5, var_13);
    // dot = wp.dot(a_unit, b_unit)                                                           <L 163>
    var_15 = wp::dot(var_12, var_14);
    // dot = wp.clamp(dot, dtype_scalar(-1.0), dtype_scalar(1.0))                             <L 164>
    var_17 = wp::float16(var_16);
    var_19 = wp::float16(var_18);
    var_20 = wp::clamp(var_15, var_17, var_19);
    // axis_vec = wp.cross(a_unit, b_unit)                                                    <L 167>
    var_21 = wp::cross(var_12, var_14);
    // if dot < dtype_scalar(-1.0) + dtype_scalar(1e-6):                                      <L 175>
    var_23 = wp::float16(var_22);
    var_25 = wp::float16(var_24);
    var_26 = wp::add(var_23, var_25);
    var_27 = (var_20 < var_26);
    if (var_27) {
        // perp_axis = dtype_vec(dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0))       <L 182>
        var_29 = wp::float16(var_28);
        var_31 = wp::float16(var_30);
        var_33 = wp::float16(var_32);
        var_34 = wp::vec_t<3, wp::float16>(var_29, var_31, var_33);
        // if wp.abs(a_unit[0]) > dtype_scalar(0.6):                                          <L 184>
        var_36 = wp::extract(var_12, var_35);
        var_37 = wp::abs(var_36);
        var_39 = wp::float16(var_38);
        var_40 = (var_37 > var_39);
        if (var_40) {
            // perp_axis = wp.cross(                                                          <L 186>
            // a_unit,                                                                        <L 187>
            // dtype_vec(dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0)),            <L 188>
            var_42 = wp::float16(var_41);
            var_44 = wp::float16(var_43);
            var_46 = wp::float16(var_45);
            var_47 = wp::vec_t<3, wp::float16>(var_42, var_44, var_46);
            var_48 = wp::cross(var_12, var_47);
        }
        if (!var_40) {
            // perp_axis = wp.cross(                                                          <L 192>
            // a_unit,                                                                        <L 193>
            // dtype_vec(dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0)),            <L 194>
            var_50 = wp::float16(var_49);
            var_52 = wp::float16(var_51);
            var_54 = wp::float16(var_53);
            var_55 = wp::vec_t<3, wp::float16>(var_50, var_52, var_54);
            var_56 = wp::cross(var_12, var_55);
        }
        var_57 = wp::where(var_40, var_48, var_56);
        // u = perp_axis / wp.length(perp_axis)                                               <L 198>
        var_58 = wp::length(var_57);
        var_59 = wp::div(var_57, var_58);
        // xx = dtype_scalar(2.0) * u[0] * u[0]                                               <L 202>
        var_61 = wp::float16(var_60);
        var_63 = wp::extract(var_59, var_62);
        var_64 = wp::mul(var_61, var_63);
        var_66 = wp::extract(var_59, var_65);
        var_67 = wp::mul(var_64, var_66);
        // yy = dtype_scalar(2.0) * u[1] * u[1]                                               <L 203>
        var_69 = wp::float16(var_68);
        var_71 = wp::extract(var_59, var_70);
        var_72 = wp::mul(var_69, var_71);
        var_74 = wp::extract(var_59, var_73);
        var_75 = wp::mul(var_72, var_74);
        // zz = dtype_scalar(2.0) * u[2] * u[2]                                               <L 204>
        var_77 = wp::float16(var_76);
        var_79 = wp::extract(var_59, var_78);
        var_80 = wp::mul(var_77, var_79);
        var_82 = wp::extract(var_59, var_81);
        var_83 = wp::mul(var_80, var_82);
        // xy = dtype_scalar(2.0) * u[0] * u[1]                                               <L 205>
        var_85 = wp::float16(var_84);
        var_87 = wp::extract(var_59, var_86);
        var_88 = wp::mul(var_85, var_87);
        var_90 = wp::extract(var_59, var_89);
        var_91 = wp::mul(var_88, var_90);
        // xz = dtype_scalar(2.0) * u[0] * u[2]                                               <L 206>
        var_93 = wp::float16(var_92);
        var_95 = wp::extract(var_59, var_94);
        var_96 = wp::mul(var_93, var_95);
        var_98 = wp::extract(var_59, var_97);
        var_99 = wp::mul(var_96, var_98);
        // yz = dtype_scalar(2.0) * u[1] * u[2]                                               <L 207>
        var_101 = wp::float16(var_100);
        var_103 = wp::extract(var_59, var_102);
        var_104 = wp::mul(var_101, var_103);
        var_106 = wp::extract(var_59, var_105);
        var_107 = wp::mul(var_104, var_106);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        // xx - dtype_scalar(1.0), xy, xz,                                                    <L 211>
        var_109 = wp::float16(var_108);
        var_110 = wp::sub(var_67, var_109);
        // xy, yy - dtype_scalar(1.0), yz,                                                    <L 212>
        var_112 = wp::float16(var_111);
        var_113 = wp::sub(var_75, var_112);
        // xz, yz, zz - dtype_scalar(1.0)                                                     <L 213>
        var_115 = wp::float16(var_114);
        var_116 = wp::sub(var_83, var_115);
        var_117 = wp::mat_t<3, 3, wp::float16>(var_110, var_91, var_99, var_91, var_113, var_107, var_99, var_107, var_116);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        wp::array_store(var_out_rotations, var_0, var_117);
    }
    if (!var_27) {
        // factor = dtype_scalar(1.0) / (dtype_scalar(1.0) + dot)                             <L 220>
        var_119 = wp::float16(var_118);
        var_121 = wp::float16(var_120);
        var_122 = wp::add(var_121, var_20);
        var_123 = wp::div(var_119, var_122);
        // kx = axis_vec[0]                                                                   <L 223>
        var_125 = wp::extract(var_21, var_124);
        // ky = axis_vec[1]                                                                   <L 224>
        var_127 = wp::extract(var_21, var_126);
        // kz = axis_vec[2]                                                                   <L 225>
        var_129 = wp::extract(var_21, var_128);
        // K = dtype_mat(                                                                     <L 239>
        // dtype_scalar(0.0), -kz, ky,                                                        <L 240>
        var_131 = wp::float16(var_130);
        var_132 = wp::neg(var_129);
        // kz, dtype_scalar(0.0), -kx,                                                        <L 241>
        var_134 = wp::float16(var_133);
        var_135 = wp::neg(var_125);
        // -ky, kx, dtype_scalar(0.0)                                                         <L 242>
        var_136 = wp::neg(var_127);
        var_138 = wp::float16(var_137);
        var_139 = wp::mat_t<3, 3, wp::float16>(var_131, var_132, var_127, var_129, var_134, var_135, var_136, var_125, var_138);
        // K2 = K * K                                                                         <L 246>
        var_140 = wp::mul(var_139, var_139);
        // eye = dtype_mat(                                                                   <L 248>
        // dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 249>
        var_142 = wp::float16(var_141);
        var_144 = wp::float16(var_143);
        var_146 = wp::float16(var_145);
        // dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                           <L 250>
        var_148 = wp::float16(var_147);
        var_150 = wp::float16(var_149);
        var_152 = wp::float16(var_151);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(1.0)                            <L 251>
        var_154 = wp::float16(var_153);
        var_156 = wp::float16(var_155);
        var_158 = wp::float16(var_157);
        var_159 = wp::mat_t<3, 3, wp::float16>(var_142, var_144, var_146, var_148, var_150, var_152, var_154, var_156, var_158);
        // out_rotations[tid] = eye + K + factor * K2                                         <L 255>
        var_160 = wp::add(var_159, var_139);
        var_161 = wp::mul(var_123, var_140);
        var_162 = wp::add(var_160, var_161);
        wp::array_store(var_out_rotations, var_0, var_162);
    }
}



template <bool wp_linear_contiguous>
static void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 wp_contiguous_args;
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.tgt_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_adj_args.tgt_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_args.src_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_adj_args.src_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float16>> var_tgt_vecs = _wp_args->tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float16>> var_src_vecs = _wp_args->src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::vec_t<3, wp::float16>> adj_tgt_vecs = _wp_adj_args->tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float16>> adj_src_vecs = _wp_adj_args->src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::vec_t<3, wp::float16>* var_1;
    wp::vec_t<3, wp::float16> var_2;
    wp::vec_t<3, wp::float16> var_3;
    wp::vec_t<3, wp::float16>* var_4;
    wp::vec_t<3, wp::float16> var_5;
    wp::vec_t<3, wp::float16> var_6;
    const wp::float32 var_7 = 1e-08;
    wp::float16 var_8;
    wp::float16 var_9;
    wp::float16 var_10;
    wp::float16 var_11;
    wp::vec_t<3, wp::float16> var_12;
    wp::float16 var_13;
    wp::vec_t<3, wp::float16> var_14;
    wp::float16 var_15;
    const wp::float32 var_16 = -1.0;
    wp::float16 var_17;
    const wp::float32 var_18 = 1.0;
    wp::float16 var_19;
    wp::float16 var_20;
    wp::vec_t<3, wp::float16> var_21;
    const wp::float32 var_22 = -1.0;
    wp::float16 var_23;
    const wp::float32 var_24 = 1e-06;
    wp::float16 var_25;
    wp::float16 var_26;
    bool var_27;
    const wp::float32 var_28 = 0.0;
    wp::float16 var_29;
    const wp::float32 var_30 = 0.0;
    wp::float16 var_31;
    const wp::float32 var_32 = 0.0;
    wp::float16 var_33;
    wp::vec_t<3, wp::float16> var_34;
    const wp::int32 var_35 = 0;
    wp::float16 var_36;
    wp::float16 var_37;
    const wp::float32 var_38 = 0.6;
    wp::float16 var_39;
    bool var_40;
    const wp::float32 var_41 = 0.0;
    wp::float16 var_42;
    const wp::float32 var_43 = 1.0;
    wp::float16 var_44;
    const wp::float32 var_45 = 0.0;
    wp::float16 var_46;
    wp::vec_t<3, wp::float16> var_47;
    wp::vec_t<3, wp::float16> var_48;
    const wp::float32 var_49 = 1.0;
    wp::float16 var_50;
    const wp::float32 var_51 = 0.0;
    wp::float16 var_52;
    const wp::float32 var_53 = 0.0;
    wp::float16 var_54;
    wp::vec_t<3, wp::float16> var_55;
    wp::vec_t<3, wp::float16> var_56;
    wp::vec_t<3, wp::float16> var_57;
    wp::float16 var_58;
    wp::vec_t<3, wp::float16> var_59;
    const wp::float32 var_60 = 2.0;
    wp::float16 var_61;
    const wp::int32 var_62 = 0;
    wp::float16 var_63;
    wp::float16 var_64;
    const wp::int32 var_65 = 0;
    wp::float16 var_66;
    wp::float16 var_67;
    const wp::float32 var_68 = 2.0;
    wp::float16 var_69;
    const wp::int32 var_70 = 1;
    wp::float16 var_71;
    wp::float16 var_72;
    const wp::int32 var_73 = 1;
    wp::float16 var_74;
    wp::float16 var_75;
    const wp::float32 var_76 = 2.0;
    wp::float16 var_77;
    const wp::int32 var_78 = 2;
    wp::float16 var_79;
    wp::float16 var_80;
    const wp::int32 var_81 = 2;
    wp::float16 var_82;
    wp::float16 var_83;
    const wp::float32 var_84 = 2.0;
    wp::float16 var_85;
    const wp::int32 var_86 = 0;
    wp::float16 var_87;
    wp::float16 var_88;
    const wp::int32 var_89 = 1;
    wp::float16 var_90;
    wp::float16 var_91;
    const wp::float32 var_92 = 2.0;
    wp::float16 var_93;
    const wp::int32 var_94 = 0;
    wp::float16 var_95;
    wp::float16 var_96;
    const wp::int32 var_97 = 2;
    wp::float16 var_98;
    wp::float16 var_99;
    const wp::float32 var_100 = 2.0;
    wp::float16 var_101;
    const wp::int32 var_102 = 1;
    wp::float16 var_103;
    wp::float16 var_104;
    const wp::int32 var_105 = 2;
    wp::float16 var_106;
    wp::float16 var_107;
    const wp::float32 var_108 = 1.0;
    wp::float16 var_109;
    wp::float16 var_110;
    const wp::float32 var_111 = 1.0;
    wp::float16 var_112;
    wp::float16 var_113;
    const wp::float32 var_114 = 1.0;
    wp::float16 var_115;
    wp::float16 var_116;
    wp::mat_t<3, 3, wp::float16> var_117;
    const wp::float32 var_118 = 1.0;
    wp::float16 var_119;
    const wp::float32 var_120 = 1.0;
    wp::float16 var_121;
    wp::float16 var_122;
    wp::float16 var_123;
    const wp::int32 var_124 = 0;
    wp::float16 var_125;
    const wp::int32 var_126 = 1;
    wp::float16 var_127;
    const wp::int32 var_128 = 2;
    wp::float16 var_129;
    const wp::float32 var_130 = 0.0;
    wp::float16 var_131;
    wp::float16 var_132;
    const wp::float32 var_133 = 0.0;
    wp::float16 var_134;
    wp::float16 var_135;
    wp::float16 var_136;
    const wp::float32 var_137 = 0.0;
    wp::float16 var_138;
    wp::mat_t<3, 3, wp::float16> var_139;
    wp::mat_t<3, 3, wp::float16> var_140;
    const wp::float32 var_141 = 1.0;
    wp::float16 var_142;
    const wp::float32 var_143 = 0.0;
    wp::float16 var_144;
    const wp::float32 var_145 = 0.0;
    wp::float16 var_146;
    const wp::float32 var_147 = 0.0;
    wp::float16 var_148;
    const wp::float32 var_149 = 1.0;
    wp::float16 var_150;
    const wp::float32 var_151 = 0.0;
    wp::float16 var_152;
    const wp::float32 var_153 = 0.0;
    wp::float16 var_154;
    const wp::float32 var_155 = 0.0;
    wp::float16 var_156;
    const wp::float32 var_157 = 1.0;
    wp::float16 var_158;
    wp::mat_t<3, 3, wp::float16> var_159;
    wp::mat_t<3, 3, wp::float16> var_160;
    wp::mat_t<3, 3, wp::float16> var_161;
    wp::mat_t<3, 3, wp::float16> var_162;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::vec_t<3, wp::float16> adj_1 = {};
    wp::vec_t<3, wp::float16> adj_2 = {};
    wp::vec_t<3, wp::float16> adj_3 = {};
    wp::vec_t<3, wp::float16> adj_4 = {};
    wp::vec_t<3, wp::float16> adj_5 = {};
    wp::vec_t<3, wp::float16> adj_6 = {};
    wp::float32 adj_7 = {};
    wp::float16 adj_8 = {};
    wp::float16 adj_9 = {};
    wp::float16 adj_10 = {};
    wp::float16 adj_11 = {};
    wp::vec_t<3, wp::float16> adj_12 = {};
    wp::float16 adj_13 = {};
    wp::vec_t<3, wp::float16> adj_14 = {};
    wp::float16 adj_15 = {};
    wp::float32 adj_16 = {};
    wp::float16 adj_17 = {};
    wp::float32 adj_18 = {};
    wp::float16 adj_19 = {};
    wp::float16 adj_20 = {};
    wp::vec_t<3, wp::float16> adj_21 = {};
    wp::float32 adj_22 = {};
    wp::float16 adj_23 = {};
    wp::float32 adj_24 = {};
    wp::float16 adj_25 = {};
    wp::float16 adj_26 = {};
    bool adj_27 = {};
    wp::float32 adj_28 = {};
    wp::float16 adj_29 = {};
    wp::float32 adj_30 = {};
    wp::float16 adj_31 = {};
    wp::float32 adj_32 = {};
    wp::float16 adj_33 = {};
    wp::vec_t<3, wp::float16> adj_34 = {};
    wp::int32 adj_35 = {};
    wp::float16 adj_36 = {};
    wp::float16 adj_37 = {};
    wp::float32 adj_38 = {};
    wp::float16 adj_39 = {};
    bool adj_40 = {};
    wp::float32 adj_41 = {};
    wp::float16 adj_42 = {};
    wp::float32 adj_43 = {};
    wp::float16 adj_44 = {};
    wp::float32 adj_45 = {};
    wp::float16 adj_46 = {};
    wp::vec_t<3, wp::float16> adj_47 = {};
    wp::vec_t<3, wp::float16> adj_48 = {};
    wp::float32 adj_49 = {};
    wp::float16 adj_50 = {};
    wp::float32 adj_51 = {};
    wp::float16 adj_52 = {};
    wp::float32 adj_53 = {};
    wp::float16 adj_54 = {};
    wp::vec_t<3, wp::float16> adj_55 = {};
    wp::vec_t<3, wp::float16> adj_56 = {};
    wp::vec_t<3, wp::float16> adj_57 = {};
    wp::float16 adj_58 = {};
    wp::vec_t<3, wp::float16> adj_59 = {};
    wp::float32 adj_60 = {};
    wp::float16 adj_61 = {};
    wp::int32 adj_62 = {};
    wp::float16 adj_63 = {};
    wp::float16 adj_64 = {};
    wp::int32 adj_65 = {};
    wp::float16 adj_66 = {};
    wp::float16 adj_67 = {};
    wp::float32 adj_68 = {};
    wp::float16 adj_69 = {};
    wp::int32 adj_70 = {};
    wp::float16 adj_71 = {};
    wp::float16 adj_72 = {};
    wp::int32 adj_73 = {};
    wp::float16 adj_74 = {};
    wp::float16 adj_75 = {};
    wp::float32 adj_76 = {};
    wp::float16 adj_77 = {};
    wp::int32 adj_78 = {};
    wp::float16 adj_79 = {};
    wp::float16 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::float16 adj_82 = {};
    wp::float16 adj_83 = {};
    wp::float32 adj_84 = {};
    wp::float16 adj_85 = {};
    wp::int32 adj_86 = {};
    wp::float16 adj_87 = {};
    wp::float16 adj_88 = {};
    wp::int32 adj_89 = {};
    wp::float16 adj_90 = {};
    wp::float16 adj_91 = {};
    wp::float32 adj_92 = {};
    wp::float16 adj_93 = {};
    wp::int32 adj_94 = {};
    wp::float16 adj_95 = {};
    wp::float16 adj_96 = {};
    wp::int32 adj_97 = {};
    wp::float16 adj_98 = {};
    wp::float16 adj_99 = {};
    wp::float32 adj_100 = {};
    wp::float16 adj_101 = {};
    wp::int32 adj_102 = {};
    wp::float16 adj_103 = {};
    wp::float16 adj_104 = {};
    wp::int32 adj_105 = {};
    wp::float16 adj_106 = {};
    wp::float16 adj_107 = {};
    wp::float32 adj_108 = {};
    wp::float16 adj_109 = {};
    wp::float16 adj_110 = {};
    wp::float32 adj_111 = {};
    wp::float16 adj_112 = {};
    wp::float16 adj_113 = {};
    wp::float32 adj_114 = {};
    wp::float16 adj_115 = {};
    wp::float16 adj_116 = {};
    wp::mat_t<3, 3, wp::float16> adj_117 = {};
    wp::float32 adj_118 = {};
    wp::float16 adj_119 = {};
    wp::float32 adj_120 = {};
    wp::float16 adj_121 = {};
    wp::float16 adj_122 = {};
    wp::float16 adj_123 = {};
    wp::int32 adj_124 = {};
    wp::float16 adj_125 = {};
    wp::int32 adj_126 = {};
    wp::float16 adj_127 = {};
    wp::int32 adj_128 = {};
    wp::float16 adj_129 = {};
    wp::float32 adj_130 = {};
    wp::float16 adj_131 = {};
    wp::float16 adj_132 = {};
    wp::float32 adj_133 = {};
    wp::float16 adj_134 = {};
    wp::float16 adj_135 = {};
    wp::float16 adj_136 = {};
    wp::float32 adj_137 = {};
    wp::float16 adj_138 = {};
    wp::mat_t<3, 3, wp::float16> adj_139 = {};
    wp::mat_t<3, 3, wp::float16> adj_140 = {};
    wp::float32 adj_141 = {};
    wp::float16 adj_142 = {};
    wp::float32 adj_143 = {};
    wp::float16 adj_144 = {};
    wp::float32 adj_145 = {};
    wp::float16 adj_146 = {};
    wp::float32 adj_147 = {};
    wp::float16 adj_148 = {};
    wp::float32 adj_149 = {};
    wp::float16 adj_150 = {};
    wp::float32 adj_151 = {};
    wp::float16 adj_152 = {};
    wp::float32 adj_153 = {};
    wp::float16 adj_154 = {};
    wp::float32 adj_155 = {};
    wp::float16 adj_156 = {};
    wp::float32 adj_157 = {};
    wp::float16 adj_158 = {};
    wp::mat_t<3, 3, wp::float16> adj_159 = {};
    wp::mat_t<3, 3, wp::float16> adj_160 = {};
    wp::mat_t<3, 3, wp::float16> adj_161 = {};
    wp::mat_t<3, 3, wp::float16> adj_162 = {};
    //---------
    // forward
    // def compute_rodrigues_rotation(                                                        <L 140>
    // tid = wp.tid()                                                                         <L 145>
    var_0 = builtin_tid1d();
    // a = src_vecs[tid]                                                                      <L 149>
    var_1 = wp::address(var_src_vecs, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // b = tgt_vecs[tid]                                                                      <L 150>
    var_4 = wp::address(var_tgt_vecs, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // eps = dtype_scalar(1e-8)                                                               <L 152>
    var_8 = wp::float16(var_7);
    // a_len = wp.length(a)                                                                   <L 156>
    var_9 = wp::length(var_2);
    // b_len = wp.length(b)                                                                   <L 157>
    var_10 = wp::length(var_5);
    // a_unit = a / wp.max(a_len, eps)                                                        <L 158>
    var_11 = wp::max(var_9, var_8);
    var_12 = wp::div(var_2, var_11);
    // b_unit = b / wp.max(b_len, eps)                                                        <L 159>
    var_13 = wp::max(var_10, var_8);
    var_14 = wp::div(var_5, var_13);
    // dot = wp.dot(a_unit, b_unit)                                                           <L 163>
    var_15 = wp::dot(var_12, var_14);
    // dot = wp.clamp(dot, dtype_scalar(-1.0), dtype_scalar(1.0))                             <L 164>
    var_17 = wp::float16(var_16);
    var_19 = wp::float16(var_18);
    var_20 = wp::clamp(var_15, var_17, var_19);
    // axis_vec = wp.cross(a_unit, b_unit)                                                    <L 167>
    var_21 = wp::cross(var_12, var_14);
    // if dot < dtype_scalar(-1.0) + dtype_scalar(1e-6):                                      <L 175>
    var_23 = wp::float16(var_22);
    var_25 = wp::float16(var_24);
    var_26 = wp::add(var_23, var_25);
    var_27 = (var_20 < var_26);
    if (var_27) {
        // perp_axis = dtype_vec(dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0))       <L 182>
        var_29 = wp::float16(var_28);
        var_31 = wp::float16(var_30);
        var_33 = wp::float16(var_32);
        var_34 = wp::vec_t<3, wp::float16>(var_29, var_31, var_33);
        // if wp.abs(a_unit[0]) > dtype_scalar(0.6):                                          <L 184>
        var_36 = wp::extract(var_12, var_35);
        var_37 = wp::abs(var_36);
        var_39 = wp::float16(var_38);
        var_40 = (var_37 > var_39);
        if (var_40) {
            // perp_axis = wp.cross(                                                          <L 186>
            // a_unit,                                                                        <L 187>
            // dtype_vec(dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0)),            <L 188>
            var_42 = wp::float16(var_41);
            var_44 = wp::float16(var_43);
            var_46 = wp::float16(var_45);
            var_47 = wp::vec_t<3, wp::float16>(var_42, var_44, var_46);
            var_48 = wp::cross(var_12, var_47);
        }
        if (!var_40) {
            // perp_axis = wp.cross(                                                          <L 192>
            // a_unit,                                                                        <L 193>
            // dtype_vec(dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0)),            <L 194>
            var_50 = wp::float16(var_49);
            var_52 = wp::float16(var_51);
            var_54 = wp::float16(var_53);
            var_55 = wp::vec_t<3, wp::float16>(var_50, var_52, var_54);
            var_56 = wp::cross(var_12, var_55);
        }
        var_57 = wp::where(var_40, var_48, var_56);
        // u = perp_axis / wp.length(perp_axis)                                               <L 198>
        var_58 = wp::length(var_57);
        var_59 = wp::div(var_57, var_58);
        // xx = dtype_scalar(2.0) * u[0] * u[0]                                               <L 202>
        var_61 = wp::float16(var_60);
        var_63 = wp::extract(var_59, var_62);
        var_64 = wp::mul(var_61, var_63);
        var_66 = wp::extract(var_59, var_65);
        var_67 = wp::mul(var_64, var_66);
        // yy = dtype_scalar(2.0) * u[1] * u[1]                                               <L 203>
        var_69 = wp::float16(var_68);
        var_71 = wp::extract(var_59, var_70);
        var_72 = wp::mul(var_69, var_71);
        var_74 = wp::extract(var_59, var_73);
        var_75 = wp::mul(var_72, var_74);
        // zz = dtype_scalar(2.0) * u[2] * u[2]                                               <L 204>
        var_77 = wp::float16(var_76);
        var_79 = wp::extract(var_59, var_78);
        var_80 = wp::mul(var_77, var_79);
        var_82 = wp::extract(var_59, var_81);
        var_83 = wp::mul(var_80, var_82);
        // xy = dtype_scalar(2.0) * u[0] * u[1]                                               <L 205>
        var_85 = wp::float16(var_84);
        var_87 = wp::extract(var_59, var_86);
        var_88 = wp::mul(var_85, var_87);
        var_90 = wp::extract(var_59, var_89);
        var_91 = wp::mul(var_88, var_90);
        // xz = dtype_scalar(2.0) * u[0] * u[2]                                               <L 206>
        var_93 = wp::float16(var_92);
        var_95 = wp::extract(var_59, var_94);
        var_96 = wp::mul(var_93, var_95);
        var_98 = wp::extract(var_59, var_97);
        var_99 = wp::mul(var_96, var_98);
        // yz = dtype_scalar(2.0) * u[1] * u[2]                                               <L 207>
        var_101 = wp::float16(var_100);
        var_103 = wp::extract(var_59, var_102);
        var_104 = wp::mul(var_101, var_103);
        var_106 = wp::extract(var_59, var_105);
        var_107 = wp::mul(var_104, var_106);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        // xx - dtype_scalar(1.0), xy, xz,                                                    <L 211>
        var_109 = wp::float16(var_108);
        var_110 = wp::sub(var_67, var_109);
        // xy, yy - dtype_scalar(1.0), yz,                                                    <L 212>
        var_112 = wp::float16(var_111);
        var_113 = wp::sub(var_75, var_112);
        // xz, yz, zz - dtype_scalar(1.0)                                                     <L 213>
        var_115 = wp::float16(var_114);
        var_116 = wp::sub(var_83, var_115);
        var_117 = wp::mat_t<3, 3, wp::float16>(var_110, var_91, var_99, var_91, var_113, var_107, var_99, var_107, var_116);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        // wp::array_store(var_out_rotations, var_0, var_117);
    }
    if (!var_27) {
        // factor = dtype_scalar(1.0) / (dtype_scalar(1.0) + dot)                             <L 220>
        var_119 = wp::float16(var_118);
        var_121 = wp::float16(var_120);
        var_122 = wp::add(var_121, var_20);
        var_123 = wp::div(var_119, var_122);
        // kx = axis_vec[0]                                                                   <L 223>
        var_125 = wp::extract(var_21, var_124);
        // ky = axis_vec[1]                                                                   <L 224>
        var_127 = wp::extract(var_21, var_126);
        // kz = axis_vec[2]                                                                   <L 225>
        var_129 = wp::extract(var_21, var_128);
        // K = dtype_mat(                                                                     <L 239>
        // dtype_scalar(0.0), -kz, ky,                                                        <L 240>
        var_131 = wp::float16(var_130);
        var_132 = wp::neg(var_129);
        // kz, dtype_scalar(0.0), -kx,                                                        <L 241>
        var_134 = wp::float16(var_133);
        var_135 = wp::neg(var_125);
        // -ky, kx, dtype_scalar(0.0)                                                         <L 242>
        var_136 = wp::neg(var_127);
        var_138 = wp::float16(var_137);
        var_139 = wp::mat_t<3, 3, wp::float16>(var_131, var_132, var_127, var_129, var_134, var_135, var_136, var_125, var_138);
        // K2 = K * K                                                                         <L 246>
        var_140 = wp::mul(var_139, var_139);
        // eye = dtype_mat(                                                                   <L 248>
        // dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 249>
        var_142 = wp::float16(var_141);
        var_144 = wp::float16(var_143);
        var_146 = wp::float16(var_145);
        // dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                           <L 250>
        var_148 = wp::float16(var_147);
        var_150 = wp::float16(var_149);
        var_152 = wp::float16(var_151);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(1.0)                            <L 251>
        var_154 = wp::float16(var_153);
        var_156 = wp::float16(var_155);
        var_158 = wp::float16(var_157);
        var_159 = wp::mat_t<3, 3, wp::float16>(var_142, var_144, var_146, var_148, var_150, var_152, var_154, var_156, var_158);
        // out_rotations[tid] = eye + K + factor * K2                                         <L 255>
        var_160 = wp::add(var_159, var_139);
        var_161 = wp::mul(var_123, var_140);
        var_162 = wp::add(var_160, var_161);
        // wp::array_store(var_out_rotations, var_0, var_162);
    }
    //---------
    // reverse
    if (!var_27) {
        wp::adj_array_store(var_out_rotations, var_0, var_162, adj_out_rotations, adj_0, adj_162);
        wp::adj_add(var_160, var_161, adj_160, adj_161, adj_162);
        wp::adj_mul(var_123, var_140, adj_123, adj_140, adj_161);
        wp::adj_add(var_159, var_139, adj_159, adj_139, adj_160);
        // adj: out_rotations[tid] = eye + K + factor * K2                                    <L 255>
        wp::adj_mat_t(var_142, var_144, var_146, var_148, var_150, var_152, var_154, var_156, var_158, adj_142, adj_144, adj_146, adj_148, adj_150, adj_152, adj_154, adj_156, adj_158, adj_159);
        wp::adj_float16(var_157, adj_157, adj_158);
        wp::adj_float16(var_155, adj_155, adj_156);
        wp::adj_float16(var_153, adj_153, adj_154);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(1.0)                       <L 251>
        wp::adj_float16(var_151, adj_151, adj_152);
        wp::adj_float16(var_149, adj_149, adj_150);
        wp::adj_float16(var_147, adj_147, adj_148);
        // adj: dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                      <L 250>
        wp::adj_float16(var_145, adj_145, adj_146);
        wp::adj_float16(var_143, adj_143, adj_144);
        wp::adj_float16(var_141, adj_141, adj_142);
        // adj: dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 249>
        // adj: eye = dtype_mat(                                                              <L 248>
        wp::adj_mul(var_139, var_139, adj_139, adj_139, adj_140);
        // adj: K2 = K * K                                                                    <L 246>
        wp::adj_mat_t(var_131, var_132, var_127, var_129, var_134, var_135, var_136, var_125, var_138, adj_131, adj_132, adj_127, adj_129, adj_134, adj_135, adj_136, adj_125, adj_138, adj_139);
        wp::adj_float16(var_137, adj_137, adj_138);
        wp::adj_neg(var_127, adj_127, adj_136);
        // adj: -ky, kx, dtype_scalar(0.0)                                                    <L 242>
        wp::adj_neg(var_125, adj_125, adj_135);
        wp::adj_float16(var_133, adj_133, adj_134);
        // adj: kz, dtype_scalar(0.0), -kx,                                                   <L 241>
        wp::adj_neg(var_129, adj_129, adj_132);
        wp::adj_float16(var_130, adj_130, adj_131);
        // adj: dtype_scalar(0.0), -kz, ky,                                                   <L 240>
        // adj: K = dtype_mat(                                                                <L 239>
        wp::adj_extract(var_21, var_128, adj_21, adj_128, adj_129);
        // adj: kz = axis_vec[2]                                                              <L 225>
        wp::adj_extract(var_21, var_126, adj_21, adj_126, adj_127);
        // adj: ky = axis_vec[1]                                                              <L 224>
        wp::adj_extract(var_21, var_124, adj_21, adj_124, adj_125);
        // adj: kx = axis_vec[0]                                                              <L 223>
        wp::adj_div(var_119, var_122, var_123, adj_119, adj_122, adj_123);
        wp::adj_add(var_121, var_20, adj_121, adj_20, adj_122);
        wp::adj_float16(var_120, adj_120, adj_121);
        wp::adj_float16(var_118, adj_118, adj_119);
        // adj: factor = dtype_scalar(1.0) / (dtype_scalar(1.0) + dot)                        <L 220>
    }
    if (var_27) {
        wp::adj_array_store(var_out_rotations, var_0, var_117, adj_out_rotations, adj_0, adj_117);
        // adj: out_rotations[tid] = dtype_mat(                                               <L 210>
        wp::adj_mat_t(var_110, var_91, var_99, var_91, var_113, var_107, var_99, var_107, var_116, adj_110, adj_91, adj_99, adj_91, adj_113, adj_107, adj_99, adj_107, adj_116, adj_117);
        wp::adj_sub(var_83, var_115, adj_83, adj_115, adj_116);
        wp::adj_float16(var_114, adj_114, adj_115);
        // adj: xz, yz, zz - dtype_scalar(1.0)                                                <L 213>
        wp::adj_sub(var_75, var_112, adj_75, adj_112, adj_113);
        wp::adj_float16(var_111, adj_111, adj_112);
        // adj: xy, yy - dtype_scalar(1.0), yz,                                               <L 212>
        wp::adj_sub(var_67, var_109, adj_67, adj_109, adj_110);
        wp::adj_float16(var_108, adj_108, adj_109);
        // adj: xx - dtype_scalar(1.0), xy, xz,                                               <L 211>
        // adj: out_rotations[tid] = dtype_mat(                                               <L 210>
        wp::adj_mul(var_104, var_106, adj_104, adj_106, adj_107);
        wp::adj_extract(var_59, var_105, adj_59, adj_105, adj_106);
        wp::adj_mul(var_101, var_103, adj_101, adj_103, adj_104);
        wp::adj_extract(var_59, var_102, adj_59, adj_102, adj_103);
        wp::adj_float16(var_100, adj_100, adj_101);
        // adj: yz = dtype_scalar(2.0) * u[1] * u[2]                                          <L 207>
        wp::adj_mul(var_96, var_98, adj_96, adj_98, adj_99);
        wp::adj_extract(var_59, var_97, adj_59, adj_97, adj_98);
        wp::adj_mul(var_93, var_95, adj_93, adj_95, adj_96);
        wp::adj_extract(var_59, var_94, adj_59, adj_94, adj_95);
        wp::adj_float16(var_92, adj_92, adj_93);
        // adj: xz = dtype_scalar(2.0) * u[0] * u[2]                                          <L 206>
        wp::adj_mul(var_88, var_90, adj_88, adj_90, adj_91);
        wp::adj_extract(var_59, var_89, adj_59, adj_89, adj_90);
        wp::adj_mul(var_85, var_87, adj_85, adj_87, adj_88);
        wp::adj_extract(var_59, var_86, adj_59, adj_86, adj_87);
        wp::adj_float16(var_84, adj_84, adj_85);
        // adj: xy = dtype_scalar(2.0) * u[0] * u[1]                                          <L 205>
        wp::adj_mul(var_80, var_82, adj_80, adj_82, adj_83);
        wp::adj_extract(var_59, var_81, adj_59, adj_81, adj_82);
        wp::adj_mul(var_77, var_79, adj_77, adj_79, adj_80);
        wp::adj_extract(var_59, var_78, adj_59, adj_78, adj_79);
        wp::adj_float16(var_76, adj_76, adj_77);
        // adj: zz = dtype_scalar(2.0) * u[2] * u[2]                                          <L 204>
        wp::adj_mul(var_72, var_74, adj_72, adj_74, adj_75);
        wp::adj_extract(var_59, var_73, adj_59, adj_73, adj_74);
        wp::adj_mul(var_69, var_71, adj_69, adj_71, adj_72);
        wp::adj_extract(var_59, var_70, adj_59, adj_70, adj_71);
        wp::adj_float16(var_68, adj_68, adj_69);
        // adj: yy = dtype_scalar(2.0) * u[1] * u[1]                                          <L 203>
        wp::adj_mul(var_64, var_66, adj_64, adj_66, adj_67);
        wp::adj_extract(var_59, var_65, adj_59, adj_65, adj_66);
        wp::adj_mul(var_61, var_63, adj_61, adj_63, adj_64);
        wp::adj_extract(var_59, var_62, adj_59, adj_62, adj_63);
        wp::adj_float16(var_60, adj_60, adj_61);
        // adj: xx = dtype_scalar(2.0) * u[0] * u[0]                                          <L 202>
        wp::adj_div(var_57, var_58, adj_57, adj_58, adj_59);
        wp::adj_length(var_57, var_58, adj_57, adj_58);
        // adj: u = perp_axis / wp.length(perp_axis)                                          <L 198>
        wp::adj_where(var_40, var_48, var_56, adj_40, adj_48, adj_56, adj_57);
        if (!var_40) {
            wp::adj_cross(var_12, var_55, adj_12, adj_55, adj_56);
            wp::adj_vec_t(var_50, var_52, var_54, adj_50, adj_52, adj_54, adj_55);
            wp::adj_float16(var_53, adj_53, adj_54);
            wp::adj_float16(var_51, adj_51, adj_52);
            wp::adj_float16(var_49, adj_49, adj_50);
            // adj: dtype_vec(dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0)),       <L 194>
            // adj: a_unit,                                                                   <L 193>
            // adj: perp_axis = wp.cross(                                                     <L 192>
        }
        if (var_40) {
            wp::adj_cross(var_12, var_47, adj_12, adj_47, adj_48);
            wp::adj_vec_t(var_42, var_44, var_46, adj_42, adj_44, adj_46, adj_47);
            wp::adj_float16(var_45, adj_45, adj_46);
            wp::adj_float16(var_43, adj_43, adj_44);
            wp::adj_float16(var_41, adj_41, adj_42);
            // adj: dtype_vec(dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0)),       <L 188>
            // adj: a_unit,                                                                   <L 187>
            // adj: perp_axis = wp.cross(                                                     <L 186>
        }
        wp::adj_float16(var_38, adj_38, adj_39);
        wp::adj_abs(var_36, adj_36, adj_37);
        wp::adj_extract(var_12, var_35, adj_12, adj_35, adj_36);
        // adj: if wp.abs(a_unit[0]) > dtype_scalar(0.6):                                     <L 184>
        wp::adj_vec_t(var_29, var_31, var_33, adj_29, adj_31, adj_33, adj_34);
        wp::adj_float16(var_32, adj_32, adj_33);
        wp::adj_float16(var_30, adj_30, adj_31);
        wp::adj_float16(var_28, adj_28, adj_29);
        // adj: perp_axis = dtype_vec(dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0))  <L 182>
    }
    wp::adj_add(var_23, var_25, adj_23, adj_25, adj_26);
    wp::adj_float16(var_24, adj_24, adj_25);
    wp::adj_float16(var_22, adj_22, adj_23);
    // adj: if dot < dtype_scalar(-1.0) + dtype_scalar(1e-6):                                 <L 175>
    wp::adj_cross(var_12, var_14, adj_12, adj_14, adj_21);
    // adj: axis_vec = wp.cross(a_unit, b_unit)                                               <L 167>
    wp::adj_clamp(var_15, var_17, var_19, adj_15, adj_17, adj_19, adj_20);
    wp::adj_float16(var_18, adj_18, adj_19);
    wp::adj_float16(var_16, adj_16, adj_17);
    // adj: dot = wp.clamp(dot, dtype_scalar(-1.0), dtype_scalar(1.0))                        <L 164>
    wp::adj_dot(var_12, var_14, adj_12, adj_14, adj_15);
    // adj: dot = wp.dot(a_unit, b_unit)                                                      <L 163>
    wp::adj_div(var_5, var_13, adj_5, adj_13, adj_14);
    wp::adj_max(var_10, var_8, adj_10, adj_8, adj_13);
    // adj: b_unit = b / wp.max(b_len, eps)                                                   <L 159>
    wp::adj_div(var_2, var_11, adj_2, adj_11, adj_12);
    wp::adj_max(var_9, var_8, adj_9, adj_8, adj_11);
    // adj: a_unit = a / wp.max(a_len, eps)                                                   <L 158>
    wp::adj_length(var_5, var_10, adj_5, adj_10);
    // adj: b_len = wp.length(b)                                                              <L 157>
    wp::adj_length(var_2, var_9, adj_2, adj_9);
    // adj: a_len = wp.length(a)                                                              <L 156>
    wp::adj_float16(var_7, adj_7, adj_8);
    // adj: eps = dtype_scalar(1e-8)                                                          <L 152>
    wp::adj_copy(var_6, adj_4, adj_5);
    wp::adj_address(var_tgt_vecs, var_0, adj_tgt_vecs, adj_0, adj_4);
    // adj: b = tgt_vecs[tid]                                                                 <L 150>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_src_vecs, var_0, adj_src_vecs, adj_0, adj_1);
    // adj: a = src_vecs[tid]                                                                 <L 149>
    // adj: tid = wp.tid()                                                                    <L 145>
    // adj: def compute_rodrigues_rotation(                                                   <L 140>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->tgt_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_args->src_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)));
    if (wp_linear_contiguous)
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_args)
{
    _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->tgt_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_adj_args->tgt_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_args->src_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_adj_args->src_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)));
    if (wp_linear_contiguous)
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740 *_wp_adj_args)
{
    _create_rodrigues_kernel__locals__compute_rodrigues_rotation_7ce52740_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb {
    wp::array_t<wp::mat_t<3, 3, wp::float64>> cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float64>* var_1;
    wp::mat_t<3, 3, wp::float64> var_2;
    wp::mat_t<3, 3, wp::float64> var_3;
    wp::mat_t<3, 3, wp::float64> var_4;
    wp::vec_t<3, wp::float64> var_5;
    wp::mat_t<3, 3, wp::float64> var_6;
    wp::mat_t<3, 3, wp::float64> var_7;
    wp::mat_t<3, 3, wp::float64> var_8;
    wp::float64 var_9;
    wp::float64 var_10;
    bool var_11;
    wp::float64 var_12;
    wp::float64 var_13;
    wp::float64 var_14;
    wp::float64 var_15;
    wp::float64 var_16;
    wp::float64 var_17;
    wp::float64 var_18;
    wp::float64 var_19;
    wp::float64 var_20;
    wp::mat_t<3, 3, wp::float64> var_21;
    wp::mat_t<3, 3, wp::float64> var_22;
    wp::mat_t<3, 3, wp::float64> var_23;
    wp::mat_t<3, 3, wp::float64> var_24;
    wp::mat_t<3, 3, wp::float64> var_25;
    //---------
    // forward
    // def compute_rotations_from_covariance(                                                 <L 324>
    // tid = wp.tid()                                                                         <L 333>
    var_0 = builtin_tid1d();
    // cov = cov_matrices[tid]                                                                <L 336>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // U = dtype_mat()                                                                        <L 338>
    var_4 = wp::mat_t<3, 3, wp::float64>();
    // S = dtype_vec()                                                                        <L 339>
    var_5 = wp::vec_t<3, wp::float64>();
    // V = dtype_mat()                                                                        <L 340>
    var_6 = wp::mat_t<3, 3, wp::float64>();
    // wp.svd3(cov, U, S, V)                                                                  <L 341>
    wp::svd3(var_2, var_4, var_5, var_6);
    // R = U * wp.transpose(V)                                                                <L 344>
    var_7 = wp::transpose(var_6);
    var_8 = wp::mul(var_4, var_7);
    // if wp.determinant(R) < dtype_scalar(0.0):                                              <L 347>
    var_9 = wp::determinant(var_8);
    var_10 = 0.0;
    var_11 = (var_9 < var_10);
    if (var_11) {
        // correction = dtype_mat(                                                            <L 350>
        // dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 351>
        var_12 = 1.0;
        var_13 = 0.0;
        var_14 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                           <L 352>
        var_15 = 0.0;
        var_16 = 1.0;
        var_17 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(-1.0)                           <L 353>
        var_18 = 0.0;
        var_19 = 0.0;
        var_20 = -1.0;
        var_21 = wp::mat_t<3, 3, wp::float64>(var_12, var_13, var_14, var_15, var_16, var_17, var_18, var_19, var_20);
        // R = U * correction * wp.transpose(V)                                               <L 356>
        var_22 = wp::mul(var_4, var_21);
        var_23 = wp::transpose(var_6);
        var_24 = wp::mul(var_22, var_23);
    }
    var_25 = wp::where(var_11, var_24, var_8);
    // out_rotations[tid] = R                                                                 <L 358>
    wp::array_store(var_out_rotations, var_0, var_25);
}



template <bool wp_linear_contiguous>
static void _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb wp_contiguous_args;
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float64>* var_1;
    wp::mat_t<3, 3, wp::float64> var_2;
    wp::mat_t<3, 3, wp::float64> var_3;
    wp::mat_t<3, 3, wp::float64> var_4;
    wp::vec_t<3, wp::float64> var_5;
    wp::mat_t<3, 3, wp::float64> var_6;
    wp::mat_t<3, 3, wp::float64> var_7;
    wp::mat_t<3, 3, wp::float64> var_8;
    wp::float64 var_9;
    wp::float64 var_10;
    bool var_11;
    wp::float64 var_12;
    wp::float64 var_13;
    wp::float64 var_14;
    wp::float64 var_15;
    wp::float64 var_16;
    wp::float64 var_17;
    wp::float64 var_18;
    wp::float64 var_19;
    wp::float64 var_20;
    wp::mat_t<3, 3, wp::float64> var_21;
    wp::mat_t<3, 3, wp::float64> var_22;
    wp::mat_t<3, 3, wp::float64> var_23;
    wp::mat_t<3, 3, wp::float64> var_24;
    wp::mat_t<3, 3, wp::float64> var_25;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::mat_t<3, 3, wp::float64> adj_1 = {};
    wp::mat_t<3, 3, wp::float64> adj_2 = {};
    wp::mat_t<3, 3, wp::float64> adj_3 = {};
    wp::mat_t<3, 3, wp::float64> adj_4 = {};
    wp::vec_t<3, wp::float64> adj_5 = {};
    wp::mat_t<3, 3, wp::float64> adj_6 = {};
    wp::mat_t<3, 3, wp::float64> adj_7 = {};
    wp::mat_t<3, 3, wp::float64> adj_8 = {};
    wp::float64 adj_9 = {};
    wp::float64 adj_10 = {};
    bool adj_11 = {};
    wp::float64 adj_12 = {};
    wp::float64 adj_13 = {};
    wp::float64 adj_14 = {};
    wp::float64 adj_15 = {};
    wp::float64 adj_16 = {};
    wp::float64 adj_17 = {};
    wp::float64 adj_18 = {};
    wp::float64 adj_19 = {};
    wp::float64 adj_20 = {};
    wp::mat_t<3, 3, wp::float64> adj_21 = {};
    wp::mat_t<3, 3, wp::float64> adj_22 = {};
    wp::mat_t<3, 3, wp::float64> adj_23 = {};
    wp::mat_t<3, 3, wp::float64> adj_24 = {};
    wp::mat_t<3, 3, wp::float64> adj_25 = {};
    //---------
    // forward
    // def compute_rotations_from_covariance(                                                 <L 324>
    // tid = wp.tid()                                                                         <L 333>
    var_0 = builtin_tid1d();
    // cov = cov_matrices[tid]                                                                <L 336>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // U = dtype_mat()                                                                        <L 338>
    var_4 = wp::mat_t<3, 3, wp::float64>();
    // S = dtype_vec()                                                                        <L 339>
    var_5 = wp::vec_t<3, wp::float64>();
    // V = dtype_mat()                                                                        <L 340>
    var_6 = wp::mat_t<3, 3, wp::float64>();
    // wp.svd3(cov, U, S, V)                                                                  <L 341>
    wp::svd3(var_2, var_4, var_5, var_6);
    // R = U * wp.transpose(V)                                                                <L 344>
    var_7 = wp::transpose(var_6);
    var_8 = wp::mul(var_4, var_7);
    // if wp.determinant(R) < dtype_scalar(0.0):                                              <L 347>
    var_9 = wp::determinant(var_8);
    var_10 = 0.0;
    var_11 = (var_9 < var_10);
    if (var_11) {
        // correction = dtype_mat(                                                            <L 350>
        // dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 351>
        var_12 = 1.0;
        var_13 = 0.0;
        var_14 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                           <L 352>
        var_15 = 0.0;
        var_16 = 1.0;
        var_17 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(-1.0)                           <L 353>
        var_18 = 0.0;
        var_19 = 0.0;
        var_20 = -1.0;
        var_21 = wp::mat_t<3, 3, wp::float64>(var_12, var_13, var_14, var_15, var_16, var_17, var_18, var_19, var_20);
        // R = U * correction * wp.transpose(V)                                               <L 356>
        var_22 = wp::mul(var_4, var_21);
        var_23 = wp::transpose(var_6);
        var_24 = wp::mul(var_22, var_23);
    }
    var_25 = wp::where(var_11, var_24, var_8);
    // out_rotations[tid] = R                                                                 <L 358>
    // wp::array_store(var_out_rotations, var_0, var_25);
    //---------
    // reverse
    wp::adj_array_store(var_out_rotations, var_0, var_25, adj_out_rotations, adj_0, adj_25);
    // adj: out_rotations[tid] = R                                                            <L 358>
    wp::adj_where(var_11, var_24, var_8, adj_11, adj_24, adj_8, adj_25);
    if (var_11) {
        wp::adj_mul(var_22, var_23, adj_22, adj_23, adj_24);
        wp::adj_transpose(var_6, adj_6, adj_23);
        wp::adj_mul(var_4, var_21, adj_4, adj_21, adj_22);
        // adj: R = U * correction * wp.transpose(V)                                          <L 356>
        wp::adj_mat_t(var_12, var_13, var_14, var_15, var_16, var_17, var_18, var_19, var_20, adj_12, adj_13, adj_14, adj_15, adj_16, adj_17, adj_18, adj_19, adj_20, adj_21);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(-1.0)                      <L 353>
        // adj: dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                      <L 352>
        // adj: dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 351>
        // adj: correction = dtype_mat(                                                       <L 350>
    }
    wp::adj_determinant(var_8, adj_8, adj_9);
    // adj: if wp.determinant(R) < dtype_scalar(0.0):                                         <L 347>
    wp::adj_mul(var_4, var_7, adj_4, adj_7, adj_8);
    wp::adj_transpose(var_6, adj_6, adj_7);
    // adj: R = U * wp.transpose(V)                                                           <L 344>
    wp::adj_svd3(var_2, var_4, var_5, var_6, adj_2, adj_4, adj_5, adj_6);
    // adj: wp.svd3(cov, U, S, V)                                                             <L 341>
    // adj: V = dtype_mat()                                                                   <L 340>
    // adj: S = dtype_vec()                                                                   <L 339>
    // adj: U = dtype_mat()                                                                   <L 338>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_cov_matrices, var_0, adj_cov_matrices, adj_0, adj_1);
    // adj: cov = cov_matrices[tid]                                                           <L 336>
    // adj: tid = wp.tid()                                                                    <L 333>
    // adj: def compute_rotations_from_covariance(                                            <L 324>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)));
    if (wp_linear_contiguous)
        _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_args)
{
    _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)));
    if (wp_linear_contiguous)
        _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb *_wp_adj_args)
{
    _create_svd_kernel__locals__compute_rotations_from_covariance_8b506afb_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 {
    wp::array_t<wp::vec_t<3, wp::float32>> flat_a;
    wp::array_t<wp::vec_t<3, wp::float32>> flat_b;
    wp::array_t<wp::int32> offsets;
    wp::array_t<wp::int32> counts;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> cov_matrices;
};


template <bool wp_linear_contiguous>
static void _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.flat_a.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_args.flat_b.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_args.offsets.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.counts.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float32>> var_flat_a = _wp_args->flat_a;
    wp::array_t<wp::vec_t<3, wp::float32>> var_flat_b = _wp_args->flat_b;
    wp::array_t<wp::int32> var_offsets = _wp_args->offsets;
    wp::array_t<wp::int32> var_counts = _wp_args->counts;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_cov_matrices = _wp_args->cov_matrices;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::int32* var_1;
    wp::int32 var_2;
    wp::int32 var_3;
    wp::int32* var_4;
    wp::int32 var_5;
    wp::int32 var_6;
    const wp::int32 var_7 = 0;
    bool var_8;
    const wp::float32 var_9 = 0.0;
    wp::float32 var_10;
    const wp::float32 var_11 = 0.0;
    wp::float32 var_12;
    const wp::float32 var_13 = 0.0;
    wp::float32 var_14;
    const wp::float32 var_15 = 0.0;
    wp::float32 var_16;
    const wp::float32 var_17 = 0.0;
    wp::float32 var_18;
    const wp::float32 var_19 = 0.0;
    wp::float32 var_20;
    const wp::float32 var_21 = 0.0;
    wp::float32 var_22;
    const wp::float32 var_23 = 0.0;
    wp::float32 var_24;
    const wp::float32 var_25 = 0.0;
    wp::float32 var_26;
    wp::mat_t<3, 3, wp::float32> var_27;
    const wp::float32 var_28 = 0.0;
    wp::float32 var_29;
    const wp::float32 var_30 = 0.0;
    wp::float32 var_31;
    const wp::float32 var_32 = 0.0;
    wp::float32 var_33;
    const wp::float32 var_34 = 0.0;
    wp::float32 var_35;
    const wp::float32 var_36 = 0.0;
    wp::float32 var_37;
    const wp::float32 var_38 = 0.0;
    wp::float32 var_39;
    const wp::float32 var_40 = 0.0;
    wp::float32 var_41;
    const wp::float32 var_42 = 0.0;
    wp::float32 var_43;
    const wp::float32 var_44 = 0.0;
    wp::float32 var_45;
    wp::range_t var_46;
    wp::int32 var_47;
    wp::int32 var_48;
    wp::vec_t<3, wp::float32>* var_49;
    wp::vec_t<3, wp::float32> var_50;
    wp::vec_t<3, wp::float32> var_51;
    wp::vec_t<3, wp::float32>* var_52;
    wp::vec_t<3, wp::float32> var_53;
    wp::vec_t<3, wp::float32> var_54;
    const wp::int32 var_55 = 0;
    wp::float32 var_56;
    const wp::int32 var_57 = 0;
    wp::float32 var_58;
    wp::float32 var_59;
    wp::float32 var_60;
    const wp::int32 var_61 = 0;
    wp::float32 var_62;
    const wp::int32 var_63 = 1;
    wp::float32 var_64;
    wp::float32 var_65;
    wp::float32 var_66;
    const wp::int32 var_67 = 0;
    wp::float32 var_68;
    const wp::int32 var_69 = 2;
    wp::float32 var_70;
    wp::float32 var_71;
    wp::float32 var_72;
    const wp::int32 var_73 = 1;
    wp::float32 var_74;
    const wp::int32 var_75 = 0;
    wp::float32 var_76;
    wp::float32 var_77;
    wp::float32 var_78;
    const wp::int32 var_79 = 1;
    wp::float32 var_80;
    const wp::int32 var_81 = 1;
    wp::float32 var_82;
    wp::float32 var_83;
    wp::float32 var_84;
    const wp::int32 var_85 = 1;
    wp::float32 var_86;
    const wp::int32 var_87 = 2;
    wp::float32 var_88;
    wp::float32 var_89;
    wp::float32 var_90;
    const wp::int32 var_91 = 2;
    wp::float32 var_92;
    const wp::int32 var_93 = 0;
    wp::float32 var_94;
    wp::float32 var_95;
    wp::float32 var_96;
    const wp::int32 var_97 = 2;
    wp::float32 var_98;
    const wp::int32 var_99 = 1;
    wp::float32 var_100;
    wp::float32 var_101;
    wp::float32 var_102;
    const wp::int32 var_103 = 2;
    wp::float32 var_104;
    const wp::int32 var_105 = 2;
    wp::float32 var_106;
    wp::float32 var_107;
    wp::float32 var_108;
    const wp::int32 var_109 = 2;
    bool var_110;
    wp::vec_t<3, wp::float32>* var_111;
    wp::vec_t<3, wp::float32> var_112;
    wp::vec_t<3, wp::float32> var_113;
    const wp::int32 var_114 = 1;
    wp::int32 var_115;
    wp::vec_t<3, wp::float32>* var_116;
    wp::vec_t<3, wp::float32> var_117;
    wp::vec_t<3, wp::float32> var_118;
    wp::vec_t<3, wp::float32>* var_119;
    wp::vec_t<3, wp::float32> var_120;
    wp::vec_t<3, wp::float32> var_121;
    const wp::int32 var_122 = 1;
    wp::int32 var_123;
    wp::vec_t<3, wp::float32>* var_124;
    wp::vec_t<3, wp::float32> var_125;
    wp::vec_t<3, wp::float32> var_126;
    wp::vec_t<3, wp::float32> var_127;
    wp::vec_t<3, wp::float32> var_128;
    wp::float32 var_129;
    wp::float32 var_130;
    bool var_131;
    const wp::float32 var_132 = 1e-09;
    wp::float32 var_133;
    bool var_134;
    const wp::float32 var_135 = 1e-09;
    wp::float32 var_136;
    bool var_137;
    wp::float32 var_138;
    const wp::float32 var_139 = 1e-08;
    wp::float32 var_140;
    wp::float32 var_141;
    wp::float32 var_142;
    wp::vec_t<3, wp::float32> var_143;
    wp::float32 var_144;
    const wp::float32 var_145 = 1e-08;
    wp::float32 var_146;
    wp::float32 var_147;
    wp::float32 var_148;
    wp::vec_t<3, wp::float32> var_149;
    const wp::int32 var_150 = 0;
    wp::float32 var_151;
    const wp::int32 var_152 = 0;
    wp::float32 var_153;
    wp::float32 var_154;
    wp::float32 var_155;
    const wp::int32 var_156 = 0;
    wp::float32 var_157;
    const wp::int32 var_158 = 1;
    wp::float32 var_159;
    wp::float32 var_160;
    wp::float32 var_161;
    const wp::int32 var_162 = 0;
    wp::float32 var_163;
    const wp::int32 var_164 = 2;
    wp::float32 var_165;
    wp::float32 var_166;
    wp::float32 var_167;
    const wp::int32 var_168 = 1;
    wp::float32 var_169;
    const wp::int32 var_170 = 0;
    wp::float32 var_171;
    wp::float32 var_172;
    wp::float32 var_173;
    const wp::int32 var_174 = 1;
    wp::float32 var_175;
    const wp::int32 var_176 = 1;
    wp::float32 var_177;
    wp::float32 var_178;
    wp::float32 var_179;
    const wp::int32 var_180 = 1;
    wp::float32 var_181;
    const wp::int32 var_182 = 2;
    wp::float32 var_183;
    wp::float32 var_184;
    wp::float32 var_185;
    const wp::int32 var_186 = 2;
    wp::float32 var_187;
    const wp::int32 var_188 = 0;
    wp::float32 var_189;
    wp::float32 var_190;
    wp::float32 var_191;
    const wp::int32 var_192 = 2;
    wp::float32 var_193;
    const wp::int32 var_194 = 1;
    wp::float32 var_195;
    wp::float32 var_196;
    wp::float32 var_197;
    const wp::int32 var_198 = 2;
    wp::float32 var_199;
    const wp::int32 var_200 = 2;
    wp::float32 var_201;
    wp::float32 var_202;
    wp::float32 var_203;
    wp::float32 var_204;
    wp::float32 var_205;
    wp::float32 var_206;
    wp::float32 var_207;
    wp::float32 var_208;
    wp::float32 var_209;
    wp::float32 var_210;
    wp::float32 var_211;
    wp::float32 var_212;
    wp::float32 var_213;
    wp::float32 var_214;
    wp::float32 var_215;
    wp::float32 var_216;
    wp::float32 var_217;
    wp::float32 var_218;
    wp::float32 var_219;
    wp::float32 var_220;
    wp::float32 var_221;
    wp::mat_t<3, 3, wp::float32> var_222;
    //---------
    // forward
    // def compute_covariance_matrices(                                                       <L 33>
    // tid = wp.tid()                                                                         <L 45>
    var_0 = builtin_tid1d();
    // start_idx = offsets[tid]                                                               <L 47>
    var_1 = wp::address(var_offsets, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // count = counts[tid]                                                                    <L 48>
    var_4 = wp::address(var_counts, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // if count == 0:                                                                         <L 50>
    var_8 = (var_5 == var_7);
    if (var_8) {
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 53>
        var_10 = wp::float32(var_9);
        var_12 = wp::float32(var_11);
        var_14 = wp::float32(var_13);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 54>
        var_16 = wp::float32(var_15);
        var_18 = wp::float32(var_17);
        var_20 = wp::float32(var_19);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0)                            <L 55>
        var_22 = wp::float32(var_21);
        var_24 = wp::float32(var_23);
        var_26 = wp::float32(var_25);
        var_27 = wp::mat_t<3, 3, wp::float32>(var_10, var_12, var_14, var_16, var_18, var_20, var_22, var_24, var_26);
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        wp::array_store(var_cov_matrices, var_0, var_27);
        // return                                                                             <L 58>
        return;
    }
    // c00 = dtype_scalar(0.0)                                                                <L 62>
    var_29 = wp::float32(var_28);
    // c01 = dtype_scalar(0.0)                                                                <L 63>
    var_31 = wp::float32(var_30);
    // c02 = dtype_scalar(0.0)                                                                <L 64>
    var_33 = wp::float32(var_32);
    // c10 = dtype_scalar(0.0)                                                                <L 65>
    var_35 = wp::float32(var_34);
    // c11 = dtype_scalar(0.0)                                                                <L 66>
    var_37 = wp::float32(var_36);
    // c12 = dtype_scalar(0.0)                                                                <L 67>
    var_39 = wp::float32(var_38);
    // c20 = dtype_scalar(0.0)                                                                <L 68>
    var_41 = wp::float32(var_40);
    // c21 = dtype_scalar(0.0)                                                                <L 69>
    var_43 = wp::float32(var_42);
    // c22 = dtype_scalar(0.0)                                                                <L 70>
    var_45 = wp::float32(var_44);
    // for i in range(count):                                                                 <L 72>
    var_46 = wp::range(var_5);
    start_for_1:;
        if (iter_cmp(var_46) == 0) goto end_for_1;
        var_47 = wp::iter_next(var_46);
        // idx = start_idx + i                                                                <L 73>
        var_48 = wp::add(var_2, var_47);
        // vec_a = flat_a[idx]                                                                <L 74>
        var_49 = wp::address(var_flat_a, var_48);
        var_51 = wp::load(var_49);
        var_50 = wp::copy(var_51);
        // vec_b = flat_b[idx]                                                                <L 75>
        var_52 = wp::address(var_flat_b, var_48);
        var_54 = wp::load(var_52);
        var_53 = wp::copy(var_54);
        // c00 += vec_a[0] * vec_b[0]                                                         <L 78>
        var_56 = wp::extract(var_50, var_55);
        var_58 = wp::extract(var_53, var_57);
        var_59 = wp::mul(var_56, var_58);
        var_60 = wp::add(var_29, var_59);
        // c01 += vec_a[0] * vec_b[1]                                                         <L 79>
        var_62 = wp::extract(var_50, var_61);
        var_64 = wp::extract(var_53, var_63);
        var_65 = wp::mul(var_62, var_64);
        var_66 = wp::add(var_31, var_65);
        // c02 += vec_a[0] * vec_b[2]                                                         <L 80>
        var_68 = wp::extract(var_50, var_67);
        var_70 = wp::extract(var_53, var_69);
        var_71 = wp::mul(var_68, var_70);
        var_72 = wp::add(var_33, var_71);
        // c10 += vec_a[1] * vec_b[0]                                                         <L 82>
        var_74 = wp::extract(var_50, var_73);
        var_76 = wp::extract(var_53, var_75);
        var_77 = wp::mul(var_74, var_76);
        var_78 = wp::add(var_35, var_77);
        // c11 += vec_a[1] * vec_b[1]                                                         <L 83>
        var_80 = wp::extract(var_50, var_79);
        var_82 = wp::extract(var_53, var_81);
        var_83 = wp::mul(var_80, var_82);
        var_84 = wp::add(var_37, var_83);
        // c12 += vec_a[1] * vec_b[2]                                                         <L 84>
        var_86 = wp::extract(var_50, var_85);
        var_88 = wp::extract(var_53, var_87);
        var_89 = wp::mul(var_86, var_88);
        var_90 = wp::add(var_39, var_89);
        // c20 += vec_a[2] * vec_b[0]                                                         <L 86>
        var_92 = wp::extract(var_50, var_91);
        var_94 = wp::extract(var_53, var_93);
        var_95 = wp::mul(var_92, var_94);
        var_96 = wp::add(var_41, var_95);
        // c21 += vec_a[2] * vec_b[1]                                                         <L 87>
        var_98 = wp::extract(var_50, var_97);
        var_100 = wp::extract(var_53, var_99);
        var_101 = wp::mul(var_98, var_100);
        var_102 = wp::add(var_43, var_101);
        // c22 += vec_a[2] * vec_b[2]                                                         <L 88>
        var_104 = wp::extract(var_50, var_103);
        var_106 = wp::extract(var_53, var_105);
        var_107 = wp::mul(var_104, var_106);
        var_108 = wp::add(var_45, var_107);
        wp::assign(var_29, var_60);
        wp::assign(var_31, var_66);
        wp::assign(var_33, var_72);
        wp::assign(var_35, var_78);
        wp::assign(var_37, var_84);
        wp::assign(var_39, var_90);
        wp::assign(var_41, var_96);
        wp::assign(var_43, var_102);
        wp::assign(var_45, var_108);
        goto start_for_1;
    end_for_1:;
    // if count >= 2:                                                                         <L 90>
    var_110 = (var_5 >= var_109);
    if (var_110) {
        // a0 = flat_a[start_idx]                                                             <L 91>
        var_111 = wp::address(var_flat_a, var_2);
        var_113 = wp::load(var_111);
        var_112 = wp::copy(var_113);
        // a1 = flat_a[start_idx + 1]                                                         <L 92>
        var_115 = wp::add(var_2, var_114);
        var_116 = wp::address(var_flat_a, var_115);
        var_118 = wp::load(var_116);
        var_117 = wp::copy(var_118);
        // b0 = flat_b[start_idx]                                                             <L 93>
        var_119 = wp::address(var_flat_b, var_2);
        var_121 = wp::load(var_119);
        var_120 = wp::copy(var_121);
        // b1 = flat_b[start_idx + 1]                                                         <L 94>
        var_123 = wp::add(var_2, var_122);
        var_124 = wp::address(var_flat_b, var_123);
        var_126 = wp::load(var_124);
        var_125 = wp::copy(var_126);
        // n_a = wp.cross(a0, a1)                                                             <L 96>
        var_127 = wp::cross(var_112, var_117);
        // n_b = wp.cross(b0, b1)                                                             <L 97>
        var_128 = wp::cross(var_120, var_125);
        // len_n_a = wp.length(n_a)                                                           <L 98>
        var_129 = wp::length(var_127);
        // len_n_b = wp.length(n_b)                                                           <L 99>
        var_130 = wp::length(var_128);
        // if len_n_a > dtype_scalar(1.0e-9) and len_n_b > dtype_scalar(1.0e-9):              <L 101>
        var_133 = wp::float32(var_132);
        var_134 = (var_129 > var_133);
        var_131 = var_134;
        if (var_131) {
            var_136 = wp::float32(var_135);
            var_137 = (var_130 > var_136);
            var_131 = var_131 && var_137;
        }
        if (var_131) {
            // v_a = n_a * (wp.length(a0) / (len_n_a + dtype_scalar(1.0e-8)))                 <L 102>
            var_138 = wp::length(var_112);
            var_140 = wp::float32(var_139);
            var_141 = wp::add(var_129, var_140);
            var_142 = wp::div(var_138, var_141);
            var_143 = wp::mul(var_127, var_142);
            // v_b = n_b * (wp.length(b0) / (len_n_b + dtype_scalar(1.0e-8)))                 <L 103>
            var_144 = wp::length(var_120);
            var_146 = wp::float32(var_145);
            var_147 = wp::add(var_130, var_146);
            var_148 = wp::div(var_144, var_147);
            var_149 = wp::mul(var_128, var_148);
            // c00 += v_a[0] * v_b[0]                                                         <L 105>
            var_151 = wp::extract(var_143, var_150);
            var_153 = wp::extract(var_149, var_152);
            var_154 = wp::mul(var_151, var_153);
            var_155 = wp::add(var_29, var_154);
            // c01 += v_a[0] * v_b[1]                                                         <L 106>
            var_157 = wp::extract(var_143, var_156);
            var_159 = wp::extract(var_149, var_158);
            var_160 = wp::mul(var_157, var_159);
            var_161 = wp::add(var_31, var_160);
            // c02 += v_a[0] * v_b[2]                                                         <L 107>
            var_163 = wp::extract(var_143, var_162);
            var_165 = wp::extract(var_149, var_164);
            var_166 = wp::mul(var_163, var_165);
            var_167 = wp::add(var_33, var_166);
            // c10 += v_a[1] * v_b[0]                                                         <L 109>
            var_169 = wp::extract(var_143, var_168);
            var_171 = wp::extract(var_149, var_170);
            var_172 = wp::mul(var_169, var_171);
            var_173 = wp::add(var_35, var_172);
            // c11 += v_a[1] * v_b[1]                                                         <L 110>
            var_175 = wp::extract(var_143, var_174);
            var_177 = wp::extract(var_149, var_176);
            var_178 = wp::mul(var_175, var_177);
            var_179 = wp::add(var_37, var_178);
            // c12 += v_a[1] * v_b[2]                                                         <L 111>
            var_181 = wp::extract(var_143, var_180);
            var_183 = wp::extract(var_149, var_182);
            var_184 = wp::mul(var_181, var_183);
            var_185 = wp::add(var_39, var_184);
            // c20 += v_a[2] * v_b[0]                                                         <L 113>
            var_187 = wp::extract(var_143, var_186);
            var_189 = wp::extract(var_149, var_188);
            var_190 = wp::mul(var_187, var_189);
            var_191 = wp::add(var_41, var_190);
            // c21 += v_a[2] * v_b[1]                                                         <L 114>
            var_193 = wp::extract(var_143, var_192);
            var_195 = wp::extract(var_149, var_194);
            var_196 = wp::mul(var_193, var_195);
            var_197 = wp::add(var_43, var_196);
            // c22 += v_a[2] * v_b[2]                                                         <L 115>
            var_199 = wp::extract(var_143, var_198);
            var_201 = wp::extract(var_149, var_200);
            var_202 = wp::mul(var_199, var_201);
            var_203 = wp::add(var_45, var_202);
        }
        var_204 = wp::where(var_131, var_155, var_29);
        var_205 = wp::where(var_131, var_161, var_31);
        var_206 = wp::where(var_131, var_167, var_33);
        var_207 = wp::where(var_131, var_173, var_35);
        var_208 = wp::where(var_131, var_179, var_37);
        var_209 = wp::where(var_131, var_185, var_39);
        var_210 = wp::where(var_131, var_191, var_41);
        var_211 = wp::where(var_131, var_197, var_43);
        var_212 = wp::where(var_131, var_203, var_45);
    }
    var_213 = wp::where(var_110, var_204, var_29);
    var_214 = wp::where(var_110, var_205, var_31);
    var_215 = wp::where(var_110, var_206, var_33);
    var_216 = wp::where(var_110, var_207, var_35);
    var_217 = wp::where(var_110, var_208, var_37);
    var_218 = wp::where(var_110, var_209, var_39);
    var_219 = wp::where(var_110, var_210, var_41);
    var_220 = wp::where(var_110, var_211, var_43);
    var_221 = wp::where(var_110, var_212, var_45);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    // c00, c01, c02,                                                                         <L 120>
    // c10, c11, c12,                                                                         <L 121>
    // c20, c21, c22                                                                          <L 122>
    var_222 = wp::mat_t<3, 3, wp::float32>(var_213, var_214, var_215, var_216, var_217, var_218, var_219, var_220, var_221);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    wp::array_store(var_cov_matrices, var_0, var_222);
}



template <bool wp_linear_contiguous>
static void _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 wp_contiguous_args;
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.flat_a.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_adj_args.flat_a.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_args.flat_b.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_adj_args.flat_b.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_args.offsets.strides[0] = sizeof(wp::int32);
        wp_contiguous_adj_args.offsets.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.counts.strides[0] = sizeof(wp::int32);
        wp_contiguous_adj_args.counts.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float32>> var_flat_a = _wp_args->flat_a;
    wp::array_t<wp::vec_t<3, wp::float32>> var_flat_b = _wp_args->flat_b;
    wp::array_t<wp::int32> var_offsets = _wp_args->offsets;
    wp::array_t<wp::int32> var_counts = _wp_args->counts;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::vec_t<3, wp::float32>> adj_flat_a = _wp_adj_args->flat_a;
    wp::array_t<wp::vec_t<3, wp::float32>> adj_flat_b = _wp_adj_args->flat_b;
    wp::array_t<wp::int32> adj_offsets = _wp_adj_args->offsets;
    wp::array_t<wp::int32> adj_counts = _wp_adj_args->counts;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::int32* var_1;
    wp::int32 var_2;
    wp::int32 var_3;
    wp::int32* var_4;
    wp::int32 var_5;
    wp::int32 var_6;
    const wp::int32 var_7 = 0;
    bool var_8;
    const wp::float32 var_9 = 0.0;
    wp::float32 var_10;
    const wp::float32 var_11 = 0.0;
    wp::float32 var_12;
    const wp::float32 var_13 = 0.0;
    wp::float32 var_14;
    const wp::float32 var_15 = 0.0;
    wp::float32 var_16;
    const wp::float32 var_17 = 0.0;
    wp::float32 var_18;
    const wp::float32 var_19 = 0.0;
    wp::float32 var_20;
    const wp::float32 var_21 = 0.0;
    wp::float32 var_22;
    const wp::float32 var_23 = 0.0;
    wp::float32 var_24;
    const wp::float32 var_25 = 0.0;
    wp::float32 var_26;
    wp::mat_t<3, 3, wp::float32> var_27;
    const wp::float32 var_28 = 0.0;
    wp::float32 var_29;
    const wp::float32 var_30 = 0.0;
    wp::float32 var_31;
    const wp::float32 var_32 = 0.0;
    wp::float32 var_33;
    const wp::float32 var_34 = 0.0;
    wp::float32 var_35;
    const wp::float32 var_36 = 0.0;
    wp::float32 var_37;
    const wp::float32 var_38 = 0.0;
    wp::float32 var_39;
    const wp::float32 var_40 = 0.0;
    wp::float32 var_41;
    const wp::float32 var_42 = 0.0;
    wp::float32 var_43;
    const wp::float32 var_44 = 0.0;
    wp::float32 var_45;
    wp::range_t var_46;
    wp::int32 var_47;
    wp::int32 var_48;
    wp::vec_t<3, wp::float32>* var_49;
    wp::vec_t<3, wp::float32> var_50;
    wp::vec_t<3, wp::float32> var_51;
    wp::vec_t<3, wp::float32>* var_52;
    wp::vec_t<3, wp::float32> var_53;
    wp::vec_t<3, wp::float32> var_54;
    const wp::int32 var_55 = 0;
    wp::float32 var_56;
    const wp::int32 var_57 = 0;
    wp::float32 var_58;
    wp::float32 var_59;
    wp::float32 var_60;
    const wp::int32 var_61 = 0;
    wp::float32 var_62;
    const wp::int32 var_63 = 1;
    wp::float32 var_64;
    wp::float32 var_65;
    wp::float32 var_66;
    const wp::int32 var_67 = 0;
    wp::float32 var_68;
    const wp::int32 var_69 = 2;
    wp::float32 var_70;
    wp::float32 var_71;
    wp::float32 var_72;
    const wp::int32 var_73 = 1;
    wp::float32 var_74;
    const wp::int32 var_75 = 0;
    wp::float32 var_76;
    wp::float32 var_77;
    wp::float32 var_78;
    const wp::int32 var_79 = 1;
    wp::float32 var_80;
    const wp::int32 var_81 = 1;
    wp::float32 var_82;
    wp::float32 var_83;
    wp::float32 var_84;
    const wp::int32 var_85 = 1;
    wp::float32 var_86;
    const wp::int32 var_87 = 2;
    wp::float32 var_88;
    wp::float32 var_89;
    wp::float32 var_90;
    const wp::int32 var_91 = 2;
    wp::float32 var_92;
    const wp::int32 var_93 = 0;
    wp::float32 var_94;
    wp::float32 var_95;
    wp::float32 var_96;
    const wp::int32 var_97 = 2;
    wp::float32 var_98;
    const wp::int32 var_99 = 1;
    wp::float32 var_100;
    wp::float32 var_101;
    wp::float32 var_102;
    const wp::int32 var_103 = 2;
    wp::float32 var_104;
    const wp::int32 var_105 = 2;
    wp::float32 var_106;
    wp::float32 var_107;
    wp::float32 var_108;
    const wp::int32 var_109 = 2;
    bool var_110;
    wp::vec_t<3, wp::float32>* var_111;
    wp::vec_t<3, wp::float32> var_112;
    wp::vec_t<3, wp::float32> var_113;
    const wp::int32 var_114 = 1;
    wp::int32 var_115;
    wp::vec_t<3, wp::float32>* var_116;
    wp::vec_t<3, wp::float32> var_117;
    wp::vec_t<3, wp::float32> var_118;
    wp::vec_t<3, wp::float32>* var_119;
    wp::vec_t<3, wp::float32> var_120;
    wp::vec_t<3, wp::float32> var_121;
    const wp::int32 var_122 = 1;
    wp::int32 var_123;
    wp::vec_t<3, wp::float32>* var_124;
    wp::vec_t<3, wp::float32> var_125;
    wp::vec_t<3, wp::float32> var_126;
    wp::vec_t<3, wp::float32> var_127;
    wp::vec_t<3, wp::float32> var_128;
    wp::float32 var_129;
    wp::float32 var_130;
    bool var_131;
    const wp::float32 var_132 = 1e-09;
    wp::float32 var_133;
    bool var_134;
    const wp::float32 var_135 = 1e-09;
    wp::float32 var_136;
    bool var_137;
    wp::float32 var_138;
    const wp::float32 var_139 = 1e-08;
    wp::float32 var_140;
    wp::float32 var_141;
    wp::float32 var_142;
    wp::vec_t<3, wp::float32> var_143;
    wp::float32 var_144;
    const wp::float32 var_145 = 1e-08;
    wp::float32 var_146;
    wp::float32 var_147;
    wp::float32 var_148;
    wp::vec_t<3, wp::float32> var_149;
    const wp::int32 var_150 = 0;
    wp::float32 var_151;
    const wp::int32 var_152 = 0;
    wp::float32 var_153;
    wp::float32 var_154;
    wp::float32 var_155;
    const wp::int32 var_156 = 0;
    wp::float32 var_157;
    const wp::int32 var_158 = 1;
    wp::float32 var_159;
    wp::float32 var_160;
    wp::float32 var_161;
    const wp::int32 var_162 = 0;
    wp::float32 var_163;
    const wp::int32 var_164 = 2;
    wp::float32 var_165;
    wp::float32 var_166;
    wp::float32 var_167;
    const wp::int32 var_168 = 1;
    wp::float32 var_169;
    const wp::int32 var_170 = 0;
    wp::float32 var_171;
    wp::float32 var_172;
    wp::float32 var_173;
    const wp::int32 var_174 = 1;
    wp::float32 var_175;
    const wp::int32 var_176 = 1;
    wp::float32 var_177;
    wp::float32 var_178;
    wp::float32 var_179;
    const wp::int32 var_180 = 1;
    wp::float32 var_181;
    const wp::int32 var_182 = 2;
    wp::float32 var_183;
    wp::float32 var_184;
    wp::float32 var_185;
    const wp::int32 var_186 = 2;
    wp::float32 var_187;
    const wp::int32 var_188 = 0;
    wp::float32 var_189;
    wp::float32 var_190;
    wp::float32 var_191;
    const wp::int32 var_192 = 2;
    wp::float32 var_193;
    const wp::int32 var_194 = 1;
    wp::float32 var_195;
    wp::float32 var_196;
    wp::float32 var_197;
    const wp::int32 var_198 = 2;
    wp::float32 var_199;
    const wp::int32 var_200 = 2;
    wp::float32 var_201;
    wp::float32 var_202;
    wp::float32 var_203;
    wp::float32 var_204;
    wp::float32 var_205;
    wp::float32 var_206;
    wp::float32 var_207;
    wp::float32 var_208;
    wp::float32 var_209;
    wp::float32 var_210;
    wp::float32 var_211;
    wp::float32 var_212;
    wp::float32 var_213;
    wp::float32 var_214;
    wp::float32 var_215;
    wp::float32 var_216;
    wp::float32 var_217;
    wp::float32 var_218;
    wp::float32 var_219;
    wp::float32 var_220;
    wp::float32 var_221;
    wp::mat_t<3, 3, wp::float32> var_222;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::int32 adj_1 = {};
    wp::int32 adj_2 = {};
    wp::int32 adj_3 = {};
    wp::int32 adj_4 = {};
    wp::int32 adj_5 = {};
    wp::int32 adj_6 = {};
    wp::int32 adj_7 = {};
    bool adj_8 = {};
    wp::float32 adj_9 = {};
    wp::float32 adj_10 = {};
    wp::float32 adj_11 = {};
    wp::float32 adj_12 = {};
    wp::float32 adj_13 = {};
    wp::float32 adj_14 = {};
    wp::float32 adj_15 = {};
    wp::float32 adj_16 = {};
    wp::float32 adj_17 = {};
    wp::float32 adj_18 = {};
    wp::float32 adj_19 = {};
    wp::float32 adj_20 = {};
    wp::float32 adj_21 = {};
    wp::float32 adj_22 = {};
    wp::float32 adj_23 = {};
    wp::float32 adj_24 = {};
    wp::float32 adj_25 = {};
    wp::float32 adj_26 = {};
    wp::mat_t<3, 3, wp::float32> adj_27 = {};
    wp::float32 adj_28 = {};
    wp::float32 adj_29 = {};
    wp::float32 adj_30 = {};
    wp::float32 adj_31 = {};
    wp::float32 adj_32 = {};
    wp::float32 adj_33 = {};
    wp::float32 adj_34 = {};
    wp::float32 adj_35 = {};
    wp::float32 adj_36 = {};
    wp::float32 adj_37 = {};
    wp::float32 adj_38 = {};
    wp::float32 adj_39 = {};
    wp::float32 adj_40 = {};
    wp::float32 adj_41 = {};
    wp::float32 adj_42 = {};
    wp::float32 adj_43 = {};
    wp::float32 adj_44 = {};
    wp::float32 adj_45 = {};
    wp::range_t adj_46 = {};
    wp::int32 adj_47 = {};
    wp::int32 adj_48 = {};
    wp::vec_t<3, wp::float32> adj_49 = {};
    wp::vec_t<3, wp::float32> adj_50 = {};
    wp::vec_t<3, wp::float32> adj_51 = {};
    wp::vec_t<3, wp::float32> adj_52 = {};
    wp::vec_t<3, wp::float32> adj_53 = {};
    wp::vec_t<3, wp::float32> adj_54 = {};
    wp::int32 adj_55 = {};
    wp::float32 adj_56 = {};
    wp::int32 adj_57 = {};
    wp::float32 adj_58 = {};
    wp::float32 adj_59 = {};
    wp::float32 adj_60 = {};
    wp::int32 adj_61 = {};
    wp::float32 adj_62 = {};
    wp::int32 adj_63 = {};
    wp::float32 adj_64 = {};
    wp::float32 adj_65 = {};
    wp::float32 adj_66 = {};
    wp::int32 adj_67 = {};
    wp::float32 adj_68 = {};
    wp::int32 adj_69 = {};
    wp::float32 adj_70 = {};
    wp::float32 adj_71 = {};
    wp::float32 adj_72 = {};
    wp::int32 adj_73 = {};
    wp::float32 adj_74 = {};
    wp::int32 adj_75 = {};
    wp::float32 adj_76 = {};
    wp::float32 adj_77 = {};
    wp::float32 adj_78 = {};
    wp::int32 adj_79 = {};
    wp::float32 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::float32 adj_82 = {};
    wp::float32 adj_83 = {};
    wp::float32 adj_84 = {};
    wp::int32 adj_85 = {};
    wp::float32 adj_86 = {};
    wp::int32 adj_87 = {};
    wp::float32 adj_88 = {};
    wp::float32 adj_89 = {};
    wp::float32 adj_90 = {};
    wp::int32 adj_91 = {};
    wp::float32 adj_92 = {};
    wp::int32 adj_93 = {};
    wp::float32 adj_94 = {};
    wp::float32 adj_95 = {};
    wp::float32 adj_96 = {};
    wp::int32 adj_97 = {};
    wp::float32 adj_98 = {};
    wp::int32 adj_99 = {};
    wp::float32 adj_100 = {};
    wp::float32 adj_101 = {};
    wp::float32 adj_102 = {};
    wp::int32 adj_103 = {};
    wp::float32 adj_104 = {};
    wp::int32 adj_105 = {};
    wp::float32 adj_106 = {};
    wp::float32 adj_107 = {};
    wp::float32 adj_108 = {};
    wp::int32 adj_109 = {};
    bool adj_110 = {};
    wp::vec_t<3, wp::float32> adj_111 = {};
    wp::vec_t<3, wp::float32> adj_112 = {};
    wp::vec_t<3, wp::float32> adj_113 = {};
    wp::int32 adj_114 = {};
    wp::int32 adj_115 = {};
    wp::vec_t<3, wp::float32> adj_116 = {};
    wp::vec_t<3, wp::float32> adj_117 = {};
    wp::vec_t<3, wp::float32> adj_118 = {};
    wp::vec_t<3, wp::float32> adj_119 = {};
    wp::vec_t<3, wp::float32> adj_120 = {};
    wp::vec_t<3, wp::float32> adj_121 = {};
    wp::int32 adj_122 = {};
    wp::int32 adj_123 = {};
    wp::vec_t<3, wp::float32> adj_124 = {};
    wp::vec_t<3, wp::float32> adj_125 = {};
    wp::vec_t<3, wp::float32> adj_126 = {};
    wp::vec_t<3, wp::float32> adj_127 = {};
    wp::vec_t<3, wp::float32> adj_128 = {};
    wp::float32 adj_129 = {};
    wp::float32 adj_130 = {};
    bool adj_131 = {};
    wp::float32 adj_132 = {};
    wp::float32 adj_133 = {};
    bool adj_134 = {};
    wp::float32 adj_135 = {};
    wp::float32 adj_136 = {};
    bool adj_137 = {};
    wp::float32 adj_138 = {};
    wp::float32 adj_139 = {};
    wp::float32 adj_140 = {};
    wp::float32 adj_141 = {};
    wp::float32 adj_142 = {};
    wp::vec_t<3, wp::float32> adj_143 = {};
    wp::float32 adj_144 = {};
    wp::float32 adj_145 = {};
    wp::float32 adj_146 = {};
    wp::float32 adj_147 = {};
    wp::float32 adj_148 = {};
    wp::vec_t<3, wp::float32> adj_149 = {};
    wp::int32 adj_150 = {};
    wp::float32 adj_151 = {};
    wp::int32 adj_152 = {};
    wp::float32 adj_153 = {};
    wp::float32 adj_154 = {};
    wp::float32 adj_155 = {};
    wp::int32 adj_156 = {};
    wp::float32 adj_157 = {};
    wp::int32 adj_158 = {};
    wp::float32 adj_159 = {};
    wp::float32 adj_160 = {};
    wp::float32 adj_161 = {};
    wp::int32 adj_162 = {};
    wp::float32 adj_163 = {};
    wp::int32 adj_164 = {};
    wp::float32 adj_165 = {};
    wp::float32 adj_166 = {};
    wp::float32 adj_167 = {};
    wp::int32 adj_168 = {};
    wp::float32 adj_169 = {};
    wp::int32 adj_170 = {};
    wp::float32 adj_171 = {};
    wp::float32 adj_172 = {};
    wp::float32 adj_173 = {};
    wp::int32 adj_174 = {};
    wp::float32 adj_175 = {};
    wp::int32 adj_176 = {};
    wp::float32 adj_177 = {};
    wp::float32 adj_178 = {};
    wp::float32 adj_179 = {};
    wp::int32 adj_180 = {};
    wp::float32 adj_181 = {};
    wp::int32 adj_182 = {};
    wp::float32 adj_183 = {};
    wp::float32 adj_184 = {};
    wp::float32 adj_185 = {};
    wp::int32 adj_186 = {};
    wp::float32 adj_187 = {};
    wp::int32 adj_188 = {};
    wp::float32 adj_189 = {};
    wp::float32 adj_190 = {};
    wp::float32 adj_191 = {};
    wp::int32 adj_192 = {};
    wp::float32 adj_193 = {};
    wp::int32 adj_194 = {};
    wp::float32 adj_195 = {};
    wp::float32 adj_196 = {};
    wp::float32 adj_197 = {};
    wp::int32 adj_198 = {};
    wp::float32 adj_199 = {};
    wp::int32 adj_200 = {};
    wp::float32 adj_201 = {};
    wp::float32 adj_202 = {};
    wp::float32 adj_203 = {};
    wp::float32 adj_204 = {};
    wp::float32 adj_205 = {};
    wp::float32 adj_206 = {};
    wp::float32 adj_207 = {};
    wp::float32 adj_208 = {};
    wp::float32 adj_209 = {};
    wp::float32 adj_210 = {};
    wp::float32 adj_211 = {};
    wp::float32 adj_212 = {};
    wp::float32 adj_213 = {};
    wp::float32 adj_214 = {};
    wp::float32 adj_215 = {};
    wp::float32 adj_216 = {};
    wp::float32 adj_217 = {};
    wp::float32 adj_218 = {};
    wp::float32 adj_219 = {};
    wp::float32 adj_220 = {};
    wp::float32 adj_221 = {};
    wp::mat_t<3, 3, wp::float32> adj_222 = {};
    //---------
    // forward
    // def compute_covariance_matrices(                                                       <L 33>
    // tid = wp.tid()                                                                         <L 45>
    var_0 = builtin_tid1d();
    // start_idx = offsets[tid]                                                               <L 47>
    var_1 = wp::address(var_offsets, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // count = counts[tid]                                                                    <L 48>
    var_4 = wp::address(var_counts, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // if count == 0:                                                                         <L 50>
    var_8 = (var_5 == var_7);
    if (var_8) {
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 53>
        var_10 = wp::float32(var_9);
        var_12 = wp::float32(var_11);
        var_14 = wp::float32(var_13);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 54>
        var_16 = wp::float32(var_15);
        var_18 = wp::float32(var_17);
        var_20 = wp::float32(var_19);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0)                            <L 55>
        var_22 = wp::float32(var_21);
        var_24 = wp::float32(var_23);
        var_26 = wp::float32(var_25);
        var_27 = wp::mat_t<3, 3, wp::float32>(var_10, var_12, var_14, var_16, var_18, var_20, var_22, var_24, var_26);
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        // wp::array_store(var_cov_matrices, var_0, var_27);
        // return                                                                             <L 58>
        goto label0;
    }
    // c00 = dtype_scalar(0.0)                                                                <L 62>
    var_29 = wp::float32(var_28);
    // c01 = dtype_scalar(0.0)                                                                <L 63>
    var_31 = wp::float32(var_30);
    // c02 = dtype_scalar(0.0)                                                                <L 64>
    var_33 = wp::float32(var_32);
    // c10 = dtype_scalar(0.0)                                                                <L 65>
    var_35 = wp::float32(var_34);
    // c11 = dtype_scalar(0.0)                                                                <L 66>
    var_37 = wp::float32(var_36);
    // c12 = dtype_scalar(0.0)                                                                <L 67>
    var_39 = wp::float32(var_38);
    // c20 = dtype_scalar(0.0)                                                                <L 68>
    var_41 = wp::float32(var_40);
    // c21 = dtype_scalar(0.0)                                                                <L 69>
    var_43 = wp::float32(var_42);
    // c22 = dtype_scalar(0.0)                                                                <L 70>
    var_45 = wp::float32(var_44);
    // for i in range(count):                                                                 <L 72>
    var_46 = wp::range(var_5);
    // if count >= 2:                                                                         <L 90>
    var_110 = (var_5 >= var_109);
    if (var_110) {
        // a0 = flat_a[start_idx]                                                             <L 91>
        var_111 = wp::address(var_flat_a, var_2);
        var_113 = wp::load(var_111);
        var_112 = wp::copy(var_113);
        // a1 = flat_a[start_idx + 1]                                                         <L 92>
        var_115 = wp::add(var_2, var_114);
        var_116 = wp::address(var_flat_a, var_115);
        var_118 = wp::load(var_116);
        var_117 = wp::copy(var_118);
        // b0 = flat_b[start_idx]                                                             <L 93>
        var_119 = wp::address(var_flat_b, var_2);
        var_121 = wp::load(var_119);
        var_120 = wp::copy(var_121);
        // b1 = flat_b[start_idx + 1]                                                         <L 94>
        var_123 = wp::add(var_2, var_122);
        var_124 = wp::address(var_flat_b, var_123);
        var_126 = wp::load(var_124);
        var_125 = wp::copy(var_126);
        // n_a = wp.cross(a0, a1)                                                             <L 96>
        var_127 = wp::cross(var_112, var_117);
        // n_b = wp.cross(b0, b1)                                                             <L 97>
        var_128 = wp::cross(var_120, var_125);
        // len_n_a = wp.length(n_a)                                                           <L 98>
        var_129 = wp::length(var_127);
        // len_n_b = wp.length(n_b)                                                           <L 99>
        var_130 = wp::length(var_128);
        // if len_n_a > dtype_scalar(1.0e-9) and len_n_b > dtype_scalar(1.0e-9):              <L 101>
        var_133 = wp::float32(var_132);
        var_134 = (var_129 > var_133);
        var_131 = var_134;
        if (var_131) {
            var_136 = wp::float32(var_135);
            var_137 = (var_130 > var_136);
            var_131 = var_131 && var_137;
        }
        if (var_131) {
            // v_a = n_a * (wp.length(a0) / (len_n_a + dtype_scalar(1.0e-8)))                 <L 102>
            var_138 = wp::length(var_112);
            var_140 = wp::float32(var_139);
            var_141 = wp::add(var_129, var_140);
            var_142 = wp::div(var_138, var_141);
            var_143 = wp::mul(var_127, var_142);
            // v_b = n_b * (wp.length(b0) / (len_n_b + dtype_scalar(1.0e-8)))                 <L 103>
            var_144 = wp::length(var_120);
            var_146 = wp::float32(var_145);
            var_147 = wp::add(var_130, var_146);
            var_148 = wp::div(var_144, var_147);
            var_149 = wp::mul(var_128, var_148);
            // c00 += v_a[0] * v_b[0]                                                         <L 105>
            var_151 = wp::extract(var_143, var_150);
            var_153 = wp::extract(var_149, var_152);
            var_154 = wp::mul(var_151, var_153);
            var_155 = wp::add(var_29, var_154);
            // c01 += v_a[0] * v_b[1]                                                         <L 106>
            var_157 = wp::extract(var_143, var_156);
            var_159 = wp::extract(var_149, var_158);
            var_160 = wp::mul(var_157, var_159);
            var_161 = wp::add(var_31, var_160);
            // c02 += v_a[0] * v_b[2]                                                         <L 107>
            var_163 = wp::extract(var_143, var_162);
            var_165 = wp::extract(var_149, var_164);
            var_166 = wp::mul(var_163, var_165);
            var_167 = wp::add(var_33, var_166);
            // c10 += v_a[1] * v_b[0]                                                         <L 109>
            var_169 = wp::extract(var_143, var_168);
            var_171 = wp::extract(var_149, var_170);
            var_172 = wp::mul(var_169, var_171);
            var_173 = wp::add(var_35, var_172);
            // c11 += v_a[1] * v_b[1]                                                         <L 110>
            var_175 = wp::extract(var_143, var_174);
            var_177 = wp::extract(var_149, var_176);
            var_178 = wp::mul(var_175, var_177);
            var_179 = wp::add(var_37, var_178);
            // c12 += v_a[1] * v_b[2]                                                         <L 111>
            var_181 = wp::extract(var_143, var_180);
            var_183 = wp::extract(var_149, var_182);
            var_184 = wp::mul(var_181, var_183);
            var_185 = wp::add(var_39, var_184);
            // c20 += v_a[2] * v_b[0]                                                         <L 113>
            var_187 = wp::extract(var_143, var_186);
            var_189 = wp::extract(var_149, var_188);
            var_190 = wp::mul(var_187, var_189);
            var_191 = wp::add(var_41, var_190);
            // c21 += v_a[2] * v_b[1]                                                         <L 114>
            var_193 = wp::extract(var_143, var_192);
            var_195 = wp::extract(var_149, var_194);
            var_196 = wp::mul(var_193, var_195);
            var_197 = wp::add(var_43, var_196);
            // c22 += v_a[2] * v_b[2]                                                         <L 115>
            var_199 = wp::extract(var_143, var_198);
            var_201 = wp::extract(var_149, var_200);
            var_202 = wp::mul(var_199, var_201);
            var_203 = wp::add(var_45, var_202);
        }
        var_204 = wp::where(var_131, var_155, var_29);
        var_205 = wp::where(var_131, var_161, var_31);
        var_206 = wp::where(var_131, var_167, var_33);
        var_207 = wp::where(var_131, var_173, var_35);
        var_208 = wp::where(var_131, var_179, var_37);
        var_209 = wp::where(var_131, var_185, var_39);
        var_210 = wp::where(var_131, var_191, var_41);
        var_211 = wp::where(var_131, var_197, var_43);
        var_212 = wp::where(var_131, var_203, var_45);
    }
    var_213 = wp::where(var_110, var_204, var_29);
    var_214 = wp::where(var_110, var_205, var_31);
    var_215 = wp::where(var_110, var_206, var_33);
    var_216 = wp::where(var_110, var_207, var_35);
    var_217 = wp::where(var_110, var_208, var_37);
    var_218 = wp::where(var_110, var_209, var_39);
    var_219 = wp::where(var_110, var_210, var_41);
    var_220 = wp::where(var_110, var_211, var_43);
    var_221 = wp::where(var_110, var_212, var_45);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    // c00, c01, c02,                                                                         <L 120>
    // c10, c11, c12,                                                                         <L 121>
    // c20, c21, c22                                                                          <L 122>
    var_222 = wp::mat_t<3, 3, wp::float32>(var_213, var_214, var_215, var_216, var_217, var_218, var_219, var_220, var_221);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    // wp::array_store(var_cov_matrices, var_0, var_222);
    //---------
    // reverse
    wp::adj_array_store(var_cov_matrices, var_0, var_222, adj_cov_matrices, adj_0, adj_222);
    // adj: cov_matrices[tid] = dtype_mat(                                                    <L 119>
    wp::adj_mat_t(var_213, var_214, var_215, var_216, var_217, var_218, var_219, var_220, var_221, adj_213, adj_214, adj_215, adj_216, adj_217, adj_218, adj_219, adj_220, adj_221, adj_222);
    // adj: c20, c21, c22                                                                     <L 122>
    // adj: c10, c11, c12,                                                                    <L 121>
    // adj: c00, c01, c02,                                                                    <L 120>
    // adj: cov_matrices[tid] = dtype_mat(                                                    <L 119>
    wp::adj_where(var_110, var_212, var_45, adj_110, adj_212, adj_45, adj_221);
    wp::adj_where(var_110, var_211, var_43, adj_110, adj_211, adj_43, adj_220);
    wp::adj_where(var_110, var_210, var_41, adj_110, adj_210, adj_41, adj_219);
    wp::adj_where(var_110, var_209, var_39, adj_110, adj_209, adj_39, adj_218);
    wp::adj_where(var_110, var_208, var_37, adj_110, adj_208, adj_37, adj_217);
    wp::adj_where(var_110, var_207, var_35, adj_110, adj_207, adj_35, adj_216);
    wp::adj_where(var_110, var_206, var_33, adj_110, adj_206, adj_33, adj_215);
    wp::adj_where(var_110, var_205, var_31, adj_110, adj_205, adj_31, adj_214);
    wp::adj_where(var_110, var_204, var_29, adj_110, adj_204, adj_29, adj_213);
    if (var_110) {
        wp::adj_where(var_131, var_203, var_45, adj_131, adj_203, adj_45, adj_212);
        wp::adj_where(var_131, var_197, var_43, adj_131, adj_197, adj_43, adj_211);
        wp::adj_where(var_131, var_191, var_41, adj_131, adj_191, adj_41, adj_210);
        wp::adj_where(var_131, var_185, var_39, adj_131, adj_185, adj_39, adj_209);
        wp::adj_where(var_131, var_179, var_37, adj_131, adj_179, adj_37, adj_208);
        wp::adj_where(var_131, var_173, var_35, adj_131, adj_173, adj_35, adj_207);
        wp::adj_where(var_131, var_167, var_33, adj_131, adj_167, adj_33, adj_206);
        wp::adj_where(var_131, var_161, var_31, adj_131, adj_161, adj_31, adj_205);
        wp::adj_where(var_131, var_155, var_29, adj_131, adj_155, adj_29, adj_204);
        if (var_131) {
            wp::adj_add(var_45, var_202, adj_45, adj_202, adj_203);
            wp::adj_mul(var_199, var_201, adj_199, adj_201, adj_202);
            wp::adj_extract(var_149, var_200, adj_149, adj_200, adj_201);
            wp::adj_extract(var_143, var_198, adj_143, adj_198, adj_199);
            // adj: c22 += v_a[2] * v_b[2]                                                    <L 115>
            wp::adj_add(var_43, var_196, adj_43, adj_196, adj_197);
            wp::adj_mul(var_193, var_195, adj_193, adj_195, adj_196);
            wp::adj_extract(var_149, var_194, adj_149, adj_194, adj_195);
            wp::adj_extract(var_143, var_192, adj_143, adj_192, adj_193);
            // adj: c21 += v_a[2] * v_b[1]                                                    <L 114>
            wp::adj_add(var_41, var_190, adj_41, adj_190, adj_191);
            wp::adj_mul(var_187, var_189, adj_187, adj_189, adj_190);
            wp::adj_extract(var_149, var_188, adj_149, adj_188, adj_189);
            wp::adj_extract(var_143, var_186, adj_143, adj_186, adj_187);
            // adj: c20 += v_a[2] * v_b[0]                                                    <L 113>
            wp::adj_add(var_39, var_184, adj_39, adj_184, adj_185);
            wp::adj_mul(var_181, var_183, adj_181, adj_183, adj_184);
            wp::adj_extract(var_149, var_182, adj_149, adj_182, adj_183);
            wp::adj_extract(var_143, var_180, adj_143, adj_180, adj_181);
            // adj: c12 += v_a[1] * v_b[2]                                                    <L 111>
            wp::adj_add(var_37, var_178, adj_37, adj_178, adj_179);
            wp::adj_mul(var_175, var_177, adj_175, adj_177, adj_178);
            wp::adj_extract(var_149, var_176, adj_149, adj_176, adj_177);
            wp::adj_extract(var_143, var_174, adj_143, adj_174, adj_175);
            // adj: c11 += v_a[1] * v_b[1]                                                    <L 110>
            wp::adj_add(var_35, var_172, adj_35, adj_172, adj_173);
            wp::adj_mul(var_169, var_171, adj_169, adj_171, adj_172);
            wp::adj_extract(var_149, var_170, adj_149, adj_170, adj_171);
            wp::adj_extract(var_143, var_168, adj_143, adj_168, adj_169);
            // adj: c10 += v_a[1] * v_b[0]                                                    <L 109>
            wp::adj_add(var_33, var_166, adj_33, adj_166, adj_167);
            wp::adj_mul(var_163, var_165, adj_163, adj_165, adj_166);
            wp::adj_extract(var_149, var_164, adj_149, adj_164, adj_165);
            wp::adj_extract(var_143, var_162, adj_143, adj_162, adj_163);
            // adj: c02 += v_a[0] * v_b[2]                                                    <L 107>
            wp::adj_add(var_31, var_160, adj_31, adj_160, adj_161);
            wp::adj_mul(var_157, var_159, adj_157, adj_159, adj_160);
            wp::adj_extract(var_149, var_158, adj_149, adj_158, adj_159);
            wp::adj_extract(var_143, var_156, adj_143, adj_156, adj_157);
            // adj: c01 += v_a[0] * v_b[1]                                                    <L 106>
            wp::adj_add(var_29, var_154, adj_29, adj_154, adj_155);
            wp::adj_mul(var_151, var_153, adj_151, adj_153, adj_154);
            wp::adj_extract(var_149, var_152, adj_149, adj_152, adj_153);
            wp::adj_extract(var_143, var_150, adj_143, adj_150, adj_151);
            // adj: c00 += v_a[0] * v_b[0]                                                    <L 105>
            wp::adj_mul(var_128, var_148, adj_128, adj_148, adj_149);
            wp::adj_div(var_144, var_147, var_148, adj_144, adj_147, adj_148);
            wp::adj_add(var_130, var_146, adj_130, adj_146, adj_147);
            wp::adj_float32(var_145, adj_145, adj_146);
            wp::adj_length(var_120, var_144, adj_120, adj_144);
            // adj: v_b = n_b * (wp.length(b0) / (len_n_b + dtype_scalar(1.0e-8)))            <L 103>
            wp::adj_mul(var_127, var_142, adj_127, adj_142, adj_143);
            wp::adj_div(var_138, var_141, var_142, adj_138, adj_141, adj_142);
            wp::adj_add(var_129, var_140, adj_129, adj_140, adj_141);
            wp::adj_float32(var_139, adj_139, adj_140);
            wp::adj_length(var_112, var_138, adj_112, adj_138);
            // adj: v_a = n_a * (wp.length(a0) / (len_n_a + dtype_scalar(1.0e-8)))            <L 102>
        }
        if (var_131) {
            wp::adj_float32(var_135, adj_135, adj_136);
        }
        wp::adj_float32(var_132, adj_132, adj_133);
        // adj: if len_n_a > dtype_scalar(1.0e-9) and len_n_b > dtype_scalar(1.0e-9):         <L 101>
        wp::adj_length(var_128, var_130, adj_128, adj_130);
        // adj: len_n_b = wp.length(n_b)                                                      <L 99>
        wp::adj_length(var_127, var_129, adj_127, adj_129);
        // adj: len_n_a = wp.length(n_a)                                                      <L 98>
        wp::adj_cross(var_120, var_125, adj_120, adj_125, adj_128);
        // adj: n_b = wp.cross(b0, b1)                                                        <L 97>
        wp::adj_cross(var_112, var_117, adj_112, adj_117, adj_127);
        // adj: n_a = wp.cross(a0, a1)                                                        <L 96>
        wp::adj_copy(var_126, adj_124, adj_125);
        wp::adj_address(var_flat_b, var_123, adj_flat_b, adj_123, adj_124);
        wp::adj_add(var_2, var_122, adj_2, adj_122, adj_123);
        // adj: b1 = flat_b[start_idx + 1]                                                    <L 94>
        wp::adj_copy(var_121, adj_119, adj_120);
        wp::adj_address(var_flat_b, var_2, adj_flat_b, adj_2, adj_119);
        // adj: b0 = flat_b[start_idx]                                                        <L 93>
        wp::adj_copy(var_118, adj_116, adj_117);
        wp::adj_address(var_flat_a, var_115, adj_flat_a, adj_115, adj_116);
        wp::adj_add(var_2, var_114, adj_2, adj_114, adj_115);
        // adj: a1 = flat_a[start_idx + 1]                                                    <L 92>
        wp::adj_copy(var_113, adj_111, adj_112);
        wp::adj_address(var_flat_a, var_2, adj_flat_a, adj_2, adj_111);
        // adj: a0 = flat_a[start_idx]                                                        <L 91>
    }
    // adj: if count >= 2:                                                                    <L 90>
    var_46 = wp::iter_reverse(var_46);
    start_for_1:;
        if (iter_cmp(var_46) == 0) goto end_for_1;
        var_47 = wp::iter_next(var_46);
    	adj_48 = {};
    	adj_49 = {};
    	adj_50 = {};
    	adj_51 = {};
    	adj_52 = {};
    	adj_53 = {};
    	adj_54 = {};
    	adj_55 = {};
    	adj_56 = {};
    	adj_57 = {};
    	adj_58 = {};
    	adj_59 = {};
    	adj_60 = {};
    	adj_61 = {};
    	adj_62 = {};
    	adj_63 = {};
    	adj_64 = {};
    	adj_65 = {};
    	adj_66 = {};
    	adj_67 = {};
    	adj_68 = {};
    	adj_69 = {};
    	adj_70 = {};
    	adj_71 = {};
    	adj_72 = {};
    	adj_73 = {};
    	adj_74 = {};
    	adj_75 = {};
    	adj_76 = {};
    	adj_77 = {};
    	adj_78 = {};
    	adj_79 = {};
    	adj_80 = {};
    	adj_81 = {};
    	adj_82 = {};
    	adj_83 = {};
    	adj_84 = {};
    	adj_85 = {};
    	adj_86 = {};
    	adj_87 = {};
    	adj_88 = {};
    	adj_89 = {};
    	adj_90 = {};
    	adj_91 = {};
    	adj_92 = {};
    	adj_93 = {};
    	adj_94 = {};
    	adj_95 = {};
    	adj_96 = {};
    	adj_97 = {};
    	adj_98 = {};
    	adj_99 = {};
    	adj_100 = {};
    	adj_101 = {};
    	adj_102 = {};
    	adj_103 = {};
    	adj_104 = {};
    	adj_105 = {};
    	adj_106 = {};
    	adj_107 = {};
    	adj_108 = {};
        // idx = start_idx + i                                                                <L 73>
        var_48 = wp::add(var_2, var_47);
        // vec_a = flat_a[idx]                                                                <L 74>
        var_49 = wp::address(var_flat_a, var_48);
        var_51 = wp::load(var_49);
        var_50 = wp::copy(var_51);
        // vec_b = flat_b[idx]                                                                <L 75>
        var_52 = wp::address(var_flat_b, var_48);
        var_54 = wp::load(var_52);
        var_53 = wp::copy(var_54);
        // c00 += vec_a[0] * vec_b[0]                                                         <L 78>
        var_56 = wp::extract(var_50, var_55);
        var_58 = wp::extract(var_53, var_57);
        var_59 = wp::mul(var_56, var_58);
        var_60 = wp::add(var_29, var_59);
        // c01 += vec_a[0] * vec_b[1]                                                         <L 79>
        var_62 = wp::extract(var_50, var_61);
        var_64 = wp::extract(var_53, var_63);
        var_65 = wp::mul(var_62, var_64);
        var_66 = wp::add(var_31, var_65);
        // c02 += vec_a[0] * vec_b[2]                                                         <L 80>
        var_68 = wp::extract(var_50, var_67);
        var_70 = wp::extract(var_53, var_69);
        var_71 = wp::mul(var_68, var_70);
        var_72 = wp::add(var_33, var_71);
        // c10 += vec_a[1] * vec_b[0]                                                         <L 82>
        var_74 = wp::extract(var_50, var_73);
        var_76 = wp::extract(var_53, var_75);
        var_77 = wp::mul(var_74, var_76);
        var_78 = wp::add(var_35, var_77);
        // c11 += vec_a[1] * vec_b[1]                                                         <L 83>
        var_80 = wp::extract(var_50, var_79);
        var_82 = wp::extract(var_53, var_81);
        var_83 = wp::mul(var_80, var_82);
        var_84 = wp::add(var_37, var_83);
        // c12 += vec_a[1] * vec_b[2]                                                         <L 84>
        var_86 = wp::extract(var_50, var_85);
        var_88 = wp::extract(var_53, var_87);
        var_89 = wp::mul(var_86, var_88);
        var_90 = wp::add(var_39, var_89);
        // c20 += vec_a[2] * vec_b[0]                                                         <L 86>
        var_92 = wp::extract(var_50, var_91);
        var_94 = wp::extract(var_53, var_93);
        var_95 = wp::mul(var_92, var_94);
        var_96 = wp::add(var_41, var_95);
        // c21 += vec_a[2] * vec_b[1]                                                         <L 87>
        var_98 = wp::extract(var_50, var_97);
        var_100 = wp::extract(var_53, var_99);
        var_101 = wp::mul(var_98, var_100);
        var_102 = wp::add(var_43, var_101);
        // c22 += vec_a[2] * vec_b[2]                                                         <L 88>
        var_104 = wp::extract(var_50, var_103);
        var_106 = wp::extract(var_53, var_105);
        var_107 = wp::mul(var_104, var_106);
        var_108 = wp::add(var_45, var_107);
        wp::assign(var_29, var_60);
        wp::assign(var_31, var_66);
        wp::assign(var_33, var_72);
        wp::assign(var_35, var_78);
        wp::assign(var_37, var_84);
        wp::assign(var_39, var_90);
        wp::assign(var_41, var_96);
        wp::assign(var_43, var_102);
        wp::assign(var_45, var_108);
        wp::adj_assign(var_45, var_108, adj_45, adj_108);
        wp::adj_assign(var_43, var_102, adj_43, adj_102);
        wp::adj_assign(var_41, var_96, adj_41, adj_96);
        wp::adj_assign(var_39, var_90, adj_39, adj_90);
        wp::adj_assign(var_37, var_84, adj_37, adj_84);
        wp::adj_assign(var_35, var_78, adj_35, adj_78);
        wp::adj_assign(var_33, var_72, adj_33, adj_72);
        wp::adj_assign(var_31, var_66, adj_31, adj_66);
        wp::adj_assign(var_29, var_60, adj_29, adj_60);
        wp::adj_add(var_45, var_107, adj_45, adj_107, adj_108);
        wp::adj_mul(var_104, var_106, adj_104, adj_106, adj_107);
        wp::adj_extract(var_53, var_105, adj_53, adj_105, adj_106);
        wp::adj_extract(var_50, var_103, adj_50, adj_103, adj_104);
        // adj: c22 += vec_a[2] * vec_b[2]                                                    <L 88>
        wp::adj_add(var_43, var_101, adj_43, adj_101, adj_102);
        wp::adj_mul(var_98, var_100, adj_98, adj_100, adj_101);
        wp::adj_extract(var_53, var_99, adj_53, adj_99, adj_100);
        wp::adj_extract(var_50, var_97, adj_50, adj_97, adj_98);
        // adj: c21 += vec_a[2] * vec_b[1]                                                    <L 87>
        wp::adj_add(var_41, var_95, adj_41, adj_95, adj_96);
        wp::adj_mul(var_92, var_94, adj_92, adj_94, adj_95);
        wp::adj_extract(var_53, var_93, adj_53, adj_93, adj_94);
        wp::adj_extract(var_50, var_91, adj_50, adj_91, adj_92);
        // adj: c20 += vec_a[2] * vec_b[0]                                                    <L 86>
        wp::adj_add(var_39, var_89, adj_39, adj_89, adj_90);
        wp::adj_mul(var_86, var_88, adj_86, adj_88, adj_89);
        wp::adj_extract(var_53, var_87, adj_53, adj_87, adj_88);
        wp::adj_extract(var_50, var_85, adj_50, adj_85, adj_86);
        // adj: c12 += vec_a[1] * vec_b[2]                                                    <L 84>
        wp::adj_add(var_37, var_83, adj_37, adj_83, adj_84);
        wp::adj_mul(var_80, var_82, adj_80, adj_82, adj_83);
        wp::adj_extract(var_53, var_81, adj_53, adj_81, adj_82);
        wp::adj_extract(var_50, var_79, adj_50, adj_79, adj_80);
        // adj: c11 += vec_a[1] * vec_b[1]                                                    <L 83>
        wp::adj_add(var_35, var_77, adj_35, adj_77, adj_78);
        wp::adj_mul(var_74, var_76, adj_74, adj_76, adj_77);
        wp::adj_extract(var_53, var_75, adj_53, adj_75, adj_76);
        wp::adj_extract(var_50, var_73, adj_50, adj_73, adj_74);
        // adj: c10 += vec_a[1] * vec_b[0]                                                    <L 82>
        wp::adj_add(var_33, var_71, adj_33, adj_71, adj_72);
        wp::adj_mul(var_68, var_70, adj_68, adj_70, adj_71);
        wp::adj_extract(var_53, var_69, adj_53, adj_69, adj_70);
        wp::adj_extract(var_50, var_67, adj_50, adj_67, adj_68);
        // adj: c02 += vec_a[0] * vec_b[2]                                                    <L 80>
        wp::adj_add(var_31, var_65, adj_31, adj_65, adj_66);
        wp::adj_mul(var_62, var_64, adj_62, adj_64, adj_65);
        wp::adj_extract(var_53, var_63, adj_53, adj_63, adj_64);
        wp::adj_extract(var_50, var_61, adj_50, adj_61, adj_62);
        // adj: c01 += vec_a[0] * vec_b[1]                                                    <L 79>
        wp::adj_add(var_29, var_59, adj_29, adj_59, adj_60);
        wp::adj_mul(var_56, var_58, adj_56, adj_58, adj_59);
        wp::adj_extract(var_53, var_57, adj_53, adj_57, adj_58);
        wp::adj_extract(var_50, var_55, adj_50, adj_55, adj_56);
        // adj: c00 += vec_a[0] * vec_b[0]                                                    <L 78>
        wp::adj_copy(var_54, adj_52, adj_53);
        wp::adj_address(var_flat_b, var_48, adj_flat_b, adj_48, adj_52);
        // adj: vec_b = flat_b[idx]                                                           <L 75>
        wp::adj_copy(var_51, adj_49, adj_50);
        wp::adj_address(var_flat_a, var_48, adj_flat_a, adj_48, adj_49);
        // adj: vec_a = flat_a[idx]                                                           <L 74>
        wp::adj_add(var_2, var_47, adj_2, adj_47, adj_48);
        // adj: idx = start_idx + i                                                           <L 73>
    	goto start_for_1;
    end_for_1:;
    // adj: for i in range(count):                                                            <L 72>
    wp::adj_float32(var_44, adj_44, adj_45);
    // adj: c22 = dtype_scalar(0.0)                                                           <L 70>
    wp::adj_float32(var_42, adj_42, adj_43);
    // adj: c21 = dtype_scalar(0.0)                                                           <L 69>
    wp::adj_float32(var_40, adj_40, adj_41);
    // adj: c20 = dtype_scalar(0.0)                                                           <L 68>
    wp::adj_float32(var_38, adj_38, adj_39);
    // adj: c12 = dtype_scalar(0.0)                                                           <L 67>
    wp::adj_float32(var_36, adj_36, adj_37);
    // adj: c11 = dtype_scalar(0.0)                                                           <L 66>
    wp::adj_float32(var_34, adj_34, adj_35);
    // adj: c10 = dtype_scalar(0.0)                                                           <L 65>
    wp::adj_float32(var_32, adj_32, adj_33);
    // adj: c02 = dtype_scalar(0.0)                                                           <L 64>
    wp::adj_float32(var_30, adj_30, adj_31);
    // adj: c01 = dtype_scalar(0.0)                                                           <L 63>
    wp::adj_float32(var_28, adj_28, adj_29);
    // adj: c00 = dtype_scalar(0.0)                                                           <L 62>
    if (var_8) {
        label0:;
        // adj: return                                                                        <L 58>
        wp::adj_array_store(var_cov_matrices, var_0, var_27, adj_cov_matrices, adj_0, adj_27);
        // adj: cov_matrices[tid] = dtype_mat(                                                <L 52>
        wp::adj_mat_t(var_10, var_12, var_14, var_16, var_18, var_20, var_22, var_24, var_26, adj_10, adj_12, adj_14, adj_16, adj_18, adj_20, adj_22, adj_24, adj_26, adj_27);
        wp::adj_float32(var_25, adj_25, adj_26);
        wp::adj_float32(var_23, adj_23, adj_24);
        wp::adj_float32(var_21, adj_21, adj_22);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0)                       <L 55>
        wp::adj_float32(var_19, adj_19, adj_20);
        wp::adj_float32(var_17, adj_17, adj_18);
        wp::adj_float32(var_15, adj_15, adj_16);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 54>
        wp::adj_float32(var_13, adj_13, adj_14);
        wp::adj_float32(var_11, adj_11, adj_12);
        wp::adj_float32(var_9, adj_9, adj_10);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 53>
        // adj: cov_matrices[tid] = dtype_mat(                                                <L 52>
    }
    // adj: if count == 0:                                                                    <L 50>
    wp::adj_copy(var_6, adj_4, adj_5);
    wp::adj_address(var_counts, var_0, adj_counts, adj_0, adj_4);
    // adj: count = counts[tid]                                                               <L 48>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_offsets, var_0, adj_offsets, adj_0, adj_1);
    // adj: start_idx = offsets[tid]                                                          <L 47>
    // adj: tid = wp.tid()                                                                    <L 45>
    // adj: def compute_covariance_matrices(                                                  <L 33>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->flat_a.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_args->flat_b.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_args->offsets.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->counts.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)));
    if (wp_linear_contiguous)
        _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_args)
{
    _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->flat_a.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_adj_args->flat_a.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_args->flat_b.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_adj_args->flat_b.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_args->offsets.strides[0] == (int)sizeof(wp::int32)) & (_wp_adj_args->offsets.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->counts.strides[0] == (int)sizeof(wp::int32)) & (_wp_adj_args->counts.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)));
    if (wp_linear_contiguous)
        _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3 *_wp_adj_args)
{
    _create_covariance_kernel__locals__compute_covariance_matrices_9b6487b3_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 {
    wp::array_t<wp::vec_t<3, wp::float32>> tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float32>> src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.tgt_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_args.src_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float32>> var_tgt_vecs = _wp_args->tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float32>> var_src_vecs = _wp_args->src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::vec_t<3, wp::float32>* var_1;
    wp::vec_t<3, wp::float32> var_2;
    wp::vec_t<3, wp::float32> var_3;
    wp::vec_t<3, wp::float32>* var_4;
    wp::vec_t<3, wp::float32> var_5;
    wp::vec_t<3, wp::float32> var_6;
    const wp::float32 var_7 = 1e-08;
    wp::float32 var_8;
    wp::float32 var_9;
    wp::float32 var_10;
    wp::float32 var_11;
    wp::vec_t<3, wp::float32> var_12;
    wp::float32 var_13;
    wp::vec_t<3, wp::float32> var_14;
    wp::float32 var_15;
    const wp::float32 var_16 = -1.0;
    wp::float32 var_17;
    const wp::float32 var_18 = 1.0;
    wp::float32 var_19;
    wp::float32 var_20;
    wp::vec_t<3, wp::float32> var_21;
    const wp::float32 var_22 = -1.0;
    wp::float32 var_23;
    const wp::float32 var_24 = 1e-06;
    wp::float32 var_25;
    wp::float32 var_26;
    bool var_27;
    const wp::float32 var_28 = 0.0;
    wp::float32 var_29;
    const wp::float32 var_30 = 0.0;
    wp::float32 var_31;
    const wp::float32 var_32 = 0.0;
    wp::float32 var_33;
    wp::vec_t<3, wp::float32> var_34;
    const wp::int32 var_35 = 0;
    wp::float32 var_36;
    wp::float32 var_37;
    const wp::float32 var_38 = 0.6;
    wp::float32 var_39;
    bool var_40;
    const wp::float32 var_41 = 0.0;
    wp::float32 var_42;
    const wp::float32 var_43 = 1.0;
    wp::float32 var_44;
    const wp::float32 var_45 = 0.0;
    wp::float32 var_46;
    wp::vec_t<3, wp::float32> var_47;
    wp::vec_t<3, wp::float32> var_48;
    const wp::float32 var_49 = 1.0;
    wp::float32 var_50;
    const wp::float32 var_51 = 0.0;
    wp::float32 var_52;
    const wp::float32 var_53 = 0.0;
    wp::float32 var_54;
    wp::vec_t<3, wp::float32> var_55;
    wp::vec_t<3, wp::float32> var_56;
    wp::vec_t<3, wp::float32> var_57;
    wp::float32 var_58;
    wp::vec_t<3, wp::float32> var_59;
    const wp::float32 var_60 = 2.0;
    wp::float32 var_61;
    const wp::int32 var_62 = 0;
    wp::float32 var_63;
    wp::float32 var_64;
    const wp::int32 var_65 = 0;
    wp::float32 var_66;
    wp::float32 var_67;
    const wp::float32 var_68 = 2.0;
    wp::float32 var_69;
    const wp::int32 var_70 = 1;
    wp::float32 var_71;
    wp::float32 var_72;
    const wp::int32 var_73 = 1;
    wp::float32 var_74;
    wp::float32 var_75;
    const wp::float32 var_76 = 2.0;
    wp::float32 var_77;
    const wp::int32 var_78 = 2;
    wp::float32 var_79;
    wp::float32 var_80;
    const wp::int32 var_81 = 2;
    wp::float32 var_82;
    wp::float32 var_83;
    const wp::float32 var_84 = 2.0;
    wp::float32 var_85;
    const wp::int32 var_86 = 0;
    wp::float32 var_87;
    wp::float32 var_88;
    const wp::int32 var_89 = 1;
    wp::float32 var_90;
    wp::float32 var_91;
    const wp::float32 var_92 = 2.0;
    wp::float32 var_93;
    const wp::int32 var_94 = 0;
    wp::float32 var_95;
    wp::float32 var_96;
    const wp::int32 var_97 = 2;
    wp::float32 var_98;
    wp::float32 var_99;
    const wp::float32 var_100 = 2.0;
    wp::float32 var_101;
    const wp::int32 var_102 = 1;
    wp::float32 var_103;
    wp::float32 var_104;
    const wp::int32 var_105 = 2;
    wp::float32 var_106;
    wp::float32 var_107;
    const wp::float32 var_108 = 1.0;
    wp::float32 var_109;
    wp::float32 var_110;
    const wp::float32 var_111 = 1.0;
    wp::float32 var_112;
    wp::float32 var_113;
    const wp::float32 var_114 = 1.0;
    wp::float32 var_115;
    wp::float32 var_116;
    wp::mat_t<3, 3, wp::float32> var_117;
    const wp::float32 var_118 = 1.0;
    wp::float32 var_119;
    const wp::float32 var_120 = 1.0;
    wp::float32 var_121;
    wp::float32 var_122;
    wp::float32 var_123;
    const wp::int32 var_124 = 0;
    wp::float32 var_125;
    const wp::int32 var_126 = 1;
    wp::float32 var_127;
    const wp::int32 var_128 = 2;
    wp::float32 var_129;
    const wp::float32 var_130 = 0.0;
    wp::float32 var_131;
    wp::float32 var_132;
    const wp::float32 var_133 = 0.0;
    wp::float32 var_134;
    wp::float32 var_135;
    wp::float32 var_136;
    const wp::float32 var_137 = 0.0;
    wp::float32 var_138;
    wp::mat_t<3, 3, wp::float32> var_139;
    wp::mat_t<3, 3, wp::float32> var_140;
    const wp::float32 var_141 = 1.0;
    wp::float32 var_142;
    const wp::float32 var_143 = 0.0;
    wp::float32 var_144;
    const wp::float32 var_145 = 0.0;
    wp::float32 var_146;
    const wp::float32 var_147 = 0.0;
    wp::float32 var_148;
    const wp::float32 var_149 = 1.0;
    wp::float32 var_150;
    const wp::float32 var_151 = 0.0;
    wp::float32 var_152;
    const wp::float32 var_153 = 0.0;
    wp::float32 var_154;
    const wp::float32 var_155 = 0.0;
    wp::float32 var_156;
    const wp::float32 var_157 = 1.0;
    wp::float32 var_158;
    wp::mat_t<3, 3, wp::float32> var_159;
    wp::mat_t<3, 3, wp::float32> var_160;
    wp::mat_t<3, 3, wp::float32> var_161;
    wp::mat_t<3, 3, wp::float32> var_162;
    //---------
    // forward
    // def compute_rodrigues_rotation(                                                        <L 140>
    // tid = wp.tid()                                                                         <L 145>
    var_0 = builtin_tid1d();
    // a = src_vecs[tid]                                                                      <L 149>
    var_1 = wp::address(var_src_vecs, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // b = tgt_vecs[tid]                                                                      <L 150>
    var_4 = wp::address(var_tgt_vecs, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // eps = dtype_scalar(1e-8)                                                               <L 152>
    var_8 = wp::float32(var_7);
    // a_len = wp.length(a)                                                                   <L 156>
    var_9 = wp::length(var_2);
    // b_len = wp.length(b)                                                                   <L 157>
    var_10 = wp::length(var_5);
    // a_unit = a / wp.max(a_len, eps)                                                        <L 158>
    var_11 = wp::max(var_9, var_8);
    var_12 = wp::div(var_2, var_11);
    // b_unit = b / wp.max(b_len, eps)                                                        <L 159>
    var_13 = wp::max(var_10, var_8);
    var_14 = wp::div(var_5, var_13);
    // dot = wp.dot(a_unit, b_unit)                                                           <L 163>
    var_15 = wp::dot(var_12, var_14);
    // dot = wp.clamp(dot, dtype_scalar(-1.0), dtype_scalar(1.0))                             <L 164>
    var_17 = wp::float32(var_16);
    var_19 = wp::float32(var_18);
    var_20 = wp::clamp(var_15, var_17, var_19);
    // axis_vec = wp.cross(a_unit, b_unit)                                                    <L 167>
    var_21 = wp::cross(var_12, var_14);
    // if dot < dtype_scalar(-1.0) + dtype_scalar(1e-6):                                      <L 175>
    var_23 = wp::float32(var_22);
    var_25 = wp::float32(var_24);
    var_26 = wp::add(var_23, var_25);
    var_27 = (var_20 < var_26);
    if (var_27) {
        // perp_axis = dtype_vec(dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0))       <L 182>
        var_29 = wp::float32(var_28);
        var_31 = wp::float32(var_30);
        var_33 = wp::float32(var_32);
        var_34 = wp::vec_t<3, wp::float32>(var_29, var_31, var_33);
        // if wp.abs(a_unit[0]) > dtype_scalar(0.6):                                          <L 184>
        var_36 = wp::extract(var_12, var_35);
        var_37 = wp::abs(var_36);
        var_39 = wp::float32(var_38);
        var_40 = (var_37 > var_39);
        if (var_40) {
            // perp_axis = wp.cross(                                                          <L 186>
            // a_unit,                                                                        <L 187>
            // dtype_vec(dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0)),            <L 188>
            var_42 = wp::float32(var_41);
            var_44 = wp::float32(var_43);
            var_46 = wp::float32(var_45);
            var_47 = wp::vec_t<3, wp::float32>(var_42, var_44, var_46);
            var_48 = wp::cross(var_12, var_47);
        }
        if (!var_40) {
            // perp_axis = wp.cross(                                                          <L 192>
            // a_unit,                                                                        <L 193>
            // dtype_vec(dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0)),            <L 194>
            var_50 = wp::float32(var_49);
            var_52 = wp::float32(var_51);
            var_54 = wp::float32(var_53);
            var_55 = wp::vec_t<3, wp::float32>(var_50, var_52, var_54);
            var_56 = wp::cross(var_12, var_55);
        }
        var_57 = wp::where(var_40, var_48, var_56);
        // u = perp_axis / wp.length(perp_axis)                                               <L 198>
        var_58 = wp::length(var_57);
        var_59 = wp::div(var_57, var_58);
        // xx = dtype_scalar(2.0) * u[0] * u[0]                                               <L 202>
        var_61 = wp::float32(var_60);
        var_63 = wp::extract(var_59, var_62);
        var_64 = wp::mul(var_61, var_63);
        var_66 = wp::extract(var_59, var_65);
        var_67 = wp::mul(var_64, var_66);
        // yy = dtype_scalar(2.0) * u[1] * u[1]                                               <L 203>
        var_69 = wp::float32(var_68);
        var_71 = wp::extract(var_59, var_70);
        var_72 = wp::mul(var_69, var_71);
        var_74 = wp::extract(var_59, var_73);
        var_75 = wp::mul(var_72, var_74);
        // zz = dtype_scalar(2.0) * u[2] * u[2]                                               <L 204>
        var_77 = wp::float32(var_76);
        var_79 = wp::extract(var_59, var_78);
        var_80 = wp::mul(var_77, var_79);
        var_82 = wp::extract(var_59, var_81);
        var_83 = wp::mul(var_80, var_82);
        // xy = dtype_scalar(2.0) * u[0] * u[1]                                               <L 205>
        var_85 = wp::float32(var_84);
        var_87 = wp::extract(var_59, var_86);
        var_88 = wp::mul(var_85, var_87);
        var_90 = wp::extract(var_59, var_89);
        var_91 = wp::mul(var_88, var_90);
        // xz = dtype_scalar(2.0) * u[0] * u[2]                                               <L 206>
        var_93 = wp::float32(var_92);
        var_95 = wp::extract(var_59, var_94);
        var_96 = wp::mul(var_93, var_95);
        var_98 = wp::extract(var_59, var_97);
        var_99 = wp::mul(var_96, var_98);
        // yz = dtype_scalar(2.0) * u[1] * u[2]                                               <L 207>
        var_101 = wp::float32(var_100);
        var_103 = wp::extract(var_59, var_102);
        var_104 = wp::mul(var_101, var_103);
        var_106 = wp::extract(var_59, var_105);
        var_107 = wp::mul(var_104, var_106);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        // xx - dtype_scalar(1.0), xy, xz,                                                    <L 211>
        var_109 = wp::float32(var_108);
        var_110 = wp::sub(var_67, var_109);
        // xy, yy - dtype_scalar(1.0), yz,                                                    <L 212>
        var_112 = wp::float32(var_111);
        var_113 = wp::sub(var_75, var_112);
        // xz, yz, zz - dtype_scalar(1.0)                                                     <L 213>
        var_115 = wp::float32(var_114);
        var_116 = wp::sub(var_83, var_115);
        var_117 = wp::mat_t<3, 3, wp::float32>(var_110, var_91, var_99, var_91, var_113, var_107, var_99, var_107, var_116);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        wp::array_store(var_out_rotations, var_0, var_117);
    }
    if (!var_27) {
        // factor = dtype_scalar(1.0) / (dtype_scalar(1.0) + dot)                             <L 220>
        var_119 = wp::float32(var_118);
        var_121 = wp::float32(var_120);
        var_122 = wp::add(var_121, var_20);
        var_123 = wp::div(var_119, var_122);
        // kx = axis_vec[0]                                                                   <L 223>
        var_125 = wp::extract(var_21, var_124);
        // ky = axis_vec[1]                                                                   <L 224>
        var_127 = wp::extract(var_21, var_126);
        // kz = axis_vec[2]                                                                   <L 225>
        var_129 = wp::extract(var_21, var_128);
        // K = dtype_mat(                                                                     <L 239>
        // dtype_scalar(0.0), -kz, ky,                                                        <L 240>
        var_131 = wp::float32(var_130);
        var_132 = wp::neg(var_129);
        // kz, dtype_scalar(0.0), -kx,                                                        <L 241>
        var_134 = wp::float32(var_133);
        var_135 = wp::neg(var_125);
        // -ky, kx, dtype_scalar(0.0)                                                         <L 242>
        var_136 = wp::neg(var_127);
        var_138 = wp::float32(var_137);
        var_139 = wp::mat_t<3, 3, wp::float32>(var_131, var_132, var_127, var_129, var_134, var_135, var_136, var_125, var_138);
        // K2 = K * K                                                                         <L 246>
        var_140 = wp::mul(var_139, var_139);
        // eye = dtype_mat(                                                                   <L 248>
        // dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 249>
        var_142 = wp::float32(var_141);
        var_144 = wp::float32(var_143);
        var_146 = wp::float32(var_145);
        // dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                           <L 250>
        var_148 = wp::float32(var_147);
        var_150 = wp::float32(var_149);
        var_152 = wp::float32(var_151);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(1.0)                            <L 251>
        var_154 = wp::float32(var_153);
        var_156 = wp::float32(var_155);
        var_158 = wp::float32(var_157);
        var_159 = wp::mat_t<3, 3, wp::float32>(var_142, var_144, var_146, var_148, var_150, var_152, var_154, var_156, var_158);
        // out_rotations[tid] = eye + K + factor * K2                                         <L 255>
        var_160 = wp::add(var_159, var_139);
        var_161 = wp::mul(var_123, var_140);
        var_162 = wp::add(var_160, var_161);
        wp::array_store(var_out_rotations, var_0, var_162);
    }
}



template <bool wp_linear_contiguous>
static void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 wp_contiguous_args;
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.tgt_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_adj_args.tgt_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_args.src_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_adj_args.src_vecs.strides[0] = sizeof(wp::vec_t<3, wp::float32>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float32>> var_tgt_vecs = _wp_args->tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float32>> var_src_vecs = _wp_args->src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::vec_t<3, wp::float32>> adj_tgt_vecs = _wp_adj_args->tgt_vecs;
    wp::array_t<wp::vec_t<3, wp::float32>> adj_src_vecs = _wp_adj_args->src_vecs;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::vec_t<3, wp::float32>* var_1;
    wp::vec_t<3, wp::float32> var_2;
    wp::vec_t<3, wp::float32> var_3;
    wp::vec_t<3, wp::float32>* var_4;
    wp::vec_t<3, wp::float32> var_5;
    wp::vec_t<3, wp::float32> var_6;
    const wp::float32 var_7 = 1e-08;
    wp::float32 var_8;
    wp::float32 var_9;
    wp::float32 var_10;
    wp::float32 var_11;
    wp::vec_t<3, wp::float32> var_12;
    wp::float32 var_13;
    wp::vec_t<3, wp::float32> var_14;
    wp::float32 var_15;
    const wp::float32 var_16 = -1.0;
    wp::float32 var_17;
    const wp::float32 var_18 = 1.0;
    wp::float32 var_19;
    wp::float32 var_20;
    wp::vec_t<3, wp::float32> var_21;
    const wp::float32 var_22 = -1.0;
    wp::float32 var_23;
    const wp::float32 var_24 = 1e-06;
    wp::float32 var_25;
    wp::float32 var_26;
    bool var_27;
    const wp::float32 var_28 = 0.0;
    wp::float32 var_29;
    const wp::float32 var_30 = 0.0;
    wp::float32 var_31;
    const wp::float32 var_32 = 0.0;
    wp::float32 var_33;
    wp::vec_t<3, wp::float32> var_34;
    const wp::int32 var_35 = 0;
    wp::float32 var_36;
    wp::float32 var_37;
    const wp::float32 var_38 = 0.6;
    wp::float32 var_39;
    bool var_40;
    const wp::float32 var_41 = 0.0;
    wp::float32 var_42;
    const wp::float32 var_43 = 1.0;
    wp::float32 var_44;
    const wp::float32 var_45 = 0.0;
    wp::float32 var_46;
    wp::vec_t<3, wp::float32> var_47;
    wp::vec_t<3, wp::float32> var_48;
    const wp::float32 var_49 = 1.0;
    wp::float32 var_50;
    const wp::float32 var_51 = 0.0;
    wp::float32 var_52;
    const wp::float32 var_53 = 0.0;
    wp::float32 var_54;
    wp::vec_t<3, wp::float32> var_55;
    wp::vec_t<3, wp::float32> var_56;
    wp::vec_t<3, wp::float32> var_57;
    wp::float32 var_58;
    wp::vec_t<3, wp::float32> var_59;
    const wp::float32 var_60 = 2.0;
    wp::float32 var_61;
    const wp::int32 var_62 = 0;
    wp::float32 var_63;
    wp::float32 var_64;
    const wp::int32 var_65 = 0;
    wp::float32 var_66;
    wp::float32 var_67;
    const wp::float32 var_68 = 2.0;
    wp::float32 var_69;
    const wp::int32 var_70 = 1;
    wp::float32 var_71;
    wp::float32 var_72;
    const wp::int32 var_73 = 1;
    wp::float32 var_74;
    wp::float32 var_75;
    const wp::float32 var_76 = 2.0;
    wp::float32 var_77;
    const wp::int32 var_78 = 2;
    wp::float32 var_79;
    wp::float32 var_80;
    const wp::int32 var_81 = 2;
    wp::float32 var_82;
    wp::float32 var_83;
    const wp::float32 var_84 = 2.0;
    wp::float32 var_85;
    const wp::int32 var_86 = 0;
    wp::float32 var_87;
    wp::float32 var_88;
    const wp::int32 var_89 = 1;
    wp::float32 var_90;
    wp::float32 var_91;
    const wp::float32 var_92 = 2.0;
    wp::float32 var_93;
    const wp::int32 var_94 = 0;
    wp::float32 var_95;
    wp::float32 var_96;
    const wp::int32 var_97 = 2;
    wp::float32 var_98;
    wp::float32 var_99;
    const wp::float32 var_100 = 2.0;
    wp::float32 var_101;
    const wp::int32 var_102 = 1;
    wp::float32 var_103;
    wp::float32 var_104;
    const wp::int32 var_105 = 2;
    wp::float32 var_106;
    wp::float32 var_107;
    const wp::float32 var_108 = 1.0;
    wp::float32 var_109;
    wp::float32 var_110;
    const wp::float32 var_111 = 1.0;
    wp::float32 var_112;
    wp::float32 var_113;
    const wp::float32 var_114 = 1.0;
    wp::float32 var_115;
    wp::float32 var_116;
    wp::mat_t<3, 3, wp::float32> var_117;
    const wp::float32 var_118 = 1.0;
    wp::float32 var_119;
    const wp::float32 var_120 = 1.0;
    wp::float32 var_121;
    wp::float32 var_122;
    wp::float32 var_123;
    const wp::int32 var_124 = 0;
    wp::float32 var_125;
    const wp::int32 var_126 = 1;
    wp::float32 var_127;
    const wp::int32 var_128 = 2;
    wp::float32 var_129;
    const wp::float32 var_130 = 0.0;
    wp::float32 var_131;
    wp::float32 var_132;
    const wp::float32 var_133 = 0.0;
    wp::float32 var_134;
    wp::float32 var_135;
    wp::float32 var_136;
    const wp::float32 var_137 = 0.0;
    wp::float32 var_138;
    wp::mat_t<3, 3, wp::float32> var_139;
    wp::mat_t<3, 3, wp::float32> var_140;
    const wp::float32 var_141 = 1.0;
    wp::float32 var_142;
    const wp::float32 var_143 = 0.0;
    wp::float32 var_144;
    const wp::float32 var_145 = 0.0;
    wp::float32 var_146;
    const wp::float32 var_147 = 0.0;
    wp::float32 var_148;
    const wp::float32 var_149 = 1.0;
    wp::float32 var_150;
    const wp::float32 var_151 = 0.0;
    wp::float32 var_152;
    const wp::float32 var_153 = 0.0;
    wp::float32 var_154;
    const wp::float32 var_155 = 0.0;
    wp::float32 var_156;
    const wp::float32 var_157 = 1.0;
    wp::float32 var_158;
    wp::mat_t<3, 3, wp::float32> var_159;
    wp::mat_t<3, 3, wp::float32> var_160;
    wp::mat_t<3, 3, wp::float32> var_161;
    wp::mat_t<3, 3, wp::float32> var_162;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::vec_t<3, wp::float32> adj_1 = {};
    wp::vec_t<3, wp::float32> adj_2 = {};
    wp::vec_t<3, wp::float32> adj_3 = {};
    wp::vec_t<3, wp::float32> adj_4 = {};
    wp::vec_t<3, wp::float32> adj_5 = {};
    wp::vec_t<3, wp::float32> adj_6 = {};
    wp::float32 adj_7 = {};
    wp::float32 adj_8 = {};
    wp::float32 adj_9 = {};
    wp::float32 adj_10 = {};
    wp::float32 adj_11 = {};
    wp::vec_t<3, wp::float32> adj_12 = {};
    wp::float32 adj_13 = {};
    wp::vec_t<3, wp::float32> adj_14 = {};
    wp::float32 adj_15 = {};
    wp::float32 adj_16 = {};
    wp::float32 adj_17 = {};
    wp::float32 adj_18 = {};
    wp::float32 adj_19 = {};
    wp::float32 adj_20 = {};
    wp::vec_t<3, wp::float32> adj_21 = {};
    wp::float32 adj_22 = {};
    wp::float32 adj_23 = {};
    wp::float32 adj_24 = {};
    wp::float32 adj_25 = {};
    wp::float32 adj_26 = {};
    bool adj_27 = {};
    wp::float32 adj_28 = {};
    wp::float32 adj_29 = {};
    wp::float32 adj_30 = {};
    wp::float32 adj_31 = {};
    wp::float32 adj_32 = {};
    wp::float32 adj_33 = {};
    wp::vec_t<3, wp::float32> adj_34 = {};
    wp::int32 adj_35 = {};
    wp::float32 adj_36 = {};
    wp::float32 adj_37 = {};
    wp::float32 adj_38 = {};
    wp::float32 adj_39 = {};
    bool adj_40 = {};
    wp::float32 adj_41 = {};
    wp::float32 adj_42 = {};
    wp::float32 adj_43 = {};
    wp::float32 adj_44 = {};
    wp::float32 adj_45 = {};
    wp::float32 adj_46 = {};
    wp::vec_t<3, wp::float32> adj_47 = {};
    wp::vec_t<3, wp::float32> adj_48 = {};
    wp::float32 adj_49 = {};
    wp::float32 adj_50 = {};
    wp::float32 adj_51 = {};
    wp::float32 adj_52 = {};
    wp::float32 adj_53 = {};
    wp::float32 adj_54 = {};
    wp::vec_t<3, wp::float32> adj_55 = {};
    wp::vec_t<3, wp::float32> adj_56 = {};
    wp::vec_t<3, wp::float32> adj_57 = {};
    wp::float32 adj_58 = {};
    wp::vec_t<3, wp::float32> adj_59 = {};
    wp::float32 adj_60 = {};
    wp::float32 adj_61 = {};
    wp::int32 adj_62 = {};
    wp::float32 adj_63 = {};
    wp::float32 adj_64 = {};
    wp::int32 adj_65 = {};
    wp::float32 adj_66 = {};
    wp::float32 adj_67 = {};
    wp::float32 adj_68 = {};
    wp::float32 adj_69 = {};
    wp::int32 adj_70 = {};
    wp::float32 adj_71 = {};
    wp::float32 adj_72 = {};
    wp::int32 adj_73 = {};
    wp::float32 adj_74 = {};
    wp::float32 adj_75 = {};
    wp::float32 adj_76 = {};
    wp::float32 adj_77 = {};
    wp::int32 adj_78 = {};
    wp::float32 adj_79 = {};
    wp::float32 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::float32 adj_82 = {};
    wp::float32 adj_83 = {};
    wp::float32 adj_84 = {};
    wp::float32 adj_85 = {};
    wp::int32 adj_86 = {};
    wp::float32 adj_87 = {};
    wp::float32 adj_88 = {};
    wp::int32 adj_89 = {};
    wp::float32 adj_90 = {};
    wp::float32 adj_91 = {};
    wp::float32 adj_92 = {};
    wp::float32 adj_93 = {};
    wp::int32 adj_94 = {};
    wp::float32 adj_95 = {};
    wp::float32 adj_96 = {};
    wp::int32 adj_97 = {};
    wp::float32 adj_98 = {};
    wp::float32 adj_99 = {};
    wp::float32 adj_100 = {};
    wp::float32 adj_101 = {};
    wp::int32 adj_102 = {};
    wp::float32 adj_103 = {};
    wp::float32 adj_104 = {};
    wp::int32 adj_105 = {};
    wp::float32 adj_106 = {};
    wp::float32 adj_107 = {};
    wp::float32 adj_108 = {};
    wp::float32 adj_109 = {};
    wp::float32 adj_110 = {};
    wp::float32 adj_111 = {};
    wp::float32 adj_112 = {};
    wp::float32 adj_113 = {};
    wp::float32 adj_114 = {};
    wp::float32 adj_115 = {};
    wp::float32 adj_116 = {};
    wp::mat_t<3, 3, wp::float32> adj_117 = {};
    wp::float32 adj_118 = {};
    wp::float32 adj_119 = {};
    wp::float32 adj_120 = {};
    wp::float32 adj_121 = {};
    wp::float32 adj_122 = {};
    wp::float32 adj_123 = {};
    wp::int32 adj_124 = {};
    wp::float32 adj_125 = {};
    wp::int32 adj_126 = {};
    wp::float32 adj_127 = {};
    wp::int32 adj_128 = {};
    wp::float32 adj_129 = {};
    wp::float32 adj_130 = {};
    wp::float32 adj_131 = {};
    wp::float32 adj_132 = {};
    wp::float32 adj_133 = {};
    wp::float32 adj_134 = {};
    wp::float32 adj_135 = {};
    wp::float32 adj_136 = {};
    wp::float32 adj_137 = {};
    wp::float32 adj_138 = {};
    wp::mat_t<3, 3, wp::float32> adj_139 = {};
    wp::mat_t<3, 3, wp::float32> adj_140 = {};
    wp::float32 adj_141 = {};
    wp::float32 adj_142 = {};
    wp::float32 adj_143 = {};
    wp::float32 adj_144 = {};
    wp::float32 adj_145 = {};
    wp::float32 adj_146 = {};
    wp::float32 adj_147 = {};
    wp::float32 adj_148 = {};
    wp::float32 adj_149 = {};
    wp::float32 adj_150 = {};
    wp::float32 adj_151 = {};
    wp::float32 adj_152 = {};
    wp::float32 adj_153 = {};
    wp::float32 adj_154 = {};
    wp::float32 adj_155 = {};
    wp::float32 adj_156 = {};
    wp::float32 adj_157 = {};
    wp::float32 adj_158 = {};
    wp::mat_t<3, 3, wp::float32> adj_159 = {};
    wp::mat_t<3, 3, wp::float32> adj_160 = {};
    wp::mat_t<3, 3, wp::float32> adj_161 = {};
    wp::mat_t<3, 3, wp::float32> adj_162 = {};
    //---------
    // forward
    // def compute_rodrigues_rotation(                                                        <L 140>
    // tid = wp.tid()                                                                         <L 145>
    var_0 = builtin_tid1d();
    // a = src_vecs[tid]                                                                      <L 149>
    var_1 = wp::address(var_src_vecs, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // b = tgt_vecs[tid]                                                                      <L 150>
    var_4 = wp::address(var_tgt_vecs, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // eps = dtype_scalar(1e-8)                                                               <L 152>
    var_8 = wp::float32(var_7);
    // a_len = wp.length(a)                                                                   <L 156>
    var_9 = wp::length(var_2);
    // b_len = wp.length(b)                                                                   <L 157>
    var_10 = wp::length(var_5);
    // a_unit = a / wp.max(a_len, eps)                                                        <L 158>
    var_11 = wp::max(var_9, var_8);
    var_12 = wp::div(var_2, var_11);
    // b_unit = b / wp.max(b_len, eps)                                                        <L 159>
    var_13 = wp::max(var_10, var_8);
    var_14 = wp::div(var_5, var_13);
    // dot = wp.dot(a_unit, b_unit)                                                           <L 163>
    var_15 = wp::dot(var_12, var_14);
    // dot = wp.clamp(dot, dtype_scalar(-1.0), dtype_scalar(1.0))                             <L 164>
    var_17 = wp::float32(var_16);
    var_19 = wp::float32(var_18);
    var_20 = wp::clamp(var_15, var_17, var_19);
    // axis_vec = wp.cross(a_unit, b_unit)                                                    <L 167>
    var_21 = wp::cross(var_12, var_14);
    // if dot < dtype_scalar(-1.0) + dtype_scalar(1e-6):                                      <L 175>
    var_23 = wp::float32(var_22);
    var_25 = wp::float32(var_24);
    var_26 = wp::add(var_23, var_25);
    var_27 = (var_20 < var_26);
    if (var_27) {
        // perp_axis = dtype_vec(dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0))       <L 182>
        var_29 = wp::float32(var_28);
        var_31 = wp::float32(var_30);
        var_33 = wp::float32(var_32);
        var_34 = wp::vec_t<3, wp::float32>(var_29, var_31, var_33);
        // if wp.abs(a_unit[0]) > dtype_scalar(0.6):                                          <L 184>
        var_36 = wp::extract(var_12, var_35);
        var_37 = wp::abs(var_36);
        var_39 = wp::float32(var_38);
        var_40 = (var_37 > var_39);
        if (var_40) {
            // perp_axis = wp.cross(                                                          <L 186>
            // a_unit,                                                                        <L 187>
            // dtype_vec(dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0)),            <L 188>
            var_42 = wp::float32(var_41);
            var_44 = wp::float32(var_43);
            var_46 = wp::float32(var_45);
            var_47 = wp::vec_t<3, wp::float32>(var_42, var_44, var_46);
            var_48 = wp::cross(var_12, var_47);
        }
        if (!var_40) {
            // perp_axis = wp.cross(                                                          <L 192>
            // a_unit,                                                                        <L 193>
            // dtype_vec(dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0)),            <L 194>
            var_50 = wp::float32(var_49);
            var_52 = wp::float32(var_51);
            var_54 = wp::float32(var_53);
            var_55 = wp::vec_t<3, wp::float32>(var_50, var_52, var_54);
            var_56 = wp::cross(var_12, var_55);
        }
        var_57 = wp::where(var_40, var_48, var_56);
        // u = perp_axis / wp.length(perp_axis)                                               <L 198>
        var_58 = wp::length(var_57);
        var_59 = wp::div(var_57, var_58);
        // xx = dtype_scalar(2.0) * u[0] * u[0]                                               <L 202>
        var_61 = wp::float32(var_60);
        var_63 = wp::extract(var_59, var_62);
        var_64 = wp::mul(var_61, var_63);
        var_66 = wp::extract(var_59, var_65);
        var_67 = wp::mul(var_64, var_66);
        // yy = dtype_scalar(2.0) * u[1] * u[1]                                               <L 203>
        var_69 = wp::float32(var_68);
        var_71 = wp::extract(var_59, var_70);
        var_72 = wp::mul(var_69, var_71);
        var_74 = wp::extract(var_59, var_73);
        var_75 = wp::mul(var_72, var_74);
        // zz = dtype_scalar(2.0) * u[2] * u[2]                                               <L 204>
        var_77 = wp::float32(var_76);
        var_79 = wp::extract(var_59, var_78);
        var_80 = wp::mul(var_77, var_79);
        var_82 = wp::extract(var_59, var_81);
        var_83 = wp::mul(var_80, var_82);
        // xy = dtype_scalar(2.0) * u[0] * u[1]                                               <L 205>
        var_85 = wp::float32(var_84);
        var_87 = wp::extract(var_59, var_86);
        var_88 = wp::mul(var_85, var_87);
        var_90 = wp::extract(var_59, var_89);
        var_91 = wp::mul(var_88, var_90);
        // xz = dtype_scalar(2.0) * u[0] * u[2]                                               <L 206>
        var_93 = wp::float32(var_92);
        var_95 = wp::extract(var_59, var_94);
        var_96 = wp::mul(var_93, var_95);
        var_98 = wp::extract(var_59, var_97);
        var_99 = wp::mul(var_96, var_98);
        // yz = dtype_scalar(2.0) * u[1] * u[2]                                               <L 207>
        var_101 = wp::float32(var_100);
        var_103 = wp::extract(var_59, var_102);
        var_104 = wp::mul(var_101, var_103);
        var_106 = wp::extract(var_59, var_105);
        var_107 = wp::mul(var_104, var_106);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        // xx - dtype_scalar(1.0), xy, xz,                                                    <L 211>
        var_109 = wp::float32(var_108);
        var_110 = wp::sub(var_67, var_109);
        // xy, yy - dtype_scalar(1.0), yz,                                                    <L 212>
        var_112 = wp::float32(var_111);
        var_113 = wp::sub(var_75, var_112);
        // xz, yz, zz - dtype_scalar(1.0)                                                     <L 213>
        var_115 = wp::float32(var_114);
        var_116 = wp::sub(var_83, var_115);
        var_117 = wp::mat_t<3, 3, wp::float32>(var_110, var_91, var_99, var_91, var_113, var_107, var_99, var_107, var_116);
        // out_rotations[tid] = dtype_mat(                                                    <L 210>
        // wp::array_store(var_out_rotations, var_0, var_117);
    }
    if (!var_27) {
        // factor = dtype_scalar(1.0) / (dtype_scalar(1.0) + dot)                             <L 220>
        var_119 = wp::float32(var_118);
        var_121 = wp::float32(var_120);
        var_122 = wp::add(var_121, var_20);
        var_123 = wp::div(var_119, var_122);
        // kx = axis_vec[0]                                                                   <L 223>
        var_125 = wp::extract(var_21, var_124);
        // ky = axis_vec[1]                                                                   <L 224>
        var_127 = wp::extract(var_21, var_126);
        // kz = axis_vec[2]                                                                   <L 225>
        var_129 = wp::extract(var_21, var_128);
        // K = dtype_mat(                                                                     <L 239>
        // dtype_scalar(0.0), -kz, ky,                                                        <L 240>
        var_131 = wp::float32(var_130);
        var_132 = wp::neg(var_129);
        // kz, dtype_scalar(0.0), -kx,                                                        <L 241>
        var_134 = wp::float32(var_133);
        var_135 = wp::neg(var_125);
        // -ky, kx, dtype_scalar(0.0)                                                         <L 242>
        var_136 = wp::neg(var_127);
        var_138 = wp::float32(var_137);
        var_139 = wp::mat_t<3, 3, wp::float32>(var_131, var_132, var_127, var_129, var_134, var_135, var_136, var_125, var_138);
        // K2 = K * K                                                                         <L 246>
        var_140 = wp::mul(var_139, var_139);
        // eye = dtype_mat(                                                                   <L 248>
        // dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 249>
        var_142 = wp::float32(var_141);
        var_144 = wp::float32(var_143);
        var_146 = wp::float32(var_145);
        // dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                           <L 250>
        var_148 = wp::float32(var_147);
        var_150 = wp::float32(var_149);
        var_152 = wp::float32(var_151);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(1.0)                            <L 251>
        var_154 = wp::float32(var_153);
        var_156 = wp::float32(var_155);
        var_158 = wp::float32(var_157);
        var_159 = wp::mat_t<3, 3, wp::float32>(var_142, var_144, var_146, var_148, var_150, var_152, var_154, var_156, var_158);
        // out_rotations[tid] = eye + K + factor * K2                                         <L 255>
        var_160 = wp::add(var_159, var_139);
        var_161 = wp::mul(var_123, var_140);
        var_162 = wp::add(var_160, var_161);
        // wp::array_store(var_out_rotations, var_0, var_162);
    }
    //---------
    // reverse
    if (!var_27) {
        wp::adj_array_store(var_out_rotations, var_0, var_162, adj_out_rotations, adj_0, adj_162);
        wp::adj_add(var_160, var_161, adj_160, adj_161, adj_162);
        wp::adj_mul(var_123, var_140, adj_123, adj_140, adj_161);
        wp::adj_add(var_159, var_139, adj_159, adj_139, adj_160);
        // adj: out_rotations[tid] = eye + K + factor * K2                                    <L 255>
        wp::adj_mat_t(var_142, var_144, var_146, var_148, var_150, var_152, var_154, var_156, var_158, adj_142, adj_144, adj_146, adj_148, adj_150, adj_152, adj_154, adj_156, adj_158, adj_159);
        wp::adj_float32(var_157, adj_157, adj_158);
        wp::adj_float32(var_155, adj_155, adj_156);
        wp::adj_float32(var_153, adj_153, adj_154);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(1.0)                       <L 251>
        wp::adj_float32(var_151, adj_151, adj_152);
        wp::adj_float32(var_149, adj_149, adj_150);
        wp::adj_float32(var_147, adj_147, adj_148);
        // adj: dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0),                      <L 250>
        wp::adj_float32(var_145, adj_145, adj_146);
        wp::adj_float32(var_143, adj_143, adj_144);
        wp::adj_float32(var_141, adj_141, adj_142);
        // adj: dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 249>
        // adj: eye = dtype_mat(                                                              <L 248>
        wp::adj_mul(var_139, var_139, adj_139, adj_139, adj_140);
        // adj: K2 = K * K                                                                    <L 246>
        wp::adj_mat_t(var_131, var_132, var_127, var_129, var_134, var_135, var_136, var_125, var_138, adj_131, adj_132, adj_127, adj_129, adj_134, adj_135, adj_136, adj_125, adj_138, adj_139);
        wp::adj_float32(var_137, adj_137, adj_138);
        wp::adj_neg(var_127, adj_127, adj_136);
        // adj: -ky, kx, dtype_scalar(0.0)                                                    <L 242>
        wp::adj_neg(var_125, adj_125, adj_135);
        wp::adj_float32(var_133, adj_133, adj_134);
        // adj: kz, dtype_scalar(0.0), -kx,                                                   <L 241>
        wp::adj_neg(var_129, adj_129, adj_132);
        wp::adj_float32(var_130, adj_130, adj_131);
        // adj: dtype_scalar(0.0), -kz, ky,                                                   <L 240>
        // adj: K = dtype_mat(                                                                <L 239>
        wp::adj_extract(var_21, var_128, adj_21, adj_128, adj_129);
        // adj: kz = axis_vec[2]                                                              <L 225>
        wp::adj_extract(var_21, var_126, adj_21, adj_126, adj_127);
        // adj: ky = axis_vec[1]                                                              <L 224>
        wp::adj_extract(var_21, var_124, adj_21, adj_124, adj_125);
        // adj: kx = axis_vec[0]                                                              <L 223>
        wp::adj_div(var_119, var_122, var_123, adj_119, adj_122, adj_123);
        wp::adj_add(var_121, var_20, adj_121, adj_20, adj_122);
        wp::adj_float32(var_120, adj_120, adj_121);
        wp::adj_float32(var_118, adj_118, adj_119);
        // adj: factor = dtype_scalar(1.0) / (dtype_scalar(1.0) + dot)                        <L 220>
    }
    if (var_27) {
        wp::adj_array_store(var_out_rotations, var_0, var_117, adj_out_rotations, adj_0, adj_117);
        // adj: out_rotations[tid] = dtype_mat(                                               <L 210>
        wp::adj_mat_t(var_110, var_91, var_99, var_91, var_113, var_107, var_99, var_107, var_116, adj_110, adj_91, adj_99, adj_91, adj_113, adj_107, adj_99, adj_107, adj_116, adj_117);
        wp::adj_sub(var_83, var_115, adj_83, adj_115, adj_116);
        wp::adj_float32(var_114, adj_114, adj_115);
        // adj: xz, yz, zz - dtype_scalar(1.0)                                                <L 213>
        wp::adj_sub(var_75, var_112, adj_75, adj_112, adj_113);
        wp::adj_float32(var_111, adj_111, adj_112);
        // adj: xy, yy - dtype_scalar(1.0), yz,                                               <L 212>
        wp::adj_sub(var_67, var_109, adj_67, adj_109, adj_110);
        wp::adj_float32(var_108, adj_108, adj_109);
        // adj: xx - dtype_scalar(1.0), xy, xz,                                               <L 211>
        // adj: out_rotations[tid] = dtype_mat(                                               <L 210>
        wp::adj_mul(var_104, var_106, adj_104, adj_106, adj_107);
        wp::adj_extract(var_59, var_105, adj_59, adj_105, adj_106);
        wp::adj_mul(var_101, var_103, adj_101, adj_103, adj_104);
        wp::adj_extract(var_59, var_102, adj_59, adj_102, adj_103);
        wp::adj_float32(var_100, adj_100, adj_101);
        // adj: yz = dtype_scalar(2.0) * u[1] * u[2]                                          <L 207>
        wp::adj_mul(var_96, var_98, adj_96, adj_98, adj_99);
        wp::adj_extract(var_59, var_97, adj_59, adj_97, adj_98);
        wp::adj_mul(var_93, var_95, adj_93, adj_95, adj_96);
        wp::adj_extract(var_59, var_94, adj_59, adj_94, adj_95);
        wp::adj_float32(var_92, adj_92, adj_93);
        // adj: xz = dtype_scalar(2.0) * u[0] * u[2]                                          <L 206>
        wp::adj_mul(var_88, var_90, adj_88, adj_90, adj_91);
        wp::adj_extract(var_59, var_89, adj_59, adj_89, adj_90);
        wp::adj_mul(var_85, var_87, adj_85, adj_87, adj_88);
        wp::adj_extract(var_59, var_86, adj_59, adj_86, adj_87);
        wp::adj_float32(var_84, adj_84, adj_85);
        // adj: xy = dtype_scalar(2.0) * u[0] * u[1]                                          <L 205>
        wp::adj_mul(var_80, var_82, adj_80, adj_82, adj_83);
        wp::adj_extract(var_59, var_81, adj_59, adj_81, adj_82);
        wp::adj_mul(var_77, var_79, adj_77, adj_79, adj_80);
        wp::adj_extract(var_59, var_78, adj_59, adj_78, adj_79);
        wp::adj_float32(var_76, adj_76, adj_77);
        // adj: zz = dtype_scalar(2.0) * u[2] * u[2]                                          <L 204>
        wp::adj_mul(var_72, var_74, adj_72, adj_74, adj_75);
        wp::adj_extract(var_59, var_73, adj_59, adj_73, adj_74);
        wp::adj_mul(var_69, var_71, adj_69, adj_71, adj_72);
        wp::adj_extract(var_59, var_70, adj_59, adj_70, adj_71);
        wp::adj_float32(var_68, adj_68, adj_69);
        // adj: yy = dtype_scalar(2.0) * u[1] * u[1]                                          <L 203>
        wp::adj_mul(var_64, var_66, adj_64, adj_66, adj_67);
        wp::adj_extract(var_59, var_65, adj_59, adj_65, adj_66);
        wp::adj_mul(var_61, var_63, adj_61, adj_63, adj_64);
        wp::adj_extract(var_59, var_62, adj_59, adj_62, adj_63);
        wp::adj_float32(var_60, adj_60, adj_61);
        // adj: xx = dtype_scalar(2.0) * u[0] * u[0]                                          <L 202>
        wp::adj_div(var_57, var_58, adj_57, adj_58, adj_59);
        wp::adj_length(var_57, var_58, adj_57, adj_58);
        // adj: u = perp_axis / wp.length(perp_axis)                                          <L 198>
        wp::adj_where(var_40, var_48, var_56, adj_40, adj_48, adj_56, adj_57);
        if (!var_40) {
            wp::adj_cross(var_12, var_55, adj_12, adj_55, adj_56);
            wp::adj_vec_t(var_50, var_52, var_54, adj_50, adj_52, adj_54, adj_55);
            wp::adj_float32(var_53, adj_53, adj_54);
            wp::adj_float32(var_51, adj_51, adj_52);
            wp::adj_float32(var_49, adj_49, adj_50);
            // adj: dtype_vec(dtype_scalar(1.0), dtype_scalar(0.0), dtype_scalar(0.0)),       <L 194>
            // adj: a_unit,                                                                   <L 193>
            // adj: perp_axis = wp.cross(                                                     <L 192>
        }
        if (var_40) {
            wp::adj_cross(var_12, var_47, adj_12, adj_47, adj_48);
            wp::adj_vec_t(var_42, var_44, var_46, adj_42, adj_44, adj_46, adj_47);
            wp::adj_float32(var_45, adj_45, adj_46);
            wp::adj_float32(var_43, adj_43, adj_44);
            wp::adj_float32(var_41, adj_41, adj_42);
            // adj: dtype_vec(dtype_scalar(0.0), dtype_scalar(1.0), dtype_scalar(0.0)),       <L 188>
            // adj: a_unit,                                                                   <L 187>
            // adj: perp_axis = wp.cross(                                                     <L 186>
        }
        wp::adj_float32(var_38, adj_38, adj_39);
        wp::adj_abs(var_36, adj_36, adj_37);
        wp::adj_extract(var_12, var_35, adj_12, adj_35, adj_36);
        // adj: if wp.abs(a_unit[0]) > dtype_scalar(0.6):                                     <L 184>
        wp::adj_vec_t(var_29, var_31, var_33, adj_29, adj_31, adj_33, adj_34);
        wp::adj_float32(var_32, adj_32, adj_33);
        wp::adj_float32(var_30, adj_30, adj_31);
        wp::adj_float32(var_28, adj_28, adj_29);
        // adj: perp_axis = dtype_vec(dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0))  <L 182>
    }
    wp::adj_add(var_23, var_25, adj_23, adj_25, adj_26);
    wp::adj_float32(var_24, adj_24, adj_25);
    wp::adj_float32(var_22, adj_22, adj_23);
    // adj: if dot < dtype_scalar(-1.0) + dtype_scalar(1e-6):                                 <L 175>
    wp::adj_cross(var_12, var_14, adj_12, adj_14, adj_21);
    // adj: axis_vec = wp.cross(a_unit, b_unit)                                               <L 167>
    wp::adj_clamp(var_15, var_17, var_19, adj_15, adj_17, adj_19, adj_20);
    wp::adj_float32(var_18, adj_18, adj_19);
    wp::adj_float32(var_16, adj_16, adj_17);
    // adj: dot = wp.clamp(dot, dtype_scalar(-1.0), dtype_scalar(1.0))                        <L 164>
    wp::adj_dot(var_12, var_14, adj_12, adj_14, adj_15);
    // adj: dot = wp.dot(a_unit, b_unit)                                                      <L 163>
    wp::adj_div(var_5, var_13, adj_5, adj_13, adj_14);
    wp::adj_max(var_10, var_8, adj_10, adj_8, adj_13);
    // adj: b_unit = b / wp.max(b_len, eps)                                                   <L 159>
    wp::adj_div(var_2, var_11, adj_2, adj_11, adj_12);
    wp::adj_max(var_9, var_8, adj_9, adj_8, adj_11);
    // adj: a_unit = a / wp.max(a_len, eps)                                                   <L 158>
    wp::adj_length(var_5, var_10, adj_5, adj_10);
    // adj: b_len = wp.length(b)                                                              <L 157>
    wp::adj_length(var_2, var_9, adj_2, adj_9);
    // adj: a_len = wp.length(a)                                                              <L 156>
    wp::adj_float32(var_7, adj_7, adj_8);
    // adj: eps = dtype_scalar(1e-8)                                                          <L 152>
    wp::adj_copy(var_6, adj_4, adj_5);
    wp::adj_address(var_tgt_vecs, var_0, adj_tgt_vecs, adj_0, adj_4);
    // adj: b = tgt_vecs[tid]                                                                 <L 150>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_src_vecs, var_0, adj_src_vecs, adj_0, adj_1);
    // adj: a = src_vecs[tid]                                                                 <L 149>
    // adj: tid = wp.tid()                                                                    <L 145>
    // adj: def compute_rodrigues_rotation(                                                   <L 140>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->tgt_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_args->src_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)));
    if (wp_linear_contiguous)
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_args)
{
    _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->tgt_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_adj_args->tgt_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_args->src_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_adj_args->src_vecs.strides[0] == (int)sizeof(wp::vec_t<3, wp::float32>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)));
    if (wp_linear_contiguous)
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_args,
    wp_args__create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55 *_wp_adj_args)
{
    _create_rodrigues_kernel__locals__compute_rodrigues_rotation_a69f6e55_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df {
    wp::array_t<wp::mat_t<3, 3, wp::float32>> cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float32>* var_1;
    wp::mat_t<3, 3, wp::float32> var_2;
    wp::mat_t<3, 3, wp::float32> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float32 var_6;
    wp::float32 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float32 var_10;
    wp::float32 var_11;
    wp::float32 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float32 var_15;
    wp::float32 var_16;
    wp::float32 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float32 var_20;
    wp::float32 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float32 var_24;
    wp::float32 var_25;
    wp::float32 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float32 var_29;
    wp::float32 var_30;
    wp::float32 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float32 var_34;
    wp::float32 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float32 var_38;
    wp::float32 var_39;
    wp::float32 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float32 var_43;
    wp::float32 var_44;
    wp::float32 var_45;
    wp::float32 var_46;
    wp::float32 var_47;
    const wp::float32 var_48 = 1e-08;
    wp::float32 var_49;
    wp::float32 var_50;
    wp::float32 var_51;
    wp::float32 var_52;
    wp::float32 var_53;
    wp::float32 var_54;
    wp::float32 var_55;
    const wp::float32 var_56 = 1e-06;
    wp::float32 var_57;
    wp::float32 var_58;
    const wp::float32 var_59 = 1e-06;
    wp::float32 var_60;
    wp::float32 var_61;
    const wp::float32 var_62 = 0.0;
    wp::float32 var_63;
    const wp::float32 var_64 = 1.0;
    wp::float32 var_65;
    wp::float32 var_66;
    const wp::float32 var_67 = 0.05;
    wp::float32 var_68;
    wp::float32 var_69;
    wp::float32 var_70;
    const wp::int32 var_71 = 0;
    const wp::int32 var_72 = 0;
    wp::float32 var_73;
    wp::float32 var_74;
    const wp::int32 var_75 = 0;
    const wp::int32 var_76 = 1;
    wp::float32 var_77;
    const wp::int32 var_78 = 0;
    const wp::int32 var_79 = 2;
    wp::float32 var_80;
    const wp::int32 var_81 = 1;
    const wp::int32 var_82 = 0;
    wp::float32 var_83;
    const wp::int32 var_84 = 1;
    const wp::int32 var_85 = 1;
    wp::float32 var_86;
    wp::float32 var_87;
    const wp::int32 var_88 = 1;
    const wp::int32 var_89 = 2;
    wp::float32 var_90;
    const wp::int32 var_91 = 2;
    const wp::int32 var_92 = 0;
    wp::float32 var_93;
    const wp::int32 var_94 = 2;
    const wp::int32 var_95 = 1;
    wp::float32 var_96;
    const wp::int32 var_97 = 2;
    const wp::int32 var_98 = 2;
    wp::float32 var_99;
    wp::float32 var_100;
    wp::mat_t<3, 3, wp::float32> var_101;
    const wp::int32 var_102 = 0;
    const wp::int32 var_103 = 0;
    wp::float32 var_104;
    wp::float32 var_105;
    const wp::int32 var_106 = 0;
    const wp::int32 var_107 = 1;
    wp::float32 var_108;
    wp::float32 var_109;
    const wp::int32 var_110 = 0;
    const wp::int32 var_111 = 2;
    wp::float32 var_112;
    wp::float32 var_113;
    const wp::int32 var_114 = 1;
    const wp::int32 var_115 = 0;
    wp::float32 var_116;
    wp::float32 var_117;
    const wp::int32 var_118 = 1;
    const wp::int32 var_119 = 1;
    wp::float32 var_120;
    wp::float32 var_121;
    const wp::int32 var_122 = 1;
    const wp::int32 var_123 = 2;
    wp::float32 var_124;
    wp::float32 var_125;
    const wp::int32 var_126 = 2;
    const wp::int32 var_127 = 0;
    wp::float32 var_128;
    wp::float32 var_129;
    const wp::int32 var_130 = 2;
    const wp::int32 var_131 = 1;
    wp::float32 var_132;
    wp::float32 var_133;
    const wp::int32 var_134 = 2;
    const wp::int32 var_135 = 2;
    wp::float32 var_136;
    wp::float32 var_137;
    wp::mat_t<3, 3, wp::float32> var_138;
    wp::float32 var_139;
    const wp::float32 var_140 = 0.0;
    wp::float32 var_141;
    bool var_142;
    wp::mat_t<3, 3, wp::float32> var_143;
    wp::vec_t<3, wp::float32> var_144;
    wp::mat_t<3, 3, wp::float32> var_145;
    const wp::float32 var_146 = 1.0;
    wp::float32 var_147;
    const wp::float32 var_148 = 0.0;
    wp::float32 var_149;
    const wp::float32 var_150 = 0.0;
    wp::float32 var_151;
    const wp::float32 var_152 = 0.0;
    wp::float32 var_153;
    const wp::float32 var_154 = 1.0;
    wp::float32 var_155;
    const wp::float32 var_156 = 0.0;
    wp::float32 var_157;
    const wp::float32 var_158 = 0.0;
    wp::float32 var_159;
    const wp::float32 var_160 = 0.0;
    wp::float32 var_161;
    const wp::float32 var_162 = -1.0;
    wp::float32 var_163;
    wp::mat_t<3, 3, wp::float32> var_164;
    wp::mat_t<3, 3, wp::float32> var_165;
    wp::mat_t<3, 3, wp::float32> var_166;
    wp::mat_t<3, 3, wp::float32> var_167;
    const wp::int32 var_168 = 0;
    const wp::int32 var_169 = 0;
    wp::float32 var_170;
    wp::float32 var_171;
    const wp::int32 var_172 = 0;
    const wp::int32 var_173 = 1;
    wp::float32 var_174;
    wp::float32 var_175;
    const wp::int32 var_176 = 0;
    const wp::int32 var_177 = 2;
    wp::float32 var_178;
    wp::float32 var_179;
    const wp::int32 var_180 = 1;
    const wp::int32 var_181 = 0;
    wp::float32 var_182;
    wp::float32 var_183;
    const wp::int32 var_184 = 1;
    const wp::int32 var_185 = 1;
    wp::float32 var_186;
    wp::float32 var_187;
    const wp::int32 var_188 = 1;
    const wp::int32 var_189 = 2;
    wp::float32 var_190;
    wp::float32 var_191;
    const wp::int32 var_192 = 2;
    const wp::int32 var_193 = 0;
    wp::float32 var_194;
    wp::float32 var_195;
    const wp::int32 var_196 = 2;
    const wp::int32 var_197 = 1;
    wp::float32 var_198;
    wp::float32 var_199;
    const wp::int32 var_200 = 2;
    const wp::int32 var_201 = 2;
    wp::float32 var_202;
    wp::float32 var_203;
    wp::mat_t<3, 3, wp::float32> var_204;
    const wp::int32 var_205 = 0;
    const wp::int32 var_206 = 0;
    wp::float32 var_207;
    wp::float32 var_208;
    const wp::int32 var_209 = 0;
    const wp::int32 var_210 = 1;
    wp::float32 var_211;
    wp::float32 var_212;
    wp::float32 var_213;
    const wp::int32 var_214 = 0;
    const wp::int32 var_215 = 2;
    wp::float32 var_216;
    wp::float32 var_217;
    wp::float32 var_218;
    const wp::int32 var_219 = 1;
    const wp::int32 var_220 = 0;
    wp::float32 var_221;
    wp::float32 var_222;
    const wp::int32 var_223 = 1;
    const wp::int32 var_224 = 1;
    wp::float32 var_225;
    wp::float32 var_226;
    wp::float32 var_227;
    const wp::int32 var_228 = 1;
    const wp::int32 var_229 = 2;
    wp::float32 var_230;
    wp::float32 var_231;
    wp::float32 var_232;
    const wp::int32 var_233 = 2;
    const wp::int32 var_234 = 0;
    wp::float32 var_235;
    wp::float32 var_236;
    const wp::int32 var_237 = 2;
    const wp::int32 var_238 = 1;
    wp::float32 var_239;
    wp::float32 var_240;
    wp::float32 var_241;
    const wp::int32 var_242 = 2;
    const wp::int32 var_243 = 2;
    wp::float32 var_244;
    wp::float32 var_245;
    wp::float32 var_246;
    wp::float32 var_247;
    wp::float32 var_248;
    const wp::float32 var_249 = 1e-08;
    wp::float32 var_250;
    wp::float32 var_251;
    const wp::float32 var_252 = 1.0;
    wp::float32 var_253;
    wp::float32 var_254;
    wp::mat_t<3, 3, wp::float32> var_255;
    wp::int32 var_256;
    wp::int32 var_257;
    wp::mat_t<3, 3, wp::float32> var_258;
    wp::mat_t<3, 3, wp::float32> var_259;
    const wp::float32 var_260 = 3.0;
    wp::float32 var_261;
    const wp::int32 var_262 = 0;
    const wp::int32 var_263 = 0;
    wp::float32 var_264;
    wp::float32 var_265;
    const wp::int32 var_266 = 0;
    const wp::int32 var_267 = 1;
    wp::float32 var_268;
    wp::float32 var_269;
    const wp::int32 var_270 = 0;
    const wp::int32 var_271 = 2;
    wp::float32 var_272;
    wp::float32 var_273;
    const wp::int32 var_274 = 1;
    const wp::int32 var_275 = 0;
    wp::float32 var_276;
    wp::float32 var_277;
    const wp::float32 var_278 = 3.0;
    wp::float32 var_279;
    const wp::int32 var_280 = 1;
    const wp::int32 var_281 = 1;
    wp::float32 var_282;
    wp::float32 var_283;
    const wp::int32 var_284 = 1;
    const wp::int32 var_285 = 2;
    wp::float32 var_286;
    wp::float32 var_287;
    const wp::int32 var_288 = 2;
    const wp::int32 var_289 = 0;
    wp::float32 var_290;
    wp::float32 var_291;
    const wp::int32 var_292 = 2;
    const wp::int32 var_293 = 1;
    wp::float32 var_294;
    wp::float32 var_295;
    const wp::float32 var_296 = 3.0;
    wp::float32 var_297;
    const wp::int32 var_298 = 2;
    const wp::int32 var_299 = 2;
    wp::float32 var_300;
    wp::float32 var_301;
    wp::mat_t<3, 3, wp::float32> var_302;
    wp::mat_t<3, 3, wp::float32> var_303;
    const wp::float32 var_304 = 0.5;
    wp::float32 var_305;
    wp::mat_t<3, 3, wp::float32> var_306;
    wp::float32 var_307;
    const wp::float32 var_308 = 0.0;
    wp::float32 var_309;
    bool var_310;
    const wp::float32 var_311 = -1.0;
    wp::float32 var_312;
    const wp::float32 var_313 = 1.0;
    wp::float32 var_314;
    wp::float32 var_315;
    const wp::int32 var_316 = 0;
    const wp::int32 var_317 = 0;
    wp::float32 var_318;
    const wp::int32 var_319 = 0;
    const wp::int32 var_320 = 1;
    wp::float32 var_321;
    const wp::int32 var_322 = 0;
    const wp::int32 var_323 = 2;
    wp::float32 var_324;
    wp::float32 var_325;
    const wp::int32 var_326 = 1;
    const wp::int32 var_327 = 0;
    wp::float32 var_328;
    const wp::int32 var_329 = 1;
    const wp::int32 var_330 = 1;
    wp::float32 var_331;
    const wp::int32 var_332 = 1;
    const wp::int32 var_333 = 2;
    wp::float32 var_334;
    wp::float32 var_335;
    const wp::int32 var_336 = 2;
    const wp::int32 var_337 = 0;
    wp::float32 var_338;
    const wp::int32 var_339 = 2;
    const wp::int32 var_340 = 1;
    wp::float32 var_341;
    const wp::int32 var_342 = 2;
    const wp::int32 var_343 = 2;
    wp::float32 var_344;
    wp::float32 var_345;
    wp::mat_t<3, 3, wp::float32> var_346;
    //---------
    // forward
    // def compute_rotations_auto(                                                            <L 463>
    // tid = wp.tid()                                                                         <L 467>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 468>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 470>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 471>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 472>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // prior_scale = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 473>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    var_49 = wp::float32(var_48);
    var_50 = wp::max(var_47, var_49);
    // volume_score = wp.abs(wp.determinant(H)) / (prior_scale * prior_scale * prior_scale)       <L 474>
    var_51 = wp::determinant(var_2);
    var_52 = wp::abs(var_51);
    var_53 = wp::mul(var_50, var_50);
    var_54 = wp::mul(var_53, var_50);
    var_55 = wp::div(var_52, var_54);
    // rank_weight = wp.clamp(                                                                <L 475>
    // (dtype_scalar(1.0e-6) - volume_score) / dtype_scalar(1.0e-6),                          <L 476>
    var_57 = wp::float32(var_56);
    var_58 = wp::sub(var_57, var_55);
    var_60 = wp::float32(var_59);
    var_61 = wp::div(var_58, var_60);
    // dtype_scalar(0.0),                                                                     <L 477>
    var_63 = wp::float32(var_62);
    // dtype_scalar(1.0),                                                                     <L 478>
    var_65 = wp::float32(var_64);
    var_66 = wp::clamp(var_61, var_63, var_65);
    // prior = dtype_scalar(0.05) * rank_weight * prior_scale                                 <L 480>
    var_68 = wp::float32(var_67);
    var_69 = wp::mul(var_68, var_66);
    var_70 = wp::mul(var_69, var_50);
    // H = dtype_mat(                                                                         <L 486>
    // H[0, 0] + prior, H[0, 1], H[0, 2],                                                     <L 487>
    var_73 = wp::extract(var_2, var_71, var_72);
    var_74 = wp::add(var_73, var_70);
    var_77 = wp::extract(var_2, var_75, var_76);
    var_80 = wp::extract(var_2, var_78, var_79);
    // H[1, 0], H[1, 1] + prior, H[1, 2],                                                     <L 488>
    var_83 = wp::extract(var_2, var_81, var_82);
    var_86 = wp::extract(var_2, var_84, var_85);
    var_87 = wp::add(var_86, var_70);
    var_90 = wp::extract(var_2, var_88, var_89);
    // H[2, 0], H[2, 1], H[2, 2] + prior,                                                     <L 489>
    var_93 = wp::extract(var_2, var_91, var_92);
    var_96 = wp::extract(var_2, var_94, var_95);
    var_99 = wp::extract(var_2, var_97, var_98);
    var_100 = wp::add(var_99, var_70);
    var_101 = wp::mat_t<3, 3, wp::float32>(var_74, var_77, var_80, var_83, var_87, var_90, var_93, var_96, var_100);
    // H_svd = svd_mat(                                                                       <L 499>
    // svd_scalar(H[0, 0]), svd_scalar(H[0, 1]), svd_scalar(H[0, 2]),                         <L 500>
    var_104 = wp::extract(var_101, var_102, var_103);
    var_105 = wp::float32(var_104);
    var_108 = wp::extract(var_101, var_106, var_107);
    var_109 = wp::float32(var_108);
    var_112 = wp::extract(var_101, var_110, var_111);
    var_113 = wp::float32(var_112);
    // svd_scalar(H[1, 0]), svd_scalar(H[1, 1]), svd_scalar(H[1, 2]),                         <L 501>
    var_116 = wp::extract(var_101, var_114, var_115);
    var_117 = wp::float32(var_116);
    var_120 = wp::extract(var_101, var_118, var_119);
    var_121 = wp::float32(var_120);
    var_124 = wp::extract(var_101, var_122, var_123);
    var_125 = wp::float32(var_124);
    // svd_scalar(H[2, 0]), svd_scalar(H[2, 1]), svd_scalar(H[2, 2]),                         <L 502>
    var_128 = wp::extract(var_101, var_126, var_127);
    var_129 = wp::float32(var_128);
    var_132 = wp::extract(var_101, var_130, var_131);
    var_133 = wp::float32(var_132);
    var_136 = wp::extract(var_101, var_134, var_135);
    var_137 = wp::float32(var_136);
    var_138 = wp::mat_t<3, 3, wp::float32>(var_105, var_109, var_113, var_117, var_121, var_125, var_129, var_133, var_137);
    // if wp.determinant(H_svd) < svd_scalar(0.0):                                            <L 505>
    var_139 = wp::determinant(var_138);
    var_141 = wp::float32(var_140);
    var_142 = (var_139 < var_141);
    if (var_142) {
        // U = svd_mat()                                                                      <L 506>
        var_143 = wp::mat_t<3, 3, wp::float32>();
        // S = svd_vec()                                                                      <L 507>
        var_144 = wp::vec_t<3, wp::float32>();
        // V = svd_mat()                                                                      <L 508>
        var_145 = wp::mat_t<3, 3, wp::float32>();
        // wp.svd3(H_svd, U, S, V)                                                            <L 509>
        wp::svd3(var_138, var_143, var_144, var_145);
        // correction = svd_mat(                                                              <L 511>
        // svd_scalar(1.0), svd_scalar(0.0), svd_scalar(0.0),                                 <L 512>
        var_147 = wp::float32(var_146);
        var_149 = wp::float32(var_148);
        var_151 = wp::float32(var_150);
        // svd_scalar(0.0), svd_scalar(1.0), svd_scalar(0.0),                                 <L 513>
        var_153 = wp::float32(var_152);
        var_155 = wp::float32(var_154);
        var_157 = wp::float32(var_156);
        // svd_scalar(0.0), svd_scalar(0.0), svd_scalar(-1.0),                                <L 514>
        var_159 = wp::float32(var_158);
        var_161 = wp::float32(var_160);
        var_163 = wp::float32(var_162);
        var_164 = wp::mat_t<3, 3, wp::float32>(var_147, var_149, var_151, var_153, var_155, var_157, var_159, var_161, var_163);
        // R_svd = U * correction * wp.transpose(V)                                           <L 517>
        var_165 = wp::mul(var_143, var_164);
        var_166 = wp::transpose(var_145);
        var_167 = wp::mul(var_165, var_166);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        // dtype_scalar(R_svd[0, 0]), dtype_scalar(R_svd[0, 1]), dtype_scalar(R_svd[0, 2]),       <L 520>
        var_170 = wp::extract(var_167, var_168, var_169);
        var_171 = wp::float32(var_170);
        var_174 = wp::extract(var_167, var_172, var_173);
        var_175 = wp::float32(var_174);
        var_178 = wp::extract(var_167, var_176, var_177);
        var_179 = wp::float32(var_178);
        // dtype_scalar(R_svd[1, 0]), dtype_scalar(R_svd[1, 1]), dtype_scalar(R_svd[1, 2]),       <L 521>
        var_182 = wp::extract(var_167, var_180, var_181);
        var_183 = wp::float32(var_182);
        var_186 = wp::extract(var_167, var_184, var_185);
        var_187 = wp::float32(var_186);
        var_190 = wp::extract(var_167, var_188, var_189);
        var_191 = wp::float32(var_190);
        // dtype_scalar(R_svd[2, 0]), dtype_scalar(R_svd[2, 1]), dtype_scalar(R_svd[2, 2]),       <L 522>
        var_194 = wp::extract(var_167, var_192, var_193);
        var_195 = wp::float32(var_194);
        var_198 = wp::extract(var_167, var_196, var_197);
        var_199 = wp::float32(var_198);
        var_202 = wp::extract(var_167, var_200, var_201);
        var_203 = wp::float32(var_202);
        var_204 = wp::mat_t<3, 3, wp::float32>(var_171, var_175, var_179, var_183, var_187, var_191, var_195, var_199, var_203);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        wp::array_store(var_out_rotations, var_0, var_204);
        // return                                                                             <L 525>
        return;
    }
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 527>
    var_207 = wp::extract(var_101, var_205, var_206);
    var_208 = wp::abs(var_207);
    var_211 = wp::extract(var_101, var_209, var_210);
    var_212 = wp::abs(var_211);
    var_213 = wp::add(var_208, var_212);
    var_216 = wp::extract(var_101, var_214, var_215);
    var_217 = wp::abs(var_216);
    var_218 = wp::add(var_213, var_217);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 528>
    var_221 = wp::extract(var_101, var_219, var_220);
    var_222 = wp::abs(var_221);
    var_225 = wp::extract(var_101, var_223, var_224);
    var_226 = wp::abs(var_225);
    var_227 = wp::add(var_222, var_226);
    var_230 = wp::extract(var_101, var_228, var_229);
    var_231 = wp::abs(var_230);
    var_232 = wp::add(var_227, var_231);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 529>
    var_235 = wp::extract(var_101, var_233, var_234);
    var_236 = wp::abs(var_235);
    var_239 = wp::extract(var_101, var_237, var_238);
    var_240 = wp::abs(var_239);
    var_241 = wp::add(var_236, var_240);
    var_244 = wp::extract(var_101, var_242, var_243);
    var_245 = wp::abs(var_244);
    var_246 = wp::add(var_241, var_245);
    // max_sum = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 530>
    var_247 = wp::max(var_232, var_246);
    var_248 = wp::max(var_218, var_247);
    var_250 = wp::float32(var_249);
    var_251 = wp::max(var_248, var_250);
    // R = H * (dtype_scalar(1.0) / max_sum)                                                  <L 531>
    var_253 = wp::float32(var_252);
    var_254 = wp::div(var_253, var_251);
    var_255 = wp::mul(var_101, var_254);
    // for _ in range(30):                                                                    <L 533>
    var_256 = 0;
    start_for_1:;
        if (var_256 >= 30) goto end_for_1;
        var_257 = var_256;
        var_256 += 1;
        // RT_R = wp.transpose(R) * R                                                         <L 534>
        var_258 = wp::transpose(var_255);
        var_259 = wp::mul(var_258, var_255);
        // term = dtype_mat(                                                                  <L 536>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 537>
        var_261 = wp::float32(var_260);
        var_264 = wp::extract(var_259, var_262, var_263);
        var_265 = wp::sub(var_261, var_264);
        var_268 = wp::extract(var_259, var_266, var_267);
        var_269 = wp::neg(var_268);
        var_272 = wp::extract(var_259, var_270, var_271);
        var_273 = wp::neg(var_272);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 538>
        var_276 = wp::extract(var_259, var_274, var_275);
        var_277 = wp::neg(var_276);
        var_279 = wp::float32(var_278);
        var_282 = wp::extract(var_259, var_280, var_281);
        var_283 = wp::sub(var_279, var_282);
        var_286 = wp::extract(var_259, var_284, var_285);
        var_287 = wp::neg(var_286);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2],                          <L 539>
        var_290 = wp::extract(var_259, var_288, var_289);
        var_291 = wp::neg(var_290);
        var_294 = wp::extract(var_259, var_292, var_293);
        var_295 = wp::neg(var_294);
        var_297 = wp::float32(var_296);
        var_300 = wp::extract(var_259, var_298, var_299);
        var_301 = wp::sub(var_297, var_300);
        var_302 = wp::mat_t<3, 3, wp::float32>(var_265, var_269, var_273, var_277, var_283, var_287, var_291, var_295, var_301);
        // R = R * term * dtype_scalar(0.5)                                                   <L 542>
        var_303 = wp::mul(var_255, var_302);
        var_305 = wp::float32(var_304);
        var_306 = wp::mul(var_303, var_305);
        wp::assign(var_255, var_306);
        goto start_for_1;
    end_for_1:;
    // det = wp.determinant(R)                                                                <L 544>
    var_307 = wp::determinant(var_255);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 545>
    var_309 = wp::float32(var_308);
    var_310 = (var_307 < var_309);
    var_312 = wp::float32(var_311);
    var_314 = wp::float32(var_313);
    var_315 = wp::where(var_310, var_312, var_314);
    // R = dtype_mat(                                                                         <L 547>
    // R[0, 0], R[0, 1], R[0, 2] * sign_factor,                                               <L 548>
    var_318 = wp::extract(var_255, var_316, var_317);
    var_321 = wp::extract(var_255, var_319, var_320);
    var_324 = wp::extract(var_255, var_322, var_323);
    var_325 = wp::mul(var_324, var_315);
    // R[1, 0], R[1, 1], R[1, 2] * sign_factor,                                               <L 549>
    var_328 = wp::extract(var_255, var_326, var_327);
    var_331 = wp::extract(var_255, var_329, var_330);
    var_334 = wp::extract(var_255, var_332, var_333);
    var_335 = wp::mul(var_334, var_315);
    // R[2, 0], R[2, 1], R[2, 2] * sign_factor,                                               <L 550>
    var_338 = wp::extract(var_255, var_336, var_337);
    var_341 = wp::extract(var_255, var_339, var_340);
    var_344 = wp::extract(var_255, var_342, var_343);
    var_345 = wp::mul(var_344, var_315);
    var_346 = wp::mat_t<3, 3, wp::float32>(var_318, var_321, var_325, var_328, var_331, var_335, var_338, var_341, var_345);
    // out_rotations[tid] = R                                                                 <L 553>
    wp::array_store(var_out_rotations, var_0, var_346);
}



template <bool wp_linear_contiguous>
static void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df wp_contiguous_args;
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float32>* var_1;
    wp::mat_t<3, 3, wp::float32> var_2;
    wp::mat_t<3, 3, wp::float32> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float32 var_6;
    wp::float32 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float32 var_10;
    wp::float32 var_11;
    wp::float32 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float32 var_15;
    wp::float32 var_16;
    wp::float32 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float32 var_20;
    wp::float32 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float32 var_24;
    wp::float32 var_25;
    wp::float32 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float32 var_29;
    wp::float32 var_30;
    wp::float32 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float32 var_34;
    wp::float32 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float32 var_38;
    wp::float32 var_39;
    wp::float32 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float32 var_43;
    wp::float32 var_44;
    wp::float32 var_45;
    wp::float32 var_46;
    wp::float32 var_47;
    const wp::float32 var_48 = 1e-08;
    wp::float32 var_49;
    wp::float32 var_50;
    wp::float32 var_51;
    wp::float32 var_52;
    wp::float32 var_53;
    wp::float32 var_54;
    wp::float32 var_55;
    const wp::float32 var_56 = 1e-06;
    wp::float32 var_57;
    wp::float32 var_58;
    const wp::float32 var_59 = 1e-06;
    wp::float32 var_60;
    wp::float32 var_61;
    const wp::float32 var_62 = 0.0;
    wp::float32 var_63;
    const wp::float32 var_64 = 1.0;
    wp::float32 var_65;
    wp::float32 var_66;
    const wp::float32 var_67 = 0.05;
    wp::float32 var_68;
    wp::float32 var_69;
    wp::float32 var_70;
    const wp::int32 var_71 = 0;
    const wp::int32 var_72 = 0;
    wp::float32 var_73;
    wp::float32 var_74;
    const wp::int32 var_75 = 0;
    const wp::int32 var_76 = 1;
    wp::float32 var_77;
    const wp::int32 var_78 = 0;
    const wp::int32 var_79 = 2;
    wp::float32 var_80;
    const wp::int32 var_81 = 1;
    const wp::int32 var_82 = 0;
    wp::float32 var_83;
    const wp::int32 var_84 = 1;
    const wp::int32 var_85 = 1;
    wp::float32 var_86;
    wp::float32 var_87;
    const wp::int32 var_88 = 1;
    const wp::int32 var_89 = 2;
    wp::float32 var_90;
    const wp::int32 var_91 = 2;
    const wp::int32 var_92 = 0;
    wp::float32 var_93;
    const wp::int32 var_94 = 2;
    const wp::int32 var_95 = 1;
    wp::float32 var_96;
    const wp::int32 var_97 = 2;
    const wp::int32 var_98 = 2;
    wp::float32 var_99;
    wp::float32 var_100;
    wp::mat_t<3, 3, wp::float32> var_101;
    const wp::int32 var_102 = 0;
    const wp::int32 var_103 = 0;
    wp::float32 var_104;
    wp::float32 var_105;
    const wp::int32 var_106 = 0;
    const wp::int32 var_107 = 1;
    wp::float32 var_108;
    wp::float32 var_109;
    const wp::int32 var_110 = 0;
    const wp::int32 var_111 = 2;
    wp::float32 var_112;
    wp::float32 var_113;
    const wp::int32 var_114 = 1;
    const wp::int32 var_115 = 0;
    wp::float32 var_116;
    wp::float32 var_117;
    const wp::int32 var_118 = 1;
    const wp::int32 var_119 = 1;
    wp::float32 var_120;
    wp::float32 var_121;
    const wp::int32 var_122 = 1;
    const wp::int32 var_123 = 2;
    wp::float32 var_124;
    wp::float32 var_125;
    const wp::int32 var_126 = 2;
    const wp::int32 var_127 = 0;
    wp::float32 var_128;
    wp::float32 var_129;
    const wp::int32 var_130 = 2;
    const wp::int32 var_131 = 1;
    wp::float32 var_132;
    wp::float32 var_133;
    const wp::int32 var_134 = 2;
    const wp::int32 var_135 = 2;
    wp::float32 var_136;
    wp::float32 var_137;
    wp::mat_t<3, 3, wp::float32> var_138;
    wp::float32 var_139;
    const wp::float32 var_140 = 0.0;
    wp::float32 var_141;
    bool var_142;
    wp::mat_t<3, 3, wp::float32> var_143;
    wp::vec_t<3, wp::float32> var_144;
    wp::mat_t<3, 3, wp::float32> var_145;
    const wp::float32 var_146 = 1.0;
    wp::float32 var_147;
    const wp::float32 var_148 = 0.0;
    wp::float32 var_149;
    const wp::float32 var_150 = 0.0;
    wp::float32 var_151;
    const wp::float32 var_152 = 0.0;
    wp::float32 var_153;
    const wp::float32 var_154 = 1.0;
    wp::float32 var_155;
    const wp::float32 var_156 = 0.0;
    wp::float32 var_157;
    const wp::float32 var_158 = 0.0;
    wp::float32 var_159;
    const wp::float32 var_160 = 0.0;
    wp::float32 var_161;
    const wp::float32 var_162 = -1.0;
    wp::float32 var_163;
    wp::mat_t<3, 3, wp::float32> var_164;
    wp::mat_t<3, 3, wp::float32> var_165;
    wp::mat_t<3, 3, wp::float32> var_166;
    wp::mat_t<3, 3, wp::float32> var_167;
    const wp::int32 var_168 = 0;
    const wp::int32 var_169 = 0;
    wp::float32 var_170;
    wp::float32 var_171;
    const wp::int32 var_172 = 0;
    const wp::int32 var_173 = 1;
    wp::float32 var_174;
    wp::float32 var_175;
    const wp::int32 var_176 = 0;
    const wp::int32 var_177 = 2;
    wp::float32 var_178;
    wp::float32 var_179;
    const wp::int32 var_180 = 1;
    const wp::int32 var_181 = 0;
    wp::float32 var_182;
    wp::float32 var_183;
    const wp::int32 var_184 = 1;
    const wp::int32 var_185 = 1;
    wp::float32 var_186;
    wp::float32 var_187;
    const wp::int32 var_188 = 1;
    const wp::int32 var_189 = 2;
    wp::float32 var_190;
    wp::float32 var_191;
    const wp::int32 var_192 = 2;
    const wp::int32 var_193 = 0;
    wp::float32 var_194;
    wp::float32 var_195;
    const wp::int32 var_196 = 2;
    const wp::int32 var_197 = 1;
    wp::float32 var_198;
    wp::float32 var_199;
    const wp::int32 var_200 = 2;
    const wp::int32 var_201 = 2;
    wp::float32 var_202;
    wp::float32 var_203;
    wp::mat_t<3, 3, wp::float32> var_204;
    const wp::int32 var_205 = 0;
    const wp::int32 var_206 = 0;
    wp::float32 var_207;
    wp::float32 var_208;
    const wp::int32 var_209 = 0;
    const wp::int32 var_210 = 1;
    wp::float32 var_211;
    wp::float32 var_212;
    wp::float32 var_213;
    const wp::int32 var_214 = 0;
    const wp::int32 var_215 = 2;
    wp::float32 var_216;
    wp::float32 var_217;
    wp::float32 var_218;
    const wp::int32 var_219 = 1;
    const wp::int32 var_220 = 0;
    wp::float32 var_221;
    wp::float32 var_222;
    const wp::int32 var_223 = 1;
    const wp::int32 var_224 = 1;
    wp::float32 var_225;
    wp::float32 var_226;
    wp::float32 var_227;
    const wp::int32 var_228 = 1;
    const wp::int32 var_229 = 2;
    wp::float32 var_230;
    wp::float32 var_231;
    wp::float32 var_232;
    const wp::int32 var_233 = 2;
    const wp::int32 var_234 = 0;
    wp::float32 var_235;
    wp::float32 var_236;
    const wp::int32 var_237 = 2;
    const wp::int32 var_238 = 1;
    wp::float32 var_239;
    wp::float32 var_240;
    wp::float32 var_241;
    const wp::int32 var_242 = 2;
    const wp::int32 var_243 = 2;
    wp::float32 var_244;
    wp::float32 var_245;
    wp::float32 var_246;
    wp::float32 var_247;
    wp::float32 var_248;
    const wp::float32 var_249 = 1e-08;
    wp::float32 var_250;
    wp::float32 var_251;
    const wp::float32 var_252 = 1.0;
    wp::float32 var_253;
    wp::float32 var_254;
    wp::mat_t<3, 3, wp::float32> var_255;
    wp::int32 var_256;
    wp::int32 var_257;
    wp::mat_t<3, 3, wp::float32> var_258;
    wp::mat_t<3, 3, wp::float32> var_259;
    const wp::float32 var_260 = 3.0;
    wp::float32 var_261;
    const wp::int32 var_262 = 0;
    const wp::int32 var_263 = 0;
    wp::float32 var_264;
    wp::float32 var_265;
    const wp::int32 var_266 = 0;
    const wp::int32 var_267 = 1;
    wp::float32 var_268;
    wp::float32 var_269;
    const wp::int32 var_270 = 0;
    const wp::int32 var_271 = 2;
    wp::float32 var_272;
    wp::float32 var_273;
    const wp::int32 var_274 = 1;
    const wp::int32 var_275 = 0;
    wp::float32 var_276;
    wp::float32 var_277;
    const wp::float32 var_278 = 3.0;
    wp::float32 var_279;
    const wp::int32 var_280 = 1;
    const wp::int32 var_281 = 1;
    wp::float32 var_282;
    wp::float32 var_283;
    const wp::int32 var_284 = 1;
    const wp::int32 var_285 = 2;
    wp::float32 var_286;
    wp::float32 var_287;
    const wp::int32 var_288 = 2;
    const wp::int32 var_289 = 0;
    wp::float32 var_290;
    wp::float32 var_291;
    const wp::int32 var_292 = 2;
    const wp::int32 var_293 = 1;
    wp::float32 var_294;
    wp::float32 var_295;
    const wp::float32 var_296 = 3.0;
    wp::float32 var_297;
    const wp::int32 var_298 = 2;
    const wp::int32 var_299 = 2;
    wp::float32 var_300;
    wp::float32 var_301;
    wp::mat_t<3, 3, wp::float32> var_302;
    wp::mat_t<3, 3, wp::float32> var_303;
    const wp::float32 var_304 = 0.5;
    wp::float32 var_305;
    wp::mat_t<3, 3, wp::float32> var_306;
    wp::float32 var_307;
    const wp::float32 var_308 = 0.0;
    wp::float32 var_309;
    bool var_310;
    const wp::float32 var_311 = -1.0;
    wp::float32 var_312;
    const wp::float32 var_313 = 1.0;
    wp::float32 var_314;
    wp::float32 var_315;
    const wp::int32 var_316 = 0;
    const wp::int32 var_317 = 0;
    wp::float32 var_318;
    const wp::int32 var_319 = 0;
    const wp::int32 var_320 = 1;
    wp::float32 var_321;
    const wp::int32 var_322 = 0;
    const wp::int32 var_323 = 2;
    wp::float32 var_324;
    wp::float32 var_325;
    const wp::int32 var_326 = 1;
    const wp::int32 var_327 = 0;
    wp::float32 var_328;
    const wp::int32 var_329 = 1;
    const wp::int32 var_330 = 1;
    wp::float32 var_331;
    const wp::int32 var_332 = 1;
    const wp::int32 var_333 = 2;
    wp::float32 var_334;
    wp::float32 var_335;
    const wp::int32 var_336 = 2;
    const wp::int32 var_337 = 0;
    wp::float32 var_338;
    const wp::int32 var_339 = 2;
    const wp::int32 var_340 = 1;
    wp::float32 var_341;
    const wp::int32 var_342 = 2;
    const wp::int32 var_343 = 2;
    wp::float32 var_344;
    wp::float32 var_345;
    wp::mat_t<3, 3, wp::float32> var_346;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::mat_t<3, 3, wp::float32> adj_1 = {};
    wp::mat_t<3, 3, wp::float32> adj_2 = {};
    wp::mat_t<3, 3, wp::float32> adj_3 = {};
    wp::int32 adj_4 = {};
    wp::int32 adj_5 = {};
    wp::float32 adj_6 = {};
    wp::float32 adj_7 = {};
    wp::int32 adj_8 = {};
    wp::int32 adj_9 = {};
    wp::float32 adj_10 = {};
    wp::float32 adj_11 = {};
    wp::float32 adj_12 = {};
    wp::int32 adj_13 = {};
    wp::int32 adj_14 = {};
    wp::float32 adj_15 = {};
    wp::float32 adj_16 = {};
    wp::float32 adj_17 = {};
    wp::int32 adj_18 = {};
    wp::int32 adj_19 = {};
    wp::float32 adj_20 = {};
    wp::float32 adj_21 = {};
    wp::int32 adj_22 = {};
    wp::int32 adj_23 = {};
    wp::float32 adj_24 = {};
    wp::float32 adj_25 = {};
    wp::float32 adj_26 = {};
    wp::int32 adj_27 = {};
    wp::int32 adj_28 = {};
    wp::float32 adj_29 = {};
    wp::float32 adj_30 = {};
    wp::float32 adj_31 = {};
    wp::int32 adj_32 = {};
    wp::int32 adj_33 = {};
    wp::float32 adj_34 = {};
    wp::float32 adj_35 = {};
    wp::int32 adj_36 = {};
    wp::int32 adj_37 = {};
    wp::float32 adj_38 = {};
    wp::float32 adj_39 = {};
    wp::float32 adj_40 = {};
    wp::int32 adj_41 = {};
    wp::int32 adj_42 = {};
    wp::float32 adj_43 = {};
    wp::float32 adj_44 = {};
    wp::float32 adj_45 = {};
    wp::float32 adj_46 = {};
    wp::float32 adj_47 = {};
    wp::float32 adj_48 = {};
    wp::float32 adj_49 = {};
    wp::float32 adj_50 = {};
    wp::float32 adj_51 = {};
    wp::float32 adj_52 = {};
    wp::float32 adj_53 = {};
    wp::float32 adj_54 = {};
    wp::float32 adj_55 = {};
    wp::float32 adj_56 = {};
    wp::float32 adj_57 = {};
    wp::float32 adj_58 = {};
    wp::float32 adj_59 = {};
    wp::float32 adj_60 = {};
    wp::float32 adj_61 = {};
    wp::float32 adj_62 = {};
    wp::float32 adj_63 = {};
    wp::float32 adj_64 = {};
    wp::float32 adj_65 = {};
    wp::float32 adj_66 = {};
    wp::float32 adj_67 = {};
    wp::float32 adj_68 = {};
    wp::float32 adj_69 = {};
    wp::float32 adj_70 = {};
    wp::int32 adj_71 = {};
    wp::int32 adj_72 = {};
    wp::float32 adj_73 = {};
    wp::float32 adj_74 = {};
    wp::int32 adj_75 = {};
    wp::int32 adj_76 = {};
    wp::float32 adj_77 = {};
    wp::int32 adj_78 = {};
    wp::int32 adj_79 = {};
    wp::float32 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::int32 adj_82 = {};
    wp::float32 adj_83 = {};
    wp::int32 adj_84 = {};
    wp::int32 adj_85 = {};
    wp::float32 adj_86 = {};
    wp::float32 adj_87 = {};
    wp::int32 adj_88 = {};
    wp::int32 adj_89 = {};
    wp::float32 adj_90 = {};
    wp::int32 adj_91 = {};
    wp::int32 adj_92 = {};
    wp::float32 adj_93 = {};
    wp::int32 adj_94 = {};
    wp::int32 adj_95 = {};
    wp::float32 adj_96 = {};
    wp::int32 adj_97 = {};
    wp::int32 adj_98 = {};
    wp::float32 adj_99 = {};
    wp::float32 adj_100 = {};
    wp::mat_t<3, 3, wp::float32> adj_101 = {};
    wp::int32 adj_102 = {};
    wp::int32 adj_103 = {};
    wp::float32 adj_104 = {};
    wp::float32 adj_105 = {};
    wp::int32 adj_106 = {};
    wp::int32 adj_107 = {};
    wp::float32 adj_108 = {};
    wp::float32 adj_109 = {};
    wp::int32 adj_110 = {};
    wp::int32 adj_111 = {};
    wp::float32 adj_112 = {};
    wp::float32 adj_113 = {};
    wp::int32 adj_114 = {};
    wp::int32 adj_115 = {};
    wp::float32 adj_116 = {};
    wp::float32 adj_117 = {};
    wp::int32 adj_118 = {};
    wp::int32 adj_119 = {};
    wp::float32 adj_120 = {};
    wp::float32 adj_121 = {};
    wp::int32 adj_122 = {};
    wp::int32 adj_123 = {};
    wp::float32 adj_124 = {};
    wp::float32 adj_125 = {};
    wp::int32 adj_126 = {};
    wp::int32 adj_127 = {};
    wp::float32 adj_128 = {};
    wp::float32 adj_129 = {};
    wp::int32 adj_130 = {};
    wp::int32 adj_131 = {};
    wp::float32 adj_132 = {};
    wp::float32 adj_133 = {};
    wp::int32 adj_134 = {};
    wp::int32 adj_135 = {};
    wp::float32 adj_136 = {};
    wp::float32 adj_137 = {};
    wp::mat_t<3, 3, wp::float32> adj_138 = {};
    wp::float32 adj_139 = {};
    wp::float32 adj_140 = {};
    wp::float32 adj_141 = {};
    bool adj_142 = {};
    wp::mat_t<3, 3, wp::float32> adj_143 = {};
    wp::vec_t<3, wp::float32> adj_144 = {};
    wp::mat_t<3, 3, wp::float32> adj_145 = {};
    wp::float32 adj_146 = {};
    wp::float32 adj_147 = {};
    wp::float32 adj_148 = {};
    wp::float32 adj_149 = {};
    wp::float32 adj_150 = {};
    wp::float32 adj_151 = {};
    wp::float32 adj_152 = {};
    wp::float32 adj_153 = {};
    wp::float32 adj_154 = {};
    wp::float32 adj_155 = {};
    wp::float32 adj_156 = {};
    wp::float32 adj_157 = {};
    wp::float32 adj_158 = {};
    wp::float32 adj_159 = {};
    wp::float32 adj_160 = {};
    wp::float32 adj_161 = {};
    wp::float32 adj_162 = {};
    wp::float32 adj_163 = {};
    wp::mat_t<3, 3, wp::float32> adj_164 = {};
    wp::mat_t<3, 3, wp::float32> adj_165 = {};
    wp::mat_t<3, 3, wp::float32> adj_166 = {};
    wp::mat_t<3, 3, wp::float32> adj_167 = {};
    wp::int32 adj_168 = {};
    wp::int32 adj_169 = {};
    wp::float32 adj_170 = {};
    wp::float32 adj_171 = {};
    wp::int32 adj_172 = {};
    wp::int32 adj_173 = {};
    wp::float32 adj_174 = {};
    wp::float32 adj_175 = {};
    wp::int32 adj_176 = {};
    wp::int32 adj_177 = {};
    wp::float32 adj_178 = {};
    wp::float32 adj_179 = {};
    wp::int32 adj_180 = {};
    wp::int32 adj_181 = {};
    wp::float32 adj_182 = {};
    wp::float32 adj_183 = {};
    wp::int32 adj_184 = {};
    wp::int32 adj_185 = {};
    wp::float32 adj_186 = {};
    wp::float32 adj_187 = {};
    wp::int32 adj_188 = {};
    wp::int32 adj_189 = {};
    wp::float32 adj_190 = {};
    wp::float32 adj_191 = {};
    wp::int32 adj_192 = {};
    wp::int32 adj_193 = {};
    wp::float32 adj_194 = {};
    wp::float32 adj_195 = {};
    wp::int32 adj_196 = {};
    wp::int32 adj_197 = {};
    wp::float32 adj_198 = {};
    wp::float32 adj_199 = {};
    wp::int32 adj_200 = {};
    wp::int32 adj_201 = {};
    wp::float32 adj_202 = {};
    wp::float32 adj_203 = {};
    wp::mat_t<3, 3, wp::float32> adj_204 = {};
    wp::int32 adj_205 = {};
    wp::int32 adj_206 = {};
    wp::float32 adj_207 = {};
    wp::float32 adj_208 = {};
    wp::int32 adj_209 = {};
    wp::int32 adj_210 = {};
    wp::float32 adj_211 = {};
    wp::float32 adj_212 = {};
    wp::float32 adj_213 = {};
    wp::int32 adj_214 = {};
    wp::int32 adj_215 = {};
    wp::float32 adj_216 = {};
    wp::float32 adj_217 = {};
    wp::float32 adj_218 = {};
    wp::int32 adj_219 = {};
    wp::int32 adj_220 = {};
    wp::float32 adj_221 = {};
    wp::float32 adj_222 = {};
    wp::int32 adj_223 = {};
    wp::int32 adj_224 = {};
    wp::float32 adj_225 = {};
    wp::float32 adj_226 = {};
    wp::float32 adj_227 = {};
    wp::int32 adj_228 = {};
    wp::int32 adj_229 = {};
    wp::float32 adj_230 = {};
    wp::float32 adj_231 = {};
    wp::float32 adj_232 = {};
    wp::int32 adj_233 = {};
    wp::int32 adj_234 = {};
    wp::float32 adj_235 = {};
    wp::float32 adj_236 = {};
    wp::int32 adj_237 = {};
    wp::int32 adj_238 = {};
    wp::float32 adj_239 = {};
    wp::float32 adj_240 = {};
    wp::float32 adj_241 = {};
    wp::int32 adj_242 = {};
    wp::int32 adj_243 = {};
    wp::float32 adj_244 = {};
    wp::float32 adj_245 = {};
    wp::float32 adj_246 = {};
    wp::float32 adj_247 = {};
    wp::float32 adj_248 = {};
    wp::float32 adj_249 = {};
    wp::float32 adj_250 = {};
    wp::float32 adj_251 = {};
    wp::float32 adj_252 = {};
    wp::float32 adj_253 = {};
    wp::float32 adj_254 = {};
    wp::mat_t<3, 3, wp::float32> adj_255 = {};
    wp::int32 adj_256 = {};
    wp::int32 adj_257 = {};
    wp::mat_t<3, 3, wp::float32> adj_258 = {};
    wp::mat_t<3, 3, wp::float32> adj_259 = {};
    wp::float32 adj_260 = {};
    wp::float32 adj_261 = {};
    wp::int32 adj_262 = {};
    wp::int32 adj_263 = {};
    wp::float32 adj_264 = {};
    wp::float32 adj_265 = {};
    wp::int32 adj_266 = {};
    wp::int32 adj_267 = {};
    wp::float32 adj_268 = {};
    wp::float32 adj_269 = {};
    wp::int32 adj_270 = {};
    wp::int32 adj_271 = {};
    wp::float32 adj_272 = {};
    wp::float32 adj_273 = {};
    wp::int32 adj_274 = {};
    wp::int32 adj_275 = {};
    wp::float32 adj_276 = {};
    wp::float32 adj_277 = {};
    wp::float32 adj_278 = {};
    wp::float32 adj_279 = {};
    wp::int32 adj_280 = {};
    wp::int32 adj_281 = {};
    wp::float32 adj_282 = {};
    wp::float32 adj_283 = {};
    wp::int32 adj_284 = {};
    wp::int32 adj_285 = {};
    wp::float32 adj_286 = {};
    wp::float32 adj_287 = {};
    wp::int32 adj_288 = {};
    wp::int32 adj_289 = {};
    wp::float32 adj_290 = {};
    wp::float32 adj_291 = {};
    wp::int32 adj_292 = {};
    wp::int32 adj_293 = {};
    wp::float32 adj_294 = {};
    wp::float32 adj_295 = {};
    wp::float32 adj_296 = {};
    wp::float32 adj_297 = {};
    wp::int32 adj_298 = {};
    wp::int32 adj_299 = {};
    wp::float32 adj_300 = {};
    wp::float32 adj_301 = {};
    wp::mat_t<3, 3, wp::float32> adj_302 = {};
    wp::mat_t<3, 3, wp::float32> adj_303 = {};
    wp::float32 adj_304 = {};
    wp::float32 adj_305 = {};
    wp::mat_t<3, 3, wp::float32> adj_306 = {};
    wp::float32 adj_307 = {};
    wp::float32 adj_308 = {};
    wp::float32 adj_309 = {};
    bool adj_310 = {};
    wp::float32 adj_311 = {};
    wp::float32 adj_312 = {};
    wp::float32 adj_313 = {};
    wp::float32 adj_314 = {};
    wp::float32 adj_315 = {};
    wp::int32 adj_316 = {};
    wp::int32 adj_317 = {};
    wp::float32 adj_318 = {};
    wp::int32 adj_319 = {};
    wp::int32 adj_320 = {};
    wp::float32 adj_321 = {};
    wp::int32 adj_322 = {};
    wp::int32 adj_323 = {};
    wp::float32 adj_324 = {};
    wp::float32 adj_325 = {};
    wp::int32 adj_326 = {};
    wp::int32 adj_327 = {};
    wp::float32 adj_328 = {};
    wp::int32 adj_329 = {};
    wp::int32 adj_330 = {};
    wp::float32 adj_331 = {};
    wp::int32 adj_332 = {};
    wp::int32 adj_333 = {};
    wp::float32 adj_334 = {};
    wp::float32 adj_335 = {};
    wp::int32 adj_336 = {};
    wp::int32 adj_337 = {};
    wp::float32 adj_338 = {};
    wp::int32 adj_339 = {};
    wp::int32 adj_340 = {};
    wp::float32 adj_341 = {};
    wp::int32 adj_342 = {};
    wp::int32 adj_343 = {};
    wp::float32 adj_344 = {};
    wp::float32 adj_345 = {};
    wp::mat_t<3, 3, wp::float32> adj_346 = {};
    //---------
    // forward
    // def compute_rotations_auto(                                                            <L 463>
    // tid = wp.tid()                                                                         <L 467>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 468>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 470>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 471>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 472>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // prior_scale = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 473>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    var_49 = wp::float32(var_48);
    var_50 = wp::max(var_47, var_49);
    // volume_score = wp.abs(wp.determinant(H)) / (prior_scale * prior_scale * prior_scale)       <L 474>
    var_51 = wp::determinant(var_2);
    var_52 = wp::abs(var_51);
    var_53 = wp::mul(var_50, var_50);
    var_54 = wp::mul(var_53, var_50);
    var_55 = wp::div(var_52, var_54);
    // rank_weight = wp.clamp(                                                                <L 475>
    // (dtype_scalar(1.0e-6) - volume_score) / dtype_scalar(1.0e-6),                          <L 476>
    var_57 = wp::float32(var_56);
    var_58 = wp::sub(var_57, var_55);
    var_60 = wp::float32(var_59);
    var_61 = wp::div(var_58, var_60);
    // dtype_scalar(0.0),                                                                     <L 477>
    var_63 = wp::float32(var_62);
    // dtype_scalar(1.0),                                                                     <L 478>
    var_65 = wp::float32(var_64);
    var_66 = wp::clamp(var_61, var_63, var_65);
    // prior = dtype_scalar(0.05) * rank_weight * prior_scale                                 <L 480>
    var_68 = wp::float32(var_67);
    var_69 = wp::mul(var_68, var_66);
    var_70 = wp::mul(var_69, var_50);
    // H = dtype_mat(                                                                         <L 486>
    // H[0, 0] + prior, H[0, 1], H[0, 2],                                                     <L 487>
    var_73 = wp::extract(var_2, var_71, var_72);
    var_74 = wp::add(var_73, var_70);
    var_77 = wp::extract(var_2, var_75, var_76);
    var_80 = wp::extract(var_2, var_78, var_79);
    // H[1, 0], H[1, 1] + prior, H[1, 2],                                                     <L 488>
    var_83 = wp::extract(var_2, var_81, var_82);
    var_86 = wp::extract(var_2, var_84, var_85);
    var_87 = wp::add(var_86, var_70);
    var_90 = wp::extract(var_2, var_88, var_89);
    // H[2, 0], H[2, 1], H[2, 2] + prior,                                                     <L 489>
    var_93 = wp::extract(var_2, var_91, var_92);
    var_96 = wp::extract(var_2, var_94, var_95);
    var_99 = wp::extract(var_2, var_97, var_98);
    var_100 = wp::add(var_99, var_70);
    var_101 = wp::mat_t<3, 3, wp::float32>(var_74, var_77, var_80, var_83, var_87, var_90, var_93, var_96, var_100);
    // H_svd = svd_mat(                                                                       <L 499>
    // svd_scalar(H[0, 0]), svd_scalar(H[0, 1]), svd_scalar(H[0, 2]),                         <L 500>
    var_104 = wp::extract(var_101, var_102, var_103);
    var_105 = wp::float32(var_104);
    var_108 = wp::extract(var_101, var_106, var_107);
    var_109 = wp::float32(var_108);
    var_112 = wp::extract(var_101, var_110, var_111);
    var_113 = wp::float32(var_112);
    // svd_scalar(H[1, 0]), svd_scalar(H[1, 1]), svd_scalar(H[1, 2]),                         <L 501>
    var_116 = wp::extract(var_101, var_114, var_115);
    var_117 = wp::float32(var_116);
    var_120 = wp::extract(var_101, var_118, var_119);
    var_121 = wp::float32(var_120);
    var_124 = wp::extract(var_101, var_122, var_123);
    var_125 = wp::float32(var_124);
    // svd_scalar(H[2, 0]), svd_scalar(H[2, 1]), svd_scalar(H[2, 2]),                         <L 502>
    var_128 = wp::extract(var_101, var_126, var_127);
    var_129 = wp::float32(var_128);
    var_132 = wp::extract(var_101, var_130, var_131);
    var_133 = wp::float32(var_132);
    var_136 = wp::extract(var_101, var_134, var_135);
    var_137 = wp::float32(var_136);
    var_138 = wp::mat_t<3, 3, wp::float32>(var_105, var_109, var_113, var_117, var_121, var_125, var_129, var_133, var_137);
    // if wp.determinant(H_svd) < svd_scalar(0.0):                                            <L 505>
    var_139 = wp::determinant(var_138);
    var_141 = wp::float32(var_140);
    var_142 = (var_139 < var_141);
    if (var_142) {
        // U = svd_mat()                                                                      <L 506>
        var_143 = wp::mat_t<3, 3, wp::float32>();
        // S = svd_vec()                                                                      <L 507>
        var_144 = wp::vec_t<3, wp::float32>();
        // V = svd_mat()                                                                      <L 508>
        var_145 = wp::mat_t<3, 3, wp::float32>();
        // wp.svd3(H_svd, U, S, V)                                                            <L 509>
        wp::svd3(var_138, var_143, var_144, var_145);
        // correction = svd_mat(                                                              <L 511>
        // svd_scalar(1.0), svd_scalar(0.0), svd_scalar(0.0),                                 <L 512>
        var_147 = wp::float32(var_146);
        var_149 = wp::float32(var_148);
        var_151 = wp::float32(var_150);
        // svd_scalar(0.0), svd_scalar(1.0), svd_scalar(0.0),                                 <L 513>
        var_153 = wp::float32(var_152);
        var_155 = wp::float32(var_154);
        var_157 = wp::float32(var_156);
        // svd_scalar(0.0), svd_scalar(0.0), svd_scalar(-1.0),                                <L 514>
        var_159 = wp::float32(var_158);
        var_161 = wp::float32(var_160);
        var_163 = wp::float32(var_162);
        var_164 = wp::mat_t<3, 3, wp::float32>(var_147, var_149, var_151, var_153, var_155, var_157, var_159, var_161, var_163);
        // R_svd = U * correction * wp.transpose(V)                                           <L 517>
        var_165 = wp::mul(var_143, var_164);
        var_166 = wp::transpose(var_145);
        var_167 = wp::mul(var_165, var_166);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        // dtype_scalar(R_svd[0, 0]), dtype_scalar(R_svd[0, 1]), dtype_scalar(R_svd[0, 2]),       <L 520>
        var_170 = wp::extract(var_167, var_168, var_169);
        var_171 = wp::float32(var_170);
        var_174 = wp::extract(var_167, var_172, var_173);
        var_175 = wp::float32(var_174);
        var_178 = wp::extract(var_167, var_176, var_177);
        var_179 = wp::float32(var_178);
        // dtype_scalar(R_svd[1, 0]), dtype_scalar(R_svd[1, 1]), dtype_scalar(R_svd[1, 2]),       <L 521>
        var_182 = wp::extract(var_167, var_180, var_181);
        var_183 = wp::float32(var_182);
        var_186 = wp::extract(var_167, var_184, var_185);
        var_187 = wp::float32(var_186);
        var_190 = wp::extract(var_167, var_188, var_189);
        var_191 = wp::float32(var_190);
        // dtype_scalar(R_svd[2, 0]), dtype_scalar(R_svd[2, 1]), dtype_scalar(R_svd[2, 2]),       <L 522>
        var_194 = wp::extract(var_167, var_192, var_193);
        var_195 = wp::float32(var_194);
        var_198 = wp::extract(var_167, var_196, var_197);
        var_199 = wp::float32(var_198);
        var_202 = wp::extract(var_167, var_200, var_201);
        var_203 = wp::float32(var_202);
        var_204 = wp::mat_t<3, 3, wp::float32>(var_171, var_175, var_179, var_183, var_187, var_191, var_195, var_199, var_203);
        // out_rotations[tid] = dtype_mat(                                                    <L 519>
        // wp::array_store(var_out_rotations, var_0, var_204);
        // return                                                                             <L 525>
        goto label0;
    }
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 527>
    var_207 = wp::extract(var_101, var_205, var_206);
    var_208 = wp::abs(var_207);
    var_211 = wp::extract(var_101, var_209, var_210);
    var_212 = wp::abs(var_211);
    var_213 = wp::add(var_208, var_212);
    var_216 = wp::extract(var_101, var_214, var_215);
    var_217 = wp::abs(var_216);
    var_218 = wp::add(var_213, var_217);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 528>
    var_221 = wp::extract(var_101, var_219, var_220);
    var_222 = wp::abs(var_221);
    var_225 = wp::extract(var_101, var_223, var_224);
    var_226 = wp::abs(var_225);
    var_227 = wp::add(var_222, var_226);
    var_230 = wp::extract(var_101, var_228, var_229);
    var_231 = wp::abs(var_230);
    var_232 = wp::add(var_227, var_231);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 529>
    var_235 = wp::extract(var_101, var_233, var_234);
    var_236 = wp::abs(var_235);
    var_239 = wp::extract(var_101, var_237, var_238);
    var_240 = wp::abs(var_239);
    var_241 = wp::add(var_236, var_240);
    var_244 = wp::extract(var_101, var_242, var_243);
    var_245 = wp::abs(var_244);
    var_246 = wp::add(var_241, var_245);
    // max_sum = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))       <L 530>
    var_247 = wp::max(var_232, var_246);
    var_248 = wp::max(var_218, var_247);
    var_250 = wp::float32(var_249);
    var_251 = wp::max(var_248, var_250);
    // R = H * (dtype_scalar(1.0) / max_sum)                                                  <L 531>
    var_253 = wp::float32(var_252);
    var_254 = wp::div(var_253, var_251);
    var_255 = wp::mul(var_101, var_254);
    // for _ in range(30):                                                                    <L 533>
    var_256 = 0;
    // det = wp.determinant(R)                                                                <L 544>
    var_307 = wp::determinant(var_255);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 545>
    var_309 = wp::float32(var_308);
    var_310 = (var_307 < var_309);
    var_312 = wp::float32(var_311);
    var_314 = wp::float32(var_313);
    var_315 = wp::where(var_310, var_312, var_314);
    // R = dtype_mat(                                                                         <L 547>
    // R[0, 0], R[0, 1], R[0, 2] * sign_factor,                                               <L 548>
    var_318 = wp::extract(var_255, var_316, var_317);
    var_321 = wp::extract(var_255, var_319, var_320);
    var_324 = wp::extract(var_255, var_322, var_323);
    var_325 = wp::mul(var_324, var_315);
    // R[1, 0], R[1, 1], R[1, 2] * sign_factor,                                               <L 549>
    var_328 = wp::extract(var_255, var_326, var_327);
    var_331 = wp::extract(var_255, var_329, var_330);
    var_334 = wp::extract(var_255, var_332, var_333);
    var_335 = wp::mul(var_334, var_315);
    // R[2, 0], R[2, 1], R[2, 2] * sign_factor,                                               <L 550>
    var_338 = wp::extract(var_255, var_336, var_337);
    var_341 = wp::extract(var_255, var_339, var_340);
    var_344 = wp::extract(var_255, var_342, var_343);
    var_345 = wp::mul(var_344, var_315);
    var_346 = wp::mat_t<3, 3, wp::float32>(var_318, var_321, var_325, var_328, var_331, var_335, var_338, var_341, var_345);
    // out_rotations[tid] = R                                                                 <L 553>
    // wp::array_store(var_out_rotations, var_0, var_346);
    //---------
    // reverse
    wp::adj_array_store(var_out_rotations, var_0, var_346, adj_out_rotations, adj_0, adj_346);
    // adj: out_rotations[tid] = R                                                            <L 553>
    wp::adj_mat_t(var_318, var_321, var_325, var_328, var_331, var_335, var_338, var_341, var_345, adj_318, adj_321, adj_325, adj_328, adj_331, adj_335, adj_338, adj_341, adj_345, adj_346);
    wp::adj_mul(var_344, var_315, adj_344, adj_315, adj_345);
    wp::adj_extract(var_255, var_342, var_343, adj_255, adj_342, adj_343, adj_344);
    wp::adj_extract(var_255, var_339, var_340, adj_255, adj_339, adj_340, adj_341);
    wp::adj_extract(var_255, var_336, var_337, adj_255, adj_336, adj_337, adj_338);
    // adj: R[2, 0], R[2, 1], R[2, 2] * sign_factor,                                          <L 550>
    wp::adj_mul(var_334, var_315, adj_334, adj_315, adj_335);
    wp::adj_extract(var_255, var_332, var_333, adj_255, adj_332, adj_333, adj_334);
    wp::adj_extract(var_255, var_329, var_330, adj_255, adj_329, adj_330, adj_331);
    wp::adj_extract(var_255, var_326, var_327, adj_255, adj_326, adj_327, adj_328);
    // adj: R[1, 0], R[1, 1], R[1, 2] * sign_factor,                                          <L 549>
    wp::adj_mul(var_324, var_315, adj_324, adj_315, adj_325);
    wp::adj_extract(var_255, var_322, var_323, adj_255, adj_322, adj_323, adj_324);
    wp::adj_extract(var_255, var_319, var_320, adj_255, adj_319, adj_320, adj_321);
    wp::adj_extract(var_255, var_316, var_317, adj_255, adj_316, adj_317, adj_318);
    // adj: R[0, 0], R[0, 1], R[0, 2] * sign_factor,                                          <L 548>
    // adj: R = dtype_mat(                                                                    <L 547>
    wp::adj_where(var_310, var_312, var_314, adj_310, adj_312, adj_314, adj_315);
    wp::adj_float32(var_313, adj_313, adj_314);
    wp::adj_float32(var_311, adj_311, adj_312);
    wp::adj_float32(var_308, adj_308, adj_309);
    // adj: sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))  <L 545>
    wp::adj_determinant(var_255, adj_255, adj_307);
    // adj: det = wp.determinant(R)                                                           <L 544>
    var_256 = 29;
    start_for_1:;
    	if (var_256 < 0) goto end_for_1;
    	var_257 = var_256;
    	var_256 -= 1;
    	adj_258 = {};
    	adj_259 = {};
    	adj_260 = {};
    	adj_261 = {};
    	adj_262 = {};
    	adj_263 = {};
    	adj_264 = {};
    	adj_265 = {};
    	adj_266 = {};
    	adj_267 = {};
    	adj_268 = {};
    	adj_269 = {};
    	adj_270 = {};
    	adj_271 = {};
    	adj_272 = {};
    	adj_273 = {};
    	adj_274 = {};
    	adj_275 = {};
    	adj_276 = {};
    	adj_277 = {};
    	adj_278 = {};
    	adj_279 = {};
    	adj_280 = {};
    	adj_281 = {};
    	adj_282 = {};
    	adj_283 = {};
    	adj_284 = {};
    	adj_285 = {};
    	adj_286 = {};
    	adj_287 = {};
    	adj_288 = {};
    	adj_289 = {};
    	adj_290 = {};
    	adj_291 = {};
    	adj_292 = {};
    	adj_293 = {};
    	adj_294 = {};
    	adj_295 = {};
    	adj_296 = {};
    	adj_297 = {};
    	adj_298 = {};
    	adj_299 = {};
    	adj_300 = {};
    	adj_301 = {};
    	adj_302 = {};
    	adj_303 = {};
    	adj_304 = {};
    	adj_305 = {};
    	adj_306 = {};
        // RT_R = wp.transpose(R) * R                                                         <L 534>
        var_258 = wp::transpose(var_255);
        var_259 = wp::mul(var_258, var_255);
        // term = dtype_mat(                                                                  <L 536>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 537>
        var_261 = wp::float32(var_260);
        var_264 = wp::extract(var_259, var_262, var_263);
        var_265 = wp::sub(var_261, var_264);
        var_268 = wp::extract(var_259, var_266, var_267);
        var_269 = wp::neg(var_268);
        var_272 = wp::extract(var_259, var_270, var_271);
        var_273 = wp::neg(var_272);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 538>
        var_276 = wp::extract(var_259, var_274, var_275);
        var_277 = wp::neg(var_276);
        var_279 = wp::float32(var_278);
        var_282 = wp::extract(var_259, var_280, var_281);
        var_283 = wp::sub(var_279, var_282);
        var_286 = wp::extract(var_259, var_284, var_285);
        var_287 = wp::neg(var_286);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2],                          <L 539>
        var_290 = wp::extract(var_259, var_288, var_289);
        var_291 = wp::neg(var_290);
        var_294 = wp::extract(var_259, var_292, var_293);
        var_295 = wp::neg(var_294);
        var_297 = wp::float32(var_296);
        var_300 = wp::extract(var_259, var_298, var_299);
        var_301 = wp::sub(var_297, var_300);
        var_302 = wp::mat_t<3, 3, wp::float32>(var_265, var_269, var_273, var_277, var_283, var_287, var_291, var_295, var_301);
        // R = R * term * dtype_scalar(0.5)                                                   <L 542>
        var_303 = wp::mul(var_255, var_302);
        var_305 = wp::float32(var_304);
        var_306 = wp::mul(var_303, var_305);
        wp::assign(var_255, var_306);
        wp::adj_assign(var_255, var_306, adj_255, adj_306);
        wp::adj_mul(var_303, var_305, adj_303, adj_305, adj_306);
        wp::adj_float32(var_304, adj_304, adj_305);
        wp::adj_mul(var_255, var_302, adj_255, adj_302, adj_303);
        // adj: R = R * term * dtype_scalar(0.5)                                              <L 542>
        wp::adj_mat_t(var_265, var_269, var_273, var_277, var_283, var_287, var_291, var_295, var_301, adj_265, adj_269, adj_273, adj_277, adj_283, adj_287, adj_291, adj_295, adj_301, adj_302);
        wp::adj_sub(var_297, var_300, adj_297, adj_300, adj_301);
        wp::adj_extract(var_259, var_298, var_299, adj_259, adj_298, adj_299, adj_300);
        wp::adj_float32(var_296, adj_296, adj_297);
        wp::adj_neg(var_294, adj_294, adj_295);
        wp::adj_extract(var_259, var_292, var_293, adj_259, adj_292, adj_293, adj_294);
        wp::adj_neg(var_290, adj_290, adj_291);
        wp::adj_extract(var_259, var_288, var_289, adj_259, adj_288, adj_289, adj_290);
        // adj: -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2],                     <L 539>
        wp::adj_neg(var_286, adj_286, adj_287);
        wp::adj_extract(var_259, var_284, var_285, adj_259, adj_284, adj_285, adj_286);
        wp::adj_sub(var_279, var_282, adj_279, adj_282, adj_283);
        wp::adj_extract(var_259, var_280, var_281, adj_259, adj_280, adj_281, adj_282);
        wp::adj_float32(var_278, adj_278, adj_279);
        wp::adj_neg(var_276, adj_276, adj_277);
        wp::adj_extract(var_259, var_274, var_275, adj_259, adj_274, adj_275, adj_276);
        // adj: -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                     <L 538>
        wp::adj_neg(var_272, adj_272, adj_273);
        wp::adj_extract(var_259, var_270, var_271, adj_259, adj_270, adj_271, adj_272);
        wp::adj_neg(var_268, adj_268, adj_269);
        wp::adj_extract(var_259, var_266, var_267, adj_259, adj_266, adj_267, adj_268);
        wp::adj_sub(var_261, var_264, adj_261, adj_264, adj_265);
        wp::adj_extract(var_259, var_262, var_263, adj_259, adj_262, adj_263, adj_264);
        wp::adj_float32(var_260, adj_260, adj_261);
        // adj: dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                     <L 537>
        // adj: term = dtype_mat(                                                             <L 536>
        wp::adj_mul(var_258, var_255, adj_258, adj_255, adj_259);
        wp::adj_transpose(var_255, adj_255, adj_258);
        // adj: RT_R = wp.transpose(R) * R                                                    <L 534>
    	goto start_for_1;
    end_for_1:;
    // adj: for _ in range(30):                                                               <L 533>
    wp::adj_mul(var_101, var_254, adj_101, adj_254, adj_255);
    wp::adj_div(var_253, var_251, var_254, adj_253, adj_251, adj_254);
    wp::adj_float32(var_252, adj_252, adj_253);
    // adj: R = H * (dtype_scalar(1.0) / max_sum)                                             <L 531>
    wp::adj_max(var_248, var_250, adj_248, adj_250, adj_251);
    wp::adj_float32(var_249, adj_249, adj_250);
    wp::adj_max(var_218, var_247, adj_218, adj_247, adj_248);
    wp::adj_max(var_232, var_246, adj_232, adj_246, adj_247);
    // adj: max_sum = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))  <L 530>
    wp::adj_add(var_241, var_245, adj_241, adj_245, adj_246);
    wp::adj_abs(var_244, adj_244, adj_245);
    wp::adj_extract(var_101, var_242, var_243, adj_101, adj_242, adj_243, adj_244);
    wp::adj_add(var_236, var_240, adj_236, adj_240, adj_241);
    wp::adj_abs(var_239, adj_239, adj_240);
    wp::adj_extract(var_101, var_237, var_238, adj_101, adj_237, adj_238, adj_239);
    wp::adj_abs(var_235, adj_235, adj_236);
    wp::adj_extract(var_101, var_233, var_234, adj_101, adj_233, adj_234, adj_235);
    // adj: row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                    <L 529>
    wp::adj_add(var_227, var_231, adj_227, adj_231, adj_232);
    wp::adj_abs(var_230, adj_230, adj_231);
    wp::adj_extract(var_101, var_228, var_229, adj_101, adj_228, adj_229, adj_230);
    wp::adj_add(var_222, var_226, adj_222, adj_226, adj_227);
    wp::adj_abs(var_225, adj_225, adj_226);
    wp::adj_extract(var_101, var_223, var_224, adj_101, adj_223, adj_224, adj_225);
    wp::adj_abs(var_221, adj_221, adj_222);
    wp::adj_extract(var_101, var_219, var_220, adj_101, adj_219, adj_220, adj_221);
    // adj: row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                    <L 528>
    wp::adj_add(var_213, var_217, adj_213, adj_217, adj_218);
    wp::adj_abs(var_216, adj_216, adj_217);
    wp::adj_extract(var_101, var_214, var_215, adj_101, adj_214, adj_215, adj_216);
    wp::adj_add(var_208, var_212, adj_208, adj_212, adj_213);
    wp::adj_abs(var_211, adj_211, adj_212);
    wp::adj_extract(var_101, var_209, var_210, adj_101, adj_209, adj_210, adj_211);
    wp::adj_abs(var_207, adj_207, adj_208);
    wp::adj_extract(var_101, var_205, var_206, adj_101, adj_205, adj_206, adj_207);
    // adj: row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                    <L 527>
    if (var_142) {
        label0:;
        // adj: return                                                                        <L 525>
        wp::adj_array_store(var_out_rotations, var_0, var_204, adj_out_rotations, adj_0, adj_204);
        // adj: out_rotations[tid] = dtype_mat(                                               <L 519>
        wp::adj_mat_t(var_171, var_175, var_179, var_183, var_187, var_191, var_195, var_199, var_203, adj_171, adj_175, adj_179, adj_183, adj_187, adj_191, adj_195, adj_199, adj_203, adj_204);
        wp::adj_float32(var_202, adj_202, adj_203);
        wp::adj_extract(var_167, var_200, var_201, adj_167, adj_200, adj_201, adj_202);
        wp::adj_float32(var_198, adj_198, adj_199);
        wp::adj_extract(var_167, var_196, var_197, adj_167, adj_196, adj_197, adj_198);
        wp::adj_float32(var_194, adj_194, adj_195);
        wp::adj_extract(var_167, var_192, var_193, adj_167, adj_192, adj_193, adj_194);
        // adj: dtype_scalar(R_svd[2, 0]), dtype_scalar(R_svd[2, 1]), dtype_scalar(R_svd[2, 2]),  <L 522>
        wp::adj_float32(var_190, adj_190, adj_191);
        wp::adj_extract(var_167, var_188, var_189, adj_167, adj_188, adj_189, adj_190);
        wp::adj_float32(var_186, adj_186, adj_187);
        wp::adj_extract(var_167, var_184, var_185, adj_167, adj_184, adj_185, adj_186);
        wp::adj_float32(var_182, adj_182, adj_183);
        wp::adj_extract(var_167, var_180, var_181, adj_167, adj_180, adj_181, adj_182);
        // adj: dtype_scalar(R_svd[1, 0]), dtype_scalar(R_svd[1, 1]), dtype_scalar(R_svd[1, 2]),  <L 521>
        wp::adj_float32(var_178, adj_178, adj_179);
        wp::adj_extract(var_167, var_176, var_177, adj_167, adj_176, adj_177, adj_178);
        wp::adj_float32(var_174, adj_174, adj_175);
        wp::adj_extract(var_167, var_172, var_173, adj_167, adj_172, adj_173, adj_174);
        wp::adj_float32(var_170, adj_170, adj_171);
        wp::adj_extract(var_167, var_168, var_169, adj_167, adj_168, adj_169, adj_170);
        // adj: dtype_scalar(R_svd[0, 0]), dtype_scalar(R_svd[0, 1]), dtype_scalar(R_svd[0, 2]),  <L 520>
        // adj: out_rotations[tid] = dtype_mat(                                               <L 519>
        wp::adj_mul(var_165, var_166, adj_165, adj_166, adj_167);
        wp::adj_transpose(var_145, adj_145, adj_166);
        wp::adj_mul(var_143, var_164, adj_143, adj_164, adj_165);
        // adj: R_svd = U * correction * wp.transpose(V)                                      <L 517>
        wp::adj_mat_t(var_147, var_149, var_151, var_153, var_155, var_157, var_159, var_161, var_163, adj_147, adj_149, adj_151, adj_153, adj_155, adj_157, adj_159, adj_161, adj_163, adj_164);
        wp::adj_float32(var_162, adj_162, adj_163);
        wp::adj_float32(var_160, adj_160, adj_161);
        wp::adj_float32(var_158, adj_158, adj_159);
        // adj: svd_scalar(0.0), svd_scalar(0.0), svd_scalar(-1.0),                           <L 514>
        wp::adj_float32(var_156, adj_156, adj_157);
        wp::adj_float32(var_154, adj_154, adj_155);
        wp::adj_float32(var_152, adj_152, adj_153);
        // adj: svd_scalar(0.0), svd_scalar(1.0), svd_scalar(0.0),                            <L 513>
        wp::adj_float32(var_150, adj_150, adj_151);
        wp::adj_float32(var_148, adj_148, adj_149);
        wp::adj_float32(var_146, adj_146, adj_147);
        // adj: svd_scalar(1.0), svd_scalar(0.0), svd_scalar(0.0),                            <L 512>
        // adj: correction = svd_mat(                                                         <L 511>
        wp::adj_svd3(var_138, var_143, var_144, var_145, adj_138, adj_143, adj_144, adj_145);
        // adj: wp.svd3(H_svd, U, S, V)                                                       <L 509>
        // adj: V = svd_mat()                                                                 <L 508>
        // adj: S = svd_vec()                                                                 <L 507>
        // adj: U = svd_mat()                                                                 <L 506>
    }
    wp::adj_float32(var_140, adj_140, adj_141);
    wp::adj_determinant(var_138, adj_138, adj_139);
    // adj: if wp.determinant(H_svd) < svd_scalar(0.0):                                       <L 505>
    wp::adj_mat_t(var_105, var_109, var_113, var_117, var_121, var_125, var_129, var_133, var_137, adj_105, adj_109, adj_113, adj_117, adj_121, adj_125, adj_129, adj_133, adj_137, adj_138);
    wp::adj_float32(var_136, adj_136, adj_137);
    wp::adj_extract(var_101, var_134, var_135, adj_101, adj_134, adj_135, adj_136);
    wp::adj_float32(var_132, adj_132, adj_133);
    wp::adj_extract(var_101, var_130, var_131, adj_101, adj_130, adj_131, adj_132);
    wp::adj_float32(var_128, adj_128, adj_129);
    wp::adj_extract(var_101, var_126, var_127, adj_101, adj_126, adj_127, adj_128);
    // adj: svd_scalar(H[2, 0]), svd_scalar(H[2, 1]), svd_scalar(H[2, 2]),                    <L 502>
    wp::adj_float32(var_124, adj_124, adj_125);
    wp::adj_extract(var_101, var_122, var_123, adj_101, adj_122, adj_123, adj_124);
    wp::adj_float32(var_120, adj_120, adj_121);
    wp::adj_extract(var_101, var_118, var_119, adj_101, adj_118, adj_119, adj_120);
    wp::adj_float32(var_116, adj_116, adj_117);
    wp::adj_extract(var_101, var_114, var_115, adj_101, adj_114, adj_115, adj_116);
    // adj: svd_scalar(H[1, 0]), svd_scalar(H[1, 1]), svd_scalar(H[1, 2]),                    <L 501>
    wp::adj_float32(var_112, adj_112, adj_113);
    wp::adj_extract(var_101, var_110, var_111, adj_101, adj_110, adj_111, adj_112);
    wp::adj_float32(var_108, adj_108, adj_109);
    wp::adj_extract(var_101, var_106, var_107, adj_101, adj_106, adj_107, adj_108);
    wp::adj_float32(var_104, adj_104, adj_105);
    wp::adj_extract(var_101, var_102, var_103, adj_101, adj_102, adj_103, adj_104);
    // adj: svd_scalar(H[0, 0]), svd_scalar(H[0, 1]), svd_scalar(H[0, 2]),                    <L 500>
    // adj: H_svd = svd_mat(                                                                  <L 499>
    wp::adj_mat_t(var_74, var_77, var_80, var_83, var_87, var_90, var_93, var_96, var_100, adj_74, adj_77, adj_80, adj_83, adj_87, adj_90, adj_93, adj_96, adj_100, adj_101);
    wp::adj_add(var_99, var_70, adj_99, adj_70, adj_100);
    wp::adj_extract(var_2, var_97, var_98, adj_2, adj_97, adj_98, adj_99);
    wp::adj_extract(var_2, var_94, var_95, adj_2, adj_94, adj_95, adj_96);
    wp::adj_extract(var_2, var_91, var_92, adj_2, adj_91, adj_92, adj_93);
    // adj: H[2, 0], H[2, 1], H[2, 2] + prior,                                                <L 489>
    wp::adj_extract(var_2, var_88, var_89, adj_2, adj_88, adj_89, adj_90);
    wp::adj_add(var_86, var_70, adj_86, adj_70, adj_87);
    wp::adj_extract(var_2, var_84, var_85, adj_2, adj_84, adj_85, adj_86);
    wp::adj_extract(var_2, var_81, var_82, adj_2, adj_81, adj_82, adj_83);
    // adj: H[1, 0], H[1, 1] + prior, H[1, 2],                                                <L 488>
    wp::adj_extract(var_2, var_78, var_79, adj_2, adj_78, adj_79, adj_80);
    wp::adj_extract(var_2, var_75, var_76, adj_2, adj_75, adj_76, adj_77);
    wp::adj_add(var_73, var_70, adj_73, adj_70, adj_74);
    wp::adj_extract(var_2, var_71, var_72, adj_2, adj_71, adj_72, adj_73);
    // adj: H[0, 0] + prior, H[0, 1], H[0, 2],                                                <L 487>
    // adj: H = dtype_mat(                                                                    <L 486>
    wp::adj_mul(var_69, var_50, adj_69, adj_50, adj_70);
    wp::adj_mul(var_68, var_66, adj_68, adj_66, adj_69);
    wp::adj_float32(var_67, adj_67, adj_68);
    // adj: prior = dtype_scalar(0.05) * rank_weight * prior_scale                            <L 480>
    wp::adj_clamp(var_61, var_63, var_65, adj_61, adj_63, adj_65, adj_66);
    wp::adj_float32(var_64, adj_64, adj_65);
    // adj: dtype_scalar(1.0),                                                                <L 478>
    wp::adj_float32(var_62, adj_62, adj_63);
    // adj: dtype_scalar(0.0),                                                                <L 477>
    wp::adj_div(var_58, var_60, var_61, adj_58, adj_60, adj_61);
    wp::adj_float32(var_59, adj_59, adj_60);
    wp::adj_sub(var_57, var_55, adj_57, adj_55, adj_58);
    wp::adj_float32(var_56, adj_56, adj_57);
    // adj: (dtype_scalar(1.0e-6) - volume_score) / dtype_scalar(1.0e-6),                     <L 476>
    // adj: rank_weight = wp.clamp(                                                           <L 475>
    wp::adj_div(var_52, var_54, var_55, adj_52, adj_54, adj_55);
    wp::adj_mul(var_53, var_50, adj_53, adj_50, adj_54);
    wp::adj_mul(var_50, var_50, adj_50, adj_50, adj_53);
    wp::adj_abs(var_51, adj_51, adj_52);
    wp::adj_determinant(var_2, adj_2, adj_51);
    // adj: volume_score = wp.abs(wp.determinant(H)) / (prior_scale * prior_scale * prior_scale)  <L 474>
    wp::adj_max(var_47, var_49, adj_47, adj_49, adj_50);
    wp::adj_float32(var_48, adj_48, adj_49);
    wp::adj_max(var_17, var_46, adj_17, adj_46, adj_47);
    wp::adj_max(var_31, var_45, adj_31, adj_45, adj_46);
    // adj: prior_scale = wp.max(wp.max(row0_sum, wp.max(row1_sum, row2_sum)), dtype_scalar(1.0e-8))  <L 473>
    wp::adj_add(var_40, var_44, adj_40, adj_44, adj_45);
    wp::adj_abs(var_43, adj_43, adj_44);
    wp::adj_extract(var_2, var_41, var_42, adj_2, adj_41, adj_42, adj_43);
    wp::adj_add(var_35, var_39, adj_35, adj_39, adj_40);
    wp::adj_abs(var_38, adj_38, adj_39);
    wp::adj_extract(var_2, var_36, var_37, adj_2, adj_36, adj_37, adj_38);
    wp::adj_abs(var_34, adj_34, adj_35);
    wp::adj_extract(var_2, var_32, var_33, adj_2, adj_32, adj_33, adj_34);
    // adj: row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                    <L 472>
    wp::adj_add(var_26, var_30, adj_26, adj_30, adj_31);
    wp::adj_abs(var_29, adj_29, adj_30);
    wp::adj_extract(var_2, var_27, var_28, adj_2, adj_27, adj_28, adj_29);
    wp::adj_add(var_21, var_25, adj_21, adj_25, adj_26);
    wp::adj_abs(var_24, adj_24, adj_25);
    wp::adj_extract(var_2, var_22, var_23, adj_2, adj_22, adj_23, adj_24);
    wp::adj_abs(var_20, adj_20, adj_21);
    wp::adj_extract(var_2, var_18, var_19, adj_2, adj_18, adj_19, adj_20);
    // adj: row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                    <L 471>
    wp::adj_add(var_12, var_16, adj_12, adj_16, adj_17);
    wp::adj_abs(var_15, adj_15, adj_16);
    wp::adj_extract(var_2, var_13, var_14, adj_2, adj_13, adj_14, adj_15);
    wp::adj_add(var_7, var_11, adj_7, adj_11, adj_12);
    wp::adj_abs(var_10, adj_10, adj_11);
    wp::adj_extract(var_2, var_8, var_9, adj_2, adj_8, adj_9, adj_10);
    wp::adj_abs(var_6, adj_6, adj_7);
    wp::adj_extract(var_2, var_4, var_5, adj_2, adj_4, adj_5, adj_6);
    // adj: row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                    <L 470>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_cov_matrices, var_0, adj_cov_matrices, adj_0, adj_1);
    // adj: H = cov_matrices[tid]                                                             <L 468>
    // adj: tid = wp.tid()                                                                    <L 467>
    // adj: def compute_rotations_auto(                                                       <L 463>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_args)
{
    _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_args,
    wp_args__create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df *_wp_adj_args)
{
    _create_newton_schulz_auto_kernel__locals__compute_rotations_auto_b14028df_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e {
    wp::array_t<wp::mat_t<3, 3, wp::float32>> cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float32>* var_1;
    wp::mat_t<3, 3, wp::float32> var_2;
    wp::mat_t<3, 3, wp::float32> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float32 var_6;
    wp::float32 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float32 var_10;
    wp::float32 var_11;
    wp::float32 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float32 var_15;
    wp::float32 var_16;
    wp::float32 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float32 var_20;
    wp::float32 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float32 var_24;
    wp::float32 var_25;
    wp::float32 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float32 var_29;
    wp::float32 var_30;
    wp::float32 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float32 var_34;
    wp::float32 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float32 var_38;
    wp::float32 var_39;
    wp::float32 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float32 var_43;
    wp::float32 var_44;
    wp::float32 var_45;
    wp::float32 var_46;
    wp::float32 var_47;
    const wp::float32 var_48 = 1.0;
    wp::float32 var_49;
    wp::float32 var_50;
    wp::mat_t<3, 3, wp::float32> var_51;
    wp::int32 var_52;
    wp::int32 var_53;
    wp::mat_t<3, 3, wp::float32> var_54;
    wp::mat_t<3, 3, wp::float32> var_55;
    const wp::float32 var_56 = 3.0;
    wp::float32 var_57;
    const wp::int32 var_58 = 0;
    const wp::int32 var_59 = 0;
    wp::float32 var_60;
    wp::float32 var_61;
    const wp::int32 var_62 = 0;
    const wp::int32 var_63 = 1;
    wp::float32 var_64;
    wp::float32 var_65;
    const wp::int32 var_66 = 0;
    const wp::int32 var_67 = 2;
    wp::float32 var_68;
    wp::float32 var_69;
    const wp::int32 var_70 = 1;
    const wp::int32 var_71 = 0;
    wp::float32 var_72;
    wp::float32 var_73;
    const wp::float32 var_74 = 3.0;
    wp::float32 var_75;
    const wp::int32 var_76 = 1;
    const wp::int32 var_77 = 1;
    wp::float32 var_78;
    wp::float32 var_79;
    const wp::int32 var_80 = 1;
    const wp::int32 var_81 = 2;
    wp::float32 var_82;
    wp::float32 var_83;
    const wp::int32 var_84 = 2;
    const wp::int32 var_85 = 0;
    wp::float32 var_86;
    wp::float32 var_87;
    const wp::int32 var_88 = 2;
    const wp::int32 var_89 = 1;
    wp::float32 var_90;
    wp::float32 var_91;
    const wp::float32 var_92 = 3.0;
    wp::float32 var_93;
    const wp::int32 var_94 = 2;
    const wp::int32 var_95 = 2;
    wp::float32 var_96;
    wp::float32 var_97;
    wp::mat_t<3, 3, wp::float32> var_98;
    wp::mat_t<3, 3, wp::float32> var_99;
    const wp::float32 var_100 = 0.5;
    wp::float32 var_101;
    wp::mat_t<3, 3, wp::float32> var_102;
    wp::float32 var_103;
    const wp::float32 var_104 = 0.0;
    wp::float32 var_105;
    bool var_106;
    const wp::float32 var_107 = -1.0;
    wp::float32 var_108;
    const wp::float32 var_109 = 1.0;
    wp::float32 var_110;
    wp::float32 var_111;
    const wp::int32 var_112 = 0;
    const wp::int32 var_113 = 2;
    wp::float32 var_114;
    wp::float32 var_115;
    const wp::int32 var_116 = 1;
    const wp::int32 var_117 = 2;
    wp::float32 var_118;
    wp::float32 var_119;
    const wp::int32 var_120 = 2;
    const wp::int32 var_121 = 2;
    wp::float32 var_122;
    wp::float32 var_123;
    const wp::int32 var_124 = 0;
    const wp::int32 var_125 = 0;
    wp::float32 var_126;
    const wp::int32 var_127 = 0;
    const wp::int32 var_128 = 1;
    wp::float32 var_129;
    const wp::int32 var_130 = 1;
    const wp::int32 var_131 = 0;
    wp::float32 var_132;
    const wp::int32 var_133 = 1;
    const wp::int32 var_134 = 1;
    wp::float32 var_135;
    const wp::int32 var_136 = 2;
    const wp::int32 var_137 = 0;
    wp::float32 var_138;
    const wp::int32 var_139 = 2;
    const wp::int32 var_140 = 1;
    wp::float32 var_141;
    wp::mat_t<3, 3, wp::float32> var_142;
    //---------
    // forward
    // def compute_rotations_newton_schulz(                                                   <L 374>
    // tid = wp.tid()                                                                         <L 383>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 385>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 389>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 390>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 391>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // max_sum = wp.max(row0_sum, wp.max(row1_sum, row2_sum))                                 <L 392>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    // scale = dtype_scalar(1.0) / max_sum  # Safe, no sqrt needed                            <L 394>
    var_49 = wp::float32(var_48);
    var_50 = wp::div(var_49, var_47);
    // R = H * scale                                                                          <L 396>
    var_51 = wp::mul(var_2, var_50);
    // for _ in range(30):                                                                    <L 402>
    var_52 = 0;
    start_for_0:;
        if (var_52 >= 30) goto end_for_0;
        var_53 = var_52;
        var_52 += 1;
        // RT_R = wp.transpose(R) * R                                                         <L 403>
        var_54 = wp::transpose(var_51);
        var_55 = wp::mul(var_54, var_51);
        // term = dtype_mat(                                                                  <L 407>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 408>
        var_57 = wp::float32(var_56);
        var_60 = wp::extract(var_55, var_58, var_59);
        var_61 = wp::sub(var_57, var_60);
        var_64 = wp::extract(var_55, var_62, var_63);
        var_65 = wp::neg(var_64);
        var_68 = wp::extract(var_55, var_66, var_67);
        var_69 = wp::neg(var_68);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 409>
        var_72 = wp::extract(var_55, var_70, var_71);
        var_73 = wp::neg(var_72);
        var_75 = wp::float32(var_74);
        var_78 = wp::extract(var_55, var_76, var_77);
        var_79 = wp::sub(var_75, var_78);
        var_82 = wp::extract(var_55, var_80, var_81);
        var_83 = wp::neg(var_82);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2]                           <L 410>
        var_86 = wp::extract(var_55, var_84, var_85);
        var_87 = wp::neg(var_86);
        var_90 = wp::extract(var_55, var_88, var_89);
        var_91 = wp::neg(var_90);
        var_93 = wp::float32(var_92);
        var_96 = wp::extract(var_55, var_94, var_95);
        var_97 = wp::sub(var_93, var_96);
        var_98 = wp::mat_t<3, 3, wp::float32>(var_61, var_65, var_69, var_73, var_79, var_83, var_87, var_91, var_97);
        // R = R * term * dtype_scalar(0.5)                                                   <L 415>
        var_99 = wp::mul(var_51, var_98);
        var_101 = wp::float32(var_100);
        var_102 = wp::mul(var_99, var_101);
        wp::assign(var_51, var_102);
        goto start_for_0;
    end_for_0:;
    // det = wp.determinant(R)                                                                <L 418>
    var_103 = wp::determinant(var_51);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 424>
    var_105 = wp::float32(var_104);
    var_106 = (var_103 < var_105);
    var_108 = wp::float32(var_107);
    var_110 = wp::float32(var_109);
    var_111 = wp::where(var_106, var_108, var_110);
    // c02 = R[0, 2] * sign_factor                                                            <L 428>
    var_114 = wp::extract(var_51, var_112, var_113);
    var_115 = wp::mul(var_114, var_111);
    // c12 = R[1, 2] * sign_factor                                                            <L 429>
    var_118 = wp::extract(var_51, var_116, var_117);
    var_119 = wp::mul(var_118, var_111);
    // c22 = R[2, 2] * sign_factor                                                            <L 430>
    var_122 = wp::extract(var_51, var_120, var_121);
    var_123 = wp::mul(var_122, var_111);
    // R = dtype_mat(                                                                         <L 434>
    // R[0,0], R[0,1], c02,                                                                   <L 435>
    var_126 = wp::extract(var_51, var_124, var_125);
    var_129 = wp::extract(var_51, var_127, var_128);
    // R[1,0], R[1,1], c12,                                                                   <L 436>
    var_132 = wp::extract(var_51, var_130, var_131);
    var_135 = wp::extract(var_51, var_133, var_134);
    // R[2,0], R[2,1], c22                                                                    <L 437>
    var_138 = wp::extract(var_51, var_136, var_137);
    var_141 = wp::extract(var_51, var_139, var_140);
    var_142 = wp::mat_t<3, 3, wp::float32>(var_126, var_129, var_115, var_132, var_135, var_119, var_138, var_141, var_123);
    // out_rotations[tid] = R                                                                 <L 441>
    wp::array_store(var_out_rotations, var_0, var_142);
}



template <bool wp_linear_contiguous>
static void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e wp_contiguous_args;
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float32>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float32>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float32>* var_1;
    wp::mat_t<3, 3, wp::float32> var_2;
    wp::mat_t<3, 3, wp::float32> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float32 var_6;
    wp::float32 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float32 var_10;
    wp::float32 var_11;
    wp::float32 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float32 var_15;
    wp::float32 var_16;
    wp::float32 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float32 var_20;
    wp::float32 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float32 var_24;
    wp::float32 var_25;
    wp::float32 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float32 var_29;
    wp::float32 var_30;
    wp::float32 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float32 var_34;
    wp::float32 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float32 var_38;
    wp::float32 var_39;
    wp::float32 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float32 var_43;
    wp::float32 var_44;
    wp::float32 var_45;
    wp::float32 var_46;
    wp::float32 var_47;
    const wp::float32 var_48 = 1.0;
    wp::float32 var_49;
    wp::float32 var_50;
    wp::mat_t<3, 3, wp::float32> var_51;
    wp::int32 var_52;
    wp::int32 var_53;
    wp::mat_t<3, 3, wp::float32> var_54;
    wp::mat_t<3, 3, wp::float32> var_55;
    const wp::float32 var_56 = 3.0;
    wp::float32 var_57;
    const wp::int32 var_58 = 0;
    const wp::int32 var_59 = 0;
    wp::float32 var_60;
    wp::float32 var_61;
    const wp::int32 var_62 = 0;
    const wp::int32 var_63 = 1;
    wp::float32 var_64;
    wp::float32 var_65;
    const wp::int32 var_66 = 0;
    const wp::int32 var_67 = 2;
    wp::float32 var_68;
    wp::float32 var_69;
    const wp::int32 var_70 = 1;
    const wp::int32 var_71 = 0;
    wp::float32 var_72;
    wp::float32 var_73;
    const wp::float32 var_74 = 3.0;
    wp::float32 var_75;
    const wp::int32 var_76 = 1;
    const wp::int32 var_77 = 1;
    wp::float32 var_78;
    wp::float32 var_79;
    const wp::int32 var_80 = 1;
    const wp::int32 var_81 = 2;
    wp::float32 var_82;
    wp::float32 var_83;
    const wp::int32 var_84 = 2;
    const wp::int32 var_85 = 0;
    wp::float32 var_86;
    wp::float32 var_87;
    const wp::int32 var_88 = 2;
    const wp::int32 var_89 = 1;
    wp::float32 var_90;
    wp::float32 var_91;
    const wp::float32 var_92 = 3.0;
    wp::float32 var_93;
    const wp::int32 var_94 = 2;
    const wp::int32 var_95 = 2;
    wp::float32 var_96;
    wp::float32 var_97;
    wp::mat_t<3, 3, wp::float32> var_98;
    wp::mat_t<3, 3, wp::float32> var_99;
    const wp::float32 var_100 = 0.5;
    wp::float32 var_101;
    wp::mat_t<3, 3, wp::float32> var_102;
    wp::float32 var_103;
    const wp::float32 var_104 = 0.0;
    wp::float32 var_105;
    bool var_106;
    const wp::float32 var_107 = -1.0;
    wp::float32 var_108;
    const wp::float32 var_109 = 1.0;
    wp::float32 var_110;
    wp::float32 var_111;
    const wp::int32 var_112 = 0;
    const wp::int32 var_113 = 2;
    wp::float32 var_114;
    wp::float32 var_115;
    const wp::int32 var_116 = 1;
    const wp::int32 var_117 = 2;
    wp::float32 var_118;
    wp::float32 var_119;
    const wp::int32 var_120 = 2;
    const wp::int32 var_121 = 2;
    wp::float32 var_122;
    wp::float32 var_123;
    const wp::int32 var_124 = 0;
    const wp::int32 var_125 = 0;
    wp::float32 var_126;
    const wp::int32 var_127 = 0;
    const wp::int32 var_128 = 1;
    wp::float32 var_129;
    const wp::int32 var_130 = 1;
    const wp::int32 var_131 = 0;
    wp::float32 var_132;
    const wp::int32 var_133 = 1;
    const wp::int32 var_134 = 1;
    wp::float32 var_135;
    const wp::int32 var_136 = 2;
    const wp::int32 var_137 = 0;
    wp::float32 var_138;
    const wp::int32 var_139 = 2;
    const wp::int32 var_140 = 1;
    wp::float32 var_141;
    wp::mat_t<3, 3, wp::float32> var_142;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::mat_t<3, 3, wp::float32> adj_1 = {};
    wp::mat_t<3, 3, wp::float32> adj_2 = {};
    wp::mat_t<3, 3, wp::float32> adj_3 = {};
    wp::int32 adj_4 = {};
    wp::int32 adj_5 = {};
    wp::float32 adj_6 = {};
    wp::float32 adj_7 = {};
    wp::int32 adj_8 = {};
    wp::int32 adj_9 = {};
    wp::float32 adj_10 = {};
    wp::float32 adj_11 = {};
    wp::float32 adj_12 = {};
    wp::int32 adj_13 = {};
    wp::int32 adj_14 = {};
    wp::float32 adj_15 = {};
    wp::float32 adj_16 = {};
    wp::float32 adj_17 = {};
    wp::int32 adj_18 = {};
    wp::int32 adj_19 = {};
    wp::float32 adj_20 = {};
    wp::float32 adj_21 = {};
    wp::int32 adj_22 = {};
    wp::int32 adj_23 = {};
    wp::float32 adj_24 = {};
    wp::float32 adj_25 = {};
    wp::float32 adj_26 = {};
    wp::int32 adj_27 = {};
    wp::int32 adj_28 = {};
    wp::float32 adj_29 = {};
    wp::float32 adj_30 = {};
    wp::float32 adj_31 = {};
    wp::int32 adj_32 = {};
    wp::int32 adj_33 = {};
    wp::float32 adj_34 = {};
    wp::float32 adj_35 = {};
    wp::int32 adj_36 = {};
    wp::int32 adj_37 = {};
    wp::float32 adj_38 = {};
    wp::float32 adj_39 = {};
    wp::float32 adj_40 = {};
    wp::int32 adj_41 = {};
    wp::int32 adj_42 = {};
    wp::float32 adj_43 = {};
    wp::float32 adj_44 = {};
    wp::float32 adj_45 = {};
    wp::float32 adj_46 = {};
    wp::float32 adj_47 = {};
    wp::float32 adj_48 = {};
    wp::float32 adj_49 = {};
    wp::float32 adj_50 = {};
    wp::mat_t<3, 3, wp::float32> adj_51 = {};
    wp::int32 adj_52 = {};
    wp::int32 adj_53 = {};
    wp::mat_t<3, 3, wp::float32> adj_54 = {};
    wp::mat_t<3, 3, wp::float32> adj_55 = {};
    wp::float32 adj_56 = {};
    wp::float32 adj_57 = {};
    wp::int32 adj_58 = {};
    wp::int32 adj_59 = {};
    wp::float32 adj_60 = {};
    wp::float32 adj_61 = {};
    wp::int32 adj_62 = {};
    wp::int32 adj_63 = {};
    wp::float32 adj_64 = {};
    wp::float32 adj_65 = {};
    wp::int32 adj_66 = {};
    wp::int32 adj_67 = {};
    wp::float32 adj_68 = {};
    wp::float32 adj_69 = {};
    wp::int32 adj_70 = {};
    wp::int32 adj_71 = {};
    wp::float32 adj_72 = {};
    wp::float32 adj_73 = {};
    wp::float32 adj_74 = {};
    wp::float32 adj_75 = {};
    wp::int32 adj_76 = {};
    wp::int32 adj_77 = {};
    wp::float32 adj_78 = {};
    wp::float32 adj_79 = {};
    wp::int32 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::float32 adj_82 = {};
    wp::float32 adj_83 = {};
    wp::int32 adj_84 = {};
    wp::int32 adj_85 = {};
    wp::float32 adj_86 = {};
    wp::float32 adj_87 = {};
    wp::int32 adj_88 = {};
    wp::int32 adj_89 = {};
    wp::float32 adj_90 = {};
    wp::float32 adj_91 = {};
    wp::float32 adj_92 = {};
    wp::float32 adj_93 = {};
    wp::int32 adj_94 = {};
    wp::int32 adj_95 = {};
    wp::float32 adj_96 = {};
    wp::float32 adj_97 = {};
    wp::mat_t<3, 3, wp::float32> adj_98 = {};
    wp::mat_t<3, 3, wp::float32> adj_99 = {};
    wp::float32 adj_100 = {};
    wp::float32 adj_101 = {};
    wp::mat_t<3, 3, wp::float32> adj_102 = {};
    wp::float32 adj_103 = {};
    wp::float32 adj_104 = {};
    wp::float32 adj_105 = {};
    bool adj_106 = {};
    wp::float32 adj_107 = {};
    wp::float32 adj_108 = {};
    wp::float32 adj_109 = {};
    wp::float32 adj_110 = {};
    wp::float32 adj_111 = {};
    wp::int32 adj_112 = {};
    wp::int32 adj_113 = {};
    wp::float32 adj_114 = {};
    wp::float32 adj_115 = {};
    wp::int32 adj_116 = {};
    wp::int32 adj_117 = {};
    wp::float32 adj_118 = {};
    wp::float32 adj_119 = {};
    wp::int32 adj_120 = {};
    wp::int32 adj_121 = {};
    wp::float32 adj_122 = {};
    wp::float32 adj_123 = {};
    wp::int32 adj_124 = {};
    wp::int32 adj_125 = {};
    wp::float32 adj_126 = {};
    wp::int32 adj_127 = {};
    wp::int32 adj_128 = {};
    wp::float32 adj_129 = {};
    wp::int32 adj_130 = {};
    wp::int32 adj_131 = {};
    wp::float32 adj_132 = {};
    wp::int32 adj_133 = {};
    wp::int32 adj_134 = {};
    wp::float32 adj_135 = {};
    wp::int32 adj_136 = {};
    wp::int32 adj_137 = {};
    wp::float32 adj_138 = {};
    wp::int32 adj_139 = {};
    wp::int32 adj_140 = {};
    wp::float32 adj_141 = {};
    wp::mat_t<3, 3, wp::float32> adj_142 = {};
    //---------
    // forward
    // def compute_rotations_newton_schulz(                                                   <L 374>
    // tid = wp.tid()                                                                         <L 383>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 385>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 389>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 390>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 391>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // max_sum = wp.max(row0_sum, wp.max(row1_sum, row2_sum))                                 <L 392>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    // scale = dtype_scalar(1.0) / max_sum  # Safe, no sqrt needed                            <L 394>
    var_49 = wp::float32(var_48);
    var_50 = wp::div(var_49, var_47);
    // R = H * scale                                                                          <L 396>
    var_51 = wp::mul(var_2, var_50);
    // for _ in range(30):                                                                    <L 402>
    var_52 = 0;
    // det = wp.determinant(R)                                                                <L 418>
    var_103 = wp::determinant(var_51);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 424>
    var_105 = wp::float32(var_104);
    var_106 = (var_103 < var_105);
    var_108 = wp::float32(var_107);
    var_110 = wp::float32(var_109);
    var_111 = wp::where(var_106, var_108, var_110);
    // c02 = R[0, 2] * sign_factor                                                            <L 428>
    var_114 = wp::extract(var_51, var_112, var_113);
    var_115 = wp::mul(var_114, var_111);
    // c12 = R[1, 2] * sign_factor                                                            <L 429>
    var_118 = wp::extract(var_51, var_116, var_117);
    var_119 = wp::mul(var_118, var_111);
    // c22 = R[2, 2] * sign_factor                                                            <L 430>
    var_122 = wp::extract(var_51, var_120, var_121);
    var_123 = wp::mul(var_122, var_111);
    // R = dtype_mat(                                                                         <L 434>
    // R[0,0], R[0,1], c02,                                                                   <L 435>
    var_126 = wp::extract(var_51, var_124, var_125);
    var_129 = wp::extract(var_51, var_127, var_128);
    // R[1,0], R[1,1], c12,                                                                   <L 436>
    var_132 = wp::extract(var_51, var_130, var_131);
    var_135 = wp::extract(var_51, var_133, var_134);
    // R[2,0], R[2,1], c22                                                                    <L 437>
    var_138 = wp::extract(var_51, var_136, var_137);
    var_141 = wp::extract(var_51, var_139, var_140);
    var_142 = wp::mat_t<3, 3, wp::float32>(var_126, var_129, var_115, var_132, var_135, var_119, var_138, var_141, var_123);
    // out_rotations[tid] = R                                                                 <L 441>
    // wp::array_store(var_out_rotations, var_0, var_142);
    //---------
    // reverse
    wp::adj_array_store(var_out_rotations, var_0, var_142, adj_out_rotations, adj_0, adj_142);
    // adj: out_rotations[tid] = R                                                            <L 441>
    wp::adj_mat_t(var_126, var_129, var_115, var_132, var_135, var_119, var_138, var_141, var_123, adj_126, adj_129, adj_115, adj_132, adj_135, adj_119, adj_138, adj_141, adj_123, adj_142);
    wp::adj_extract(var_51, var_139, var_140, adj_51, adj_139, adj_140, adj_141);
    wp::adj_extract(var_51, var_136, var_137, adj_51, adj_136, adj_137, adj_138);
    // adj: R[2,0], R[2,1], c22                                                               <L 437>
    wp::adj_extract(var_51, var_133, var_134, adj_51, adj_133, adj_134, adj_135);
    wp::adj_extract(var_51, var_130, var_131, adj_51, adj_130, adj_131, adj_132);
    // adj: R[1,0], R[1,1], c12,                                                              <L 436>
    wp::adj_extract(var_51, var_127, var_128, adj_51, adj_127, adj_128, adj_129);
    wp::adj_extract(var_51, var_124, var_125, adj_51, adj_124, adj_125, adj_126);
    // adj: R[0,0], R[0,1], c02,                                                              <L 435>
    // adj: R = dtype_mat(                                                                    <L 434>
    wp::adj_mul(var_122, var_111, adj_122, adj_111, adj_123);
    wp::adj_extract(var_51, var_120, var_121, adj_51, adj_120, adj_121, adj_122);
    // adj: c22 = R[2, 2] * sign_factor                                                       <L 430>
    wp::adj_mul(var_118, var_111, adj_118, adj_111, adj_119);
    wp::adj_extract(var_51, var_116, var_117, adj_51, adj_116, adj_117, adj_118);
    // adj: c12 = R[1, 2] * sign_factor                                                       <L 429>
    wp::adj_mul(var_114, var_111, adj_114, adj_111, adj_115);
    wp::adj_extract(var_51, var_112, var_113, adj_51, adj_112, adj_113, adj_114);
    // adj: c02 = R[0, 2] * sign_factor                                                       <L 428>
    wp::adj_where(var_106, var_108, var_110, adj_106, adj_108, adj_110, adj_111);
    wp::adj_float32(var_109, adj_109, adj_110);
    wp::adj_float32(var_107, adj_107, adj_108);
    wp::adj_float32(var_104, adj_104, adj_105);
    // adj: sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))  <L 424>
    wp::adj_determinant(var_51, adj_51, adj_103);
    // adj: det = wp.determinant(R)                                                           <L 418>
    var_52 = 29;
    start_for_0:;
    	if (var_52 < 0) goto end_for_0;
    	var_53 = var_52;
    	var_52 -= 1;
    	adj_54 = {};
    	adj_55 = {};
    	adj_56 = {};
    	adj_57 = {};
    	adj_58 = {};
    	adj_59 = {};
    	adj_60 = {};
    	adj_61 = {};
    	adj_62 = {};
    	adj_63 = {};
    	adj_64 = {};
    	adj_65 = {};
    	adj_66 = {};
    	adj_67 = {};
    	adj_68 = {};
    	adj_69 = {};
    	adj_70 = {};
    	adj_71 = {};
    	adj_72 = {};
    	adj_73 = {};
    	adj_74 = {};
    	adj_75 = {};
    	adj_76 = {};
    	adj_77 = {};
    	adj_78 = {};
    	adj_79 = {};
    	adj_80 = {};
    	adj_81 = {};
    	adj_82 = {};
    	adj_83 = {};
    	adj_84 = {};
    	adj_85 = {};
    	adj_86 = {};
    	adj_87 = {};
    	adj_88 = {};
    	adj_89 = {};
    	adj_90 = {};
    	adj_91 = {};
    	adj_92 = {};
    	adj_93 = {};
    	adj_94 = {};
    	adj_95 = {};
    	adj_96 = {};
    	adj_97 = {};
    	adj_98 = {};
    	adj_99 = {};
    	adj_100 = {};
    	adj_101 = {};
    	adj_102 = {};
        // RT_R = wp.transpose(R) * R                                                         <L 403>
        var_54 = wp::transpose(var_51);
        var_55 = wp::mul(var_54, var_51);
        // term = dtype_mat(                                                                  <L 407>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 408>
        var_57 = wp::float32(var_56);
        var_60 = wp::extract(var_55, var_58, var_59);
        var_61 = wp::sub(var_57, var_60);
        var_64 = wp::extract(var_55, var_62, var_63);
        var_65 = wp::neg(var_64);
        var_68 = wp::extract(var_55, var_66, var_67);
        var_69 = wp::neg(var_68);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 409>
        var_72 = wp::extract(var_55, var_70, var_71);
        var_73 = wp::neg(var_72);
        var_75 = wp::float32(var_74);
        var_78 = wp::extract(var_55, var_76, var_77);
        var_79 = wp::sub(var_75, var_78);
        var_82 = wp::extract(var_55, var_80, var_81);
        var_83 = wp::neg(var_82);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2]                           <L 410>
        var_86 = wp::extract(var_55, var_84, var_85);
        var_87 = wp::neg(var_86);
        var_90 = wp::extract(var_55, var_88, var_89);
        var_91 = wp::neg(var_90);
        var_93 = wp::float32(var_92);
        var_96 = wp::extract(var_55, var_94, var_95);
        var_97 = wp::sub(var_93, var_96);
        var_98 = wp::mat_t<3, 3, wp::float32>(var_61, var_65, var_69, var_73, var_79, var_83, var_87, var_91, var_97);
        // R = R * term * dtype_scalar(0.5)                                                   <L 415>
        var_99 = wp::mul(var_51, var_98);
        var_101 = wp::float32(var_100);
        var_102 = wp::mul(var_99, var_101);
        wp::assign(var_51, var_102);
        wp::adj_assign(var_51, var_102, adj_51, adj_102);
        wp::adj_mul(var_99, var_101, adj_99, adj_101, adj_102);
        wp::adj_float32(var_100, adj_100, adj_101);
        wp::adj_mul(var_51, var_98, adj_51, adj_98, adj_99);
        // adj: R = R * term * dtype_scalar(0.5)                                              <L 415>
        wp::adj_mat_t(var_61, var_65, var_69, var_73, var_79, var_83, var_87, var_91, var_97, adj_61, adj_65, adj_69, adj_73, adj_79, adj_83, adj_87, adj_91, adj_97, adj_98);
        wp::adj_sub(var_93, var_96, adj_93, adj_96, adj_97);
        wp::adj_extract(var_55, var_94, var_95, adj_55, adj_94, adj_95, adj_96);
        wp::adj_float32(var_92, adj_92, adj_93);
        wp::adj_neg(var_90, adj_90, adj_91);
        wp::adj_extract(var_55, var_88, var_89, adj_55, adj_88, adj_89, adj_90);
        wp::adj_neg(var_86, adj_86, adj_87);
        wp::adj_extract(var_55, var_84, var_85, adj_55, adj_84, adj_85, adj_86);
        // adj: -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2]                      <L 410>
        wp::adj_neg(var_82, adj_82, adj_83);
        wp::adj_extract(var_55, var_80, var_81, adj_55, adj_80, adj_81, adj_82);
        wp::adj_sub(var_75, var_78, adj_75, adj_78, adj_79);
        wp::adj_extract(var_55, var_76, var_77, adj_55, adj_76, adj_77, adj_78);
        wp::adj_float32(var_74, adj_74, adj_75);
        wp::adj_neg(var_72, adj_72, adj_73);
        wp::adj_extract(var_55, var_70, var_71, adj_55, adj_70, adj_71, adj_72);
        // adj: -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                     <L 409>
        wp::adj_neg(var_68, adj_68, adj_69);
        wp::adj_extract(var_55, var_66, var_67, adj_55, adj_66, adj_67, adj_68);
        wp::adj_neg(var_64, adj_64, adj_65);
        wp::adj_extract(var_55, var_62, var_63, adj_55, adj_62, adj_63, adj_64);
        wp::adj_sub(var_57, var_60, adj_57, adj_60, adj_61);
        wp::adj_extract(var_55, var_58, var_59, adj_55, adj_58, adj_59, adj_60);
        wp::adj_float32(var_56, adj_56, adj_57);
        // adj: dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                     <L 408>
        // adj: term = dtype_mat(                                                             <L 407>
        wp::adj_mul(var_54, var_51, adj_54, adj_51, adj_55);
        wp::adj_transpose(var_51, adj_51, adj_54);
        // adj: RT_R = wp.transpose(R) * R                                                    <L 403>
    	goto start_for_0;
    end_for_0:;
    // adj: for _ in range(30):                                                               <L 402>
    wp::adj_mul(var_2, var_50, adj_2, adj_50, adj_51);
    // adj: R = H * scale                                                                     <L 396>
    wp::adj_div(var_49, var_47, var_50, adj_49, adj_47, adj_50);
    wp::adj_float32(var_48, adj_48, adj_49);
    // adj: scale = dtype_scalar(1.0) / max_sum  # Safe, no sqrt needed                       <L 394>
    wp::adj_max(var_17, var_46, adj_17, adj_46, adj_47);
    wp::adj_max(var_31, var_45, adj_31, adj_45, adj_46);
    // adj: max_sum = wp.max(row0_sum, wp.max(row1_sum, row2_sum))                            <L 392>
    wp::adj_add(var_40, var_44, adj_40, adj_44, adj_45);
    wp::adj_abs(var_43, adj_43, adj_44);
    wp::adj_extract(var_2, var_41, var_42, adj_2, adj_41, adj_42, adj_43);
    wp::adj_add(var_35, var_39, adj_35, adj_39, adj_40);
    wp::adj_abs(var_38, adj_38, adj_39);
    wp::adj_extract(var_2, var_36, var_37, adj_2, adj_36, adj_37, adj_38);
    wp::adj_abs(var_34, adj_34, adj_35);
    wp::adj_extract(var_2, var_32, var_33, adj_2, adj_32, adj_33, adj_34);
    // adj: row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                    <L 391>
    wp::adj_add(var_26, var_30, adj_26, adj_30, adj_31);
    wp::adj_abs(var_29, adj_29, adj_30);
    wp::adj_extract(var_2, var_27, var_28, adj_2, adj_27, adj_28, adj_29);
    wp::adj_add(var_21, var_25, adj_21, adj_25, adj_26);
    wp::adj_abs(var_24, adj_24, adj_25);
    wp::adj_extract(var_2, var_22, var_23, adj_2, adj_22, adj_23, adj_24);
    wp::adj_abs(var_20, adj_20, adj_21);
    wp::adj_extract(var_2, var_18, var_19, adj_2, adj_18, adj_19, adj_20);
    // adj: row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                    <L 390>
    wp::adj_add(var_12, var_16, adj_12, adj_16, adj_17);
    wp::adj_abs(var_15, adj_15, adj_16);
    wp::adj_extract(var_2, var_13, var_14, adj_2, adj_13, adj_14, adj_15);
    wp::adj_add(var_7, var_11, adj_7, adj_11, adj_12);
    wp::adj_abs(var_10, adj_10, adj_11);
    wp::adj_extract(var_2, var_8, var_9, adj_2, adj_8, adj_9, adj_10);
    wp::adj_abs(var_6, adj_6, adj_7);
    wp::adj_extract(var_2, var_4, var_5, adj_2, adj_4, adj_5, adj_6);
    // adj: row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                    <L 389>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_cov_matrices, var_0, adj_cov_matrices, adj_0, adj_1);
    // adj: H = cov_matrices[tid]                                                             <L 385>
    // adj: tid = wp.tid()                                                                    <L 383>
    // adj: def compute_rotations_newton_schulz(                                              <L 374>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_args)
{
    _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float32>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e *_wp_adj_args)
{
    _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_b2a0ef5e_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 {
    wp::array_t<wp::vec_t<3, wp::float16>> flat_a;
    wp::array_t<wp::vec_t<3, wp::float16>> flat_b;
    wp::array_t<wp::int32> offsets;
    wp::array_t<wp::int32> counts;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> cov_matrices;
};


template <bool wp_linear_contiguous>
static void _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.flat_a.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_args.flat_b.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_args.offsets.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.counts.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float16>> var_flat_a = _wp_args->flat_a;
    wp::array_t<wp::vec_t<3, wp::float16>> var_flat_b = _wp_args->flat_b;
    wp::array_t<wp::int32> var_offsets = _wp_args->offsets;
    wp::array_t<wp::int32> var_counts = _wp_args->counts;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_cov_matrices = _wp_args->cov_matrices;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::int32* var_1;
    wp::int32 var_2;
    wp::int32 var_3;
    wp::int32* var_4;
    wp::int32 var_5;
    wp::int32 var_6;
    const wp::int32 var_7 = 0;
    bool var_8;
    const wp::float32 var_9 = 0.0;
    wp::float16 var_10;
    const wp::float32 var_11 = 0.0;
    wp::float16 var_12;
    const wp::float32 var_13 = 0.0;
    wp::float16 var_14;
    const wp::float32 var_15 = 0.0;
    wp::float16 var_16;
    const wp::float32 var_17 = 0.0;
    wp::float16 var_18;
    const wp::float32 var_19 = 0.0;
    wp::float16 var_20;
    const wp::float32 var_21 = 0.0;
    wp::float16 var_22;
    const wp::float32 var_23 = 0.0;
    wp::float16 var_24;
    const wp::float32 var_25 = 0.0;
    wp::float16 var_26;
    wp::mat_t<3, 3, wp::float16> var_27;
    const wp::float32 var_28 = 0.0;
    wp::float16 var_29;
    const wp::float32 var_30 = 0.0;
    wp::float16 var_31;
    const wp::float32 var_32 = 0.0;
    wp::float16 var_33;
    const wp::float32 var_34 = 0.0;
    wp::float16 var_35;
    const wp::float32 var_36 = 0.0;
    wp::float16 var_37;
    const wp::float32 var_38 = 0.0;
    wp::float16 var_39;
    const wp::float32 var_40 = 0.0;
    wp::float16 var_41;
    const wp::float32 var_42 = 0.0;
    wp::float16 var_43;
    const wp::float32 var_44 = 0.0;
    wp::float16 var_45;
    wp::range_t var_46;
    wp::int32 var_47;
    wp::int32 var_48;
    wp::vec_t<3, wp::float16>* var_49;
    wp::vec_t<3, wp::float16> var_50;
    wp::vec_t<3, wp::float16> var_51;
    wp::vec_t<3, wp::float16>* var_52;
    wp::vec_t<3, wp::float16> var_53;
    wp::vec_t<3, wp::float16> var_54;
    const wp::int32 var_55 = 0;
    wp::float16 var_56;
    const wp::int32 var_57 = 0;
    wp::float16 var_58;
    wp::float16 var_59;
    wp::float16 var_60;
    const wp::int32 var_61 = 0;
    wp::float16 var_62;
    const wp::int32 var_63 = 1;
    wp::float16 var_64;
    wp::float16 var_65;
    wp::float16 var_66;
    const wp::int32 var_67 = 0;
    wp::float16 var_68;
    const wp::int32 var_69 = 2;
    wp::float16 var_70;
    wp::float16 var_71;
    wp::float16 var_72;
    const wp::int32 var_73 = 1;
    wp::float16 var_74;
    const wp::int32 var_75 = 0;
    wp::float16 var_76;
    wp::float16 var_77;
    wp::float16 var_78;
    const wp::int32 var_79 = 1;
    wp::float16 var_80;
    const wp::int32 var_81 = 1;
    wp::float16 var_82;
    wp::float16 var_83;
    wp::float16 var_84;
    const wp::int32 var_85 = 1;
    wp::float16 var_86;
    const wp::int32 var_87 = 2;
    wp::float16 var_88;
    wp::float16 var_89;
    wp::float16 var_90;
    const wp::int32 var_91 = 2;
    wp::float16 var_92;
    const wp::int32 var_93 = 0;
    wp::float16 var_94;
    wp::float16 var_95;
    wp::float16 var_96;
    const wp::int32 var_97 = 2;
    wp::float16 var_98;
    const wp::int32 var_99 = 1;
    wp::float16 var_100;
    wp::float16 var_101;
    wp::float16 var_102;
    const wp::int32 var_103 = 2;
    wp::float16 var_104;
    const wp::int32 var_105 = 2;
    wp::float16 var_106;
    wp::float16 var_107;
    wp::float16 var_108;
    const wp::int32 var_109 = 2;
    bool var_110;
    wp::vec_t<3, wp::float16>* var_111;
    wp::vec_t<3, wp::float16> var_112;
    wp::vec_t<3, wp::float16> var_113;
    const wp::int32 var_114 = 1;
    wp::int32 var_115;
    wp::vec_t<3, wp::float16>* var_116;
    wp::vec_t<3, wp::float16> var_117;
    wp::vec_t<3, wp::float16> var_118;
    wp::vec_t<3, wp::float16>* var_119;
    wp::vec_t<3, wp::float16> var_120;
    wp::vec_t<3, wp::float16> var_121;
    const wp::int32 var_122 = 1;
    wp::int32 var_123;
    wp::vec_t<3, wp::float16>* var_124;
    wp::vec_t<3, wp::float16> var_125;
    wp::vec_t<3, wp::float16> var_126;
    wp::vec_t<3, wp::float16> var_127;
    wp::vec_t<3, wp::float16> var_128;
    wp::float16 var_129;
    wp::float16 var_130;
    bool var_131;
    const wp::float32 var_132 = 1e-09;
    wp::float16 var_133;
    bool var_134;
    const wp::float32 var_135 = 1e-09;
    wp::float16 var_136;
    bool var_137;
    wp::float16 var_138;
    const wp::float32 var_139 = 1e-08;
    wp::float16 var_140;
    wp::float16 var_141;
    wp::float16 var_142;
    wp::vec_t<3, wp::float16> var_143;
    wp::float16 var_144;
    const wp::float32 var_145 = 1e-08;
    wp::float16 var_146;
    wp::float16 var_147;
    wp::float16 var_148;
    wp::vec_t<3, wp::float16> var_149;
    const wp::int32 var_150 = 0;
    wp::float16 var_151;
    const wp::int32 var_152 = 0;
    wp::float16 var_153;
    wp::float16 var_154;
    wp::float16 var_155;
    const wp::int32 var_156 = 0;
    wp::float16 var_157;
    const wp::int32 var_158 = 1;
    wp::float16 var_159;
    wp::float16 var_160;
    wp::float16 var_161;
    const wp::int32 var_162 = 0;
    wp::float16 var_163;
    const wp::int32 var_164 = 2;
    wp::float16 var_165;
    wp::float16 var_166;
    wp::float16 var_167;
    const wp::int32 var_168 = 1;
    wp::float16 var_169;
    const wp::int32 var_170 = 0;
    wp::float16 var_171;
    wp::float16 var_172;
    wp::float16 var_173;
    const wp::int32 var_174 = 1;
    wp::float16 var_175;
    const wp::int32 var_176 = 1;
    wp::float16 var_177;
    wp::float16 var_178;
    wp::float16 var_179;
    const wp::int32 var_180 = 1;
    wp::float16 var_181;
    const wp::int32 var_182 = 2;
    wp::float16 var_183;
    wp::float16 var_184;
    wp::float16 var_185;
    const wp::int32 var_186 = 2;
    wp::float16 var_187;
    const wp::int32 var_188 = 0;
    wp::float16 var_189;
    wp::float16 var_190;
    wp::float16 var_191;
    const wp::int32 var_192 = 2;
    wp::float16 var_193;
    const wp::int32 var_194 = 1;
    wp::float16 var_195;
    wp::float16 var_196;
    wp::float16 var_197;
    const wp::int32 var_198 = 2;
    wp::float16 var_199;
    const wp::int32 var_200 = 2;
    wp::float16 var_201;
    wp::float16 var_202;
    wp::float16 var_203;
    wp::float16 var_204;
    wp::float16 var_205;
    wp::float16 var_206;
    wp::float16 var_207;
    wp::float16 var_208;
    wp::float16 var_209;
    wp::float16 var_210;
    wp::float16 var_211;
    wp::float16 var_212;
    wp::float16 var_213;
    wp::float16 var_214;
    wp::float16 var_215;
    wp::float16 var_216;
    wp::float16 var_217;
    wp::float16 var_218;
    wp::float16 var_219;
    wp::float16 var_220;
    wp::float16 var_221;
    wp::mat_t<3, 3, wp::float16> var_222;
    //---------
    // forward
    // def compute_covariance_matrices(                                                       <L 33>
    // tid = wp.tid()                                                                         <L 45>
    var_0 = builtin_tid1d();
    // start_idx = offsets[tid]                                                               <L 47>
    var_1 = wp::address(var_offsets, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // count = counts[tid]                                                                    <L 48>
    var_4 = wp::address(var_counts, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // if count == 0:                                                                         <L 50>
    var_8 = (var_5 == var_7);
    if (var_8) {
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 53>
        var_10 = wp::float16(var_9);
        var_12 = wp::float16(var_11);
        var_14 = wp::float16(var_13);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 54>
        var_16 = wp::float16(var_15);
        var_18 = wp::float16(var_17);
        var_20 = wp::float16(var_19);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0)                            <L 55>
        var_22 = wp::float16(var_21);
        var_24 = wp::float16(var_23);
        var_26 = wp::float16(var_25);
        var_27 = wp::mat_t<3, 3, wp::float16>(var_10, var_12, var_14, var_16, var_18, var_20, var_22, var_24, var_26);
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        wp::array_store(var_cov_matrices, var_0, var_27);
        // return                                                                             <L 58>
        return;
    }
    // c00 = dtype_scalar(0.0)                                                                <L 62>
    var_29 = wp::float16(var_28);
    // c01 = dtype_scalar(0.0)                                                                <L 63>
    var_31 = wp::float16(var_30);
    // c02 = dtype_scalar(0.0)                                                                <L 64>
    var_33 = wp::float16(var_32);
    // c10 = dtype_scalar(0.0)                                                                <L 65>
    var_35 = wp::float16(var_34);
    // c11 = dtype_scalar(0.0)                                                                <L 66>
    var_37 = wp::float16(var_36);
    // c12 = dtype_scalar(0.0)                                                                <L 67>
    var_39 = wp::float16(var_38);
    // c20 = dtype_scalar(0.0)                                                                <L 68>
    var_41 = wp::float16(var_40);
    // c21 = dtype_scalar(0.0)                                                                <L 69>
    var_43 = wp::float16(var_42);
    // c22 = dtype_scalar(0.0)                                                                <L 70>
    var_45 = wp::float16(var_44);
    // for i in range(count):                                                                 <L 72>
    var_46 = wp::range(var_5);
    start_for_1:;
        if (iter_cmp(var_46) == 0) goto end_for_1;
        var_47 = wp::iter_next(var_46);
        // idx = start_idx + i                                                                <L 73>
        var_48 = wp::add(var_2, var_47);
        // vec_a = flat_a[idx]                                                                <L 74>
        var_49 = wp::address(var_flat_a, var_48);
        var_51 = wp::load(var_49);
        var_50 = wp::copy(var_51);
        // vec_b = flat_b[idx]                                                                <L 75>
        var_52 = wp::address(var_flat_b, var_48);
        var_54 = wp::load(var_52);
        var_53 = wp::copy(var_54);
        // c00 += vec_a[0] * vec_b[0]                                                         <L 78>
        var_56 = wp::extract(var_50, var_55);
        var_58 = wp::extract(var_53, var_57);
        var_59 = wp::mul(var_56, var_58);
        var_60 = wp::add(var_29, var_59);
        // c01 += vec_a[0] * vec_b[1]                                                         <L 79>
        var_62 = wp::extract(var_50, var_61);
        var_64 = wp::extract(var_53, var_63);
        var_65 = wp::mul(var_62, var_64);
        var_66 = wp::add(var_31, var_65);
        // c02 += vec_a[0] * vec_b[2]                                                         <L 80>
        var_68 = wp::extract(var_50, var_67);
        var_70 = wp::extract(var_53, var_69);
        var_71 = wp::mul(var_68, var_70);
        var_72 = wp::add(var_33, var_71);
        // c10 += vec_a[1] * vec_b[0]                                                         <L 82>
        var_74 = wp::extract(var_50, var_73);
        var_76 = wp::extract(var_53, var_75);
        var_77 = wp::mul(var_74, var_76);
        var_78 = wp::add(var_35, var_77);
        // c11 += vec_a[1] * vec_b[1]                                                         <L 83>
        var_80 = wp::extract(var_50, var_79);
        var_82 = wp::extract(var_53, var_81);
        var_83 = wp::mul(var_80, var_82);
        var_84 = wp::add(var_37, var_83);
        // c12 += vec_a[1] * vec_b[2]                                                         <L 84>
        var_86 = wp::extract(var_50, var_85);
        var_88 = wp::extract(var_53, var_87);
        var_89 = wp::mul(var_86, var_88);
        var_90 = wp::add(var_39, var_89);
        // c20 += vec_a[2] * vec_b[0]                                                         <L 86>
        var_92 = wp::extract(var_50, var_91);
        var_94 = wp::extract(var_53, var_93);
        var_95 = wp::mul(var_92, var_94);
        var_96 = wp::add(var_41, var_95);
        // c21 += vec_a[2] * vec_b[1]                                                         <L 87>
        var_98 = wp::extract(var_50, var_97);
        var_100 = wp::extract(var_53, var_99);
        var_101 = wp::mul(var_98, var_100);
        var_102 = wp::add(var_43, var_101);
        // c22 += vec_a[2] * vec_b[2]                                                         <L 88>
        var_104 = wp::extract(var_50, var_103);
        var_106 = wp::extract(var_53, var_105);
        var_107 = wp::mul(var_104, var_106);
        var_108 = wp::add(var_45, var_107);
        wp::assign(var_29, var_60);
        wp::assign(var_31, var_66);
        wp::assign(var_33, var_72);
        wp::assign(var_35, var_78);
        wp::assign(var_37, var_84);
        wp::assign(var_39, var_90);
        wp::assign(var_41, var_96);
        wp::assign(var_43, var_102);
        wp::assign(var_45, var_108);
        goto start_for_1;
    end_for_1:;
    // if count >= 2:                                                                         <L 90>
    var_110 = (var_5 >= var_109);
    if (var_110) {
        // a0 = flat_a[start_idx]                                                             <L 91>
        var_111 = wp::address(var_flat_a, var_2);
        var_113 = wp::load(var_111);
        var_112 = wp::copy(var_113);
        // a1 = flat_a[start_idx + 1]                                                         <L 92>
        var_115 = wp::add(var_2, var_114);
        var_116 = wp::address(var_flat_a, var_115);
        var_118 = wp::load(var_116);
        var_117 = wp::copy(var_118);
        // b0 = flat_b[start_idx]                                                             <L 93>
        var_119 = wp::address(var_flat_b, var_2);
        var_121 = wp::load(var_119);
        var_120 = wp::copy(var_121);
        // b1 = flat_b[start_idx + 1]                                                         <L 94>
        var_123 = wp::add(var_2, var_122);
        var_124 = wp::address(var_flat_b, var_123);
        var_126 = wp::load(var_124);
        var_125 = wp::copy(var_126);
        // n_a = wp.cross(a0, a1)                                                             <L 96>
        var_127 = wp::cross(var_112, var_117);
        // n_b = wp.cross(b0, b1)                                                             <L 97>
        var_128 = wp::cross(var_120, var_125);
        // len_n_a = wp.length(n_a)                                                           <L 98>
        var_129 = wp::length(var_127);
        // len_n_b = wp.length(n_b)                                                           <L 99>
        var_130 = wp::length(var_128);
        // if len_n_a > dtype_scalar(1.0e-9) and len_n_b > dtype_scalar(1.0e-9):              <L 101>
        var_133 = wp::float16(var_132);
        var_134 = (var_129 > var_133);
        var_131 = var_134;
        if (var_131) {
            var_136 = wp::float16(var_135);
            var_137 = (var_130 > var_136);
            var_131 = var_131 && var_137;
        }
        if (var_131) {
            // v_a = n_a * (wp.length(a0) / (len_n_a + dtype_scalar(1.0e-8)))                 <L 102>
            var_138 = wp::length(var_112);
            var_140 = wp::float16(var_139);
            var_141 = wp::add(var_129, var_140);
            var_142 = wp::div(var_138, var_141);
            var_143 = wp::mul(var_127, var_142);
            // v_b = n_b * (wp.length(b0) / (len_n_b + dtype_scalar(1.0e-8)))                 <L 103>
            var_144 = wp::length(var_120);
            var_146 = wp::float16(var_145);
            var_147 = wp::add(var_130, var_146);
            var_148 = wp::div(var_144, var_147);
            var_149 = wp::mul(var_128, var_148);
            // c00 += v_a[0] * v_b[0]                                                         <L 105>
            var_151 = wp::extract(var_143, var_150);
            var_153 = wp::extract(var_149, var_152);
            var_154 = wp::mul(var_151, var_153);
            var_155 = wp::add(var_29, var_154);
            // c01 += v_a[0] * v_b[1]                                                         <L 106>
            var_157 = wp::extract(var_143, var_156);
            var_159 = wp::extract(var_149, var_158);
            var_160 = wp::mul(var_157, var_159);
            var_161 = wp::add(var_31, var_160);
            // c02 += v_a[0] * v_b[2]                                                         <L 107>
            var_163 = wp::extract(var_143, var_162);
            var_165 = wp::extract(var_149, var_164);
            var_166 = wp::mul(var_163, var_165);
            var_167 = wp::add(var_33, var_166);
            // c10 += v_a[1] * v_b[0]                                                         <L 109>
            var_169 = wp::extract(var_143, var_168);
            var_171 = wp::extract(var_149, var_170);
            var_172 = wp::mul(var_169, var_171);
            var_173 = wp::add(var_35, var_172);
            // c11 += v_a[1] * v_b[1]                                                         <L 110>
            var_175 = wp::extract(var_143, var_174);
            var_177 = wp::extract(var_149, var_176);
            var_178 = wp::mul(var_175, var_177);
            var_179 = wp::add(var_37, var_178);
            // c12 += v_a[1] * v_b[2]                                                         <L 111>
            var_181 = wp::extract(var_143, var_180);
            var_183 = wp::extract(var_149, var_182);
            var_184 = wp::mul(var_181, var_183);
            var_185 = wp::add(var_39, var_184);
            // c20 += v_a[2] * v_b[0]                                                         <L 113>
            var_187 = wp::extract(var_143, var_186);
            var_189 = wp::extract(var_149, var_188);
            var_190 = wp::mul(var_187, var_189);
            var_191 = wp::add(var_41, var_190);
            // c21 += v_a[2] * v_b[1]                                                         <L 114>
            var_193 = wp::extract(var_143, var_192);
            var_195 = wp::extract(var_149, var_194);
            var_196 = wp::mul(var_193, var_195);
            var_197 = wp::add(var_43, var_196);
            // c22 += v_a[2] * v_b[2]                                                         <L 115>
            var_199 = wp::extract(var_143, var_198);
            var_201 = wp::extract(var_149, var_200);
            var_202 = wp::mul(var_199, var_201);
            var_203 = wp::add(var_45, var_202);
        }
        var_204 = wp::where(var_131, var_155, var_29);
        var_205 = wp::where(var_131, var_161, var_31);
        var_206 = wp::where(var_131, var_167, var_33);
        var_207 = wp::where(var_131, var_173, var_35);
        var_208 = wp::where(var_131, var_179, var_37);
        var_209 = wp::where(var_131, var_185, var_39);
        var_210 = wp::where(var_131, var_191, var_41);
        var_211 = wp::where(var_131, var_197, var_43);
        var_212 = wp::where(var_131, var_203, var_45);
    }
    var_213 = wp::where(var_110, var_204, var_29);
    var_214 = wp::where(var_110, var_205, var_31);
    var_215 = wp::where(var_110, var_206, var_33);
    var_216 = wp::where(var_110, var_207, var_35);
    var_217 = wp::where(var_110, var_208, var_37);
    var_218 = wp::where(var_110, var_209, var_39);
    var_219 = wp::where(var_110, var_210, var_41);
    var_220 = wp::where(var_110, var_211, var_43);
    var_221 = wp::where(var_110, var_212, var_45);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    // c00, c01, c02,                                                                         <L 120>
    // c10, c11, c12,                                                                         <L 121>
    // c20, c21, c22                                                                          <L 122>
    var_222 = wp::mat_t<3, 3, wp::float16>(var_213, var_214, var_215, var_216, var_217, var_218, var_219, var_220, var_221);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    wp::array_store(var_cov_matrices, var_0, var_222);
}



template <bool wp_linear_contiguous>
static void _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 wp_contiguous_args;
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.flat_a.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_adj_args.flat_a.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_args.flat_b.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_adj_args.flat_b.strides[0] = sizeof(wp::vec_t<3, wp::float16>);
        wp_contiguous_args.offsets.strides[0] = sizeof(wp::int32);
        wp_contiguous_adj_args.offsets.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.counts.strides[0] = sizeof(wp::int32);
        wp_contiguous_adj_args.counts.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float16>> var_flat_a = _wp_args->flat_a;
    wp::array_t<wp::vec_t<3, wp::float16>> var_flat_b = _wp_args->flat_b;
    wp::array_t<wp::int32> var_offsets = _wp_args->offsets;
    wp::array_t<wp::int32> var_counts = _wp_args->counts;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::vec_t<3, wp::float16>> adj_flat_a = _wp_adj_args->flat_a;
    wp::array_t<wp::vec_t<3, wp::float16>> adj_flat_b = _wp_adj_args->flat_b;
    wp::array_t<wp::int32> adj_offsets = _wp_adj_args->offsets;
    wp::array_t<wp::int32> adj_counts = _wp_adj_args->counts;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::int32* var_1;
    wp::int32 var_2;
    wp::int32 var_3;
    wp::int32* var_4;
    wp::int32 var_5;
    wp::int32 var_6;
    const wp::int32 var_7 = 0;
    bool var_8;
    const wp::float32 var_9 = 0.0;
    wp::float16 var_10;
    const wp::float32 var_11 = 0.0;
    wp::float16 var_12;
    const wp::float32 var_13 = 0.0;
    wp::float16 var_14;
    const wp::float32 var_15 = 0.0;
    wp::float16 var_16;
    const wp::float32 var_17 = 0.0;
    wp::float16 var_18;
    const wp::float32 var_19 = 0.0;
    wp::float16 var_20;
    const wp::float32 var_21 = 0.0;
    wp::float16 var_22;
    const wp::float32 var_23 = 0.0;
    wp::float16 var_24;
    const wp::float32 var_25 = 0.0;
    wp::float16 var_26;
    wp::mat_t<3, 3, wp::float16> var_27;
    const wp::float32 var_28 = 0.0;
    wp::float16 var_29;
    const wp::float32 var_30 = 0.0;
    wp::float16 var_31;
    const wp::float32 var_32 = 0.0;
    wp::float16 var_33;
    const wp::float32 var_34 = 0.0;
    wp::float16 var_35;
    const wp::float32 var_36 = 0.0;
    wp::float16 var_37;
    const wp::float32 var_38 = 0.0;
    wp::float16 var_39;
    const wp::float32 var_40 = 0.0;
    wp::float16 var_41;
    const wp::float32 var_42 = 0.0;
    wp::float16 var_43;
    const wp::float32 var_44 = 0.0;
    wp::float16 var_45;
    wp::range_t var_46;
    wp::int32 var_47;
    wp::int32 var_48;
    wp::vec_t<3, wp::float16>* var_49;
    wp::vec_t<3, wp::float16> var_50;
    wp::vec_t<3, wp::float16> var_51;
    wp::vec_t<3, wp::float16>* var_52;
    wp::vec_t<3, wp::float16> var_53;
    wp::vec_t<3, wp::float16> var_54;
    const wp::int32 var_55 = 0;
    wp::float16 var_56;
    const wp::int32 var_57 = 0;
    wp::float16 var_58;
    wp::float16 var_59;
    wp::float16 var_60;
    const wp::int32 var_61 = 0;
    wp::float16 var_62;
    const wp::int32 var_63 = 1;
    wp::float16 var_64;
    wp::float16 var_65;
    wp::float16 var_66;
    const wp::int32 var_67 = 0;
    wp::float16 var_68;
    const wp::int32 var_69 = 2;
    wp::float16 var_70;
    wp::float16 var_71;
    wp::float16 var_72;
    const wp::int32 var_73 = 1;
    wp::float16 var_74;
    const wp::int32 var_75 = 0;
    wp::float16 var_76;
    wp::float16 var_77;
    wp::float16 var_78;
    const wp::int32 var_79 = 1;
    wp::float16 var_80;
    const wp::int32 var_81 = 1;
    wp::float16 var_82;
    wp::float16 var_83;
    wp::float16 var_84;
    const wp::int32 var_85 = 1;
    wp::float16 var_86;
    const wp::int32 var_87 = 2;
    wp::float16 var_88;
    wp::float16 var_89;
    wp::float16 var_90;
    const wp::int32 var_91 = 2;
    wp::float16 var_92;
    const wp::int32 var_93 = 0;
    wp::float16 var_94;
    wp::float16 var_95;
    wp::float16 var_96;
    const wp::int32 var_97 = 2;
    wp::float16 var_98;
    const wp::int32 var_99 = 1;
    wp::float16 var_100;
    wp::float16 var_101;
    wp::float16 var_102;
    const wp::int32 var_103 = 2;
    wp::float16 var_104;
    const wp::int32 var_105 = 2;
    wp::float16 var_106;
    wp::float16 var_107;
    wp::float16 var_108;
    const wp::int32 var_109 = 2;
    bool var_110;
    wp::vec_t<3, wp::float16>* var_111;
    wp::vec_t<3, wp::float16> var_112;
    wp::vec_t<3, wp::float16> var_113;
    const wp::int32 var_114 = 1;
    wp::int32 var_115;
    wp::vec_t<3, wp::float16>* var_116;
    wp::vec_t<3, wp::float16> var_117;
    wp::vec_t<3, wp::float16> var_118;
    wp::vec_t<3, wp::float16>* var_119;
    wp::vec_t<3, wp::float16> var_120;
    wp::vec_t<3, wp::float16> var_121;
    const wp::int32 var_122 = 1;
    wp::int32 var_123;
    wp::vec_t<3, wp::float16>* var_124;
    wp::vec_t<3, wp::float16> var_125;
    wp::vec_t<3, wp::float16> var_126;
    wp::vec_t<3, wp::float16> var_127;
    wp::vec_t<3, wp::float16> var_128;
    wp::float16 var_129;
    wp::float16 var_130;
    bool var_131;
    const wp::float32 var_132 = 1e-09;
    wp::float16 var_133;
    bool var_134;
    const wp::float32 var_135 = 1e-09;
    wp::float16 var_136;
    bool var_137;
    wp::float16 var_138;
    const wp::float32 var_139 = 1e-08;
    wp::float16 var_140;
    wp::float16 var_141;
    wp::float16 var_142;
    wp::vec_t<3, wp::float16> var_143;
    wp::float16 var_144;
    const wp::float32 var_145 = 1e-08;
    wp::float16 var_146;
    wp::float16 var_147;
    wp::float16 var_148;
    wp::vec_t<3, wp::float16> var_149;
    const wp::int32 var_150 = 0;
    wp::float16 var_151;
    const wp::int32 var_152 = 0;
    wp::float16 var_153;
    wp::float16 var_154;
    wp::float16 var_155;
    const wp::int32 var_156 = 0;
    wp::float16 var_157;
    const wp::int32 var_158 = 1;
    wp::float16 var_159;
    wp::float16 var_160;
    wp::float16 var_161;
    const wp::int32 var_162 = 0;
    wp::float16 var_163;
    const wp::int32 var_164 = 2;
    wp::float16 var_165;
    wp::float16 var_166;
    wp::float16 var_167;
    const wp::int32 var_168 = 1;
    wp::float16 var_169;
    const wp::int32 var_170 = 0;
    wp::float16 var_171;
    wp::float16 var_172;
    wp::float16 var_173;
    const wp::int32 var_174 = 1;
    wp::float16 var_175;
    const wp::int32 var_176 = 1;
    wp::float16 var_177;
    wp::float16 var_178;
    wp::float16 var_179;
    const wp::int32 var_180 = 1;
    wp::float16 var_181;
    const wp::int32 var_182 = 2;
    wp::float16 var_183;
    wp::float16 var_184;
    wp::float16 var_185;
    const wp::int32 var_186 = 2;
    wp::float16 var_187;
    const wp::int32 var_188 = 0;
    wp::float16 var_189;
    wp::float16 var_190;
    wp::float16 var_191;
    const wp::int32 var_192 = 2;
    wp::float16 var_193;
    const wp::int32 var_194 = 1;
    wp::float16 var_195;
    wp::float16 var_196;
    wp::float16 var_197;
    const wp::int32 var_198 = 2;
    wp::float16 var_199;
    const wp::int32 var_200 = 2;
    wp::float16 var_201;
    wp::float16 var_202;
    wp::float16 var_203;
    wp::float16 var_204;
    wp::float16 var_205;
    wp::float16 var_206;
    wp::float16 var_207;
    wp::float16 var_208;
    wp::float16 var_209;
    wp::float16 var_210;
    wp::float16 var_211;
    wp::float16 var_212;
    wp::float16 var_213;
    wp::float16 var_214;
    wp::float16 var_215;
    wp::float16 var_216;
    wp::float16 var_217;
    wp::float16 var_218;
    wp::float16 var_219;
    wp::float16 var_220;
    wp::float16 var_221;
    wp::mat_t<3, 3, wp::float16> var_222;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::int32 adj_1 = {};
    wp::int32 adj_2 = {};
    wp::int32 adj_3 = {};
    wp::int32 adj_4 = {};
    wp::int32 adj_5 = {};
    wp::int32 adj_6 = {};
    wp::int32 adj_7 = {};
    bool adj_8 = {};
    wp::float32 adj_9 = {};
    wp::float16 adj_10 = {};
    wp::float32 adj_11 = {};
    wp::float16 adj_12 = {};
    wp::float32 adj_13 = {};
    wp::float16 adj_14 = {};
    wp::float32 adj_15 = {};
    wp::float16 adj_16 = {};
    wp::float32 adj_17 = {};
    wp::float16 adj_18 = {};
    wp::float32 adj_19 = {};
    wp::float16 adj_20 = {};
    wp::float32 adj_21 = {};
    wp::float16 adj_22 = {};
    wp::float32 adj_23 = {};
    wp::float16 adj_24 = {};
    wp::float32 adj_25 = {};
    wp::float16 adj_26 = {};
    wp::mat_t<3, 3, wp::float16> adj_27 = {};
    wp::float32 adj_28 = {};
    wp::float16 adj_29 = {};
    wp::float32 adj_30 = {};
    wp::float16 adj_31 = {};
    wp::float32 adj_32 = {};
    wp::float16 adj_33 = {};
    wp::float32 adj_34 = {};
    wp::float16 adj_35 = {};
    wp::float32 adj_36 = {};
    wp::float16 adj_37 = {};
    wp::float32 adj_38 = {};
    wp::float16 adj_39 = {};
    wp::float32 adj_40 = {};
    wp::float16 adj_41 = {};
    wp::float32 adj_42 = {};
    wp::float16 adj_43 = {};
    wp::float32 adj_44 = {};
    wp::float16 adj_45 = {};
    wp::range_t adj_46 = {};
    wp::int32 adj_47 = {};
    wp::int32 adj_48 = {};
    wp::vec_t<3, wp::float16> adj_49 = {};
    wp::vec_t<3, wp::float16> adj_50 = {};
    wp::vec_t<3, wp::float16> adj_51 = {};
    wp::vec_t<3, wp::float16> adj_52 = {};
    wp::vec_t<3, wp::float16> adj_53 = {};
    wp::vec_t<3, wp::float16> adj_54 = {};
    wp::int32 adj_55 = {};
    wp::float16 adj_56 = {};
    wp::int32 adj_57 = {};
    wp::float16 adj_58 = {};
    wp::float16 adj_59 = {};
    wp::float16 adj_60 = {};
    wp::int32 adj_61 = {};
    wp::float16 adj_62 = {};
    wp::int32 adj_63 = {};
    wp::float16 adj_64 = {};
    wp::float16 adj_65 = {};
    wp::float16 adj_66 = {};
    wp::int32 adj_67 = {};
    wp::float16 adj_68 = {};
    wp::int32 adj_69 = {};
    wp::float16 adj_70 = {};
    wp::float16 adj_71 = {};
    wp::float16 adj_72 = {};
    wp::int32 adj_73 = {};
    wp::float16 adj_74 = {};
    wp::int32 adj_75 = {};
    wp::float16 adj_76 = {};
    wp::float16 adj_77 = {};
    wp::float16 adj_78 = {};
    wp::int32 adj_79 = {};
    wp::float16 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::float16 adj_82 = {};
    wp::float16 adj_83 = {};
    wp::float16 adj_84 = {};
    wp::int32 adj_85 = {};
    wp::float16 adj_86 = {};
    wp::int32 adj_87 = {};
    wp::float16 adj_88 = {};
    wp::float16 adj_89 = {};
    wp::float16 adj_90 = {};
    wp::int32 adj_91 = {};
    wp::float16 adj_92 = {};
    wp::int32 adj_93 = {};
    wp::float16 adj_94 = {};
    wp::float16 adj_95 = {};
    wp::float16 adj_96 = {};
    wp::int32 adj_97 = {};
    wp::float16 adj_98 = {};
    wp::int32 adj_99 = {};
    wp::float16 adj_100 = {};
    wp::float16 adj_101 = {};
    wp::float16 adj_102 = {};
    wp::int32 adj_103 = {};
    wp::float16 adj_104 = {};
    wp::int32 adj_105 = {};
    wp::float16 adj_106 = {};
    wp::float16 adj_107 = {};
    wp::float16 adj_108 = {};
    wp::int32 adj_109 = {};
    bool adj_110 = {};
    wp::vec_t<3, wp::float16> adj_111 = {};
    wp::vec_t<3, wp::float16> adj_112 = {};
    wp::vec_t<3, wp::float16> adj_113 = {};
    wp::int32 adj_114 = {};
    wp::int32 adj_115 = {};
    wp::vec_t<3, wp::float16> adj_116 = {};
    wp::vec_t<3, wp::float16> adj_117 = {};
    wp::vec_t<3, wp::float16> adj_118 = {};
    wp::vec_t<3, wp::float16> adj_119 = {};
    wp::vec_t<3, wp::float16> adj_120 = {};
    wp::vec_t<3, wp::float16> adj_121 = {};
    wp::int32 adj_122 = {};
    wp::int32 adj_123 = {};
    wp::vec_t<3, wp::float16> adj_124 = {};
    wp::vec_t<3, wp::float16> adj_125 = {};
    wp::vec_t<3, wp::float16> adj_126 = {};
    wp::vec_t<3, wp::float16> adj_127 = {};
    wp::vec_t<3, wp::float16> adj_128 = {};
    wp::float16 adj_129 = {};
    wp::float16 adj_130 = {};
    bool adj_131 = {};
    wp::float32 adj_132 = {};
    wp::float16 adj_133 = {};
    bool adj_134 = {};
    wp::float32 adj_135 = {};
    wp::float16 adj_136 = {};
    bool adj_137 = {};
    wp::float16 adj_138 = {};
    wp::float32 adj_139 = {};
    wp::float16 adj_140 = {};
    wp::float16 adj_141 = {};
    wp::float16 adj_142 = {};
    wp::vec_t<3, wp::float16> adj_143 = {};
    wp::float16 adj_144 = {};
    wp::float32 adj_145 = {};
    wp::float16 adj_146 = {};
    wp::float16 adj_147 = {};
    wp::float16 adj_148 = {};
    wp::vec_t<3, wp::float16> adj_149 = {};
    wp::int32 adj_150 = {};
    wp::float16 adj_151 = {};
    wp::int32 adj_152 = {};
    wp::float16 adj_153 = {};
    wp::float16 adj_154 = {};
    wp::float16 adj_155 = {};
    wp::int32 adj_156 = {};
    wp::float16 adj_157 = {};
    wp::int32 adj_158 = {};
    wp::float16 adj_159 = {};
    wp::float16 adj_160 = {};
    wp::float16 adj_161 = {};
    wp::int32 adj_162 = {};
    wp::float16 adj_163 = {};
    wp::int32 adj_164 = {};
    wp::float16 adj_165 = {};
    wp::float16 adj_166 = {};
    wp::float16 adj_167 = {};
    wp::int32 adj_168 = {};
    wp::float16 adj_169 = {};
    wp::int32 adj_170 = {};
    wp::float16 adj_171 = {};
    wp::float16 adj_172 = {};
    wp::float16 adj_173 = {};
    wp::int32 adj_174 = {};
    wp::float16 adj_175 = {};
    wp::int32 adj_176 = {};
    wp::float16 adj_177 = {};
    wp::float16 adj_178 = {};
    wp::float16 adj_179 = {};
    wp::int32 adj_180 = {};
    wp::float16 adj_181 = {};
    wp::int32 adj_182 = {};
    wp::float16 adj_183 = {};
    wp::float16 adj_184 = {};
    wp::float16 adj_185 = {};
    wp::int32 adj_186 = {};
    wp::float16 adj_187 = {};
    wp::int32 adj_188 = {};
    wp::float16 adj_189 = {};
    wp::float16 adj_190 = {};
    wp::float16 adj_191 = {};
    wp::int32 adj_192 = {};
    wp::float16 adj_193 = {};
    wp::int32 adj_194 = {};
    wp::float16 adj_195 = {};
    wp::float16 adj_196 = {};
    wp::float16 adj_197 = {};
    wp::int32 adj_198 = {};
    wp::float16 adj_199 = {};
    wp::int32 adj_200 = {};
    wp::float16 adj_201 = {};
    wp::float16 adj_202 = {};
    wp::float16 adj_203 = {};
    wp::float16 adj_204 = {};
    wp::float16 adj_205 = {};
    wp::float16 adj_206 = {};
    wp::float16 adj_207 = {};
    wp::float16 adj_208 = {};
    wp::float16 adj_209 = {};
    wp::float16 adj_210 = {};
    wp::float16 adj_211 = {};
    wp::float16 adj_212 = {};
    wp::float16 adj_213 = {};
    wp::float16 adj_214 = {};
    wp::float16 adj_215 = {};
    wp::float16 adj_216 = {};
    wp::float16 adj_217 = {};
    wp::float16 adj_218 = {};
    wp::float16 adj_219 = {};
    wp::float16 adj_220 = {};
    wp::float16 adj_221 = {};
    wp::mat_t<3, 3, wp::float16> adj_222 = {};
    //---------
    // forward
    // def compute_covariance_matrices(                                                       <L 33>
    // tid = wp.tid()                                                                         <L 45>
    var_0 = builtin_tid1d();
    // start_idx = offsets[tid]                                                               <L 47>
    var_1 = wp::address(var_offsets, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // count = counts[tid]                                                                    <L 48>
    var_4 = wp::address(var_counts, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // if count == 0:                                                                         <L 50>
    var_8 = (var_5 == var_7);
    if (var_8) {
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 53>
        var_10 = wp::float16(var_9);
        var_12 = wp::float16(var_11);
        var_14 = wp::float16(var_13);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 54>
        var_16 = wp::float16(var_15);
        var_18 = wp::float16(var_17);
        var_20 = wp::float16(var_19);
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0)                            <L 55>
        var_22 = wp::float16(var_21);
        var_24 = wp::float16(var_23);
        var_26 = wp::float16(var_25);
        var_27 = wp::mat_t<3, 3, wp::float16>(var_10, var_12, var_14, var_16, var_18, var_20, var_22, var_24, var_26);
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        // wp::array_store(var_cov_matrices, var_0, var_27);
        // return                                                                             <L 58>
        goto label0;
    }
    // c00 = dtype_scalar(0.0)                                                                <L 62>
    var_29 = wp::float16(var_28);
    // c01 = dtype_scalar(0.0)                                                                <L 63>
    var_31 = wp::float16(var_30);
    // c02 = dtype_scalar(0.0)                                                                <L 64>
    var_33 = wp::float16(var_32);
    // c10 = dtype_scalar(0.0)                                                                <L 65>
    var_35 = wp::float16(var_34);
    // c11 = dtype_scalar(0.0)                                                                <L 66>
    var_37 = wp::float16(var_36);
    // c12 = dtype_scalar(0.0)                                                                <L 67>
    var_39 = wp::float16(var_38);
    // c20 = dtype_scalar(0.0)                                                                <L 68>
    var_41 = wp::float16(var_40);
    // c21 = dtype_scalar(0.0)                                                                <L 69>
    var_43 = wp::float16(var_42);
    // c22 = dtype_scalar(0.0)                                                                <L 70>
    var_45 = wp::float16(var_44);
    // for i in range(count):                                                                 <L 72>
    var_46 = wp::range(var_5);
    // if count >= 2:                                                                         <L 90>
    var_110 = (var_5 >= var_109);
    if (var_110) {
        // a0 = flat_a[start_idx]                                                             <L 91>
        var_111 = wp::address(var_flat_a, var_2);
        var_113 = wp::load(var_111);
        var_112 = wp::copy(var_113);
        // a1 = flat_a[start_idx + 1]                                                         <L 92>
        var_115 = wp::add(var_2, var_114);
        var_116 = wp::address(var_flat_a, var_115);
        var_118 = wp::load(var_116);
        var_117 = wp::copy(var_118);
        // b0 = flat_b[start_idx]                                                             <L 93>
        var_119 = wp::address(var_flat_b, var_2);
        var_121 = wp::load(var_119);
        var_120 = wp::copy(var_121);
        // b1 = flat_b[start_idx + 1]                                                         <L 94>
        var_123 = wp::add(var_2, var_122);
        var_124 = wp::address(var_flat_b, var_123);
        var_126 = wp::load(var_124);
        var_125 = wp::copy(var_126);
        // n_a = wp.cross(a0, a1)                                                             <L 96>
        var_127 = wp::cross(var_112, var_117);
        // n_b = wp.cross(b0, b1)                                                             <L 97>
        var_128 = wp::cross(var_120, var_125);
        // len_n_a = wp.length(n_a)                                                           <L 98>
        var_129 = wp::length(var_127);
        // len_n_b = wp.length(n_b)                                                           <L 99>
        var_130 = wp::length(var_128);
        // if len_n_a > dtype_scalar(1.0e-9) and len_n_b > dtype_scalar(1.0e-9):              <L 101>
        var_133 = wp::float16(var_132);
        var_134 = (var_129 > var_133);
        var_131 = var_134;
        if (var_131) {
            var_136 = wp::float16(var_135);
            var_137 = (var_130 > var_136);
            var_131 = var_131 && var_137;
        }
        if (var_131) {
            // v_a = n_a * (wp.length(a0) / (len_n_a + dtype_scalar(1.0e-8)))                 <L 102>
            var_138 = wp::length(var_112);
            var_140 = wp::float16(var_139);
            var_141 = wp::add(var_129, var_140);
            var_142 = wp::div(var_138, var_141);
            var_143 = wp::mul(var_127, var_142);
            // v_b = n_b * (wp.length(b0) / (len_n_b + dtype_scalar(1.0e-8)))                 <L 103>
            var_144 = wp::length(var_120);
            var_146 = wp::float16(var_145);
            var_147 = wp::add(var_130, var_146);
            var_148 = wp::div(var_144, var_147);
            var_149 = wp::mul(var_128, var_148);
            // c00 += v_a[0] * v_b[0]                                                         <L 105>
            var_151 = wp::extract(var_143, var_150);
            var_153 = wp::extract(var_149, var_152);
            var_154 = wp::mul(var_151, var_153);
            var_155 = wp::add(var_29, var_154);
            // c01 += v_a[0] * v_b[1]                                                         <L 106>
            var_157 = wp::extract(var_143, var_156);
            var_159 = wp::extract(var_149, var_158);
            var_160 = wp::mul(var_157, var_159);
            var_161 = wp::add(var_31, var_160);
            // c02 += v_a[0] * v_b[2]                                                         <L 107>
            var_163 = wp::extract(var_143, var_162);
            var_165 = wp::extract(var_149, var_164);
            var_166 = wp::mul(var_163, var_165);
            var_167 = wp::add(var_33, var_166);
            // c10 += v_a[1] * v_b[0]                                                         <L 109>
            var_169 = wp::extract(var_143, var_168);
            var_171 = wp::extract(var_149, var_170);
            var_172 = wp::mul(var_169, var_171);
            var_173 = wp::add(var_35, var_172);
            // c11 += v_a[1] * v_b[1]                                                         <L 110>
            var_175 = wp::extract(var_143, var_174);
            var_177 = wp::extract(var_149, var_176);
            var_178 = wp::mul(var_175, var_177);
            var_179 = wp::add(var_37, var_178);
            // c12 += v_a[1] * v_b[2]                                                         <L 111>
            var_181 = wp::extract(var_143, var_180);
            var_183 = wp::extract(var_149, var_182);
            var_184 = wp::mul(var_181, var_183);
            var_185 = wp::add(var_39, var_184);
            // c20 += v_a[2] * v_b[0]                                                         <L 113>
            var_187 = wp::extract(var_143, var_186);
            var_189 = wp::extract(var_149, var_188);
            var_190 = wp::mul(var_187, var_189);
            var_191 = wp::add(var_41, var_190);
            // c21 += v_a[2] * v_b[1]                                                         <L 114>
            var_193 = wp::extract(var_143, var_192);
            var_195 = wp::extract(var_149, var_194);
            var_196 = wp::mul(var_193, var_195);
            var_197 = wp::add(var_43, var_196);
            // c22 += v_a[2] * v_b[2]                                                         <L 115>
            var_199 = wp::extract(var_143, var_198);
            var_201 = wp::extract(var_149, var_200);
            var_202 = wp::mul(var_199, var_201);
            var_203 = wp::add(var_45, var_202);
        }
        var_204 = wp::where(var_131, var_155, var_29);
        var_205 = wp::where(var_131, var_161, var_31);
        var_206 = wp::where(var_131, var_167, var_33);
        var_207 = wp::where(var_131, var_173, var_35);
        var_208 = wp::where(var_131, var_179, var_37);
        var_209 = wp::where(var_131, var_185, var_39);
        var_210 = wp::where(var_131, var_191, var_41);
        var_211 = wp::where(var_131, var_197, var_43);
        var_212 = wp::where(var_131, var_203, var_45);
    }
    var_213 = wp::where(var_110, var_204, var_29);
    var_214 = wp::where(var_110, var_205, var_31);
    var_215 = wp::where(var_110, var_206, var_33);
    var_216 = wp::where(var_110, var_207, var_35);
    var_217 = wp::where(var_110, var_208, var_37);
    var_218 = wp::where(var_110, var_209, var_39);
    var_219 = wp::where(var_110, var_210, var_41);
    var_220 = wp::where(var_110, var_211, var_43);
    var_221 = wp::where(var_110, var_212, var_45);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    // c00, c01, c02,                                                                         <L 120>
    // c10, c11, c12,                                                                         <L 121>
    // c20, c21, c22                                                                          <L 122>
    var_222 = wp::mat_t<3, 3, wp::float16>(var_213, var_214, var_215, var_216, var_217, var_218, var_219, var_220, var_221);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    // wp::array_store(var_cov_matrices, var_0, var_222);
    //---------
    // reverse
    wp::adj_array_store(var_cov_matrices, var_0, var_222, adj_cov_matrices, adj_0, adj_222);
    // adj: cov_matrices[tid] = dtype_mat(                                                    <L 119>
    wp::adj_mat_t(var_213, var_214, var_215, var_216, var_217, var_218, var_219, var_220, var_221, adj_213, adj_214, adj_215, adj_216, adj_217, adj_218, adj_219, adj_220, adj_221, adj_222);
    // adj: c20, c21, c22                                                                     <L 122>
    // adj: c10, c11, c12,                                                                    <L 121>
    // adj: c00, c01, c02,                                                                    <L 120>
    // adj: cov_matrices[tid] = dtype_mat(                                                    <L 119>
    wp::adj_where(var_110, var_212, var_45, adj_110, adj_212, adj_45, adj_221);
    wp::adj_where(var_110, var_211, var_43, adj_110, adj_211, adj_43, adj_220);
    wp::adj_where(var_110, var_210, var_41, adj_110, adj_210, adj_41, adj_219);
    wp::adj_where(var_110, var_209, var_39, adj_110, adj_209, adj_39, adj_218);
    wp::adj_where(var_110, var_208, var_37, adj_110, adj_208, adj_37, adj_217);
    wp::adj_where(var_110, var_207, var_35, adj_110, adj_207, adj_35, adj_216);
    wp::adj_where(var_110, var_206, var_33, adj_110, adj_206, adj_33, adj_215);
    wp::adj_where(var_110, var_205, var_31, adj_110, adj_205, adj_31, adj_214);
    wp::adj_where(var_110, var_204, var_29, adj_110, adj_204, adj_29, adj_213);
    if (var_110) {
        wp::adj_where(var_131, var_203, var_45, adj_131, adj_203, adj_45, adj_212);
        wp::adj_where(var_131, var_197, var_43, adj_131, adj_197, adj_43, adj_211);
        wp::adj_where(var_131, var_191, var_41, adj_131, adj_191, adj_41, adj_210);
        wp::adj_where(var_131, var_185, var_39, adj_131, adj_185, adj_39, adj_209);
        wp::adj_where(var_131, var_179, var_37, adj_131, adj_179, adj_37, adj_208);
        wp::adj_where(var_131, var_173, var_35, adj_131, adj_173, adj_35, adj_207);
        wp::adj_where(var_131, var_167, var_33, adj_131, adj_167, adj_33, adj_206);
        wp::adj_where(var_131, var_161, var_31, adj_131, adj_161, adj_31, adj_205);
        wp::adj_where(var_131, var_155, var_29, adj_131, adj_155, adj_29, adj_204);
        if (var_131) {
            wp::adj_add(var_45, var_202, adj_45, adj_202, adj_203);
            wp::adj_mul(var_199, var_201, adj_199, adj_201, adj_202);
            wp::adj_extract(var_149, var_200, adj_149, adj_200, adj_201);
            wp::adj_extract(var_143, var_198, adj_143, adj_198, adj_199);
            // adj: c22 += v_a[2] * v_b[2]                                                    <L 115>
            wp::adj_add(var_43, var_196, adj_43, adj_196, adj_197);
            wp::adj_mul(var_193, var_195, adj_193, adj_195, adj_196);
            wp::adj_extract(var_149, var_194, adj_149, adj_194, adj_195);
            wp::adj_extract(var_143, var_192, adj_143, adj_192, adj_193);
            // adj: c21 += v_a[2] * v_b[1]                                                    <L 114>
            wp::adj_add(var_41, var_190, adj_41, adj_190, adj_191);
            wp::adj_mul(var_187, var_189, adj_187, adj_189, adj_190);
            wp::adj_extract(var_149, var_188, adj_149, adj_188, adj_189);
            wp::adj_extract(var_143, var_186, adj_143, adj_186, adj_187);
            // adj: c20 += v_a[2] * v_b[0]                                                    <L 113>
            wp::adj_add(var_39, var_184, adj_39, adj_184, adj_185);
            wp::adj_mul(var_181, var_183, adj_181, adj_183, adj_184);
            wp::adj_extract(var_149, var_182, adj_149, adj_182, adj_183);
            wp::adj_extract(var_143, var_180, adj_143, adj_180, adj_181);
            // adj: c12 += v_a[1] * v_b[2]                                                    <L 111>
            wp::adj_add(var_37, var_178, adj_37, adj_178, adj_179);
            wp::adj_mul(var_175, var_177, adj_175, adj_177, adj_178);
            wp::adj_extract(var_149, var_176, adj_149, adj_176, adj_177);
            wp::adj_extract(var_143, var_174, adj_143, adj_174, adj_175);
            // adj: c11 += v_a[1] * v_b[1]                                                    <L 110>
            wp::adj_add(var_35, var_172, adj_35, adj_172, adj_173);
            wp::adj_mul(var_169, var_171, adj_169, adj_171, adj_172);
            wp::adj_extract(var_149, var_170, adj_149, adj_170, adj_171);
            wp::adj_extract(var_143, var_168, adj_143, adj_168, adj_169);
            // adj: c10 += v_a[1] * v_b[0]                                                    <L 109>
            wp::adj_add(var_33, var_166, adj_33, adj_166, adj_167);
            wp::adj_mul(var_163, var_165, adj_163, adj_165, adj_166);
            wp::adj_extract(var_149, var_164, adj_149, adj_164, adj_165);
            wp::adj_extract(var_143, var_162, adj_143, adj_162, adj_163);
            // adj: c02 += v_a[0] * v_b[2]                                                    <L 107>
            wp::adj_add(var_31, var_160, adj_31, adj_160, adj_161);
            wp::adj_mul(var_157, var_159, adj_157, adj_159, adj_160);
            wp::adj_extract(var_149, var_158, adj_149, adj_158, adj_159);
            wp::adj_extract(var_143, var_156, adj_143, adj_156, adj_157);
            // adj: c01 += v_a[0] * v_b[1]                                                    <L 106>
            wp::adj_add(var_29, var_154, adj_29, adj_154, adj_155);
            wp::adj_mul(var_151, var_153, adj_151, adj_153, adj_154);
            wp::adj_extract(var_149, var_152, adj_149, adj_152, adj_153);
            wp::adj_extract(var_143, var_150, adj_143, adj_150, adj_151);
            // adj: c00 += v_a[0] * v_b[0]                                                    <L 105>
            wp::adj_mul(var_128, var_148, adj_128, adj_148, adj_149);
            wp::adj_div(var_144, var_147, var_148, adj_144, adj_147, adj_148);
            wp::adj_add(var_130, var_146, adj_130, adj_146, adj_147);
            wp::adj_float16(var_145, adj_145, adj_146);
            wp::adj_length(var_120, var_144, adj_120, adj_144);
            // adj: v_b = n_b * (wp.length(b0) / (len_n_b + dtype_scalar(1.0e-8)))            <L 103>
            wp::adj_mul(var_127, var_142, adj_127, adj_142, adj_143);
            wp::adj_div(var_138, var_141, var_142, adj_138, adj_141, adj_142);
            wp::adj_add(var_129, var_140, adj_129, adj_140, adj_141);
            wp::adj_float16(var_139, adj_139, adj_140);
            wp::adj_length(var_112, var_138, adj_112, adj_138);
            // adj: v_a = n_a * (wp.length(a0) / (len_n_a + dtype_scalar(1.0e-8)))            <L 102>
        }
        if (var_131) {
            wp::adj_float16(var_135, adj_135, adj_136);
        }
        wp::adj_float16(var_132, adj_132, adj_133);
        // adj: if len_n_a > dtype_scalar(1.0e-9) and len_n_b > dtype_scalar(1.0e-9):         <L 101>
        wp::adj_length(var_128, var_130, adj_128, adj_130);
        // adj: len_n_b = wp.length(n_b)                                                      <L 99>
        wp::adj_length(var_127, var_129, adj_127, adj_129);
        // adj: len_n_a = wp.length(n_a)                                                      <L 98>
        wp::adj_cross(var_120, var_125, adj_120, adj_125, adj_128);
        // adj: n_b = wp.cross(b0, b1)                                                        <L 97>
        wp::adj_cross(var_112, var_117, adj_112, adj_117, adj_127);
        // adj: n_a = wp.cross(a0, a1)                                                        <L 96>
        wp::adj_copy(var_126, adj_124, adj_125);
        wp::adj_address(var_flat_b, var_123, adj_flat_b, adj_123, adj_124);
        wp::adj_add(var_2, var_122, adj_2, adj_122, adj_123);
        // adj: b1 = flat_b[start_idx + 1]                                                    <L 94>
        wp::adj_copy(var_121, adj_119, adj_120);
        wp::adj_address(var_flat_b, var_2, adj_flat_b, adj_2, adj_119);
        // adj: b0 = flat_b[start_idx]                                                        <L 93>
        wp::adj_copy(var_118, adj_116, adj_117);
        wp::adj_address(var_flat_a, var_115, adj_flat_a, adj_115, adj_116);
        wp::adj_add(var_2, var_114, adj_2, adj_114, adj_115);
        // adj: a1 = flat_a[start_idx + 1]                                                    <L 92>
        wp::adj_copy(var_113, adj_111, adj_112);
        wp::adj_address(var_flat_a, var_2, adj_flat_a, adj_2, adj_111);
        // adj: a0 = flat_a[start_idx]                                                        <L 91>
    }
    // adj: if count >= 2:                                                                    <L 90>
    var_46 = wp::iter_reverse(var_46);
    start_for_1:;
        if (iter_cmp(var_46) == 0) goto end_for_1;
        var_47 = wp::iter_next(var_46);
    	adj_48 = {};
    	adj_49 = {};
    	adj_50 = {};
    	adj_51 = {};
    	adj_52 = {};
    	adj_53 = {};
    	adj_54 = {};
    	adj_55 = {};
    	adj_56 = {};
    	adj_57 = {};
    	adj_58 = {};
    	adj_59 = {};
    	adj_60 = {};
    	adj_61 = {};
    	adj_62 = {};
    	adj_63 = {};
    	adj_64 = {};
    	adj_65 = {};
    	adj_66 = {};
    	adj_67 = {};
    	adj_68 = {};
    	adj_69 = {};
    	adj_70 = {};
    	adj_71 = {};
    	adj_72 = {};
    	adj_73 = {};
    	adj_74 = {};
    	adj_75 = {};
    	adj_76 = {};
    	adj_77 = {};
    	adj_78 = {};
    	adj_79 = {};
    	adj_80 = {};
    	adj_81 = {};
    	adj_82 = {};
    	adj_83 = {};
    	adj_84 = {};
    	adj_85 = {};
    	adj_86 = {};
    	adj_87 = {};
    	adj_88 = {};
    	adj_89 = {};
    	adj_90 = {};
    	adj_91 = {};
    	adj_92 = {};
    	adj_93 = {};
    	adj_94 = {};
    	adj_95 = {};
    	adj_96 = {};
    	adj_97 = {};
    	adj_98 = {};
    	adj_99 = {};
    	adj_100 = {};
    	adj_101 = {};
    	adj_102 = {};
    	adj_103 = {};
    	adj_104 = {};
    	adj_105 = {};
    	adj_106 = {};
    	adj_107 = {};
    	adj_108 = {};
        // idx = start_idx + i                                                                <L 73>
        var_48 = wp::add(var_2, var_47);
        // vec_a = flat_a[idx]                                                                <L 74>
        var_49 = wp::address(var_flat_a, var_48);
        var_51 = wp::load(var_49);
        var_50 = wp::copy(var_51);
        // vec_b = flat_b[idx]                                                                <L 75>
        var_52 = wp::address(var_flat_b, var_48);
        var_54 = wp::load(var_52);
        var_53 = wp::copy(var_54);
        // c00 += vec_a[0] * vec_b[0]                                                         <L 78>
        var_56 = wp::extract(var_50, var_55);
        var_58 = wp::extract(var_53, var_57);
        var_59 = wp::mul(var_56, var_58);
        var_60 = wp::add(var_29, var_59);
        // c01 += vec_a[0] * vec_b[1]                                                         <L 79>
        var_62 = wp::extract(var_50, var_61);
        var_64 = wp::extract(var_53, var_63);
        var_65 = wp::mul(var_62, var_64);
        var_66 = wp::add(var_31, var_65);
        // c02 += vec_a[0] * vec_b[2]                                                         <L 80>
        var_68 = wp::extract(var_50, var_67);
        var_70 = wp::extract(var_53, var_69);
        var_71 = wp::mul(var_68, var_70);
        var_72 = wp::add(var_33, var_71);
        // c10 += vec_a[1] * vec_b[0]                                                         <L 82>
        var_74 = wp::extract(var_50, var_73);
        var_76 = wp::extract(var_53, var_75);
        var_77 = wp::mul(var_74, var_76);
        var_78 = wp::add(var_35, var_77);
        // c11 += vec_a[1] * vec_b[1]                                                         <L 83>
        var_80 = wp::extract(var_50, var_79);
        var_82 = wp::extract(var_53, var_81);
        var_83 = wp::mul(var_80, var_82);
        var_84 = wp::add(var_37, var_83);
        // c12 += vec_a[1] * vec_b[2]                                                         <L 84>
        var_86 = wp::extract(var_50, var_85);
        var_88 = wp::extract(var_53, var_87);
        var_89 = wp::mul(var_86, var_88);
        var_90 = wp::add(var_39, var_89);
        // c20 += vec_a[2] * vec_b[0]                                                         <L 86>
        var_92 = wp::extract(var_50, var_91);
        var_94 = wp::extract(var_53, var_93);
        var_95 = wp::mul(var_92, var_94);
        var_96 = wp::add(var_41, var_95);
        // c21 += vec_a[2] * vec_b[1]                                                         <L 87>
        var_98 = wp::extract(var_50, var_97);
        var_100 = wp::extract(var_53, var_99);
        var_101 = wp::mul(var_98, var_100);
        var_102 = wp::add(var_43, var_101);
        // c22 += vec_a[2] * vec_b[2]                                                         <L 88>
        var_104 = wp::extract(var_50, var_103);
        var_106 = wp::extract(var_53, var_105);
        var_107 = wp::mul(var_104, var_106);
        var_108 = wp::add(var_45, var_107);
        wp::assign(var_29, var_60);
        wp::assign(var_31, var_66);
        wp::assign(var_33, var_72);
        wp::assign(var_35, var_78);
        wp::assign(var_37, var_84);
        wp::assign(var_39, var_90);
        wp::assign(var_41, var_96);
        wp::assign(var_43, var_102);
        wp::assign(var_45, var_108);
        wp::adj_assign(var_45, var_108, adj_45, adj_108);
        wp::adj_assign(var_43, var_102, adj_43, adj_102);
        wp::adj_assign(var_41, var_96, adj_41, adj_96);
        wp::adj_assign(var_39, var_90, adj_39, adj_90);
        wp::adj_assign(var_37, var_84, adj_37, adj_84);
        wp::adj_assign(var_35, var_78, adj_35, adj_78);
        wp::adj_assign(var_33, var_72, adj_33, adj_72);
        wp::adj_assign(var_31, var_66, adj_31, adj_66);
        wp::adj_assign(var_29, var_60, adj_29, adj_60);
        wp::adj_add(var_45, var_107, adj_45, adj_107, adj_108);
        wp::adj_mul(var_104, var_106, adj_104, adj_106, adj_107);
        wp::adj_extract(var_53, var_105, adj_53, adj_105, adj_106);
        wp::adj_extract(var_50, var_103, adj_50, adj_103, adj_104);
        // adj: c22 += vec_a[2] * vec_b[2]                                                    <L 88>
        wp::adj_add(var_43, var_101, adj_43, adj_101, adj_102);
        wp::adj_mul(var_98, var_100, adj_98, adj_100, adj_101);
        wp::adj_extract(var_53, var_99, adj_53, adj_99, adj_100);
        wp::adj_extract(var_50, var_97, adj_50, adj_97, adj_98);
        // adj: c21 += vec_a[2] * vec_b[1]                                                    <L 87>
        wp::adj_add(var_41, var_95, adj_41, adj_95, adj_96);
        wp::adj_mul(var_92, var_94, adj_92, adj_94, adj_95);
        wp::adj_extract(var_53, var_93, adj_53, adj_93, adj_94);
        wp::adj_extract(var_50, var_91, adj_50, adj_91, adj_92);
        // adj: c20 += vec_a[2] * vec_b[0]                                                    <L 86>
        wp::adj_add(var_39, var_89, adj_39, adj_89, adj_90);
        wp::adj_mul(var_86, var_88, adj_86, adj_88, adj_89);
        wp::adj_extract(var_53, var_87, adj_53, adj_87, adj_88);
        wp::adj_extract(var_50, var_85, adj_50, adj_85, adj_86);
        // adj: c12 += vec_a[1] * vec_b[2]                                                    <L 84>
        wp::adj_add(var_37, var_83, adj_37, adj_83, adj_84);
        wp::adj_mul(var_80, var_82, adj_80, adj_82, adj_83);
        wp::adj_extract(var_53, var_81, adj_53, adj_81, adj_82);
        wp::adj_extract(var_50, var_79, adj_50, adj_79, adj_80);
        // adj: c11 += vec_a[1] * vec_b[1]                                                    <L 83>
        wp::adj_add(var_35, var_77, adj_35, adj_77, adj_78);
        wp::adj_mul(var_74, var_76, adj_74, adj_76, adj_77);
        wp::adj_extract(var_53, var_75, adj_53, adj_75, adj_76);
        wp::adj_extract(var_50, var_73, adj_50, adj_73, adj_74);
        // adj: c10 += vec_a[1] * vec_b[0]                                                    <L 82>
        wp::adj_add(var_33, var_71, adj_33, adj_71, adj_72);
        wp::adj_mul(var_68, var_70, adj_68, adj_70, adj_71);
        wp::adj_extract(var_53, var_69, adj_53, adj_69, adj_70);
        wp::adj_extract(var_50, var_67, adj_50, adj_67, adj_68);
        // adj: c02 += vec_a[0] * vec_b[2]                                                    <L 80>
        wp::adj_add(var_31, var_65, adj_31, adj_65, adj_66);
        wp::adj_mul(var_62, var_64, adj_62, adj_64, adj_65);
        wp::adj_extract(var_53, var_63, adj_53, adj_63, adj_64);
        wp::adj_extract(var_50, var_61, adj_50, adj_61, adj_62);
        // adj: c01 += vec_a[0] * vec_b[1]                                                    <L 79>
        wp::adj_add(var_29, var_59, adj_29, adj_59, adj_60);
        wp::adj_mul(var_56, var_58, adj_56, adj_58, adj_59);
        wp::adj_extract(var_53, var_57, adj_53, adj_57, adj_58);
        wp::adj_extract(var_50, var_55, adj_50, adj_55, adj_56);
        // adj: c00 += vec_a[0] * vec_b[0]                                                    <L 78>
        wp::adj_copy(var_54, adj_52, adj_53);
        wp::adj_address(var_flat_b, var_48, adj_flat_b, adj_48, adj_52);
        // adj: vec_b = flat_b[idx]                                                           <L 75>
        wp::adj_copy(var_51, adj_49, adj_50);
        wp::adj_address(var_flat_a, var_48, adj_flat_a, adj_48, adj_49);
        // adj: vec_a = flat_a[idx]                                                           <L 74>
        wp::adj_add(var_2, var_47, adj_2, adj_47, adj_48);
        // adj: idx = start_idx + i                                                           <L 73>
    	goto start_for_1;
    end_for_1:;
    // adj: for i in range(count):                                                            <L 72>
    wp::adj_float16(var_44, adj_44, adj_45);
    // adj: c22 = dtype_scalar(0.0)                                                           <L 70>
    wp::adj_float16(var_42, adj_42, adj_43);
    // adj: c21 = dtype_scalar(0.0)                                                           <L 69>
    wp::adj_float16(var_40, adj_40, adj_41);
    // adj: c20 = dtype_scalar(0.0)                                                           <L 68>
    wp::adj_float16(var_38, adj_38, adj_39);
    // adj: c12 = dtype_scalar(0.0)                                                           <L 67>
    wp::adj_float16(var_36, adj_36, adj_37);
    // adj: c11 = dtype_scalar(0.0)                                                           <L 66>
    wp::adj_float16(var_34, adj_34, adj_35);
    // adj: c10 = dtype_scalar(0.0)                                                           <L 65>
    wp::adj_float16(var_32, adj_32, adj_33);
    // adj: c02 = dtype_scalar(0.0)                                                           <L 64>
    wp::adj_float16(var_30, adj_30, adj_31);
    // adj: c01 = dtype_scalar(0.0)                                                           <L 63>
    wp::adj_float16(var_28, adj_28, adj_29);
    // adj: c00 = dtype_scalar(0.0)                                                           <L 62>
    if (var_8) {
        label0:;
        // adj: return                                                                        <L 58>
        wp::adj_array_store(var_cov_matrices, var_0, var_27, adj_cov_matrices, adj_0, adj_27);
        // adj: cov_matrices[tid] = dtype_mat(                                                <L 52>
        wp::adj_mat_t(var_10, var_12, var_14, var_16, var_18, var_20, var_22, var_24, var_26, adj_10, adj_12, adj_14, adj_16, adj_18, adj_20, adj_22, adj_24, adj_26, adj_27);
        wp::adj_float16(var_25, adj_25, adj_26);
        wp::adj_float16(var_23, adj_23, adj_24);
        wp::adj_float16(var_21, adj_21, adj_22);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0)                       <L 55>
        wp::adj_float16(var_19, adj_19, adj_20);
        wp::adj_float16(var_17, adj_17, adj_18);
        wp::adj_float16(var_15, adj_15, adj_16);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 54>
        wp::adj_float16(var_13, adj_13, adj_14);
        wp::adj_float16(var_11, adj_11, adj_12);
        wp::adj_float16(var_9, adj_9, adj_10);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 53>
        // adj: cov_matrices[tid] = dtype_mat(                                                <L 52>
    }
    // adj: if count == 0:                                                                    <L 50>
    wp::adj_copy(var_6, adj_4, adj_5);
    wp::adj_address(var_counts, var_0, adj_counts, adj_0, adj_4);
    // adj: count = counts[tid]                                                               <L 48>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_offsets, var_0, adj_offsets, adj_0, adj_1);
    // adj: start_idx = offsets[tid]                                                          <L 47>
    // adj: tid = wp.tid()                                                                    <L 45>
    // adj: def compute_covariance_matrices(                                                  <L 33>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->flat_a.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_args->flat_b.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_args->offsets.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->counts.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)));
    if (wp_linear_contiguous)
        _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_args)
{
    _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->flat_a.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_adj_args->flat_a.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_args->flat_b.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_adj_args->flat_b.strides[0] == (int)sizeof(wp::vec_t<3, wp::float16>)) & (_wp_args->offsets.strides[0] == (int)sizeof(wp::int32)) & (_wp_adj_args->offsets.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->counts.strides[0] == (int)sizeof(wp::int32)) & (_wp_adj_args->counts.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)));
    if (wp_linear_contiguous)
        _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5 *_wp_adj_args)
{
    _create_covariance_kernel__locals__compute_covariance_matrices_b3ab19f5_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 {
    wp::array_t<wp::mat_t<3, 3, wp::float16>> cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float16>* var_1;
    wp::mat_t<3, 3, wp::float16> var_2;
    wp::mat_t<3, 3, wp::float16> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float16 var_6;
    wp::float32 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float16 var_10;
    wp::float32 var_11;
    const wp::int32 var_12 = 0;
    const wp::int32 var_13 = 2;
    wp::float16 var_14;
    wp::float32 var_15;
    const wp::int32 var_16 = 1;
    const wp::int32 var_17 = 0;
    wp::float16 var_18;
    wp::float32 var_19;
    const wp::int32 var_20 = 1;
    const wp::int32 var_21 = 1;
    wp::float16 var_22;
    wp::float32 var_23;
    const wp::int32 var_24 = 1;
    const wp::int32 var_25 = 2;
    wp::float16 var_26;
    wp::float32 var_27;
    const wp::int32 var_28 = 2;
    const wp::int32 var_29 = 0;
    wp::float16 var_30;
    wp::float32 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 1;
    wp::float16 var_34;
    wp::float32 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 2;
    wp::float16 var_38;
    wp::float32 var_39;
    wp::mat_t<3, 3, wp::float32> var_40;
    wp::mat_t<3, 3, wp::float32> var_41;
    wp::vec_t<3, wp::float32> var_42;
    wp::mat_t<3, 3, wp::float32> var_43;
    wp::mat_t<3, 3, wp::float32> var_44;
    wp::mat_t<3, 3, wp::float32> var_45;
    wp::float32 var_46;
    const wp::float32 var_47 = 0.0;
    wp::float32 var_48;
    bool var_49;
    const wp::float32 var_50 = 1.0;
    wp::float32 var_51;
    const wp::float32 var_52 = 0.0;
    wp::float32 var_53;
    const wp::float32 var_54 = 0.0;
    wp::float32 var_55;
    const wp::float32 var_56 = 0.0;
    wp::float32 var_57;
    const wp::float32 var_58 = 1.0;
    wp::float32 var_59;
    const wp::float32 var_60 = 0.0;
    wp::float32 var_61;
    const wp::float32 var_62 = 0.0;
    wp::float32 var_63;
    const wp::float32 var_64 = 0.0;
    wp::float32 var_65;
    const wp::float32 var_66 = -1.0;
    wp::float32 var_67;
    wp::mat_t<3, 3, wp::float32> var_68;
    wp::mat_t<3, 3, wp::float32> var_69;
    wp::mat_t<3, 3, wp::float32> var_70;
    wp::mat_t<3, 3, wp::float32> var_71;
    wp::mat_t<3, 3, wp::float32> var_72;
    const wp::int32 var_73 = 0;
    const wp::int32 var_74 = 0;
    wp::float32 var_75;
    wp::float16 var_76;
    const wp::int32 var_77 = 0;
    const wp::int32 var_78 = 1;
    wp::float32 var_79;
    wp::float16 var_80;
    const wp::int32 var_81 = 0;
    const wp::int32 var_82 = 2;
    wp::float32 var_83;
    wp::float16 var_84;
    const wp::int32 var_85 = 1;
    const wp::int32 var_86 = 0;
    wp::float32 var_87;
    wp::float16 var_88;
    const wp::int32 var_89 = 1;
    const wp::int32 var_90 = 1;
    wp::float32 var_91;
    wp::float16 var_92;
    const wp::int32 var_93 = 1;
    const wp::int32 var_94 = 2;
    wp::float32 var_95;
    wp::float16 var_96;
    const wp::int32 var_97 = 2;
    const wp::int32 var_98 = 0;
    wp::float32 var_99;
    wp::float16 var_100;
    const wp::int32 var_101 = 2;
    const wp::int32 var_102 = 1;
    wp::float32 var_103;
    wp::float16 var_104;
    const wp::int32 var_105 = 2;
    const wp::int32 var_106 = 2;
    wp::float32 var_107;
    wp::float16 var_108;
    wp::mat_t<3, 3, wp::float16> var_109;
    //---------
    // forward
    // def compute_rotations_from_covariance(                                                 <L 274>
    // tid = wp.tid()                                                                         <L 282>
    var_0 = builtin_tid1d();
    // cov_in = cov_matrices[tid]                                                             <L 285>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // cov = wp.mat33(                                                                        <L 287>
    // wp.float32(cov_in[0, 0]), wp.float32(cov_in[0, 1]), wp.float32(cov_in[0, 2]),          <L 288>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::float32(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::float32(var_10);
    var_14 = wp::extract(var_2, var_12, var_13);
    var_15 = wp::float32(var_14);
    // wp.float32(cov_in[1, 0]), wp.float32(cov_in[1, 1]), wp.float32(cov_in[1, 2]),          <L 289>
    var_18 = wp::extract(var_2, var_16, var_17);
    var_19 = wp::float32(var_18);
    var_22 = wp::extract(var_2, var_20, var_21);
    var_23 = wp::float32(var_22);
    var_26 = wp::extract(var_2, var_24, var_25);
    var_27 = wp::float32(var_26);
    // wp.float32(cov_in[2, 0]), wp.float32(cov_in[2, 1]), wp.float32(cov_in[2, 2])           <L 290>
    var_30 = wp::extract(var_2, var_28, var_29);
    var_31 = wp::float32(var_30);
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::float32(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::float32(var_38);
    var_40 = wp::mat_t<3, 3, wp::float32>(var_7, var_11, var_15, var_19, var_23, var_27, var_31, var_35, var_39);
    // U = wp.mat33()                                                                         <L 294>
    var_41 = wp::mat_t<3, 3, wp::float32>();
    // S = wp.vec3()                                                                          <L 295>
    var_42 = wp::vec_t<3, wp::float32>();
    // V = wp.mat33()                                                                         <L 296>
    var_43 = wp::mat_t<3, 3, wp::float32>();
    // wp.svd3(cov, U, S, V)                                                                  <L 297>
    wp::svd3(var_40, var_41, var_42, var_43);
    // R = U * wp.transpose(V)                                                                <L 300>
    var_44 = wp::transpose(var_43);
    var_45 = wp::mul(var_41, var_44);
    // if wp.determinant(R) < wp.float32(0.0):                                                <L 303>
    var_46 = wp::determinant(var_45);
    var_48 = wp::float32(var_47);
    var_49 = (var_46 < var_48);
    if (var_49) {
        // correction = wp.mat33(                                                             <L 305>
        // wp.float32(1.0), wp.float32(0.0), wp.float32(0.0),                                 <L 306>
        var_51 = wp::float32(var_50);
        var_53 = wp::float32(var_52);
        var_55 = wp::float32(var_54);
        // wp.float32(0.0), wp.float32(1.0), wp.float32(0.0),                                 <L 307>
        var_57 = wp::float32(var_56);
        var_59 = wp::float32(var_58);
        var_61 = wp::float32(var_60);
        // wp.float32(0.0), wp.float32(0.0), wp.float32(-1.0)                                 <L 308>
        var_63 = wp::float32(var_62);
        var_65 = wp::float32(var_64);
        var_67 = wp::float32(var_66);
        var_68 = wp::mat_t<3, 3, wp::float32>(var_51, var_53, var_55, var_57, var_59, var_61, var_63, var_65, var_67);
        // R = U * correction * wp.transpose(V)                                               <L 311>
        var_69 = wp::mul(var_41, var_68);
        var_70 = wp::transpose(var_43);
        var_71 = wp::mul(var_69, var_70);
    }
    var_72 = wp::where(var_49, var_71, var_45);
    // out_rotations[tid] = dtype_mat(                                                        <L 315>
    // dtype_scalar(R[0, 0]), dtype_scalar(R[0, 1]), dtype_scalar(R[0, 2]),                   <L 316>
    var_75 = wp::extract(var_72, var_73, var_74);
    var_76 = wp::float16(var_75);
    var_79 = wp::extract(var_72, var_77, var_78);
    var_80 = wp::float16(var_79);
    var_83 = wp::extract(var_72, var_81, var_82);
    var_84 = wp::float16(var_83);
    // dtype_scalar(R[1, 0]), dtype_scalar(R[1, 1]), dtype_scalar(R[1, 2]),                   <L 317>
    var_87 = wp::extract(var_72, var_85, var_86);
    var_88 = wp::float16(var_87);
    var_91 = wp::extract(var_72, var_89, var_90);
    var_92 = wp::float16(var_91);
    var_95 = wp::extract(var_72, var_93, var_94);
    var_96 = wp::float16(var_95);
    // dtype_scalar(R[2, 0]), dtype_scalar(R[2, 1]), dtype_scalar(R[2, 2])                    <L 318>
    var_99 = wp::extract(var_72, var_97, var_98);
    var_100 = wp::float16(var_99);
    var_103 = wp::extract(var_72, var_101, var_102);
    var_104 = wp::float16(var_103);
    var_107 = wp::extract(var_72, var_105, var_106);
    var_108 = wp::float16(var_107);
    var_109 = wp::mat_t<3, 3, wp::float16>(var_76, var_80, var_84, var_88, var_92, var_96, var_100, var_104, var_108);
    // out_rotations[tid] = dtype_mat(                                                        <L 315>
    wp::array_store(var_out_rotations, var_0, var_109);
}



template <bool wp_linear_contiguous>
static void _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 wp_contiguous_args;
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float16>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float16>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float16>* var_1;
    wp::mat_t<3, 3, wp::float16> var_2;
    wp::mat_t<3, 3, wp::float16> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float16 var_6;
    wp::float32 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float16 var_10;
    wp::float32 var_11;
    const wp::int32 var_12 = 0;
    const wp::int32 var_13 = 2;
    wp::float16 var_14;
    wp::float32 var_15;
    const wp::int32 var_16 = 1;
    const wp::int32 var_17 = 0;
    wp::float16 var_18;
    wp::float32 var_19;
    const wp::int32 var_20 = 1;
    const wp::int32 var_21 = 1;
    wp::float16 var_22;
    wp::float32 var_23;
    const wp::int32 var_24 = 1;
    const wp::int32 var_25 = 2;
    wp::float16 var_26;
    wp::float32 var_27;
    const wp::int32 var_28 = 2;
    const wp::int32 var_29 = 0;
    wp::float16 var_30;
    wp::float32 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 1;
    wp::float16 var_34;
    wp::float32 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 2;
    wp::float16 var_38;
    wp::float32 var_39;
    wp::mat_t<3, 3, wp::float32> var_40;
    wp::mat_t<3, 3, wp::float32> var_41;
    wp::vec_t<3, wp::float32> var_42;
    wp::mat_t<3, 3, wp::float32> var_43;
    wp::mat_t<3, 3, wp::float32> var_44;
    wp::mat_t<3, 3, wp::float32> var_45;
    wp::float32 var_46;
    const wp::float32 var_47 = 0.0;
    wp::float32 var_48;
    bool var_49;
    const wp::float32 var_50 = 1.0;
    wp::float32 var_51;
    const wp::float32 var_52 = 0.0;
    wp::float32 var_53;
    const wp::float32 var_54 = 0.0;
    wp::float32 var_55;
    const wp::float32 var_56 = 0.0;
    wp::float32 var_57;
    const wp::float32 var_58 = 1.0;
    wp::float32 var_59;
    const wp::float32 var_60 = 0.0;
    wp::float32 var_61;
    const wp::float32 var_62 = 0.0;
    wp::float32 var_63;
    const wp::float32 var_64 = 0.0;
    wp::float32 var_65;
    const wp::float32 var_66 = -1.0;
    wp::float32 var_67;
    wp::mat_t<3, 3, wp::float32> var_68;
    wp::mat_t<3, 3, wp::float32> var_69;
    wp::mat_t<3, 3, wp::float32> var_70;
    wp::mat_t<3, 3, wp::float32> var_71;
    wp::mat_t<3, 3, wp::float32> var_72;
    const wp::int32 var_73 = 0;
    const wp::int32 var_74 = 0;
    wp::float32 var_75;
    wp::float16 var_76;
    const wp::int32 var_77 = 0;
    const wp::int32 var_78 = 1;
    wp::float32 var_79;
    wp::float16 var_80;
    const wp::int32 var_81 = 0;
    const wp::int32 var_82 = 2;
    wp::float32 var_83;
    wp::float16 var_84;
    const wp::int32 var_85 = 1;
    const wp::int32 var_86 = 0;
    wp::float32 var_87;
    wp::float16 var_88;
    const wp::int32 var_89 = 1;
    const wp::int32 var_90 = 1;
    wp::float32 var_91;
    wp::float16 var_92;
    const wp::int32 var_93 = 1;
    const wp::int32 var_94 = 2;
    wp::float32 var_95;
    wp::float16 var_96;
    const wp::int32 var_97 = 2;
    const wp::int32 var_98 = 0;
    wp::float32 var_99;
    wp::float16 var_100;
    const wp::int32 var_101 = 2;
    const wp::int32 var_102 = 1;
    wp::float32 var_103;
    wp::float16 var_104;
    const wp::int32 var_105 = 2;
    const wp::int32 var_106 = 2;
    wp::float32 var_107;
    wp::float16 var_108;
    wp::mat_t<3, 3, wp::float16> var_109;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::mat_t<3, 3, wp::float16> adj_1 = {};
    wp::mat_t<3, 3, wp::float16> adj_2 = {};
    wp::mat_t<3, 3, wp::float16> adj_3 = {};
    wp::int32 adj_4 = {};
    wp::int32 adj_5 = {};
    wp::float16 adj_6 = {};
    wp::float32 adj_7 = {};
    wp::int32 adj_8 = {};
    wp::int32 adj_9 = {};
    wp::float16 adj_10 = {};
    wp::float32 adj_11 = {};
    wp::int32 adj_12 = {};
    wp::int32 adj_13 = {};
    wp::float16 adj_14 = {};
    wp::float32 adj_15 = {};
    wp::int32 adj_16 = {};
    wp::int32 adj_17 = {};
    wp::float16 adj_18 = {};
    wp::float32 adj_19 = {};
    wp::int32 adj_20 = {};
    wp::int32 adj_21 = {};
    wp::float16 adj_22 = {};
    wp::float32 adj_23 = {};
    wp::int32 adj_24 = {};
    wp::int32 adj_25 = {};
    wp::float16 adj_26 = {};
    wp::float32 adj_27 = {};
    wp::int32 adj_28 = {};
    wp::int32 adj_29 = {};
    wp::float16 adj_30 = {};
    wp::float32 adj_31 = {};
    wp::int32 adj_32 = {};
    wp::int32 adj_33 = {};
    wp::float16 adj_34 = {};
    wp::float32 adj_35 = {};
    wp::int32 adj_36 = {};
    wp::int32 adj_37 = {};
    wp::float16 adj_38 = {};
    wp::float32 adj_39 = {};
    wp::mat_t<3, 3, wp::float32> adj_40 = {};
    wp::mat_t<3, 3, wp::float32> adj_41 = {};
    wp::vec_t<3, wp::float32> adj_42 = {};
    wp::mat_t<3, 3, wp::float32> adj_43 = {};
    wp::mat_t<3, 3, wp::float32> adj_44 = {};
    wp::mat_t<3, 3, wp::float32> adj_45 = {};
    wp::float32 adj_46 = {};
    wp::float32 adj_47 = {};
    wp::float32 adj_48 = {};
    bool adj_49 = {};
    wp::float32 adj_50 = {};
    wp::float32 adj_51 = {};
    wp::float32 adj_52 = {};
    wp::float32 adj_53 = {};
    wp::float32 adj_54 = {};
    wp::float32 adj_55 = {};
    wp::float32 adj_56 = {};
    wp::float32 adj_57 = {};
    wp::float32 adj_58 = {};
    wp::float32 adj_59 = {};
    wp::float32 adj_60 = {};
    wp::float32 adj_61 = {};
    wp::float32 adj_62 = {};
    wp::float32 adj_63 = {};
    wp::float32 adj_64 = {};
    wp::float32 adj_65 = {};
    wp::float32 adj_66 = {};
    wp::float32 adj_67 = {};
    wp::mat_t<3, 3, wp::float32> adj_68 = {};
    wp::mat_t<3, 3, wp::float32> adj_69 = {};
    wp::mat_t<3, 3, wp::float32> adj_70 = {};
    wp::mat_t<3, 3, wp::float32> adj_71 = {};
    wp::mat_t<3, 3, wp::float32> adj_72 = {};
    wp::int32 adj_73 = {};
    wp::int32 adj_74 = {};
    wp::float32 adj_75 = {};
    wp::float16 adj_76 = {};
    wp::int32 adj_77 = {};
    wp::int32 adj_78 = {};
    wp::float32 adj_79 = {};
    wp::float16 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::int32 adj_82 = {};
    wp::float32 adj_83 = {};
    wp::float16 adj_84 = {};
    wp::int32 adj_85 = {};
    wp::int32 adj_86 = {};
    wp::float32 adj_87 = {};
    wp::float16 adj_88 = {};
    wp::int32 adj_89 = {};
    wp::int32 adj_90 = {};
    wp::float32 adj_91 = {};
    wp::float16 adj_92 = {};
    wp::int32 adj_93 = {};
    wp::int32 adj_94 = {};
    wp::float32 adj_95 = {};
    wp::float16 adj_96 = {};
    wp::int32 adj_97 = {};
    wp::int32 adj_98 = {};
    wp::float32 adj_99 = {};
    wp::float16 adj_100 = {};
    wp::int32 adj_101 = {};
    wp::int32 adj_102 = {};
    wp::float32 adj_103 = {};
    wp::float16 adj_104 = {};
    wp::int32 adj_105 = {};
    wp::int32 adj_106 = {};
    wp::float32 adj_107 = {};
    wp::float16 adj_108 = {};
    wp::mat_t<3, 3, wp::float16> adj_109 = {};
    //---------
    // forward
    // def compute_rotations_from_covariance(                                                 <L 274>
    // tid = wp.tid()                                                                         <L 282>
    var_0 = builtin_tid1d();
    // cov_in = cov_matrices[tid]                                                             <L 285>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // cov = wp.mat33(                                                                        <L 287>
    // wp.float32(cov_in[0, 0]), wp.float32(cov_in[0, 1]), wp.float32(cov_in[0, 2]),          <L 288>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::float32(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::float32(var_10);
    var_14 = wp::extract(var_2, var_12, var_13);
    var_15 = wp::float32(var_14);
    // wp.float32(cov_in[1, 0]), wp.float32(cov_in[1, 1]), wp.float32(cov_in[1, 2]),          <L 289>
    var_18 = wp::extract(var_2, var_16, var_17);
    var_19 = wp::float32(var_18);
    var_22 = wp::extract(var_2, var_20, var_21);
    var_23 = wp::float32(var_22);
    var_26 = wp::extract(var_2, var_24, var_25);
    var_27 = wp::float32(var_26);
    // wp.float32(cov_in[2, 0]), wp.float32(cov_in[2, 1]), wp.float32(cov_in[2, 2])           <L 290>
    var_30 = wp::extract(var_2, var_28, var_29);
    var_31 = wp::float32(var_30);
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::float32(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::float32(var_38);
    var_40 = wp::mat_t<3, 3, wp::float32>(var_7, var_11, var_15, var_19, var_23, var_27, var_31, var_35, var_39);
    // U = wp.mat33()                                                                         <L 294>
    var_41 = wp::mat_t<3, 3, wp::float32>();
    // S = wp.vec3()                                                                          <L 295>
    var_42 = wp::vec_t<3, wp::float32>();
    // V = wp.mat33()                                                                         <L 296>
    var_43 = wp::mat_t<3, 3, wp::float32>();
    // wp.svd3(cov, U, S, V)                                                                  <L 297>
    wp::svd3(var_40, var_41, var_42, var_43);
    // R = U * wp.transpose(V)                                                                <L 300>
    var_44 = wp::transpose(var_43);
    var_45 = wp::mul(var_41, var_44);
    // if wp.determinant(R) < wp.float32(0.0):                                                <L 303>
    var_46 = wp::determinant(var_45);
    var_48 = wp::float32(var_47);
    var_49 = (var_46 < var_48);
    if (var_49) {
        // correction = wp.mat33(                                                             <L 305>
        // wp.float32(1.0), wp.float32(0.0), wp.float32(0.0),                                 <L 306>
        var_51 = wp::float32(var_50);
        var_53 = wp::float32(var_52);
        var_55 = wp::float32(var_54);
        // wp.float32(0.0), wp.float32(1.0), wp.float32(0.0),                                 <L 307>
        var_57 = wp::float32(var_56);
        var_59 = wp::float32(var_58);
        var_61 = wp::float32(var_60);
        // wp.float32(0.0), wp.float32(0.0), wp.float32(-1.0)                                 <L 308>
        var_63 = wp::float32(var_62);
        var_65 = wp::float32(var_64);
        var_67 = wp::float32(var_66);
        var_68 = wp::mat_t<3, 3, wp::float32>(var_51, var_53, var_55, var_57, var_59, var_61, var_63, var_65, var_67);
        // R = U * correction * wp.transpose(V)                                               <L 311>
        var_69 = wp::mul(var_41, var_68);
        var_70 = wp::transpose(var_43);
        var_71 = wp::mul(var_69, var_70);
    }
    var_72 = wp::where(var_49, var_71, var_45);
    // out_rotations[tid] = dtype_mat(                                                        <L 315>
    // dtype_scalar(R[0, 0]), dtype_scalar(R[0, 1]), dtype_scalar(R[0, 2]),                   <L 316>
    var_75 = wp::extract(var_72, var_73, var_74);
    var_76 = wp::float16(var_75);
    var_79 = wp::extract(var_72, var_77, var_78);
    var_80 = wp::float16(var_79);
    var_83 = wp::extract(var_72, var_81, var_82);
    var_84 = wp::float16(var_83);
    // dtype_scalar(R[1, 0]), dtype_scalar(R[1, 1]), dtype_scalar(R[1, 2]),                   <L 317>
    var_87 = wp::extract(var_72, var_85, var_86);
    var_88 = wp::float16(var_87);
    var_91 = wp::extract(var_72, var_89, var_90);
    var_92 = wp::float16(var_91);
    var_95 = wp::extract(var_72, var_93, var_94);
    var_96 = wp::float16(var_95);
    // dtype_scalar(R[2, 0]), dtype_scalar(R[2, 1]), dtype_scalar(R[2, 2])                    <L 318>
    var_99 = wp::extract(var_72, var_97, var_98);
    var_100 = wp::float16(var_99);
    var_103 = wp::extract(var_72, var_101, var_102);
    var_104 = wp::float16(var_103);
    var_107 = wp::extract(var_72, var_105, var_106);
    var_108 = wp::float16(var_107);
    var_109 = wp::mat_t<3, 3, wp::float16>(var_76, var_80, var_84, var_88, var_92, var_96, var_100, var_104, var_108);
    // out_rotations[tid] = dtype_mat(                                                        <L 315>
    // wp::array_store(var_out_rotations, var_0, var_109);
    //---------
    // reverse
    wp::adj_array_store(var_out_rotations, var_0, var_109, adj_out_rotations, adj_0, adj_109);
    // adj: out_rotations[tid] = dtype_mat(                                                   <L 315>
    wp::adj_mat_t(var_76, var_80, var_84, var_88, var_92, var_96, var_100, var_104, var_108, adj_76, adj_80, adj_84, adj_88, adj_92, adj_96, adj_100, adj_104, adj_108, adj_109);
    wp::adj_float16(var_107, adj_107, adj_108);
    wp::adj_extract(var_72, var_105, var_106, adj_72, adj_105, adj_106, adj_107);
    wp::adj_float16(var_103, adj_103, adj_104);
    wp::adj_extract(var_72, var_101, var_102, adj_72, adj_101, adj_102, adj_103);
    wp::adj_float16(var_99, adj_99, adj_100);
    wp::adj_extract(var_72, var_97, var_98, adj_72, adj_97, adj_98, adj_99);
    // adj: dtype_scalar(R[2, 0]), dtype_scalar(R[2, 1]), dtype_scalar(R[2, 2])               <L 318>
    wp::adj_float16(var_95, adj_95, adj_96);
    wp::adj_extract(var_72, var_93, var_94, adj_72, adj_93, adj_94, adj_95);
    wp::adj_float16(var_91, adj_91, adj_92);
    wp::adj_extract(var_72, var_89, var_90, adj_72, adj_89, adj_90, adj_91);
    wp::adj_float16(var_87, adj_87, adj_88);
    wp::adj_extract(var_72, var_85, var_86, adj_72, adj_85, adj_86, adj_87);
    // adj: dtype_scalar(R[1, 0]), dtype_scalar(R[1, 1]), dtype_scalar(R[1, 2]),              <L 317>
    wp::adj_float16(var_83, adj_83, adj_84);
    wp::adj_extract(var_72, var_81, var_82, adj_72, adj_81, adj_82, adj_83);
    wp::adj_float16(var_79, adj_79, adj_80);
    wp::adj_extract(var_72, var_77, var_78, adj_72, adj_77, adj_78, adj_79);
    wp::adj_float16(var_75, adj_75, adj_76);
    wp::adj_extract(var_72, var_73, var_74, adj_72, adj_73, adj_74, adj_75);
    // adj: dtype_scalar(R[0, 0]), dtype_scalar(R[0, 1]), dtype_scalar(R[0, 2]),              <L 316>
    // adj: out_rotations[tid] = dtype_mat(                                                   <L 315>
    wp::adj_where(var_49, var_71, var_45, adj_49, adj_71, adj_45, adj_72);
    if (var_49) {
        wp::adj_mul(var_69, var_70, adj_69, adj_70, adj_71);
        wp::adj_transpose(var_43, adj_43, adj_70);
        wp::adj_mul(var_41, var_68, adj_41, adj_68, adj_69);
        // adj: R = U * correction * wp.transpose(V)                                          <L 311>
        wp::adj_mat_t(var_51, var_53, var_55, var_57, var_59, var_61, var_63, var_65, var_67, adj_51, adj_53, adj_55, adj_57, adj_59, adj_61, adj_63, adj_65, adj_67, adj_68);
        wp::adj_float32(var_66, adj_66, adj_67);
        wp::adj_float32(var_64, adj_64, adj_65);
        wp::adj_float32(var_62, adj_62, adj_63);
        // adj: wp.float32(0.0), wp.float32(0.0), wp.float32(-1.0)                            <L 308>
        wp::adj_float32(var_60, adj_60, adj_61);
        wp::adj_float32(var_58, adj_58, adj_59);
        wp::adj_float32(var_56, adj_56, adj_57);
        // adj: wp.float32(0.0), wp.float32(1.0), wp.float32(0.0),                            <L 307>
        wp::adj_float32(var_54, adj_54, adj_55);
        wp::adj_float32(var_52, adj_52, adj_53);
        wp::adj_float32(var_50, adj_50, adj_51);
        // adj: wp.float32(1.0), wp.float32(0.0), wp.float32(0.0),                            <L 306>
        // adj: correction = wp.mat33(                                                        <L 305>
    }
    wp::adj_float32(var_47, adj_47, adj_48);
    wp::adj_determinant(var_45, adj_45, adj_46);
    // adj: if wp.determinant(R) < wp.float32(0.0):                                           <L 303>
    wp::adj_mul(var_41, var_44, adj_41, adj_44, adj_45);
    wp::adj_transpose(var_43, adj_43, adj_44);
    // adj: R = U * wp.transpose(V)                                                           <L 300>
    wp::adj_svd3(var_40, var_41, var_42, var_43, adj_40, adj_41, adj_42, adj_43);
    // adj: wp.svd3(cov, U, S, V)                                                             <L 297>
    // adj: V = wp.mat33()                                                                    <L 296>
    // adj: S = wp.vec3()                                                                     <L 295>
    // adj: U = wp.mat33()                                                                    <L 294>
    wp::adj_mat_t(var_7, var_11, var_15, var_19, var_23, var_27, var_31, var_35, var_39, adj_7, adj_11, adj_15, adj_19, adj_23, adj_27, adj_31, adj_35, adj_39, adj_40);
    wp::adj_float32(var_38, adj_38, adj_39);
    wp::adj_extract(var_2, var_36, var_37, adj_2, adj_36, adj_37, adj_38);
    wp::adj_float32(var_34, adj_34, adj_35);
    wp::adj_extract(var_2, var_32, var_33, adj_2, adj_32, adj_33, adj_34);
    wp::adj_float32(var_30, adj_30, adj_31);
    wp::adj_extract(var_2, var_28, var_29, adj_2, adj_28, adj_29, adj_30);
    // adj: wp.float32(cov_in[2, 0]), wp.float32(cov_in[2, 1]), wp.float32(cov_in[2, 2])      <L 290>
    wp::adj_float32(var_26, adj_26, adj_27);
    wp::adj_extract(var_2, var_24, var_25, adj_2, adj_24, adj_25, adj_26);
    wp::adj_float32(var_22, adj_22, adj_23);
    wp::adj_extract(var_2, var_20, var_21, adj_2, adj_20, adj_21, adj_22);
    wp::adj_float32(var_18, adj_18, adj_19);
    wp::adj_extract(var_2, var_16, var_17, adj_2, adj_16, adj_17, adj_18);
    // adj: wp.float32(cov_in[1, 0]), wp.float32(cov_in[1, 1]), wp.float32(cov_in[1, 2]),     <L 289>
    wp::adj_float32(var_14, adj_14, adj_15);
    wp::adj_extract(var_2, var_12, var_13, adj_2, adj_12, adj_13, adj_14);
    wp::adj_float32(var_10, adj_10, adj_11);
    wp::adj_extract(var_2, var_8, var_9, adj_2, adj_8, adj_9, adj_10);
    wp::adj_float32(var_6, adj_6, adj_7);
    wp::adj_extract(var_2, var_4, var_5, adj_2, adj_4, adj_5, adj_6);
    // adj: wp.float32(cov_in[0, 0]), wp.float32(cov_in[0, 1]), wp.float32(cov_in[0, 2]),     <L 288>
    // adj: cov = wp.mat33(                                                                   <L 287>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_cov_matrices, var_0, adj_cov_matrices, adj_0, adj_1);
    // adj: cov_in = cov_matrices[tid]                                                        <L 285>
    // adj: tid = wp.tid()                                                                    <L 282>
    // adj: def compute_rotations_from_covariance(                                            <L 274>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)));
    if (wp_linear_contiguous)
        _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_args)
{
    _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float16>)));
    if (wp_linear_contiguous)
        _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_args,
    wp_args__create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32 *_wp_adj_args)
{
    _create_svd_kernel__locals__compute_rotations_from_covariance_ce7ffc32_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 {
    wp::array_t<wp::mat_t<3, 3, wp::float64>> cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> out_rotations;
};


template <bool wp_linear_contiguous>
static void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_out_rotations = _wp_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float64>* var_1;
    wp::mat_t<3, 3, wp::float64> var_2;
    wp::mat_t<3, 3, wp::float64> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float64 var_6;
    wp::float64 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float64 var_10;
    wp::float64 var_11;
    wp::float64 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float64 var_15;
    wp::float64 var_16;
    wp::float64 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float64 var_20;
    wp::float64 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float64 var_24;
    wp::float64 var_25;
    wp::float64 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float64 var_29;
    wp::float64 var_30;
    wp::float64 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float64 var_34;
    wp::float64 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float64 var_38;
    wp::float64 var_39;
    wp::float64 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float64 var_43;
    wp::float64 var_44;
    wp::float64 var_45;
    wp::float64 var_46;
    wp::float64 var_47;
    wp::float64 var_48;
    wp::float64 var_49;
    wp::mat_t<3, 3, wp::float64> var_50;
    wp::int32 var_51;
    wp::int32 var_52;
    wp::mat_t<3, 3, wp::float64> var_53;
    wp::mat_t<3, 3, wp::float64> var_54;
    wp::float64 var_55;
    const wp::int32 var_56 = 0;
    const wp::int32 var_57 = 0;
    wp::float64 var_58;
    wp::float64 var_59;
    const wp::int32 var_60 = 0;
    const wp::int32 var_61 = 1;
    wp::float64 var_62;
    wp::float64 var_63;
    const wp::int32 var_64 = 0;
    const wp::int32 var_65 = 2;
    wp::float64 var_66;
    wp::float64 var_67;
    const wp::int32 var_68 = 1;
    const wp::int32 var_69 = 0;
    wp::float64 var_70;
    wp::float64 var_71;
    wp::float64 var_72;
    const wp::int32 var_73 = 1;
    const wp::int32 var_74 = 1;
    wp::float64 var_75;
    wp::float64 var_76;
    const wp::int32 var_77 = 1;
    const wp::int32 var_78 = 2;
    wp::float64 var_79;
    wp::float64 var_80;
    const wp::int32 var_81 = 2;
    const wp::int32 var_82 = 0;
    wp::float64 var_83;
    wp::float64 var_84;
    const wp::int32 var_85 = 2;
    const wp::int32 var_86 = 1;
    wp::float64 var_87;
    wp::float64 var_88;
    wp::float64 var_89;
    const wp::int32 var_90 = 2;
    const wp::int32 var_91 = 2;
    wp::float64 var_92;
    wp::float64 var_93;
    wp::mat_t<3, 3, wp::float64> var_94;
    wp::mat_t<3, 3, wp::float64> var_95;
    wp::float64 var_96;
    wp::mat_t<3, 3, wp::float64> var_97;
    wp::float64 var_98;
    wp::float64 var_99;
    bool var_100;
    wp::float64 var_101;
    wp::float64 var_102;
    wp::float64 var_103;
    const wp::int32 var_104 = 0;
    const wp::int32 var_105 = 2;
    wp::float64 var_106;
    wp::float64 var_107;
    const wp::int32 var_108 = 1;
    const wp::int32 var_109 = 2;
    wp::float64 var_110;
    wp::float64 var_111;
    const wp::int32 var_112 = 2;
    const wp::int32 var_113 = 2;
    wp::float64 var_114;
    wp::float64 var_115;
    const wp::int32 var_116 = 0;
    const wp::int32 var_117 = 0;
    wp::float64 var_118;
    const wp::int32 var_119 = 0;
    const wp::int32 var_120 = 1;
    wp::float64 var_121;
    const wp::int32 var_122 = 1;
    const wp::int32 var_123 = 0;
    wp::float64 var_124;
    const wp::int32 var_125 = 1;
    const wp::int32 var_126 = 1;
    wp::float64 var_127;
    const wp::int32 var_128 = 2;
    const wp::int32 var_129 = 0;
    wp::float64 var_130;
    const wp::int32 var_131 = 2;
    const wp::int32 var_132 = 1;
    wp::float64 var_133;
    wp::mat_t<3, 3, wp::float64> var_134;
    //---------
    // forward
    // def compute_rotations_newton_schulz(                                                   <L 374>
    // tid = wp.tid()                                                                         <L 383>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 385>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 389>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 390>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 391>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // max_sum = wp.max(row0_sum, wp.max(row1_sum, row2_sum))                                 <L 392>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    // scale = dtype_scalar(1.0) / max_sum  # Safe, no sqrt needed                            <L 394>
    var_48 = 1.0;
    var_49 = wp::div(var_48, var_47);
    // R = H * scale                                                                          <L 396>
    var_50 = wp::mul(var_2, var_49);
    // for _ in range(30):                                                                    <L 402>
    var_51 = 0;
    start_for_0:;
        if (var_51 >= 30) goto end_for_0;
        var_52 = var_51;
        var_51 += 1;
        // RT_R = wp.transpose(R) * R                                                         <L 403>
        var_53 = wp::transpose(var_50);
        var_54 = wp::mul(var_53, var_50);
        // term = dtype_mat(                                                                  <L 407>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 408>
        var_55 = 3.0;
        var_58 = wp::extract(var_54, var_56, var_57);
        var_59 = wp::sub(var_55, var_58);
        var_62 = wp::extract(var_54, var_60, var_61);
        var_63 = wp::neg(var_62);
        var_66 = wp::extract(var_54, var_64, var_65);
        var_67 = wp::neg(var_66);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 409>
        var_70 = wp::extract(var_54, var_68, var_69);
        var_71 = wp::neg(var_70);
        var_72 = 3.0;
        var_75 = wp::extract(var_54, var_73, var_74);
        var_76 = wp::sub(var_72, var_75);
        var_79 = wp::extract(var_54, var_77, var_78);
        var_80 = wp::neg(var_79);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2]                           <L 410>
        var_83 = wp::extract(var_54, var_81, var_82);
        var_84 = wp::neg(var_83);
        var_87 = wp::extract(var_54, var_85, var_86);
        var_88 = wp::neg(var_87);
        var_89 = 3.0;
        var_92 = wp::extract(var_54, var_90, var_91);
        var_93 = wp::sub(var_89, var_92);
        var_94 = wp::mat_t<3, 3, wp::float64>(var_59, var_63, var_67, var_71, var_76, var_80, var_84, var_88, var_93);
        // R = R * term * dtype_scalar(0.5)                                                   <L 415>
        var_95 = wp::mul(var_50, var_94);
        var_96 = 0.5;
        var_97 = wp::mul(var_95, var_96);
        wp::assign(var_50, var_97);
        goto start_for_0;
    end_for_0:;
    // det = wp.determinant(R)                                                                <L 418>
    var_98 = wp::determinant(var_50);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 424>
    var_99 = 0.0;
    var_100 = (var_98 < var_99);
    var_101 = -1.0;
    var_102 = 1.0;
    var_103 = wp::where(var_100, var_101, var_102);
    // c02 = R[0, 2] * sign_factor                                                            <L 428>
    var_106 = wp::extract(var_50, var_104, var_105);
    var_107 = wp::mul(var_106, var_103);
    // c12 = R[1, 2] * sign_factor                                                            <L 429>
    var_110 = wp::extract(var_50, var_108, var_109);
    var_111 = wp::mul(var_110, var_103);
    // c22 = R[2, 2] * sign_factor                                                            <L 430>
    var_114 = wp::extract(var_50, var_112, var_113);
    var_115 = wp::mul(var_114, var_103);
    // R = dtype_mat(                                                                         <L 434>
    // R[0,0], R[0,1], c02,                                                                   <L 435>
    var_118 = wp::extract(var_50, var_116, var_117);
    var_121 = wp::extract(var_50, var_119, var_120);
    // R[1,0], R[1,1], c12,                                                                   <L 436>
    var_124 = wp::extract(var_50, var_122, var_123);
    var_127 = wp::extract(var_50, var_125, var_126);
    // R[2,0], R[2,1], c22                                                                    <L 437>
    var_130 = wp::extract(var_50, var_128, var_129);
    var_133 = wp::extract(var_50, var_131, var_132);
    var_134 = wp::mat_t<3, 3, wp::float64>(var_118, var_121, var_107, var_124, var_127, var_111, var_130, var_133, var_115);
    // out_rotations[tid] = R                                                                 <L 441>
    wp::array_store(var_out_rotations, var_0, var_134);
}



template <bool wp_linear_contiguous>
static void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 wp_contiguous_args;
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_adj_args.out_rotations.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_out_rotations = _wp_args->out_rotations;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> adj_out_rotations = _wp_adj_args->out_rotations;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::mat_t<3, 3, wp::float64>* var_1;
    wp::mat_t<3, 3, wp::float64> var_2;
    wp::mat_t<3, 3, wp::float64> var_3;
    const wp::int32 var_4 = 0;
    const wp::int32 var_5 = 0;
    wp::float64 var_6;
    wp::float64 var_7;
    const wp::int32 var_8 = 0;
    const wp::int32 var_9 = 1;
    wp::float64 var_10;
    wp::float64 var_11;
    wp::float64 var_12;
    const wp::int32 var_13 = 0;
    const wp::int32 var_14 = 2;
    wp::float64 var_15;
    wp::float64 var_16;
    wp::float64 var_17;
    const wp::int32 var_18 = 1;
    const wp::int32 var_19 = 0;
    wp::float64 var_20;
    wp::float64 var_21;
    const wp::int32 var_22 = 1;
    const wp::int32 var_23 = 1;
    wp::float64 var_24;
    wp::float64 var_25;
    wp::float64 var_26;
    const wp::int32 var_27 = 1;
    const wp::int32 var_28 = 2;
    wp::float64 var_29;
    wp::float64 var_30;
    wp::float64 var_31;
    const wp::int32 var_32 = 2;
    const wp::int32 var_33 = 0;
    wp::float64 var_34;
    wp::float64 var_35;
    const wp::int32 var_36 = 2;
    const wp::int32 var_37 = 1;
    wp::float64 var_38;
    wp::float64 var_39;
    wp::float64 var_40;
    const wp::int32 var_41 = 2;
    const wp::int32 var_42 = 2;
    wp::float64 var_43;
    wp::float64 var_44;
    wp::float64 var_45;
    wp::float64 var_46;
    wp::float64 var_47;
    wp::float64 var_48;
    wp::float64 var_49;
    wp::mat_t<3, 3, wp::float64> var_50;
    wp::int32 var_51;
    wp::int32 var_52;
    wp::mat_t<3, 3, wp::float64> var_53;
    wp::mat_t<3, 3, wp::float64> var_54;
    wp::float64 var_55;
    const wp::int32 var_56 = 0;
    const wp::int32 var_57 = 0;
    wp::float64 var_58;
    wp::float64 var_59;
    const wp::int32 var_60 = 0;
    const wp::int32 var_61 = 1;
    wp::float64 var_62;
    wp::float64 var_63;
    const wp::int32 var_64 = 0;
    const wp::int32 var_65 = 2;
    wp::float64 var_66;
    wp::float64 var_67;
    const wp::int32 var_68 = 1;
    const wp::int32 var_69 = 0;
    wp::float64 var_70;
    wp::float64 var_71;
    wp::float64 var_72;
    const wp::int32 var_73 = 1;
    const wp::int32 var_74 = 1;
    wp::float64 var_75;
    wp::float64 var_76;
    const wp::int32 var_77 = 1;
    const wp::int32 var_78 = 2;
    wp::float64 var_79;
    wp::float64 var_80;
    const wp::int32 var_81 = 2;
    const wp::int32 var_82 = 0;
    wp::float64 var_83;
    wp::float64 var_84;
    const wp::int32 var_85 = 2;
    const wp::int32 var_86 = 1;
    wp::float64 var_87;
    wp::float64 var_88;
    wp::float64 var_89;
    const wp::int32 var_90 = 2;
    const wp::int32 var_91 = 2;
    wp::float64 var_92;
    wp::float64 var_93;
    wp::mat_t<3, 3, wp::float64> var_94;
    wp::mat_t<3, 3, wp::float64> var_95;
    wp::float64 var_96;
    wp::mat_t<3, 3, wp::float64> var_97;
    wp::float64 var_98;
    wp::float64 var_99;
    bool var_100;
    wp::float64 var_101;
    wp::float64 var_102;
    wp::float64 var_103;
    const wp::int32 var_104 = 0;
    const wp::int32 var_105 = 2;
    wp::float64 var_106;
    wp::float64 var_107;
    const wp::int32 var_108 = 1;
    const wp::int32 var_109 = 2;
    wp::float64 var_110;
    wp::float64 var_111;
    const wp::int32 var_112 = 2;
    const wp::int32 var_113 = 2;
    wp::float64 var_114;
    wp::float64 var_115;
    const wp::int32 var_116 = 0;
    const wp::int32 var_117 = 0;
    wp::float64 var_118;
    const wp::int32 var_119 = 0;
    const wp::int32 var_120 = 1;
    wp::float64 var_121;
    const wp::int32 var_122 = 1;
    const wp::int32 var_123 = 0;
    wp::float64 var_124;
    const wp::int32 var_125 = 1;
    const wp::int32 var_126 = 1;
    wp::float64 var_127;
    const wp::int32 var_128 = 2;
    const wp::int32 var_129 = 0;
    wp::float64 var_130;
    const wp::int32 var_131 = 2;
    const wp::int32 var_132 = 1;
    wp::float64 var_133;
    wp::mat_t<3, 3, wp::float64> var_134;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::mat_t<3, 3, wp::float64> adj_1 = {};
    wp::mat_t<3, 3, wp::float64> adj_2 = {};
    wp::mat_t<3, 3, wp::float64> adj_3 = {};
    wp::int32 adj_4 = {};
    wp::int32 adj_5 = {};
    wp::float64 adj_6 = {};
    wp::float64 adj_7 = {};
    wp::int32 adj_8 = {};
    wp::int32 adj_9 = {};
    wp::float64 adj_10 = {};
    wp::float64 adj_11 = {};
    wp::float64 adj_12 = {};
    wp::int32 adj_13 = {};
    wp::int32 adj_14 = {};
    wp::float64 adj_15 = {};
    wp::float64 adj_16 = {};
    wp::float64 adj_17 = {};
    wp::int32 adj_18 = {};
    wp::int32 adj_19 = {};
    wp::float64 adj_20 = {};
    wp::float64 adj_21 = {};
    wp::int32 adj_22 = {};
    wp::int32 adj_23 = {};
    wp::float64 adj_24 = {};
    wp::float64 adj_25 = {};
    wp::float64 adj_26 = {};
    wp::int32 adj_27 = {};
    wp::int32 adj_28 = {};
    wp::float64 adj_29 = {};
    wp::float64 adj_30 = {};
    wp::float64 adj_31 = {};
    wp::int32 adj_32 = {};
    wp::int32 adj_33 = {};
    wp::float64 adj_34 = {};
    wp::float64 adj_35 = {};
    wp::int32 adj_36 = {};
    wp::int32 adj_37 = {};
    wp::float64 adj_38 = {};
    wp::float64 adj_39 = {};
    wp::float64 adj_40 = {};
    wp::int32 adj_41 = {};
    wp::int32 adj_42 = {};
    wp::float64 adj_43 = {};
    wp::float64 adj_44 = {};
    wp::float64 adj_45 = {};
    wp::float64 adj_46 = {};
    wp::float64 adj_47 = {};
    wp::float64 adj_48 = {};
    wp::float64 adj_49 = {};
    wp::mat_t<3, 3, wp::float64> adj_50 = {};
    wp::int32 adj_51 = {};
    wp::int32 adj_52 = {};
    wp::mat_t<3, 3, wp::float64> adj_53 = {};
    wp::mat_t<3, 3, wp::float64> adj_54 = {};
    wp::float64 adj_55 = {};
    wp::int32 adj_56 = {};
    wp::int32 adj_57 = {};
    wp::float64 adj_58 = {};
    wp::float64 adj_59 = {};
    wp::int32 adj_60 = {};
    wp::int32 adj_61 = {};
    wp::float64 adj_62 = {};
    wp::float64 adj_63 = {};
    wp::int32 adj_64 = {};
    wp::int32 adj_65 = {};
    wp::float64 adj_66 = {};
    wp::float64 adj_67 = {};
    wp::int32 adj_68 = {};
    wp::int32 adj_69 = {};
    wp::float64 adj_70 = {};
    wp::float64 adj_71 = {};
    wp::float64 adj_72 = {};
    wp::int32 adj_73 = {};
    wp::int32 adj_74 = {};
    wp::float64 adj_75 = {};
    wp::float64 adj_76 = {};
    wp::int32 adj_77 = {};
    wp::int32 adj_78 = {};
    wp::float64 adj_79 = {};
    wp::float64 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::int32 adj_82 = {};
    wp::float64 adj_83 = {};
    wp::float64 adj_84 = {};
    wp::int32 adj_85 = {};
    wp::int32 adj_86 = {};
    wp::float64 adj_87 = {};
    wp::float64 adj_88 = {};
    wp::float64 adj_89 = {};
    wp::int32 adj_90 = {};
    wp::int32 adj_91 = {};
    wp::float64 adj_92 = {};
    wp::float64 adj_93 = {};
    wp::mat_t<3, 3, wp::float64> adj_94 = {};
    wp::mat_t<3, 3, wp::float64> adj_95 = {};
    wp::float64 adj_96 = {};
    wp::mat_t<3, 3, wp::float64> adj_97 = {};
    wp::float64 adj_98 = {};
    wp::float64 adj_99 = {};
    bool adj_100 = {};
    wp::float64 adj_101 = {};
    wp::float64 adj_102 = {};
    wp::float64 adj_103 = {};
    wp::int32 adj_104 = {};
    wp::int32 adj_105 = {};
    wp::float64 adj_106 = {};
    wp::float64 adj_107 = {};
    wp::int32 adj_108 = {};
    wp::int32 adj_109 = {};
    wp::float64 adj_110 = {};
    wp::float64 adj_111 = {};
    wp::int32 adj_112 = {};
    wp::int32 adj_113 = {};
    wp::float64 adj_114 = {};
    wp::float64 adj_115 = {};
    wp::int32 adj_116 = {};
    wp::int32 adj_117 = {};
    wp::float64 adj_118 = {};
    wp::int32 adj_119 = {};
    wp::int32 adj_120 = {};
    wp::float64 adj_121 = {};
    wp::int32 adj_122 = {};
    wp::int32 adj_123 = {};
    wp::float64 adj_124 = {};
    wp::int32 adj_125 = {};
    wp::int32 adj_126 = {};
    wp::float64 adj_127 = {};
    wp::int32 adj_128 = {};
    wp::int32 adj_129 = {};
    wp::float64 adj_130 = {};
    wp::int32 adj_131 = {};
    wp::int32 adj_132 = {};
    wp::float64 adj_133 = {};
    wp::mat_t<3, 3, wp::float64> adj_134 = {};
    //---------
    // forward
    // def compute_rotations_newton_schulz(                                                   <L 374>
    // tid = wp.tid()                                                                         <L 383>
    var_0 = builtin_tid1d();
    // H = cov_matrices[tid]                                                                  <L 385>
    var_1 = wp::address(var_cov_matrices, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                         <L 389>
    var_6 = wp::extract(var_2, var_4, var_5);
    var_7 = wp::abs(var_6);
    var_10 = wp::extract(var_2, var_8, var_9);
    var_11 = wp::abs(var_10);
    var_12 = wp::add(var_7, var_11);
    var_15 = wp::extract(var_2, var_13, var_14);
    var_16 = wp::abs(var_15);
    var_17 = wp::add(var_12, var_16);
    // row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                         <L 390>
    var_20 = wp::extract(var_2, var_18, var_19);
    var_21 = wp::abs(var_20);
    var_24 = wp::extract(var_2, var_22, var_23);
    var_25 = wp::abs(var_24);
    var_26 = wp::add(var_21, var_25);
    var_29 = wp::extract(var_2, var_27, var_28);
    var_30 = wp::abs(var_29);
    var_31 = wp::add(var_26, var_30);
    // row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                         <L 391>
    var_34 = wp::extract(var_2, var_32, var_33);
    var_35 = wp::abs(var_34);
    var_38 = wp::extract(var_2, var_36, var_37);
    var_39 = wp::abs(var_38);
    var_40 = wp::add(var_35, var_39);
    var_43 = wp::extract(var_2, var_41, var_42);
    var_44 = wp::abs(var_43);
    var_45 = wp::add(var_40, var_44);
    // max_sum = wp.max(row0_sum, wp.max(row1_sum, row2_sum))                                 <L 392>
    var_46 = wp::max(var_31, var_45);
    var_47 = wp::max(var_17, var_46);
    // scale = dtype_scalar(1.0) / max_sum  # Safe, no sqrt needed                            <L 394>
    var_48 = 1.0;
    var_49 = wp::div(var_48, var_47);
    // R = H * scale                                                                          <L 396>
    var_50 = wp::mul(var_2, var_49);
    // for _ in range(30):                                                                    <L 402>
    var_51 = 0;
    // det = wp.determinant(R)                                                                <L 418>
    var_98 = wp::determinant(var_50);
    // sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))       <L 424>
    var_99 = 0.0;
    var_100 = (var_98 < var_99);
    var_101 = -1.0;
    var_102 = 1.0;
    var_103 = wp::where(var_100, var_101, var_102);
    // c02 = R[0, 2] * sign_factor                                                            <L 428>
    var_106 = wp::extract(var_50, var_104, var_105);
    var_107 = wp::mul(var_106, var_103);
    // c12 = R[1, 2] * sign_factor                                                            <L 429>
    var_110 = wp::extract(var_50, var_108, var_109);
    var_111 = wp::mul(var_110, var_103);
    // c22 = R[2, 2] * sign_factor                                                            <L 430>
    var_114 = wp::extract(var_50, var_112, var_113);
    var_115 = wp::mul(var_114, var_103);
    // R = dtype_mat(                                                                         <L 434>
    // R[0,0], R[0,1], c02,                                                                   <L 435>
    var_118 = wp::extract(var_50, var_116, var_117);
    var_121 = wp::extract(var_50, var_119, var_120);
    // R[1,0], R[1,1], c12,                                                                   <L 436>
    var_124 = wp::extract(var_50, var_122, var_123);
    var_127 = wp::extract(var_50, var_125, var_126);
    // R[2,0], R[2,1], c22                                                                    <L 437>
    var_130 = wp::extract(var_50, var_128, var_129);
    var_133 = wp::extract(var_50, var_131, var_132);
    var_134 = wp::mat_t<3, 3, wp::float64>(var_118, var_121, var_107, var_124, var_127, var_111, var_130, var_133, var_115);
    // out_rotations[tid] = R                                                                 <L 441>
    // wp::array_store(var_out_rotations, var_0, var_134);
    //---------
    // reverse
    wp::adj_array_store(var_out_rotations, var_0, var_134, adj_out_rotations, adj_0, adj_134);
    // adj: out_rotations[tid] = R                                                            <L 441>
    wp::adj_mat_t(var_118, var_121, var_107, var_124, var_127, var_111, var_130, var_133, var_115, adj_118, adj_121, adj_107, adj_124, adj_127, adj_111, adj_130, adj_133, adj_115, adj_134);
    wp::adj_extract(var_50, var_131, var_132, adj_50, adj_131, adj_132, adj_133);
    wp::adj_extract(var_50, var_128, var_129, adj_50, adj_128, adj_129, adj_130);
    // adj: R[2,0], R[2,1], c22                                                               <L 437>
    wp::adj_extract(var_50, var_125, var_126, adj_50, adj_125, adj_126, adj_127);
    wp::adj_extract(var_50, var_122, var_123, adj_50, adj_122, adj_123, adj_124);
    // adj: R[1,0], R[1,1], c12,                                                              <L 436>
    wp::adj_extract(var_50, var_119, var_120, adj_50, adj_119, adj_120, adj_121);
    wp::adj_extract(var_50, var_116, var_117, adj_50, adj_116, adj_117, adj_118);
    // adj: R[0,0], R[0,1], c02,                                                              <L 435>
    // adj: R = dtype_mat(                                                                    <L 434>
    wp::adj_mul(var_114, var_103, adj_114, adj_103, adj_115);
    wp::adj_extract(var_50, var_112, var_113, adj_50, adj_112, adj_113, adj_114);
    // adj: c22 = R[2, 2] * sign_factor                                                       <L 430>
    wp::adj_mul(var_110, var_103, adj_110, adj_103, adj_111);
    wp::adj_extract(var_50, var_108, var_109, adj_50, adj_108, adj_109, adj_110);
    // adj: c12 = R[1, 2] * sign_factor                                                       <L 429>
    wp::adj_mul(var_106, var_103, adj_106, adj_103, adj_107);
    wp::adj_extract(var_50, var_104, var_105, adj_50, adj_104, adj_105, adj_106);
    // adj: c02 = R[0, 2] * sign_factor                                                       <L 428>
    wp::adj_where(var_100, var_101, var_102, adj_100, adj_101, adj_102, adj_103);
    // adj: sign_factor = wp.where(det < dtype_scalar(0.0), dtype_scalar(-1.0), dtype_scalar(1.0))  <L 424>
    wp::adj_determinant(var_50, adj_50, adj_98);
    // adj: det = wp.determinant(R)                                                           <L 418>
    var_51 = 29;
    start_for_0:;
    	if (var_51 < 0) goto end_for_0;
    	var_52 = var_51;
    	var_51 -= 1;
    	adj_53 = {};
    	adj_54 = {};
    	adj_55 = {};
    	adj_56 = {};
    	adj_57 = {};
    	adj_58 = {};
    	adj_59 = {};
    	adj_60 = {};
    	adj_61 = {};
    	adj_62 = {};
    	adj_63 = {};
    	adj_64 = {};
    	adj_65 = {};
    	adj_66 = {};
    	adj_67 = {};
    	adj_68 = {};
    	adj_69 = {};
    	adj_70 = {};
    	adj_71 = {};
    	adj_72 = {};
    	adj_73 = {};
    	adj_74 = {};
    	adj_75 = {};
    	adj_76 = {};
    	adj_77 = {};
    	adj_78 = {};
    	adj_79 = {};
    	adj_80 = {};
    	adj_81 = {};
    	adj_82 = {};
    	adj_83 = {};
    	adj_84 = {};
    	adj_85 = {};
    	adj_86 = {};
    	adj_87 = {};
    	adj_88 = {};
    	adj_89 = {};
    	adj_90 = {};
    	adj_91 = {};
    	adj_92 = {};
    	adj_93 = {};
    	adj_94 = {};
    	adj_95 = {};
    	adj_96 = {};
    	adj_97 = {};
        // RT_R = wp.transpose(R) * R                                                         <L 403>
        var_53 = wp::transpose(var_50);
        var_54 = wp::mul(var_53, var_50);
        // term = dtype_mat(                                                                  <L 407>
        // dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                          <L 408>
        var_55 = 3.0;
        var_58 = wp::extract(var_54, var_56, var_57);
        var_59 = wp::sub(var_55, var_58);
        var_62 = wp::extract(var_54, var_60, var_61);
        var_63 = wp::neg(var_62);
        var_66 = wp::extract(var_54, var_64, var_65);
        var_67 = wp::neg(var_66);
        // -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                          <L 409>
        var_70 = wp::extract(var_54, var_68, var_69);
        var_71 = wp::neg(var_70);
        var_72 = 3.0;
        var_75 = wp::extract(var_54, var_73, var_74);
        var_76 = wp::sub(var_72, var_75);
        var_79 = wp::extract(var_54, var_77, var_78);
        var_80 = wp::neg(var_79);
        // -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2]                           <L 410>
        var_83 = wp::extract(var_54, var_81, var_82);
        var_84 = wp::neg(var_83);
        var_87 = wp::extract(var_54, var_85, var_86);
        var_88 = wp::neg(var_87);
        var_89 = 3.0;
        var_92 = wp::extract(var_54, var_90, var_91);
        var_93 = wp::sub(var_89, var_92);
        var_94 = wp::mat_t<3, 3, wp::float64>(var_59, var_63, var_67, var_71, var_76, var_80, var_84, var_88, var_93);
        // R = R * term * dtype_scalar(0.5)                                                   <L 415>
        var_95 = wp::mul(var_50, var_94);
        var_96 = 0.5;
        var_97 = wp::mul(var_95, var_96);
        wp::assign(var_50, var_97);
        wp::adj_assign(var_50, var_97, adj_50, adj_97);
        wp::adj_mul(var_95, var_96, adj_95, adj_96, adj_97);
        wp::adj_mul(var_50, var_94, adj_50, adj_94, adj_95);
        // adj: R = R * term * dtype_scalar(0.5)                                              <L 415>
        wp::adj_mat_t(var_59, var_63, var_67, var_71, var_76, var_80, var_84, var_88, var_93, adj_59, adj_63, adj_67, adj_71, adj_76, adj_80, adj_84, adj_88, adj_93, adj_94);
        wp::adj_sub(var_89, var_92, adj_89, adj_92, adj_93);
        wp::adj_extract(var_54, var_90, var_91, adj_54, adj_90, adj_91, adj_92);
        wp::adj_neg(var_87, adj_87, adj_88);
        wp::adj_extract(var_54, var_85, var_86, adj_54, adj_85, adj_86, adj_87);
        wp::adj_neg(var_83, adj_83, adj_84);
        wp::adj_extract(var_54, var_81, var_82, adj_54, adj_81, adj_82, adj_83);
        // adj: -RT_R[2, 0], -RT_R[2, 1], dtype_scalar(3.0) - RT_R[2, 2]                      <L 410>
        wp::adj_neg(var_79, adj_79, adj_80);
        wp::adj_extract(var_54, var_77, var_78, adj_54, adj_77, adj_78, adj_79);
        wp::adj_sub(var_72, var_75, adj_72, adj_75, adj_76);
        wp::adj_extract(var_54, var_73, var_74, adj_54, adj_73, adj_74, adj_75);
        wp::adj_neg(var_70, adj_70, adj_71);
        wp::adj_extract(var_54, var_68, var_69, adj_54, adj_68, adj_69, adj_70);
        // adj: -RT_R[1, 0], dtype_scalar(3.0) - RT_R[1, 1], -RT_R[1, 2],                     <L 409>
        wp::adj_neg(var_66, adj_66, adj_67);
        wp::adj_extract(var_54, var_64, var_65, adj_54, adj_64, adj_65, adj_66);
        wp::adj_neg(var_62, adj_62, adj_63);
        wp::adj_extract(var_54, var_60, var_61, adj_54, adj_60, adj_61, adj_62);
        wp::adj_sub(var_55, var_58, adj_55, adj_58, adj_59);
        wp::adj_extract(var_54, var_56, var_57, adj_54, adj_56, adj_57, adj_58);
        // adj: dtype_scalar(3.0) - RT_R[0, 0], -RT_R[0, 1], -RT_R[0, 2],                     <L 408>
        // adj: term = dtype_mat(                                                             <L 407>
        wp::adj_mul(var_53, var_50, adj_53, adj_50, adj_54);
        wp::adj_transpose(var_50, adj_50, adj_53);
        // adj: RT_R = wp.transpose(R) * R                                                    <L 403>
    	goto start_for_0;
    end_for_0:;
    // adj: for _ in range(30):                                                               <L 402>
    wp::adj_mul(var_2, var_49, adj_2, adj_49, adj_50);
    // adj: R = H * scale                                                                     <L 396>
    wp::adj_div(var_48, var_47, var_49, adj_48, adj_47, adj_49);
    // adj: scale = dtype_scalar(1.0) / max_sum  # Safe, no sqrt needed                       <L 394>
    wp::adj_max(var_17, var_46, adj_17, adj_46, adj_47);
    wp::adj_max(var_31, var_45, adj_31, adj_45, adj_46);
    // adj: max_sum = wp.max(row0_sum, wp.max(row1_sum, row2_sum))                            <L 392>
    wp::adj_add(var_40, var_44, adj_40, adj_44, adj_45);
    wp::adj_abs(var_43, adj_43, adj_44);
    wp::adj_extract(var_2, var_41, var_42, adj_2, adj_41, adj_42, adj_43);
    wp::adj_add(var_35, var_39, adj_35, adj_39, adj_40);
    wp::adj_abs(var_38, adj_38, adj_39);
    wp::adj_extract(var_2, var_36, var_37, adj_2, adj_36, adj_37, adj_38);
    wp::adj_abs(var_34, adj_34, adj_35);
    wp::adj_extract(var_2, var_32, var_33, adj_2, adj_32, adj_33, adj_34);
    // adj: row2_sum = wp.abs(H[2, 0]) + wp.abs(H[2, 1]) + wp.abs(H[2, 2])                    <L 391>
    wp::adj_add(var_26, var_30, adj_26, adj_30, adj_31);
    wp::adj_abs(var_29, adj_29, adj_30);
    wp::adj_extract(var_2, var_27, var_28, adj_2, adj_27, adj_28, adj_29);
    wp::adj_add(var_21, var_25, adj_21, adj_25, adj_26);
    wp::adj_abs(var_24, adj_24, adj_25);
    wp::adj_extract(var_2, var_22, var_23, adj_2, adj_22, adj_23, adj_24);
    wp::adj_abs(var_20, adj_20, adj_21);
    wp::adj_extract(var_2, var_18, var_19, adj_2, adj_18, adj_19, adj_20);
    // adj: row1_sum = wp.abs(H[1, 0]) + wp.abs(H[1, 1]) + wp.abs(H[1, 2])                    <L 390>
    wp::adj_add(var_12, var_16, adj_12, adj_16, adj_17);
    wp::adj_abs(var_15, adj_15, adj_16);
    wp::adj_extract(var_2, var_13, var_14, adj_2, adj_13, adj_14, adj_15);
    wp::adj_add(var_7, var_11, adj_7, adj_11, adj_12);
    wp::adj_abs(var_10, adj_10, adj_11);
    wp::adj_extract(var_2, var_8, var_9, adj_2, adj_8, adj_9, adj_10);
    wp::adj_abs(var_6, adj_6, adj_7);
    wp::adj_extract(var_2, var_4, var_5, adj_2, adj_4, adj_5, adj_6);
    // adj: row0_sum = wp.abs(H[0, 0]) + wp.abs(H[0, 1]) + wp.abs(H[0, 2])                    <L 389>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_cov_matrices, var_0, adj_cov_matrices, adj_0, adj_1);
    // adj: H = cov_matrices[tid]                                                             <L 385>
    // adj: tid = wp.tid()                                                                    <L 383>
    // adj: def compute_rotations_newton_schulz(                                              <L 374>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_args)
{
    _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_adj_args->out_rotations.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)));
    if (wp_linear_contiguous)
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_args,
    wp_args__create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252 *_wp_adj_args)
{
    _create_newton_schulz_kernel__locals__compute_rotations_newton_schulz_d0b3f252_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

struct wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 {
    wp::array_t<wp::vec_t<3, wp::float64>> flat_a;
    wp::array_t<wp::vec_t<3, wp::float64>> flat_b;
    wp::array_t<wp::int32> offsets;
    wp::array_t<wp::int32> counts;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> cov_matrices;
};


template <bool wp_linear_contiguous>
static void _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_kernel_forward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 wp_contiguous_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_args.flat_a.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_args.flat_b.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_args.offsets.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.counts.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        _wp_args = &wp_contiguous_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float64>> var_flat_a = _wp_args->flat_a;
    wp::array_t<wp::vec_t<3, wp::float64>> var_flat_b = _wp_args->flat_b;
    wp::array_t<wp::int32> var_offsets = _wp_args->offsets;
    wp::array_t<wp::int32> var_counts = _wp_args->counts;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_cov_matrices = _wp_args->cov_matrices;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::int32* var_1;
    wp::int32 var_2;
    wp::int32 var_3;
    wp::int32* var_4;
    wp::int32 var_5;
    wp::int32 var_6;
    const wp::int32 var_7 = 0;
    bool var_8;
    wp::float64 var_9;
    wp::float64 var_10;
    wp::float64 var_11;
    wp::float64 var_12;
    wp::float64 var_13;
    wp::float64 var_14;
    wp::float64 var_15;
    wp::float64 var_16;
    wp::float64 var_17;
    wp::mat_t<3, 3, wp::float64> var_18;
    wp::float64 var_19;
    wp::float64 var_20;
    wp::float64 var_21;
    wp::float64 var_22;
    wp::float64 var_23;
    wp::float64 var_24;
    wp::float64 var_25;
    wp::float64 var_26;
    wp::float64 var_27;
    wp::range_t var_28;
    wp::int32 var_29;
    wp::int32 var_30;
    wp::vec_t<3, wp::float64>* var_31;
    wp::vec_t<3, wp::float64> var_32;
    wp::vec_t<3, wp::float64> var_33;
    wp::vec_t<3, wp::float64>* var_34;
    wp::vec_t<3, wp::float64> var_35;
    wp::vec_t<3, wp::float64> var_36;
    const wp::int32 var_37 = 0;
    wp::float64 var_38;
    const wp::int32 var_39 = 0;
    wp::float64 var_40;
    wp::float64 var_41;
    wp::float64 var_42;
    const wp::int32 var_43 = 0;
    wp::float64 var_44;
    const wp::int32 var_45 = 1;
    wp::float64 var_46;
    wp::float64 var_47;
    wp::float64 var_48;
    const wp::int32 var_49 = 0;
    wp::float64 var_50;
    const wp::int32 var_51 = 2;
    wp::float64 var_52;
    wp::float64 var_53;
    wp::float64 var_54;
    const wp::int32 var_55 = 1;
    wp::float64 var_56;
    const wp::int32 var_57 = 0;
    wp::float64 var_58;
    wp::float64 var_59;
    wp::float64 var_60;
    const wp::int32 var_61 = 1;
    wp::float64 var_62;
    const wp::int32 var_63 = 1;
    wp::float64 var_64;
    wp::float64 var_65;
    wp::float64 var_66;
    const wp::int32 var_67 = 1;
    wp::float64 var_68;
    const wp::int32 var_69 = 2;
    wp::float64 var_70;
    wp::float64 var_71;
    wp::float64 var_72;
    const wp::int32 var_73 = 2;
    wp::float64 var_74;
    const wp::int32 var_75 = 0;
    wp::float64 var_76;
    wp::float64 var_77;
    wp::float64 var_78;
    const wp::int32 var_79 = 2;
    wp::float64 var_80;
    const wp::int32 var_81 = 1;
    wp::float64 var_82;
    wp::float64 var_83;
    wp::float64 var_84;
    const wp::int32 var_85 = 2;
    wp::float64 var_86;
    const wp::int32 var_87 = 2;
    wp::float64 var_88;
    wp::float64 var_89;
    wp::float64 var_90;
    const wp::int32 var_91 = 2;
    bool var_92;
    wp::vec_t<3, wp::float64>* var_93;
    wp::vec_t<3, wp::float64> var_94;
    wp::vec_t<3, wp::float64> var_95;
    const wp::int32 var_96 = 1;
    wp::int32 var_97;
    wp::vec_t<3, wp::float64>* var_98;
    wp::vec_t<3, wp::float64> var_99;
    wp::vec_t<3, wp::float64> var_100;
    wp::vec_t<3, wp::float64>* var_101;
    wp::vec_t<3, wp::float64> var_102;
    wp::vec_t<3, wp::float64> var_103;
    const wp::int32 var_104 = 1;
    wp::int32 var_105;
    wp::vec_t<3, wp::float64>* var_106;
    wp::vec_t<3, wp::float64> var_107;
    wp::vec_t<3, wp::float64> var_108;
    wp::vec_t<3, wp::float64> var_109;
    wp::vec_t<3, wp::float64> var_110;
    wp::float64 var_111;
    wp::float64 var_112;
    bool var_113;
    wp::float64 var_114;
    bool var_115;
    wp::float64 var_116;
    bool var_117;
    wp::float64 var_118;
    wp::float64 var_119;
    wp::float64 var_120;
    wp::float64 var_121;
    wp::vec_t<3, wp::float64> var_122;
    wp::float64 var_123;
    wp::float64 var_124;
    wp::float64 var_125;
    wp::float64 var_126;
    wp::vec_t<3, wp::float64> var_127;
    const wp::int32 var_128 = 0;
    wp::float64 var_129;
    const wp::int32 var_130 = 0;
    wp::float64 var_131;
    wp::float64 var_132;
    wp::float64 var_133;
    const wp::int32 var_134 = 0;
    wp::float64 var_135;
    const wp::int32 var_136 = 1;
    wp::float64 var_137;
    wp::float64 var_138;
    wp::float64 var_139;
    const wp::int32 var_140 = 0;
    wp::float64 var_141;
    const wp::int32 var_142 = 2;
    wp::float64 var_143;
    wp::float64 var_144;
    wp::float64 var_145;
    const wp::int32 var_146 = 1;
    wp::float64 var_147;
    const wp::int32 var_148 = 0;
    wp::float64 var_149;
    wp::float64 var_150;
    wp::float64 var_151;
    const wp::int32 var_152 = 1;
    wp::float64 var_153;
    const wp::int32 var_154 = 1;
    wp::float64 var_155;
    wp::float64 var_156;
    wp::float64 var_157;
    const wp::int32 var_158 = 1;
    wp::float64 var_159;
    const wp::int32 var_160 = 2;
    wp::float64 var_161;
    wp::float64 var_162;
    wp::float64 var_163;
    const wp::int32 var_164 = 2;
    wp::float64 var_165;
    const wp::int32 var_166 = 0;
    wp::float64 var_167;
    wp::float64 var_168;
    wp::float64 var_169;
    const wp::int32 var_170 = 2;
    wp::float64 var_171;
    const wp::int32 var_172 = 1;
    wp::float64 var_173;
    wp::float64 var_174;
    wp::float64 var_175;
    const wp::int32 var_176 = 2;
    wp::float64 var_177;
    const wp::int32 var_178 = 2;
    wp::float64 var_179;
    wp::float64 var_180;
    wp::float64 var_181;
    wp::float64 var_182;
    wp::float64 var_183;
    wp::float64 var_184;
    wp::float64 var_185;
    wp::float64 var_186;
    wp::float64 var_187;
    wp::float64 var_188;
    wp::float64 var_189;
    wp::float64 var_190;
    wp::float64 var_191;
    wp::float64 var_192;
    wp::float64 var_193;
    wp::float64 var_194;
    wp::float64 var_195;
    wp::float64 var_196;
    wp::float64 var_197;
    wp::float64 var_198;
    wp::float64 var_199;
    wp::mat_t<3, 3, wp::float64> var_200;
    //---------
    // forward
    // def compute_covariance_matrices(                                                       <L 33>
    // tid = wp.tid()                                                                         <L 45>
    var_0 = builtin_tid1d();
    // start_idx = offsets[tid]                                                               <L 47>
    var_1 = wp::address(var_offsets, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // count = counts[tid]                                                                    <L 48>
    var_4 = wp::address(var_counts, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // if count == 0:                                                                         <L 50>
    var_8 = (var_5 == var_7);
    if (var_8) {
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 53>
        var_9 = 0.0;
        var_10 = 0.0;
        var_11 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 54>
        var_12 = 0.0;
        var_13 = 0.0;
        var_14 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0)                            <L 55>
        var_15 = 0.0;
        var_16 = 0.0;
        var_17 = 0.0;
        var_18 = wp::mat_t<3, 3, wp::float64>(var_9, var_10, var_11, var_12, var_13, var_14, var_15, var_16, var_17);
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        wp::array_store(var_cov_matrices, var_0, var_18);
        // return                                                                             <L 58>
        return;
    }
    // c00 = dtype_scalar(0.0)                                                                <L 62>
    var_19 = 0.0;
    // c01 = dtype_scalar(0.0)                                                                <L 63>
    var_20 = 0.0;
    // c02 = dtype_scalar(0.0)                                                                <L 64>
    var_21 = 0.0;
    // c10 = dtype_scalar(0.0)                                                                <L 65>
    var_22 = 0.0;
    // c11 = dtype_scalar(0.0)                                                                <L 66>
    var_23 = 0.0;
    // c12 = dtype_scalar(0.0)                                                                <L 67>
    var_24 = 0.0;
    // c20 = dtype_scalar(0.0)                                                                <L 68>
    var_25 = 0.0;
    // c21 = dtype_scalar(0.0)                                                                <L 69>
    var_26 = 0.0;
    // c22 = dtype_scalar(0.0)                                                                <L 70>
    var_27 = 0.0;
    // for i in range(count):                                                                 <L 72>
    var_28 = wp::range(var_5);
    start_for_1:;
        if (iter_cmp(var_28) == 0) goto end_for_1;
        var_29 = wp::iter_next(var_28);
        // idx = start_idx + i                                                                <L 73>
        var_30 = wp::add(var_2, var_29);
        // vec_a = flat_a[idx]                                                                <L 74>
        var_31 = wp::address(var_flat_a, var_30);
        var_33 = wp::load(var_31);
        var_32 = wp::copy(var_33);
        // vec_b = flat_b[idx]                                                                <L 75>
        var_34 = wp::address(var_flat_b, var_30);
        var_36 = wp::load(var_34);
        var_35 = wp::copy(var_36);
        // c00 += vec_a[0] * vec_b[0]                                                         <L 78>
        var_38 = wp::extract(var_32, var_37);
        var_40 = wp::extract(var_35, var_39);
        var_41 = wp::mul(var_38, var_40);
        var_42 = wp::add(var_19, var_41);
        // c01 += vec_a[0] * vec_b[1]                                                         <L 79>
        var_44 = wp::extract(var_32, var_43);
        var_46 = wp::extract(var_35, var_45);
        var_47 = wp::mul(var_44, var_46);
        var_48 = wp::add(var_20, var_47);
        // c02 += vec_a[0] * vec_b[2]                                                         <L 80>
        var_50 = wp::extract(var_32, var_49);
        var_52 = wp::extract(var_35, var_51);
        var_53 = wp::mul(var_50, var_52);
        var_54 = wp::add(var_21, var_53);
        // c10 += vec_a[1] * vec_b[0]                                                         <L 82>
        var_56 = wp::extract(var_32, var_55);
        var_58 = wp::extract(var_35, var_57);
        var_59 = wp::mul(var_56, var_58);
        var_60 = wp::add(var_22, var_59);
        // c11 += vec_a[1] * vec_b[1]                                                         <L 83>
        var_62 = wp::extract(var_32, var_61);
        var_64 = wp::extract(var_35, var_63);
        var_65 = wp::mul(var_62, var_64);
        var_66 = wp::add(var_23, var_65);
        // c12 += vec_a[1] * vec_b[2]                                                         <L 84>
        var_68 = wp::extract(var_32, var_67);
        var_70 = wp::extract(var_35, var_69);
        var_71 = wp::mul(var_68, var_70);
        var_72 = wp::add(var_24, var_71);
        // c20 += vec_a[2] * vec_b[0]                                                         <L 86>
        var_74 = wp::extract(var_32, var_73);
        var_76 = wp::extract(var_35, var_75);
        var_77 = wp::mul(var_74, var_76);
        var_78 = wp::add(var_25, var_77);
        // c21 += vec_a[2] * vec_b[1]                                                         <L 87>
        var_80 = wp::extract(var_32, var_79);
        var_82 = wp::extract(var_35, var_81);
        var_83 = wp::mul(var_80, var_82);
        var_84 = wp::add(var_26, var_83);
        // c22 += vec_a[2] * vec_b[2]                                                         <L 88>
        var_86 = wp::extract(var_32, var_85);
        var_88 = wp::extract(var_35, var_87);
        var_89 = wp::mul(var_86, var_88);
        var_90 = wp::add(var_27, var_89);
        wp::assign(var_19, var_42);
        wp::assign(var_20, var_48);
        wp::assign(var_21, var_54);
        wp::assign(var_22, var_60);
        wp::assign(var_23, var_66);
        wp::assign(var_24, var_72);
        wp::assign(var_25, var_78);
        wp::assign(var_26, var_84);
        wp::assign(var_27, var_90);
        goto start_for_1;
    end_for_1:;
    // if count >= 2:                                                                         <L 90>
    var_92 = (var_5 >= var_91);
    if (var_92) {
        // a0 = flat_a[start_idx]                                                             <L 91>
        var_93 = wp::address(var_flat_a, var_2);
        var_95 = wp::load(var_93);
        var_94 = wp::copy(var_95);
        // a1 = flat_a[start_idx + 1]                                                         <L 92>
        var_97 = wp::add(var_2, var_96);
        var_98 = wp::address(var_flat_a, var_97);
        var_100 = wp::load(var_98);
        var_99 = wp::copy(var_100);
        // b0 = flat_b[start_idx]                                                             <L 93>
        var_101 = wp::address(var_flat_b, var_2);
        var_103 = wp::load(var_101);
        var_102 = wp::copy(var_103);
        // b1 = flat_b[start_idx + 1]                                                         <L 94>
        var_105 = wp::add(var_2, var_104);
        var_106 = wp::address(var_flat_b, var_105);
        var_108 = wp::load(var_106);
        var_107 = wp::copy(var_108);
        // n_a = wp.cross(a0, a1)                                                             <L 96>
        var_109 = wp::cross(var_94, var_99);
        // n_b = wp.cross(b0, b1)                                                             <L 97>
        var_110 = wp::cross(var_102, var_107);
        // len_n_a = wp.length(n_a)                                                           <L 98>
        var_111 = wp::length(var_109);
        // len_n_b = wp.length(n_b)                                                           <L 99>
        var_112 = wp::length(var_110);
        // if len_n_a > dtype_scalar(1.0e-9) and len_n_b > dtype_scalar(1.0e-9):              <L 101>
        var_114 = 1e-09;
        var_115 = (var_111 > var_114);
        var_113 = var_115;
        if (var_113) {
            var_116 = 1e-09;
            var_117 = (var_112 > var_116);
            var_113 = var_113 && var_117;
        }
        if (var_113) {
            // v_a = n_a * (wp.length(a0) / (len_n_a + dtype_scalar(1.0e-8)))                 <L 102>
            var_118 = wp::length(var_94);
            var_119 = 1e-08;
            var_120 = wp::add(var_111, var_119);
            var_121 = wp::div(var_118, var_120);
            var_122 = wp::mul(var_109, var_121);
            // v_b = n_b * (wp.length(b0) / (len_n_b + dtype_scalar(1.0e-8)))                 <L 103>
            var_123 = wp::length(var_102);
            var_124 = 1e-08;
            var_125 = wp::add(var_112, var_124);
            var_126 = wp::div(var_123, var_125);
            var_127 = wp::mul(var_110, var_126);
            // c00 += v_a[0] * v_b[0]                                                         <L 105>
            var_129 = wp::extract(var_122, var_128);
            var_131 = wp::extract(var_127, var_130);
            var_132 = wp::mul(var_129, var_131);
            var_133 = wp::add(var_19, var_132);
            // c01 += v_a[0] * v_b[1]                                                         <L 106>
            var_135 = wp::extract(var_122, var_134);
            var_137 = wp::extract(var_127, var_136);
            var_138 = wp::mul(var_135, var_137);
            var_139 = wp::add(var_20, var_138);
            // c02 += v_a[0] * v_b[2]                                                         <L 107>
            var_141 = wp::extract(var_122, var_140);
            var_143 = wp::extract(var_127, var_142);
            var_144 = wp::mul(var_141, var_143);
            var_145 = wp::add(var_21, var_144);
            // c10 += v_a[1] * v_b[0]                                                         <L 109>
            var_147 = wp::extract(var_122, var_146);
            var_149 = wp::extract(var_127, var_148);
            var_150 = wp::mul(var_147, var_149);
            var_151 = wp::add(var_22, var_150);
            // c11 += v_a[1] * v_b[1]                                                         <L 110>
            var_153 = wp::extract(var_122, var_152);
            var_155 = wp::extract(var_127, var_154);
            var_156 = wp::mul(var_153, var_155);
            var_157 = wp::add(var_23, var_156);
            // c12 += v_a[1] * v_b[2]                                                         <L 111>
            var_159 = wp::extract(var_122, var_158);
            var_161 = wp::extract(var_127, var_160);
            var_162 = wp::mul(var_159, var_161);
            var_163 = wp::add(var_24, var_162);
            // c20 += v_a[2] * v_b[0]                                                         <L 113>
            var_165 = wp::extract(var_122, var_164);
            var_167 = wp::extract(var_127, var_166);
            var_168 = wp::mul(var_165, var_167);
            var_169 = wp::add(var_25, var_168);
            // c21 += v_a[2] * v_b[1]                                                         <L 114>
            var_171 = wp::extract(var_122, var_170);
            var_173 = wp::extract(var_127, var_172);
            var_174 = wp::mul(var_171, var_173);
            var_175 = wp::add(var_26, var_174);
            // c22 += v_a[2] * v_b[2]                                                         <L 115>
            var_177 = wp::extract(var_122, var_176);
            var_179 = wp::extract(var_127, var_178);
            var_180 = wp::mul(var_177, var_179);
            var_181 = wp::add(var_27, var_180);
        }
        var_182 = wp::where(var_113, var_133, var_19);
        var_183 = wp::where(var_113, var_139, var_20);
        var_184 = wp::where(var_113, var_145, var_21);
        var_185 = wp::where(var_113, var_151, var_22);
        var_186 = wp::where(var_113, var_157, var_23);
        var_187 = wp::where(var_113, var_163, var_24);
        var_188 = wp::where(var_113, var_169, var_25);
        var_189 = wp::where(var_113, var_175, var_26);
        var_190 = wp::where(var_113, var_181, var_27);
    }
    var_191 = wp::where(var_92, var_182, var_19);
    var_192 = wp::where(var_92, var_183, var_20);
    var_193 = wp::where(var_92, var_184, var_21);
    var_194 = wp::where(var_92, var_185, var_22);
    var_195 = wp::where(var_92, var_186, var_23);
    var_196 = wp::where(var_92, var_187, var_24);
    var_197 = wp::where(var_92, var_188, var_25);
    var_198 = wp::where(var_92, var_189, var_26);
    var_199 = wp::where(var_92, var_190, var_27);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    // c00, c01, c02,                                                                         <L 120>
    // c10, c11, c12,                                                                         <L 121>
    // c20, c21, c22                                                                          <L 122>
    var_200 = wp::mat_t<3, 3, wp::float64>(var_191, var_192, var_193, var_194, var_195, var_196, var_197, var_198, var_199);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    wp::array_store(var_cov_matrices, var_0, var_200);
}



template <bool wp_linear_contiguous>
static void _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_kernel_backward(
    wp::launch_bounds_t<1> dim,
    size_t task_index,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_adj_args)
{
    static constexpr bool wp_linear_tid = wp_linear_contiguous;
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 wp_contiguous_args;
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 wp_contiguous_adj_args;
    if constexpr (wp_linear_contiguous)
    {
        wp_contiguous_args = *_wp_args;
        wp_contiguous_adj_args = *_wp_adj_args;
        wp_contiguous_args.flat_a.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_adj_args.flat_a.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_args.flat_b.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_adj_args.flat_b.strides[0] = sizeof(wp::vec_t<3, wp::float64>);
        wp_contiguous_args.offsets.strides[0] = sizeof(wp::int32);
        wp_contiguous_adj_args.offsets.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.counts.strides[0] = sizeof(wp::int32);
        wp_contiguous_adj_args.counts.strides[0] = sizeof(wp::int32);
        wp_contiguous_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        wp_contiguous_adj_args.cov_matrices.strides[0] = sizeof(wp::mat_t<3, 3, wp::float64>);
        _wp_args = &wp_contiguous_args;
        _wp_adj_args = &wp_contiguous_adj_args;
    }
    //---------
    // argument vars
    wp::array_t<wp::vec_t<3, wp::float64>> var_flat_a = _wp_args->flat_a;
    wp::array_t<wp::vec_t<3, wp::float64>> var_flat_b = _wp_args->flat_b;
    wp::array_t<wp::int32> var_offsets = _wp_args->offsets;
    wp::array_t<wp::int32> var_counts = _wp_args->counts;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> var_cov_matrices = _wp_args->cov_matrices;
    wp::array_t<wp::vec_t<3, wp::float64>> adj_flat_a = _wp_adj_args->flat_a;
    wp::array_t<wp::vec_t<3, wp::float64>> adj_flat_b = _wp_adj_args->flat_b;
    wp::array_t<wp::int32> adj_offsets = _wp_adj_args->offsets;
    wp::array_t<wp::int32> adj_counts = _wp_adj_args->counts;
    wp::array_t<wp::mat_t<3, 3, wp::float64>> adj_cov_matrices = _wp_adj_args->cov_matrices;
    //---------
    // primal vars
    wp::int32 var_0;
    wp::int32* var_1;
    wp::int32 var_2;
    wp::int32 var_3;
    wp::int32* var_4;
    wp::int32 var_5;
    wp::int32 var_6;
    const wp::int32 var_7 = 0;
    bool var_8;
    wp::float64 var_9;
    wp::float64 var_10;
    wp::float64 var_11;
    wp::float64 var_12;
    wp::float64 var_13;
    wp::float64 var_14;
    wp::float64 var_15;
    wp::float64 var_16;
    wp::float64 var_17;
    wp::mat_t<3, 3, wp::float64> var_18;
    wp::float64 var_19;
    wp::float64 var_20;
    wp::float64 var_21;
    wp::float64 var_22;
    wp::float64 var_23;
    wp::float64 var_24;
    wp::float64 var_25;
    wp::float64 var_26;
    wp::float64 var_27;
    wp::range_t var_28;
    wp::int32 var_29;
    wp::int32 var_30;
    wp::vec_t<3, wp::float64>* var_31;
    wp::vec_t<3, wp::float64> var_32;
    wp::vec_t<3, wp::float64> var_33;
    wp::vec_t<3, wp::float64>* var_34;
    wp::vec_t<3, wp::float64> var_35;
    wp::vec_t<3, wp::float64> var_36;
    const wp::int32 var_37 = 0;
    wp::float64 var_38;
    const wp::int32 var_39 = 0;
    wp::float64 var_40;
    wp::float64 var_41;
    wp::float64 var_42;
    const wp::int32 var_43 = 0;
    wp::float64 var_44;
    const wp::int32 var_45 = 1;
    wp::float64 var_46;
    wp::float64 var_47;
    wp::float64 var_48;
    const wp::int32 var_49 = 0;
    wp::float64 var_50;
    const wp::int32 var_51 = 2;
    wp::float64 var_52;
    wp::float64 var_53;
    wp::float64 var_54;
    const wp::int32 var_55 = 1;
    wp::float64 var_56;
    const wp::int32 var_57 = 0;
    wp::float64 var_58;
    wp::float64 var_59;
    wp::float64 var_60;
    const wp::int32 var_61 = 1;
    wp::float64 var_62;
    const wp::int32 var_63 = 1;
    wp::float64 var_64;
    wp::float64 var_65;
    wp::float64 var_66;
    const wp::int32 var_67 = 1;
    wp::float64 var_68;
    const wp::int32 var_69 = 2;
    wp::float64 var_70;
    wp::float64 var_71;
    wp::float64 var_72;
    const wp::int32 var_73 = 2;
    wp::float64 var_74;
    const wp::int32 var_75 = 0;
    wp::float64 var_76;
    wp::float64 var_77;
    wp::float64 var_78;
    const wp::int32 var_79 = 2;
    wp::float64 var_80;
    const wp::int32 var_81 = 1;
    wp::float64 var_82;
    wp::float64 var_83;
    wp::float64 var_84;
    const wp::int32 var_85 = 2;
    wp::float64 var_86;
    const wp::int32 var_87 = 2;
    wp::float64 var_88;
    wp::float64 var_89;
    wp::float64 var_90;
    const wp::int32 var_91 = 2;
    bool var_92;
    wp::vec_t<3, wp::float64>* var_93;
    wp::vec_t<3, wp::float64> var_94;
    wp::vec_t<3, wp::float64> var_95;
    const wp::int32 var_96 = 1;
    wp::int32 var_97;
    wp::vec_t<3, wp::float64>* var_98;
    wp::vec_t<3, wp::float64> var_99;
    wp::vec_t<3, wp::float64> var_100;
    wp::vec_t<3, wp::float64>* var_101;
    wp::vec_t<3, wp::float64> var_102;
    wp::vec_t<3, wp::float64> var_103;
    const wp::int32 var_104 = 1;
    wp::int32 var_105;
    wp::vec_t<3, wp::float64>* var_106;
    wp::vec_t<3, wp::float64> var_107;
    wp::vec_t<3, wp::float64> var_108;
    wp::vec_t<3, wp::float64> var_109;
    wp::vec_t<3, wp::float64> var_110;
    wp::float64 var_111;
    wp::float64 var_112;
    bool var_113;
    wp::float64 var_114;
    bool var_115;
    wp::float64 var_116;
    bool var_117;
    wp::float64 var_118;
    wp::float64 var_119;
    wp::float64 var_120;
    wp::float64 var_121;
    wp::vec_t<3, wp::float64> var_122;
    wp::float64 var_123;
    wp::float64 var_124;
    wp::float64 var_125;
    wp::float64 var_126;
    wp::vec_t<3, wp::float64> var_127;
    const wp::int32 var_128 = 0;
    wp::float64 var_129;
    const wp::int32 var_130 = 0;
    wp::float64 var_131;
    wp::float64 var_132;
    wp::float64 var_133;
    const wp::int32 var_134 = 0;
    wp::float64 var_135;
    const wp::int32 var_136 = 1;
    wp::float64 var_137;
    wp::float64 var_138;
    wp::float64 var_139;
    const wp::int32 var_140 = 0;
    wp::float64 var_141;
    const wp::int32 var_142 = 2;
    wp::float64 var_143;
    wp::float64 var_144;
    wp::float64 var_145;
    const wp::int32 var_146 = 1;
    wp::float64 var_147;
    const wp::int32 var_148 = 0;
    wp::float64 var_149;
    wp::float64 var_150;
    wp::float64 var_151;
    const wp::int32 var_152 = 1;
    wp::float64 var_153;
    const wp::int32 var_154 = 1;
    wp::float64 var_155;
    wp::float64 var_156;
    wp::float64 var_157;
    const wp::int32 var_158 = 1;
    wp::float64 var_159;
    const wp::int32 var_160 = 2;
    wp::float64 var_161;
    wp::float64 var_162;
    wp::float64 var_163;
    const wp::int32 var_164 = 2;
    wp::float64 var_165;
    const wp::int32 var_166 = 0;
    wp::float64 var_167;
    wp::float64 var_168;
    wp::float64 var_169;
    const wp::int32 var_170 = 2;
    wp::float64 var_171;
    const wp::int32 var_172 = 1;
    wp::float64 var_173;
    wp::float64 var_174;
    wp::float64 var_175;
    const wp::int32 var_176 = 2;
    wp::float64 var_177;
    const wp::int32 var_178 = 2;
    wp::float64 var_179;
    wp::float64 var_180;
    wp::float64 var_181;
    wp::float64 var_182;
    wp::float64 var_183;
    wp::float64 var_184;
    wp::float64 var_185;
    wp::float64 var_186;
    wp::float64 var_187;
    wp::float64 var_188;
    wp::float64 var_189;
    wp::float64 var_190;
    wp::float64 var_191;
    wp::float64 var_192;
    wp::float64 var_193;
    wp::float64 var_194;
    wp::float64 var_195;
    wp::float64 var_196;
    wp::float64 var_197;
    wp::float64 var_198;
    wp::float64 var_199;
    wp::mat_t<3, 3, wp::float64> var_200;
    //---------
    // dual vars
    wp::int32 adj_0 = {};
    wp::int32 adj_1 = {};
    wp::int32 adj_2 = {};
    wp::int32 adj_3 = {};
    wp::int32 adj_4 = {};
    wp::int32 adj_5 = {};
    wp::int32 adj_6 = {};
    wp::int32 adj_7 = {};
    bool adj_8 = {};
    wp::float64 adj_9 = {};
    wp::float64 adj_10 = {};
    wp::float64 adj_11 = {};
    wp::float64 adj_12 = {};
    wp::float64 adj_13 = {};
    wp::float64 adj_14 = {};
    wp::float64 adj_15 = {};
    wp::float64 adj_16 = {};
    wp::float64 adj_17 = {};
    wp::mat_t<3, 3, wp::float64> adj_18 = {};
    wp::float64 adj_19 = {};
    wp::float64 adj_20 = {};
    wp::float64 adj_21 = {};
    wp::float64 adj_22 = {};
    wp::float64 adj_23 = {};
    wp::float64 adj_24 = {};
    wp::float64 adj_25 = {};
    wp::float64 adj_26 = {};
    wp::float64 adj_27 = {};
    wp::range_t adj_28 = {};
    wp::int32 adj_29 = {};
    wp::int32 adj_30 = {};
    wp::vec_t<3, wp::float64> adj_31 = {};
    wp::vec_t<3, wp::float64> adj_32 = {};
    wp::vec_t<3, wp::float64> adj_33 = {};
    wp::vec_t<3, wp::float64> adj_34 = {};
    wp::vec_t<3, wp::float64> adj_35 = {};
    wp::vec_t<3, wp::float64> adj_36 = {};
    wp::int32 adj_37 = {};
    wp::float64 adj_38 = {};
    wp::int32 adj_39 = {};
    wp::float64 adj_40 = {};
    wp::float64 adj_41 = {};
    wp::float64 adj_42 = {};
    wp::int32 adj_43 = {};
    wp::float64 adj_44 = {};
    wp::int32 adj_45 = {};
    wp::float64 adj_46 = {};
    wp::float64 adj_47 = {};
    wp::float64 adj_48 = {};
    wp::int32 adj_49 = {};
    wp::float64 adj_50 = {};
    wp::int32 adj_51 = {};
    wp::float64 adj_52 = {};
    wp::float64 adj_53 = {};
    wp::float64 adj_54 = {};
    wp::int32 adj_55 = {};
    wp::float64 adj_56 = {};
    wp::int32 adj_57 = {};
    wp::float64 adj_58 = {};
    wp::float64 adj_59 = {};
    wp::float64 adj_60 = {};
    wp::int32 adj_61 = {};
    wp::float64 adj_62 = {};
    wp::int32 adj_63 = {};
    wp::float64 adj_64 = {};
    wp::float64 adj_65 = {};
    wp::float64 adj_66 = {};
    wp::int32 adj_67 = {};
    wp::float64 adj_68 = {};
    wp::int32 adj_69 = {};
    wp::float64 adj_70 = {};
    wp::float64 adj_71 = {};
    wp::float64 adj_72 = {};
    wp::int32 adj_73 = {};
    wp::float64 adj_74 = {};
    wp::int32 adj_75 = {};
    wp::float64 adj_76 = {};
    wp::float64 adj_77 = {};
    wp::float64 adj_78 = {};
    wp::int32 adj_79 = {};
    wp::float64 adj_80 = {};
    wp::int32 adj_81 = {};
    wp::float64 adj_82 = {};
    wp::float64 adj_83 = {};
    wp::float64 adj_84 = {};
    wp::int32 adj_85 = {};
    wp::float64 adj_86 = {};
    wp::int32 adj_87 = {};
    wp::float64 adj_88 = {};
    wp::float64 adj_89 = {};
    wp::float64 adj_90 = {};
    wp::int32 adj_91 = {};
    bool adj_92 = {};
    wp::vec_t<3, wp::float64> adj_93 = {};
    wp::vec_t<3, wp::float64> adj_94 = {};
    wp::vec_t<3, wp::float64> adj_95 = {};
    wp::int32 adj_96 = {};
    wp::int32 adj_97 = {};
    wp::vec_t<3, wp::float64> adj_98 = {};
    wp::vec_t<3, wp::float64> adj_99 = {};
    wp::vec_t<3, wp::float64> adj_100 = {};
    wp::vec_t<3, wp::float64> adj_101 = {};
    wp::vec_t<3, wp::float64> adj_102 = {};
    wp::vec_t<3, wp::float64> adj_103 = {};
    wp::int32 adj_104 = {};
    wp::int32 adj_105 = {};
    wp::vec_t<3, wp::float64> adj_106 = {};
    wp::vec_t<3, wp::float64> adj_107 = {};
    wp::vec_t<3, wp::float64> adj_108 = {};
    wp::vec_t<3, wp::float64> adj_109 = {};
    wp::vec_t<3, wp::float64> adj_110 = {};
    wp::float64 adj_111 = {};
    wp::float64 adj_112 = {};
    bool adj_113 = {};
    wp::float64 adj_114 = {};
    bool adj_115 = {};
    wp::float64 adj_116 = {};
    bool adj_117 = {};
    wp::float64 adj_118 = {};
    wp::float64 adj_119 = {};
    wp::float64 adj_120 = {};
    wp::float64 adj_121 = {};
    wp::vec_t<3, wp::float64> adj_122 = {};
    wp::float64 adj_123 = {};
    wp::float64 adj_124 = {};
    wp::float64 adj_125 = {};
    wp::float64 adj_126 = {};
    wp::vec_t<3, wp::float64> adj_127 = {};
    wp::int32 adj_128 = {};
    wp::float64 adj_129 = {};
    wp::int32 adj_130 = {};
    wp::float64 adj_131 = {};
    wp::float64 adj_132 = {};
    wp::float64 adj_133 = {};
    wp::int32 adj_134 = {};
    wp::float64 adj_135 = {};
    wp::int32 adj_136 = {};
    wp::float64 adj_137 = {};
    wp::float64 adj_138 = {};
    wp::float64 adj_139 = {};
    wp::int32 adj_140 = {};
    wp::float64 adj_141 = {};
    wp::int32 adj_142 = {};
    wp::float64 adj_143 = {};
    wp::float64 adj_144 = {};
    wp::float64 adj_145 = {};
    wp::int32 adj_146 = {};
    wp::float64 adj_147 = {};
    wp::int32 adj_148 = {};
    wp::float64 adj_149 = {};
    wp::float64 adj_150 = {};
    wp::float64 adj_151 = {};
    wp::int32 adj_152 = {};
    wp::float64 adj_153 = {};
    wp::int32 adj_154 = {};
    wp::float64 adj_155 = {};
    wp::float64 adj_156 = {};
    wp::float64 adj_157 = {};
    wp::int32 adj_158 = {};
    wp::float64 adj_159 = {};
    wp::int32 adj_160 = {};
    wp::float64 adj_161 = {};
    wp::float64 adj_162 = {};
    wp::float64 adj_163 = {};
    wp::int32 adj_164 = {};
    wp::float64 adj_165 = {};
    wp::int32 adj_166 = {};
    wp::float64 adj_167 = {};
    wp::float64 adj_168 = {};
    wp::float64 adj_169 = {};
    wp::int32 adj_170 = {};
    wp::float64 adj_171 = {};
    wp::int32 adj_172 = {};
    wp::float64 adj_173 = {};
    wp::float64 adj_174 = {};
    wp::float64 adj_175 = {};
    wp::int32 adj_176 = {};
    wp::float64 adj_177 = {};
    wp::int32 adj_178 = {};
    wp::float64 adj_179 = {};
    wp::float64 adj_180 = {};
    wp::float64 adj_181 = {};
    wp::float64 adj_182 = {};
    wp::float64 adj_183 = {};
    wp::float64 adj_184 = {};
    wp::float64 adj_185 = {};
    wp::float64 adj_186 = {};
    wp::float64 adj_187 = {};
    wp::float64 adj_188 = {};
    wp::float64 adj_189 = {};
    wp::float64 adj_190 = {};
    wp::float64 adj_191 = {};
    wp::float64 adj_192 = {};
    wp::float64 adj_193 = {};
    wp::float64 adj_194 = {};
    wp::float64 adj_195 = {};
    wp::float64 adj_196 = {};
    wp::float64 adj_197 = {};
    wp::float64 adj_198 = {};
    wp::float64 adj_199 = {};
    wp::mat_t<3, 3, wp::float64> adj_200 = {};
    //---------
    // forward
    // def compute_covariance_matrices(                                                       <L 33>
    // tid = wp.tid()                                                                         <L 45>
    var_0 = builtin_tid1d();
    // start_idx = offsets[tid]                                                               <L 47>
    var_1 = wp::address(var_offsets, var_0);
    var_3 = wp::load(var_1);
    var_2 = wp::copy(var_3);
    // count = counts[tid]                                                                    <L 48>
    var_4 = wp::address(var_counts, var_0);
    var_6 = wp::load(var_4);
    var_5 = wp::copy(var_6);
    // if count == 0:                                                                         <L 50>
    var_8 = (var_5 == var_7);
    if (var_8) {
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 53>
        var_9 = 0.0;
        var_10 = 0.0;
        var_11 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                           <L 54>
        var_12 = 0.0;
        var_13 = 0.0;
        var_14 = 0.0;
        // dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0)                            <L 55>
        var_15 = 0.0;
        var_16 = 0.0;
        var_17 = 0.0;
        var_18 = wp::mat_t<3, 3, wp::float64>(var_9, var_10, var_11, var_12, var_13, var_14, var_15, var_16, var_17);
        // cov_matrices[tid] = dtype_mat(                                                     <L 52>
        // wp::array_store(var_cov_matrices, var_0, var_18);
        // return                                                                             <L 58>
        goto label0;
    }
    // c00 = dtype_scalar(0.0)                                                                <L 62>
    var_19 = 0.0;
    // c01 = dtype_scalar(0.0)                                                                <L 63>
    var_20 = 0.0;
    // c02 = dtype_scalar(0.0)                                                                <L 64>
    var_21 = 0.0;
    // c10 = dtype_scalar(0.0)                                                                <L 65>
    var_22 = 0.0;
    // c11 = dtype_scalar(0.0)                                                                <L 66>
    var_23 = 0.0;
    // c12 = dtype_scalar(0.0)                                                                <L 67>
    var_24 = 0.0;
    // c20 = dtype_scalar(0.0)                                                                <L 68>
    var_25 = 0.0;
    // c21 = dtype_scalar(0.0)                                                                <L 69>
    var_26 = 0.0;
    // c22 = dtype_scalar(0.0)                                                                <L 70>
    var_27 = 0.0;
    // for i in range(count):                                                                 <L 72>
    var_28 = wp::range(var_5);
    // if count >= 2:                                                                         <L 90>
    var_92 = (var_5 >= var_91);
    if (var_92) {
        // a0 = flat_a[start_idx]                                                             <L 91>
        var_93 = wp::address(var_flat_a, var_2);
        var_95 = wp::load(var_93);
        var_94 = wp::copy(var_95);
        // a1 = flat_a[start_idx + 1]                                                         <L 92>
        var_97 = wp::add(var_2, var_96);
        var_98 = wp::address(var_flat_a, var_97);
        var_100 = wp::load(var_98);
        var_99 = wp::copy(var_100);
        // b0 = flat_b[start_idx]                                                             <L 93>
        var_101 = wp::address(var_flat_b, var_2);
        var_103 = wp::load(var_101);
        var_102 = wp::copy(var_103);
        // b1 = flat_b[start_idx + 1]                                                         <L 94>
        var_105 = wp::add(var_2, var_104);
        var_106 = wp::address(var_flat_b, var_105);
        var_108 = wp::load(var_106);
        var_107 = wp::copy(var_108);
        // n_a = wp.cross(a0, a1)                                                             <L 96>
        var_109 = wp::cross(var_94, var_99);
        // n_b = wp.cross(b0, b1)                                                             <L 97>
        var_110 = wp::cross(var_102, var_107);
        // len_n_a = wp.length(n_a)                                                           <L 98>
        var_111 = wp::length(var_109);
        // len_n_b = wp.length(n_b)                                                           <L 99>
        var_112 = wp::length(var_110);
        // if len_n_a > dtype_scalar(1.0e-9) and len_n_b > dtype_scalar(1.0e-9):              <L 101>
        var_114 = 1e-09;
        var_115 = (var_111 > var_114);
        var_113 = var_115;
        if (var_113) {
            var_116 = 1e-09;
            var_117 = (var_112 > var_116);
            var_113 = var_113 && var_117;
        }
        if (var_113) {
            // v_a = n_a * (wp.length(a0) / (len_n_a + dtype_scalar(1.0e-8)))                 <L 102>
            var_118 = wp::length(var_94);
            var_119 = 1e-08;
            var_120 = wp::add(var_111, var_119);
            var_121 = wp::div(var_118, var_120);
            var_122 = wp::mul(var_109, var_121);
            // v_b = n_b * (wp.length(b0) / (len_n_b + dtype_scalar(1.0e-8)))                 <L 103>
            var_123 = wp::length(var_102);
            var_124 = 1e-08;
            var_125 = wp::add(var_112, var_124);
            var_126 = wp::div(var_123, var_125);
            var_127 = wp::mul(var_110, var_126);
            // c00 += v_a[0] * v_b[0]                                                         <L 105>
            var_129 = wp::extract(var_122, var_128);
            var_131 = wp::extract(var_127, var_130);
            var_132 = wp::mul(var_129, var_131);
            var_133 = wp::add(var_19, var_132);
            // c01 += v_a[0] * v_b[1]                                                         <L 106>
            var_135 = wp::extract(var_122, var_134);
            var_137 = wp::extract(var_127, var_136);
            var_138 = wp::mul(var_135, var_137);
            var_139 = wp::add(var_20, var_138);
            // c02 += v_a[0] * v_b[2]                                                         <L 107>
            var_141 = wp::extract(var_122, var_140);
            var_143 = wp::extract(var_127, var_142);
            var_144 = wp::mul(var_141, var_143);
            var_145 = wp::add(var_21, var_144);
            // c10 += v_a[1] * v_b[0]                                                         <L 109>
            var_147 = wp::extract(var_122, var_146);
            var_149 = wp::extract(var_127, var_148);
            var_150 = wp::mul(var_147, var_149);
            var_151 = wp::add(var_22, var_150);
            // c11 += v_a[1] * v_b[1]                                                         <L 110>
            var_153 = wp::extract(var_122, var_152);
            var_155 = wp::extract(var_127, var_154);
            var_156 = wp::mul(var_153, var_155);
            var_157 = wp::add(var_23, var_156);
            // c12 += v_a[1] * v_b[2]                                                         <L 111>
            var_159 = wp::extract(var_122, var_158);
            var_161 = wp::extract(var_127, var_160);
            var_162 = wp::mul(var_159, var_161);
            var_163 = wp::add(var_24, var_162);
            // c20 += v_a[2] * v_b[0]                                                         <L 113>
            var_165 = wp::extract(var_122, var_164);
            var_167 = wp::extract(var_127, var_166);
            var_168 = wp::mul(var_165, var_167);
            var_169 = wp::add(var_25, var_168);
            // c21 += v_a[2] * v_b[1]                                                         <L 114>
            var_171 = wp::extract(var_122, var_170);
            var_173 = wp::extract(var_127, var_172);
            var_174 = wp::mul(var_171, var_173);
            var_175 = wp::add(var_26, var_174);
            // c22 += v_a[2] * v_b[2]                                                         <L 115>
            var_177 = wp::extract(var_122, var_176);
            var_179 = wp::extract(var_127, var_178);
            var_180 = wp::mul(var_177, var_179);
            var_181 = wp::add(var_27, var_180);
        }
        var_182 = wp::where(var_113, var_133, var_19);
        var_183 = wp::where(var_113, var_139, var_20);
        var_184 = wp::where(var_113, var_145, var_21);
        var_185 = wp::where(var_113, var_151, var_22);
        var_186 = wp::where(var_113, var_157, var_23);
        var_187 = wp::where(var_113, var_163, var_24);
        var_188 = wp::where(var_113, var_169, var_25);
        var_189 = wp::where(var_113, var_175, var_26);
        var_190 = wp::where(var_113, var_181, var_27);
    }
    var_191 = wp::where(var_92, var_182, var_19);
    var_192 = wp::where(var_92, var_183, var_20);
    var_193 = wp::where(var_92, var_184, var_21);
    var_194 = wp::where(var_92, var_185, var_22);
    var_195 = wp::where(var_92, var_186, var_23);
    var_196 = wp::where(var_92, var_187, var_24);
    var_197 = wp::where(var_92, var_188, var_25);
    var_198 = wp::where(var_92, var_189, var_26);
    var_199 = wp::where(var_92, var_190, var_27);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    // c00, c01, c02,                                                                         <L 120>
    // c10, c11, c12,                                                                         <L 121>
    // c20, c21, c22                                                                          <L 122>
    var_200 = wp::mat_t<3, 3, wp::float64>(var_191, var_192, var_193, var_194, var_195, var_196, var_197, var_198, var_199);
    // cov_matrices[tid] = dtype_mat(                                                         <L 119>
    // wp::array_store(var_cov_matrices, var_0, var_200);
    //---------
    // reverse
    wp::adj_array_store(var_cov_matrices, var_0, var_200, adj_cov_matrices, adj_0, adj_200);
    // adj: cov_matrices[tid] = dtype_mat(                                                    <L 119>
    wp::adj_mat_t(var_191, var_192, var_193, var_194, var_195, var_196, var_197, var_198, var_199, adj_191, adj_192, adj_193, adj_194, adj_195, adj_196, adj_197, adj_198, adj_199, adj_200);
    // adj: c20, c21, c22                                                                     <L 122>
    // adj: c10, c11, c12,                                                                    <L 121>
    // adj: c00, c01, c02,                                                                    <L 120>
    // adj: cov_matrices[tid] = dtype_mat(                                                    <L 119>
    wp::adj_where(var_92, var_190, var_27, adj_92, adj_190, adj_27, adj_199);
    wp::adj_where(var_92, var_189, var_26, adj_92, adj_189, adj_26, adj_198);
    wp::adj_where(var_92, var_188, var_25, adj_92, adj_188, adj_25, adj_197);
    wp::adj_where(var_92, var_187, var_24, adj_92, adj_187, adj_24, adj_196);
    wp::adj_where(var_92, var_186, var_23, adj_92, adj_186, adj_23, adj_195);
    wp::adj_where(var_92, var_185, var_22, adj_92, adj_185, adj_22, adj_194);
    wp::adj_where(var_92, var_184, var_21, adj_92, adj_184, adj_21, adj_193);
    wp::adj_where(var_92, var_183, var_20, adj_92, adj_183, adj_20, adj_192);
    wp::adj_where(var_92, var_182, var_19, adj_92, adj_182, adj_19, adj_191);
    if (var_92) {
        wp::adj_where(var_113, var_181, var_27, adj_113, adj_181, adj_27, adj_190);
        wp::adj_where(var_113, var_175, var_26, adj_113, adj_175, adj_26, adj_189);
        wp::adj_where(var_113, var_169, var_25, adj_113, adj_169, adj_25, adj_188);
        wp::adj_where(var_113, var_163, var_24, adj_113, adj_163, adj_24, adj_187);
        wp::adj_where(var_113, var_157, var_23, adj_113, adj_157, adj_23, adj_186);
        wp::adj_where(var_113, var_151, var_22, adj_113, adj_151, adj_22, adj_185);
        wp::adj_where(var_113, var_145, var_21, adj_113, adj_145, adj_21, adj_184);
        wp::adj_where(var_113, var_139, var_20, adj_113, adj_139, adj_20, adj_183);
        wp::adj_where(var_113, var_133, var_19, adj_113, adj_133, adj_19, adj_182);
        if (var_113) {
            wp::adj_add(var_27, var_180, adj_27, adj_180, adj_181);
            wp::adj_mul(var_177, var_179, adj_177, adj_179, adj_180);
            wp::adj_extract(var_127, var_178, adj_127, adj_178, adj_179);
            wp::adj_extract(var_122, var_176, adj_122, adj_176, adj_177);
            // adj: c22 += v_a[2] * v_b[2]                                                    <L 115>
            wp::adj_add(var_26, var_174, adj_26, adj_174, adj_175);
            wp::adj_mul(var_171, var_173, adj_171, adj_173, adj_174);
            wp::adj_extract(var_127, var_172, adj_127, adj_172, adj_173);
            wp::adj_extract(var_122, var_170, adj_122, adj_170, adj_171);
            // adj: c21 += v_a[2] * v_b[1]                                                    <L 114>
            wp::adj_add(var_25, var_168, adj_25, adj_168, adj_169);
            wp::adj_mul(var_165, var_167, adj_165, adj_167, adj_168);
            wp::adj_extract(var_127, var_166, adj_127, adj_166, adj_167);
            wp::adj_extract(var_122, var_164, adj_122, adj_164, adj_165);
            // adj: c20 += v_a[2] * v_b[0]                                                    <L 113>
            wp::adj_add(var_24, var_162, adj_24, adj_162, adj_163);
            wp::adj_mul(var_159, var_161, adj_159, adj_161, adj_162);
            wp::adj_extract(var_127, var_160, adj_127, adj_160, adj_161);
            wp::adj_extract(var_122, var_158, adj_122, adj_158, adj_159);
            // adj: c12 += v_a[1] * v_b[2]                                                    <L 111>
            wp::adj_add(var_23, var_156, adj_23, adj_156, adj_157);
            wp::adj_mul(var_153, var_155, adj_153, adj_155, adj_156);
            wp::adj_extract(var_127, var_154, adj_127, adj_154, adj_155);
            wp::adj_extract(var_122, var_152, adj_122, adj_152, adj_153);
            // adj: c11 += v_a[1] * v_b[1]                                                    <L 110>
            wp::adj_add(var_22, var_150, adj_22, adj_150, adj_151);
            wp::adj_mul(var_147, var_149, adj_147, adj_149, adj_150);
            wp::adj_extract(var_127, var_148, adj_127, adj_148, adj_149);
            wp::adj_extract(var_122, var_146, adj_122, adj_146, adj_147);
            // adj: c10 += v_a[1] * v_b[0]                                                    <L 109>
            wp::adj_add(var_21, var_144, adj_21, adj_144, adj_145);
            wp::adj_mul(var_141, var_143, adj_141, adj_143, adj_144);
            wp::adj_extract(var_127, var_142, adj_127, adj_142, adj_143);
            wp::adj_extract(var_122, var_140, adj_122, adj_140, adj_141);
            // adj: c02 += v_a[0] * v_b[2]                                                    <L 107>
            wp::adj_add(var_20, var_138, adj_20, adj_138, adj_139);
            wp::adj_mul(var_135, var_137, adj_135, adj_137, adj_138);
            wp::adj_extract(var_127, var_136, adj_127, adj_136, adj_137);
            wp::adj_extract(var_122, var_134, adj_122, adj_134, adj_135);
            // adj: c01 += v_a[0] * v_b[1]                                                    <L 106>
            wp::adj_add(var_19, var_132, adj_19, adj_132, adj_133);
            wp::adj_mul(var_129, var_131, adj_129, adj_131, adj_132);
            wp::adj_extract(var_127, var_130, adj_127, adj_130, adj_131);
            wp::adj_extract(var_122, var_128, adj_122, adj_128, adj_129);
            // adj: c00 += v_a[0] * v_b[0]                                                    <L 105>
            wp::adj_mul(var_110, var_126, adj_110, adj_126, adj_127);
            wp::adj_div(var_123, var_125, var_126, adj_123, adj_125, adj_126);
            wp::adj_add(var_112, var_124, adj_112, adj_124, adj_125);
            wp::adj_length(var_102, var_123, adj_102, adj_123);
            // adj: v_b = n_b * (wp.length(b0) / (len_n_b + dtype_scalar(1.0e-8)))            <L 103>
            wp::adj_mul(var_109, var_121, adj_109, adj_121, adj_122);
            wp::adj_div(var_118, var_120, var_121, adj_118, adj_120, adj_121);
            wp::adj_add(var_111, var_119, adj_111, adj_119, adj_120);
            wp::adj_length(var_94, var_118, adj_94, adj_118);
            // adj: v_a = n_a * (wp.length(a0) / (len_n_a + dtype_scalar(1.0e-8)))            <L 102>
        }
        if (var_113) {
        }
        // adj: if len_n_a > dtype_scalar(1.0e-9) and len_n_b > dtype_scalar(1.0e-9):         <L 101>
        wp::adj_length(var_110, var_112, adj_110, adj_112);
        // adj: len_n_b = wp.length(n_b)                                                      <L 99>
        wp::adj_length(var_109, var_111, adj_109, adj_111);
        // adj: len_n_a = wp.length(n_a)                                                      <L 98>
        wp::adj_cross(var_102, var_107, adj_102, adj_107, adj_110);
        // adj: n_b = wp.cross(b0, b1)                                                        <L 97>
        wp::adj_cross(var_94, var_99, adj_94, adj_99, adj_109);
        // adj: n_a = wp.cross(a0, a1)                                                        <L 96>
        wp::adj_copy(var_108, adj_106, adj_107);
        wp::adj_address(var_flat_b, var_105, adj_flat_b, adj_105, adj_106);
        wp::adj_add(var_2, var_104, adj_2, adj_104, adj_105);
        // adj: b1 = flat_b[start_idx + 1]                                                    <L 94>
        wp::adj_copy(var_103, adj_101, adj_102);
        wp::adj_address(var_flat_b, var_2, adj_flat_b, adj_2, adj_101);
        // adj: b0 = flat_b[start_idx]                                                        <L 93>
        wp::adj_copy(var_100, adj_98, adj_99);
        wp::adj_address(var_flat_a, var_97, adj_flat_a, adj_97, adj_98);
        wp::adj_add(var_2, var_96, adj_2, adj_96, adj_97);
        // adj: a1 = flat_a[start_idx + 1]                                                    <L 92>
        wp::adj_copy(var_95, adj_93, adj_94);
        wp::adj_address(var_flat_a, var_2, adj_flat_a, adj_2, adj_93);
        // adj: a0 = flat_a[start_idx]                                                        <L 91>
    }
    // adj: if count >= 2:                                                                    <L 90>
    var_28 = wp::iter_reverse(var_28);
    start_for_1:;
        if (iter_cmp(var_28) == 0) goto end_for_1;
        var_29 = wp::iter_next(var_28);
    	adj_30 = {};
    	adj_31 = {};
    	adj_32 = {};
    	adj_33 = {};
    	adj_34 = {};
    	adj_35 = {};
    	adj_36 = {};
    	adj_37 = {};
    	adj_38 = {};
    	adj_39 = {};
    	adj_40 = {};
    	adj_41 = {};
    	adj_42 = {};
    	adj_43 = {};
    	adj_44 = {};
    	adj_45 = {};
    	adj_46 = {};
    	adj_47 = {};
    	adj_48 = {};
    	adj_49 = {};
    	adj_50 = {};
    	adj_51 = {};
    	adj_52 = {};
    	adj_53 = {};
    	adj_54 = {};
    	adj_55 = {};
    	adj_56 = {};
    	adj_57 = {};
    	adj_58 = {};
    	adj_59 = {};
    	adj_60 = {};
    	adj_61 = {};
    	adj_62 = {};
    	adj_63 = {};
    	adj_64 = {};
    	adj_65 = {};
    	adj_66 = {};
    	adj_67 = {};
    	adj_68 = {};
    	adj_69 = {};
    	adj_70 = {};
    	adj_71 = {};
    	adj_72 = {};
    	adj_73 = {};
    	adj_74 = {};
    	adj_75 = {};
    	adj_76 = {};
    	adj_77 = {};
    	adj_78 = {};
    	adj_79 = {};
    	adj_80 = {};
    	adj_81 = {};
    	adj_82 = {};
    	adj_83 = {};
    	adj_84 = {};
    	adj_85 = {};
    	adj_86 = {};
    	adj_87 = {};
    	adj_88 = {};
    	adj_89 = {};
    	adj_90 = {};
        // idx = start_idx + i                                                                <L 73>
        var_30 = wp::add(var_2, var_29);
        // vec_a = flat_a[idx]                                                                <L 74>
        var_31 = wp::address(var_flat_a, var_30);
        var_33 = wp::load(var_31);
        var_32 = wp::copy(var_33);
        // vec_b = flat_b[idx]                                                                <L 75>
        var_34 = wp::address(var_flat_b, var_30);
        var_36 = wp::load(var_34);
        var_35 = wp::copy(var_36);
        // c00 += vec_a[0] * vec_b[0]                                                         <L 78>
        var_38 = wp::extract(var_32, var_37);
        var_40 = wp::extract(var_35, var_39);
        var_41 = wp::mul(var_38, var_40);
        var_42 = wp::add(var_19, var_41);
        // c01 += vec_a[0] * vec_b[1]                                                         <L 79>
        var_44 = wp::extract(var_32, var_43);
        var_46 = wp::extract(var_35, var_45);
        var_47 = wp::mul(var_44, var_46);
        var_48 = wp::add(var_20, var_47);
        // c02 += vec_a[0] * vec_b[2]                                                         <L 80>
        var_50 = wp::extract(var_32, var_49);
        var_52 = wp::extract(var_35, var_51);
        var_53 = wp::mul(var_50, var_52);
        var_54 = wp::add(var_21, var_53);
        // c10 += vec_a[1] * vec_b[0]                                                         <L 82>
        var_56 = wp::extract(var_32, var_55);
        var_58 = wp::extract(var_35, var_57);
        var_59 = wp::mul(var_56, var_58);
        var_60 = wp::add(var_22, var_59);
        // c11 += vec_a[1] * vec_b[1]                                                         <L 83>
        var_62 = wp::extract(var_32, var_61);
        var_64 = wp::extract(var_35, var_63);
        var_65 = wp::mul(var_62, var_64);
        var_66 = wp::add(var_23, var_65);
        // c12 += vec_a[1] * vec_b[2]                                                         <L 84>
        var_68 = wp::extract(var_32, var_67);
        var_70 = wp::extract(var_35, var_69);
        var_71 = wp::mul(var_68, var_70);
        var_72 = wp::add(var_24, var_71);
        // c20 += vec_a[2] * vec_b[0]                                                         <L 86>
        var_74 = wp::extract(var_32, var_73);
        var_76 = wp::extract(var_35, var_75);
        var_77 = wp::mul(var_74, var_76);
        var_78 = wp::add(var_25, var_77);
        // c21 += vec_a[2] * vec_b[1]                                                         <L 87>
        var_80 = wp::extract(var_32, var_79);
        var_82 = wp::extract(var_35, var_81);
        var_83 = wp::mul(var_80, var_82);
        var_84 = wp::add(var_26, var_83);
        // c22 += vec_a[2] * vec_b[2]                                                         <L 88>
        var_86 = wp::extract(var_32, var_85);
        var_88 = wp::extract(var_35, var_87);
        var_89 = wp::mul(var_86, var_88);
        var_90 = wp::add(var_27, var_89);
        wp::assign(var_19, var_42);
        wp::assign(var_20, var_48);
        wp::assign(var_21, var_54);
        wp::assign(var_22, var_60);
        wp::assign(var_23, var_66);
        wp::assign(var_24, var_72);
        wp::assign(var_25, var_78);
        wp::assign(var_26, var_84);
        wp::assign(var_27, var_90);
        wp::adj_assign(var_27, var_90, adj_27, adj_90);
        wp::adj_assign(var_26, var_84, adj_26, adj_84);
        wp::adj_assign(var_25, var_78, adj_25, adj_78);
        wp::adj_assign(var_24, var_72, adj_24, adj_72);
        wp::adj_assign(var_23, var_66, adj_23, adj_66);
        wp::adj_assign(var_22, var_60, adj_22, adj_60);
        wp::adj_assign(var_21, var_54, adj_21, adj_54);
        wp::adj_assign(var_20, var_48, adj_20, adj_48);
        wp::adj_assign(var_19, var_42, adj_19, adj_42);
        wp::adj_add(var_27, var_89, adj_27, adj_89, adj_90);
        wp::adj_mul(var_86, var_88, adj_86, adj_88, adj_89);
        wp::adj_extract(var_35, var_87, adj_35, adj_87, adj_88);
        wp::adj_extract(var_32, var_85, adj_32, adj_85, adj_86);
        // adj: c22 += vec_a[2] * vec_b[2]                                                    <L 88>
        wp::adj_add(var_26, var_83, adj_26, adj_83, adj_84);
        wp::adj_mul(var_80, var_82, adj_80, adj_82, adj_83);
        wp::adj_extract(var_35, var_81, adj_35, adj_81, adj_82);
        wp::adj_extract(var_32, var_79, adj_32, adj_79, adj_80);
        // adj: c21 += vec_a[2] * vec_b[1]                                                    <L 87>
        wp::adj_add(var_25, var_77, adj_25, adj_77, adj_78);
        wp::adj_mul(var_74, var_76, adj_74, adj_76, adj_77);
        wp::adj_extract(var_35, var_75, adj_35, adj_75, adj_76);
        wp::adj_extract(var_32, var_73, adj_32, adj_73, adj_74);
        // adj: c20 += vec_a[2] * vec_b[0]                                                    <L 86>
        wp::adj_add(var_24, var_71, adj_24, adj_71, adj_72);
        wp::adj_mul(var_68, var_70, adj_68, adj_70, adj_71);
        wp::adj_extract(var_35, var_69, adj_35, adj_69, adj_70);
        wp::adj_extract(var_32, var_67, adj_32, adj_67, adj_68);
        // adj: c12 += vec_a[1] * vec_b[2]                                                    <L 84>
        wp::adj_add(var_23, var_65, adj_23, adj_65, adj_66);
        wp::adj_mul(var_62, var_64, adj_62, adj_64, adj_65);
        wp::adj_extract(var_35, var_63, adj_35, adj_63, adj_64);
        wp::adj_extract(var_32, var_61, adj_32, adj_61, adj_62);
        // adj: c11 += vec_a[1] * vec_b[1]                                                    <L 83>
        wp::adj_add(var_22, var_59, adj_22, adj_59, adj_60);
        wp::adj_mul(var_56, var_58, adj_56, adj_58, adj_59);
        wp::adj_extract(var_35, var_57, adj_35, adj_57, adj_58);
        wp::adj_extract(var_32, var_55, adj_32, adj_55, adj_56);
        // adj: c10 += vec_a[1] * vec_b[0]                                                    <L 82>
        wp::adj_add(var_21, var_53, adj_21, adj_53, adj_54);
        wp::adj_mul(var_50, var_52, adj_50, adj_52, adj_53);
        wp::adj_extract(var_35, var_51, adj_35, adj_51, adj_52);
        wp::adj_extract(var_32, var_49, adj_32, adj_49, adj_50);
        // adj: c02 += vec_a[0] * vec_b[2]                                                    <L 80>
        wp::adj_add(var_20, var_47, adj_20, adj_47, adj_48);
        wp::adj_mul(var_44, var_46, adj_44, adj_46, adj_47);
        wp::adj_extract(var_35, var_45, adj_35, adj_45, adj_46);
        wp::adj_extract(var_32, var_43, adj_32, adj_43, adj_44);
        // adj: c01 += vec_a[0] * vec_b[1]                                                    <L 79>
        wp::adj_add(var_19, var_41, adj_19, adj_41, adj_42);
        wp::adj_mul(var_38, var_40, adj_38, adj_40, adj_41);
        wp::adj_extract(var_35, var_39, adj_35, adj_39, adj_40);
        wp::adj_extract(var_32, var_37, adj_32, adj_37, adj_38);
        // adj: c00 += vec_a[0] * vec_b[0]                                                    <L 78>
        wp::adj_copy(var_36, adj_34, adj_35);
        wp::adj_address(var_flat_b, var_30, adj_flat_b, adj_30, adj_34);
        // adj: vec_b = flat_b[idx]                                                           <L 75>
        wp::adj_copy(var_33, adj_31, adj_32);
        wp::adj_address(var_flat_a, var_30, adj_flat_a, adj_30, adj_31);
        // adj: vec_a = flat_a[idx]                                                           <L 74>
        wp::adj_add(var_2, var_29, adj_2, adj_29, adj_30);
        // adj: idx = start_idx + i                                                           <L 73>
    	goto start_for_1;
    end_for_1:;
    // adj: for i in range(count):                                                            <L 72>
    // adj: c22 = dtype_scalar(0.0)                                                           <L 70>
    // adj: c21 = dtype_scalar(0.0)                                                           <L 69>
    // adj: c20 = dtype_scalar(0.0)                                                           <L 68>
    // adj: c12 = dtype_scalar(0.0)                                                           <L 67>
    // adj: c11 = dtype_scalar(0.0)                                                           <L 66>
    // adj: c10 = dtype_scalar(0.0)                                                           <L 65>
    // adj: c02 = dtype_scalar(0.0)                                                           <L 64>
    // adj: c01 = dtype_scalar(0.0)                                                           <L 63>
    // adj: c00 = dtype_scalar(0.0)                                                           <L 62>
    if (var_8) {
        label0:;
        // adj: return                                                                        <L 58>
        wp::adj_array_store(var_cov_matrices, var_0, var_18, adj_cov_matrices, adj_0, adj_18);
        // adj: cov_matrices[tid] = dtype_mat(                                                <L 52>
        wp::adj_mat_t(var_9, var_10, var_11, var_12, var_13, var_14, var_15, var_16, var_17, adj_9, adj_10, adj_11, adj_12, adj_13, adj_14, adj_15, adj_16, adj_17, adj_18);
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0)                       <L 55>
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 54>
        // adj: dtype_scalar(0.0), dtype_scalar(0.0), dtype_scalar(0.0),                      <L 53>
        // adj: cov_matrices[tid] = dtype_mat(                                                <L 52>
    }
    // adj: if count == 0:                                                                    <L 50>
    wp::adj_copy(var_6, adj_4, adj_5);
    wp::adj_address(var_counts, var_0, adj_counts, adj_0, adj_4);
    // adj: count = counts[tid]                                                               <L 48>
    wp::adj_copy(var_3, adj_1, adj_2);
    wp::adj_address(var_offsets, var_0, adj_offsets, adj_0, adj_1);
    // adj: start_idx = offsets[tid]                                                          <L 47>
    // adj: tid = wp.tid()                                                                    <L 45>
    // adj: def compute_covariance_matrices(                                                  <L 33>
    return;
}



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_forward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_kernel_forward<wp_linear_contiguous>(*dim, task_index, _wp_args);
    }
}

static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_forward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->flat_a.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_args->flat_b.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_args->offsets.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->counts.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)));
    if (wp_linear_contiguous)
        _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_forward_tasks<true>(dim, _wp_args);
    else
        _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_forward_tasks<false>(dim, _wp_args);
}

extern "C" {

// Python CPU entry points
WP_API void _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_forward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_args)
{
    _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_forward_dispatch(dim, _wp_args);
}

} // extern C



template <bool wp_linear_contiguous>
static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_backward_tasks(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_adj_args)
{
    for (size_t task_index = 0; task_index < dim->size; ++task_index)
    {
        _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_kernel_backward<wp_linear_contiguous>(
            *dim, task_index, _wp_args, _wp_adj_args);
    }
}

static WP_FORCEINLINE void _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_backward_dispatch(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_adj_args)
{
    wp::tile_shared_storage_t tile_mem;
#if defined(WP_ENABLE_TILES_IN_STACK_MEMORY)
    wp::shared_tile_storage = &tile_mem;
#endif

    const bool wp_linear_contiguous = dim->coord_mult == 1 && ((_wp_args->flat_a.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_adj_args->flat_a.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_args->flat_b.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_adj_args->flat_b.strides[0] == (int)sizeof(wp::vec_t<3, wp::float64>)) & (_wp_args->offsets.strides[0] == (int)sizeof(wp::int32)) & (_wp_adj_args->offsets.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->counts.strides[0] == (int)sizeof(wp::int32)) & (_wp_adj_args->counts.strides[0] == (int)sizeof(wp::int32)) & (_wp_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)) & (_wp_adj_args->cov_matrices.strides[0] == (int)sizeof(wp::mat_t<3, 3, wp::float64>)));
    if (wp_linear_contiguous)
        _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_backward_tasks<true>(dim, _wp_args, _wp_adj_args);
    else
        _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_backward_tasks<false>(dim, _wp_args, _wp_adj_args);
}

extern "C" {

WP_API void _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_backward(
    wp::launch_bounds_t<1> *dim,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_args,
    wp_args__create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2 *_wp_adj_args)
{
    _create_covariance_kernel__locals__compute_covariance_matrices_f94bc9b2_cpu_backward_dispatch(dim, _wp_args, _wp_adj_args);
}

} // extern C

